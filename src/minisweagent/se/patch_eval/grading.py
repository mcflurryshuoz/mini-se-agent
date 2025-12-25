"""Grading functions for patch evaluation.

Migrated from SWE-bench/SWE-smith harness.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .constants import (
    APPLY_PATCH_FAIL,
    FAIL_TO_FAIL,
    FAIL_TO_PASS,
    PASS_TO_FAIL,
    PASS_TO_PASS,
    RESET_FAILED,
    START_TEST_OUTPUT,
    END_TEST_OUTPUT,
    TEST_OUTPUT_START,
    TEST_OUTPUT_END,
    TESTS_ERROR,
    TESTS_TIMEOUT,
    ResolvedStatus,
    TestStatus,
)
from .log_parsers import get_log_parser


@dataclass
class EvalResult:
    """Evaluation result for a single trajectory/patch."""
    traj_id: int
    resolved: bool
    f2p_success: int
    f2p_total: int
    p2p_success: int
    p2p_total: int

    @property
    def f2p_ratio(self) -> float:
        return self.f2p_success / self.f2p_total if self.f2p_total > 0 else 0.0

    @property
    def p2p_ratio(self) -> float:
        return self.p2p_success / self.p2p_total if self.p2p_total > 0 else 0.0

    @property
    def combined_score(self) -> float:
        """Combined score weighted by f2p (more important) and p2p."""
        return 0.7 * self.f2p_ratio + 0.3 * self.p2p_ratio


def test_passed(case: str, sm: dict[str, str]) -> bool:
    """Check if a test case passed."""
    return case in sm and sm[case] in [TestStatus.PASSED.value, TestStatus.XFAIL.value]


def test_failed(case: str, sm: dict[str, str]) -> bool:
    """Check if a test case failed."""
    return case not in sm or sm[case] in [TestStatus.FAILED.value, TestStatus.ERROR.value]


def read_test_output(content: str) -> tuple[str | None, bool]:
    """Extract test output from log content.
    
    Returns:
        Tuple of (test_output, found) where found indicates if markers were found.
    """
    if APPLY_PATCH_FAIL in content:
        return None, False
    if TESTS_TIMEOUT in content:
        return None, False

    # Try SWE-bench markers
    if START_TEST_OUTPUT in content and END_TEST_OUTPUT in content:
        test_content = content.split(START_TEST_OUTPUT)[1].split(END_TEST_OUTPUT)[0]
        return test_content, True

    # Try SWE-smith markers
    if TEST_OUTPUT_START in content and TEST_OUTPUT_END in content:
        start_sep = f"+ : '{TEST_OUTPUT_START}'"
        end_sep = f"+ : '{TEST_OUTPUT_END}'"
        start_idx = content.find(start_sep)
        end_idx = content.find(end_sep)
        if start_idx >= 0 and end_idx > start_idx:
            return content[start_idx:end_idx][len(start_sep):], True

    return content, False


def get_logs_eval(
    log_content: str,
    repo: str,
) -> tuple[dict[str, str], bool]:
    """Retrieve evaluation results from log content.
    
    Args:
        log_content: The test log content
        repo: Repository name for selecting the right parser
        
    Returns:
        Tuple of (status_map, found) where status_map maps test cases to status.
    """
    bad_codes = [APPLY_PATCH_FAIL, RESET_FAILED, TESTS_ERROR, TESTS_TIMEOUT]
    if any(x in log_content for x in bad_codes):
        return {}, False
    if not (START_TEST_OUTPUT in log_content and END_TEST_OUTPUT in log_content):
        # Try SWE-smith markers
        if not (TEST_OUTPUT_START in log_content and TEST_OUTPUT_END in log_content):
            return {}, False

    test_output, found = read_test_output(log_content)
    if not found or test_output is None:
        return {}, False

    log_parser = get_log_parser(repo)
    status_map = log_parser(test_output)

    # If no results found, try parsing entire content as fallback
    if not status_map:
        status_map = log_parser(log_content)

    return status_map, True


def get_eval_tests_report(
    eval_status_map: dict[str, str],
    gold_results: dict[str, list[str]],
    calculate_to_fail: bool = False,
) -> dict[str, dict[str, list[str]]]:
    """Create a report based on failure/pass change from gold results to eval results.
    
    Args:
        eval_status_map: Evaluation status map from test output
        gold_results: Gold results with FAIL_TO_PASS and PASS_TO_PASS keys
        calculate_to_fail: Whether to calculate metrics for "x to fail" tests
        
    Returns:
        Report dict with success/failure lists for each category.
    """
    f2p_success, f2p_failure = [], []
    for test_case in gold_results.get(FAIL_TO_PASS, []):
        if test_passed(test_case, eval_status_map):
            f2p_success.append(test_case)
        elif test_failed(test_case, eval_status_map):
            f2p_failure.append(test_case)

    p2p_success, p2p_failure = [], []
    for test_case in gold_results.get(PASS_TO_PASS, []):
        if test_passed(test_case, eval_status_map):
            p2p_success.append(test_case)
        elif test_failed(test_case, eval_status_map):
            p2p_failure.append(test_case)

    results = {
        FAIL_TO_PASS: {"success": f2p_success, "failure": f2p_failure},
        PASS_TO_PASS: {"success": p2p_success, "failure": p2p_failure},
    }

    f2f_success, f2f_failure = [], []
    p2f_success, p2f_failure = [], []
    if calculate_to_fail:
        for test_case in gold_results.get(FAIL_TO_FAIL, []):
            if test_passed(test_case, eval_status_map):
                f2f_success.append(test_case)
            elif test_failed(test_case, eval_status_map):
                f2f_failure.append(test_case)

        for test_case in gold_results.get(PASS_TO_FAIL, []):
            if test_passed(test_case, eval_status_map):
                p2f_success.append(test_case)
            elif test_failed(test_case, eval_status_map):
                p2f_failure.append(test_case)

    results.update({
        FAIL_TO_FAIL: {"success": f2f_success, "failure": f2f_failure},
        PASS_TO_FAIL: {"success": p2f_success, "failure": p2f_failure},
    })
    return results


def compute_fail_to_pass(report: dict[str, dict[str, Any]]) -> float:
    """Compute fail-to-pass metric from a single report."""
    total = len(report[FAIL_TO_PASS]["success"]) + len(report[FAIL_TO_PASS]["failure"])
    if total == 0:
        return 1.0
    return len(report[FAIL_TO_PASS]["success"]) / total


def compute_pass_to_pass(report: dict[str, dict[str, Any]]) -> float:
    """Compute pass-to-pass metric from a single report."""
    total = len(report[PASS_TO_PASS]["success"]) + len(report[PASS_TO_PASS]["failure"])
    if total == 0:
        return 1.0
    return len(report[PASS_TO_PASS]["success"]) / total


def get_resolution_status(report: dict[str, dict[str, Any]]) -> str:
    """Determine resolved status of an evaluation instance.
    
    Criteria:
        - If fail-to-pass = 1 and pass-to-pass = 1 -> FULL
        - If (fail-to-pass < 1 and > 0) and pass-to-pass = 1 -> PARTIAL
        - Otherwise -> NO
    """
    f2p = compute_fail_to_pass(report)
    p2p = compute_pass_to_pass(report)

    if f2p == 1 and p2p == 1:
        return ResolvedStatus.FULL.value
    elif 0 < f2p < 1 and p2p == 1:
        return ResolvedStatus.PARTIAL.value
    return ResolvedStatus.NO.value


def get_eval_report(
    log_content: str,
    repo: str,
    fail_to_pass: list[str],
    pass_to_pass: list[str],
    include_tests_status: bool = True,
) -> dict[str, Any]:
    """Generate an evaluation report from test log content.
    
    Args:
        log_content: Test output log content
        repo: Repository name for parser selection
        fail_to_pass: List of expected FAIL_TO_PASS test cases
        pass_to_pass: List of expected PASS_TO_PASS test cases
        include_tests_status: Whether to include detailed test status
        
    Returns:
        Report dict with resolved status and optionally test details.
    """
    report_map: dict[str, Any] = {
        "patch_successfully_applied": False,
        "resolved": False,
    }

    eval_status_map, found = get_logs_eval(log_content, repo)
    if not found:
        return report_map

    report_map["patch_successfully_applied"] = True

    gold_results = {
        FAIL_TO_PASS: fail_to_pass,
        PASS_TO_PASS: pass_to_pass,
    }

    report = get_eval_tests_report(eval_status_map, gold_results)
    if get_resolution_status(report) == ResolvedStatus.FULL.value:
        report_map["resolved"] = True

    if include_tests_status:
        report_map["tests_status"] = report

    return report_map


def grade_from_log_file(
    log_path: Path,
    repo: str,
    fail_to_pass: list[str],
    pass_to_pass: list[str],
) -> dict[str, Any]:
    """Grade a patch from a test output log file."""
    if not log_path.exists():
        return {
            "patch_successfully_applied": False,
            "resolved": False,
            "error": "Log file not found",
        }
    return get_eval_report(
        log_content=log_path.read_text(),
        repo=repo,
        fail_to_pass=fail_to_pass,
        pass_to_pass=pass_to_pass,
    )

