"""Main evaluator API for patch evaluation.

This module provides the high-level API for evaluating patches directly,
without subprocess calls to external evaluation scripts.

Note: Docker-based evaluation requires the 'docker' package.
Install with: pip install docker
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from minisweagent.utils.log import logger

from .constants import (
    DEFAULT_TIMEOUT,
    FAIL_TO_PASS,
    PASS_TO_PASS,
    RUN_EVALUATION_LOG_DIR,
)
from .grading import EvalResult, get_eval_report
from .runner import DockerRunner

# Non-test file extensions (skip these when extracting test directives)
NON_TEST_EXTS = (".txt", ".md", ".rst", ".json", ".yml", ".yaml", ".toml", ".cfg", ".ini")


def get_test_directives_from_patch(test_patch: str, repo: str = "") -> list[str]:
    """Extract test file paths from a test patch.
    
    Args:
        test_patch: The test patch content
        repo: Repository name (used for Django special handling)
        
    Returns:
        List of test file paths or module references
    """
    if not test_patch:
        return []
    
    diff_pat = r"diff --git a/.* b/(.*)"
    directives = re.findall(diff_pat, test_patch)
    directives = [d for d in directives if not any(d.endswith(ext) for ext in NON_TEST_EXTS)]
    
    # For Django tests, remove extension + "tests/" prefix and convert slashes to dots
    if repo == "django/django":
        directives_transformed = []
        for d in directives:
            d = d[:-len(".py")] if d.endswith(".py") else d
            d = d[len("tests/"):] if d.startswith("tests/") else d
            d = d.replace("/", ".")
            directives_transformed.append(d)
        directives = directives_transformed
    
    return directives


@dataclass
class PatchEvaluator:
    """Evaluator for patch quality assessment using Docker containers."""

    image_name: str
    repo: str
    fail_to_pass: list[str] = field(default_factory=list)
    pass_to_pass: list[str] = field(default_factory=list)
    test_command: str = "pytest --disable-warnings --color=no --tb=no --verbose"
    timeout: int = DEFAULT_TIMEOUT
    log_dir: Path = field(default_factory=lambda: RUN_EVALUATION_LOG_DIR)
    test_patch: str = ""
    test_directives: list[str] = field(default_factory=list)
    is_swesmith: bool = False

    def __post_init__(self):
        self._runner = DockerRunner(
            image_name=self.image_name,
            log_dir=self.log_dir,
            timeout=self.timeout,
        )

    def evaluate(
        self,
        instance_id: str,
        patch: str,
        run_id: str,
        checkout_commit: str | None = None,
        is_gold: bool = False,
    ) -> dict[str, Any]:
        """Evaluate a single patch.
        
        Args:
            instance_id: The instance being evaluated
            patch: The patch content to evaluate
            run_id: Unique run identifier
            checkout_commit: Optional commit to checkout before applying patch
            is_gold: Whether this is a gold patch (apply in reverse)
            
        Returns:
            Evaluation report dict with resolved status and test details.
        """
        if not patch or len(patch.strip()) == 0:
            return {
                "resolved": False,
                "patch_exists": False,
                "f2p_success": 0,
                "f2p_total": len(self.fail_to_pass),
                "p2p_success": 0,
                "p2p_total": len(self.pass_to_pass),
            }

        # Get test files for reverting after patch application
        f2p_files = self._get_test_files(self.fail_to_pass)
        p2p_files = self._get_test_files(self.pass_to_pass)

        # Run evaluation in container
        test_output_path, timed_out = self._runner.run_patch_evaluation(
            instance_id=instance_id,
            patch=patch,
            test_command=self.test_command,
            run_id=run_id,
            checkout_commit=checkout_commit,
            is_gold=is_gold,
            f2p_files=f2p_files,
            p2p_files=p2p_files,
            test_patch=self.test_patch,
            test_directives=self.test_directives,
            repo=self.repo,
            is_swesmith=self.is_swesmith,
        )

        if test_output_path is None:
            return {
                "resolved": False,
                "error": "Evaluation failed",
                "f2p_success": 0,
                "f2p_total": len(self.fail_to_pass),
                "p2p_success": 0,
                "p2p_total": len(self.pass_to_pass),
            }

        # Grade the test output (even if timed out, we can still parse partial results)
        log_content = Path(test_output_path).read_text()
        report = get_eval_report(
            log_content=log_content,
            repo=self.repo,
            fail_to_pass=self.fail_to_pass,
            pass_to_pass=self.pass_to_pass,
        )

        # Extract counts from report
        tests_status = report.get("tests_status", {})
        f2p = tests_status.get(FAIL_TO_PASS, {})
        p2p = tests_status.get(PASS_TO_PASS, {})

        result = {
            "resolved": False if timed_out else report.get("resolved", False),
            "patch_successfully_applied": report.get("patch_successfully_applied", False),
            "f2p_success": len(f2p.get("success", [])),
            "f2p_total": len(f2p.get("success", [])) + len(f2p.get("failure", [])),
            "p2p_success": len(p2p.get("success", [])),
            "p2p_total": len(p2p.get("success", [])) + len(p2p.get("failure", [])),
            "tests_status": tests_status,
        }
        
        if timed_out:
            result["timed_out"] = True

        # Save report.json alongside test_output.txt
        report_path = Path(test_output_path).parent / "report.json"
        report_path.write_text(json.dumps(result, indent=2))

        return result

    def _get_test_files(self, tests: list[str]) -> list[str]:
        """Extract test file paths from test names."""
        return sorted(set(x.split("::", 1)[0] for x in tests if "::" in x))


def evaluate_patch(
    instance_id: str,
    patch: str,
    image_name: str,
    repo: str,
    fail_to_pass: list[str],
    pass_to_pass: list[str],
    test_command: str,
    run_id: str,
    timeout: int = DEFAULT_TIMEOUT,
    checkout_commit: str | None = None,
    test_patch: str = "",
    test_directives: list[str] | None = None,
    is_swesmith: bool = False,
) -> dict[str, Any]:
    """Convenience function to evaluate a single patch.
    
    Args:
        instance_id: The instance being evaluated
        patch: The patch content to evaluate
        image_name: Docker image name for evaluation
        repo: Repository name
        fail_to_pass: List of expected FAIL_TO_PASS test cases
        pass_to_pass: List of expected PASS_TO_PASS test cases
        test_command: Command to run tests
        run_id: Unique run identifier
        timeout: Timeout for test execution
        checkout_commit: Optional commit to checkout
        test_patch: The test patch to apply (contains new test cases)
        test_directives: Test file paths to append to test_command
        is_swesmith: Whether this is a SWE-smith instance
        
    Returns:
        Evaluation report dict.
    """
    evaluator = PatchEvaluator(
        image_name=image_name,
        repo=repo,
        fail_to_pass=fail_to_pass,
        pass_to_pass=pass_to_pass,
        test_command=test_command,
        timeout=timeout,
        test_patch=test_patch,
        test_directives=test_directives or [],
        is_swesmith=is_swesmith,
    )
    return evaluator.evaluate(
        instance_id=instance_id,
        patch=patch,
        run_id=run_id,
        checkout_commit=checkout_commit,
    )


def evaluate_trajectories(
    instance_id: str,
    traj_files_by_id: dict[int, Path],
    image_name: str,
    repo: str,
    fail_to_pass: list[str],
    pass_to_pass: list[str],
    test_command: str,
    timeout: int = DEFAULT_TIMEOUT,
    checkout_commit: str | None = None,
    log_dir: Path | None = None,
    test_directives: list[str] | None = None,
) -> dict[int, EvalResult]:
    """Evaluate multiple trajectories and return results.
    
    Args:
        instance_id: The instance being evaluated
        traj_files_by_id: Mapping of trajectory ID to trajectory file path
        image_name: Docker image name for evaluation
        repo: Repository name
        fail_to_pass: List of expected FAIL_TO_PASS test cases
        pass_to_pass: List of expected PASS_TO_PASS test cases
        test_command: Command to run tests
        timeout: Timeout for test execution
        checkout_commit: Optional commit to checkout
        log_dir: Directory for evaluation logs
        test_directives: Specific test files/modules to run
        
    Returns:
        Dict mapping trajectory ID to EvalResult.
    """
    evaluator = PatchEvaluator(
        image_name=image_name,
        repo=repo,
        fail_to_pass=fail_to_pass,
        pass_to_pass=pass_to_pass,
        test_command=test_command,
        timeout=timeout,
        test_directives=test_directives or [],
        **({"log_dir": log_dir} if log_dir else {}),
    )

    results: dict[int, EvalResult] = {}

    for traj_id, traj_file in traj_files_by_id.items():
        try:
            traj_data = json.loads(traj_file.read_text())
            patch = traj_data.get("info", {}).get("submission", "")

            if not patch:
                results[traj_id] = EvalResult(
                    traj_id=traj_id,
                    resolved=False,
                    f2p_success=0,
                    f2p_total=len(fail_to_pass),
                    p2p_success=0,
                    p2p_total=len(pass_to_pass),
                )
                continue

            run_id = f"traj_eval_{instance_id}_{traj_id}"
            eval_result = evaluator.evaluate(
                instance_id=instance_id,
                patch=patch,
                run_id=run_id,
                checkout_commit=checkout_commit,
            )

            results[traj_id] = EvalResult(
                traj_id=traj_id,
                resolved=eval_result.get("resolved", False),
                f2p_success=eval_result.get("f2p_success", 0),
                f2p_total=eval_result.get("f2p_total", len(fail_to_pass)),
                p2p_success=eval_result.get("p2p_success", 0),
                p2p_total=eval_result.get("p2p_total", len(pass_to_pass)),
            )

            logger.info(
                f"Trajectory {traj_id}: resolved={results[traj_id].resolved}, "
                f"f2p={results[traj_id].f2p_success}/{results[traj_id].f2p_total}, "
                f"p2p={results[traj_id].p2p_success}/{results[traj_id].p2p_total}"
            )

        except Exception as e:
            logger.error(f"Error evaluating trajectory {traj_id}: {e}")
            results[traj_id] = EvalResult(
                traj_id=traj_id,
                resolved=False,
                f2p_success=0,
                f2p_total=len(fail_to_pass),
                p2p_success=0,
                p2p_total=len(pass_to_pass),
            )

    return results


def select_topk_by_eval(
    instance_id: str,
    traj_files_by_id: dict[int, Path],
    candidate_ids: list[int],
    topk: int,
    image_name: str,
    repo: str,
    fail_to_pass: list[str],
    pass_to_pass: list[str],
    test_command: str,
    fallback_scorer: Callable | None = None,
    timeout: int = DEFAULT_TIMEOUT,
    checkout_commit: str | None = None,
    log_dir: Path | None = None,
    test_directives: list[str] | None = None,
) -> tuple[list[int], dict[int, float]]:
    """Select top-k trajectories based on real evaluation results.
    
    Priority:
    1. Fully resolved trajectories (resolved=True)
    2. Partially passing based on f2p/p2p ratios
    3. Fall back to rule-based scoring if not enough candidates
    
    Args:
        instance_id: The instance being evaluated
        traj_files_by_id: Mapping of trajectory ID to trajectory file path
        candidate_ids: List of candidate trajectory IDs
        topk: Number of top trajectories to select
        image_name: Docker image name for evaluation
        repo: Repository name
        fail_to_pass: List of expected FAIL_TO_PASS test cases
        pass_to_pass: List of expected PASS_TO_PASS test cases
        test_command: Command to run tests
        fallback_scorer: Fallback scoring function
        timeout: Timeout for test execution
        checkout_commit: Optional commit to checkout
        log_dir: Directory for evaluation logs
        test_directives: Specific test files/modules to run
        
    Returns:
        Tuple of (selected_ids, scores_dict)
    """
    # Filter to valid candidates
    valid_candidates = {tid: traj_files_by_id[tid] for tid in candidate_ids if tid in traj_files_by_id}

    if not valid_candidates:
        return [], {}

    # Run evaluation on all candidates
    logger.info(f"Running evaluation on {len(valid_candidates)} trajectories for {instance_id}")
    eval_results = evaluate_trajectories(
        instance_id=instance_id,
        traj_files_by_id=valid_candidates,
        image_name=image_name,
        repo=repo,
        fail_to_pass=fail_to_pass,
        pass_to_pass=pass_to_pass,
        test_command=test_command,
        timeout=timeout,
        checkout_commit=checkout_commit,
        log_dir=log_dir,
        test_directives=test_directives,
    )

    # Separate resolved and unresolved
    resolved_ids = [tid for tid, r in eval_results.items() if r.resolved]
    unresolved = [(tid, r) for tid, r in eval_results.items() if not r.resolved]

    # Sort unresolved by combined score
    unresolved.sort(key=lambda x: x[1].combined_score, reverse=True)

    # Build result
    selected: list[int] = []
    scores: dict[int, float] = {}

    # First add resolved trajectories (score=1.0)
    for tid in resolved_ids:
        if len(selected) < topk:
            selected.append(tid)
            scores[tid] = 1.0

    # Then add by combined score (only if score > 0)
    for tid, result in unresolved:
        if len(selected) < topk and result.combined_score > 0:
            selected.append(tid)
            scores[tid] = result.combined_score * 10

    logger.info(f"Eval-based selection: {len(resolved_ids)} resolved, selected {len(selected)} trajectories")

    # Fallback if not enough
    if len(selected) < topk and fallback_scorer is not None:
        remaining_ids = [tid for tid in candidate_ids if tid not in selected and tid in traj_files_by_id]
        if remaining_ids:
            remaining_files = {tid: traj_files_by_id[tid] for tid in remaining_ids}
            fallback_ids, fallback_scores = fallback_scorer(remaining_files, remaining_ids, topk - len(selected))
            for tid in fallback_ids:
                if len(selected) < topk:
                    selected.append(tid)
                    scores[tid] = fallback_scores.get(tid, 0.0)
            logger.info(f"Fallback added {len(fallback_ids)} more trajectories")

    return selected, scores


# SWE-smith style evaluator for swesmith datasets
@dataclass
class SWESmithEvaluator:
    """Evaluator specifically for SWE-smith style datasets."""

    repo_profile: Any  # RepoProfile from swesmith
    log_dir: Path = field(default_factory=lambda: RUN_EVALUATION_LOG_DIR)

    def __post_init__(self):
        self._runner = DockerRunner(
            image_name=self.repo_profile.image_name,
            log_dir=self.log_dir,
            timeout=self.repo_profile.timeout,
        )

    def evaluate(
        self,
        instance: dict,
        patch: str,
        run_id: str,
        f2p_only: bool = False,
        is_gold: bool = False,
    ) -> dict[str, Any]:
        """Evaluate a patch against a SWE-smith instance.
        
        Args:
            instance: SWE-smith instance dict
            patch: The patch to evaluate
            run_id: Unique run identifier
            f2p_only: Only test F2P files
            is_gold: Whether this is a gold patch
            
        Returns:
            Evaluation report dict.
        """
        instance_id = instance["instance_id"]
        test_command, _ = self.repo_profile.get_test_cmd(instance, f2p_only=f2p_only)

        f2p_files, p2p_files = self.repo_profile.get_test_files(instance)

        test_output_path, timed_out = self._runner.run_patch_evaluation(
            instance_id=instance_id,
            patch=patch,
            test_command=test_command,
            run_id=run_id,
            checkout_commit=instance_id,
            is_gold=is_gold,
            f2p_files=f2p_files,
            p2p_files=p2p_files,
        )

        if test_output_path is None:
            return {"resolved": False, "error": "Evaluation failed"}

        if timed_out:
            return {"resolved": False, "timed_out": True}

        # Use the profile's log parser
        log_content = Path(test_output_path).read_text()
        from .grading import get_logs_eval, get_eval_tests_report, get_resolution_status
        from .constants import ResolvedStatus

        # Parse using profile's parser
        test_status_map = self.repo_profile.log_parser(log_content)

        # Build gold results
        gold_results = {
            FAIL_TO_PASS: instance.get(FAIL_TO_PASS, []),
            PASS_TO_PASS: instance.get(PASS_TO_PASS, []),
        }

        report = get_eval_tests_report(test_status_map, gold_results)
        resolved = get_resolution_status(report) == ResolvedStatus.FULL.value

        return {
            "resolved": resolved,
            "tests_status": report,
        }

