"""Trajectory selection based on real SWE-bench/SWE-smith evaluation.

This module provides two approaches for trajectory evaluation:
1. Subprocess-based: Calls external SWE-bench/SWE-smith scripts (slower but simpler)
2. Direct evaluation: Uses minisweagent.se.patch_eval module (faster, embedded)

Use `select_topk_by_eval` for subprocess-based evaluation.
Use `select_topk_by_direct_eval` for direct evaluation with patch_eval module.
"""

import json
import subprocess
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from minisweagent.run.extra.swebench import DATASET_MAPPING
from minisweagent.utils.log import logger

# Re-export EvalResult from patch_eval for backwards compatibility
from minisweagent.se.patch_eval.grading import EvalResult


def is_swesmith_dataset(dataset: str) -> bool:
    """Check if dataset is SWE-smith."""
    return "smith" in dataset.lower() or "swesmith" in dataset.lower()


def run_single_eval(
    instance_id: str,
    patch: str,
    dataset: str,
    run_id: str,
    conda_env: str,
    max_workers: int = 4,
    swesmith_path: Path = Path("/data/harry/SWE-smith"),
    swebench_path: Path = Path("/data/harry/SWE-bench"),
    report_dir: Path | None = None,
) -> dict:
    """Run evaluation for a single prediction and return the report.
    
    Returns:
        Dict with keys: resolved, f2p_success, f2p_total, p2p_success, p2p_total
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        # Create preds.json
        preds = {
            instance_id: {
                "model_name_or_path": "SE-Agent",
                "instance_id": instance_id,
                "model_patch": patch,
            }
        }
        preds_path = Path(tmpdir) / "preds.json"
        preds_path.write_text(json.dumps(preds, indent=2))
        
        # Run evaluation
        if is_swesmith_dataset(dataset):
            eval_cmd = [
                "conda", "run", "-n", conda_env,
                "python", "-m", "swesmith.harness.eval",
                "--predictions_path", str(preds_path),
                "--run_id", run_id,
                "--workers", str(max_workers),
                "--instance_ids", instance_id,
            ]
            cwd = swesmith_path
            log_dir = cwd / "logs/run_evaluation" / run_id / instance_id
        else:
            eval_cmd = [
                "conda", "run", "-n", conda_env,
                "python", "-m", "swebench.harness.run_evaluation",
                "--dataset_name", DATASET_MAPPING.get(dataset, dataset),
                "--predictions_path", str(preds_path),
                "--max_workers", str(max_workers),
                "--run_id", run_id,
            ]
            cwd = swebench_path
            if report_dir:
                eval_cmd.extend(["--report_dir", str(report_dir)])
                log_dir = report_dir / run_id / "SE-Agent" / instance_id
            else:
                log_dir = cwd / "logs/run_evaluation" / run_id / "SE-Agent" / instance_id
        
        try:
            result = subprocess.run(eval_cmd, cwd=cwd, capture_output=True, text=True, timeout=600)
            if result.returncode != 0:
                logger.warning(f"Evaluation failed for {instance_id}: {result.stderr}")
                return {"resolved": False, "f2p_success": 0, "f2p_total": 0, "p2p_success": 0, "p2p_total": 0}
        except subprocess.TimeoutExpired:
            logger.warning(f"Evaluation timed out for {instance_id}")
            return {"resolved": False, "f2p_success": 0, "f2p_total": 0, "p2p_success": 0, "p2p_total": 0}
        
        # Parse report
        report_path = log_dir / "report.json"
        
        if not report_path.exists():
            return {"resolved": False, "f2p_success": 0, "f2p_total": 0, "p2p_success": 0, "p2p_total": 0}
        
        report = json.loads(report_path.read_text())
        tests_status = report.get("tests_status", {})
        
        f2p = tests_status.get("FAIL_TO_PASS", {})
        p2p = tests_status.get("PASS_TO_PASS", {})
        
        return {
            "resolved": report.get("resolved", False),
            "f2p_success": len(f2p.get("success", [])),
            "f2p_total": len(f2p.get("success", [])) + len(f2p.get("failure", [])),
            "p2p_success": len(p2p.get("success", [])),
            "p2p_total": len(p2p.get("success", [])) + len(p2p.get("failure", [])),
        }


def evaluate_trajectories(
    instance_id: str,
    traj_files_by_id: dict[int, Path],
    dataset: str,
    conda_env: str | None = None,
    max_workers: int = 4,
    swesmith_path: Path = Path("/data/harry/SWE-smith"),
    swebench_path: Path = Path("/data/harry/SWE-bench"),
    report_dir: Path | None = None,
) -> dict[int, EvalResult]:
    """Run real evaluation on trajectories and return results.
    
    Args:
        instance_id: The instance being evaluated
        traj_files_by_id: Mapping of trajectory ID to trajectory file path
        dataset: Dataset name (e.g., "swesmith", "swebench-lite")
        conda_env: Conda environment for evaluation
        max_workers: Number of workers for evaluation
        swesmith_path: Path to SWE-smith repository
        swebench_path: Path to SWE-bench repository
        report_dir: Directory to store evaluation reports (instance's eval_logs dir)
        
    Returns:
        Dict mapping trajectory ID to EvalResult
    """
    if conda_env is None:
        conda_env = "swesmith" if is_swesmith_dataset(dataset) else "swebench"
    
    results: dict[int, EvalResult] = {}
    
    for traj_id, traj_file in traj_files_by_id.items():
        try:
            traj_data = json.loads(traj_file.read_text())
            patch = traj_data.get("info", {}).get("submission", "")
            
            if not patch:
                results[traj_id] = EvalResult(
                    traj_id=traj_id, resolved=False,
                    f2p_success=0, f2p_total=0, p2p_success=0, p2p_total=0,
                )
                continue
            
            run_id = f"traj_eval_{instance_id}_{traj_id}"
            eval_result = run_single_eval(
                instance_id=instance_id,
                patch=patch,
                dataset=dataset,
                run_id=run_id,
                conda_env=conda_env,
                max_workers=max_workers,
                swesmith_path=swesmith_path,
                swebench_path=swebench_path,
                report_dir=report_dir,
            )
            
            results[traj_id] = EvalResult(
                traj_id=traj_id,
                resolved=eval_result["resolved"],
                f2p_success=eval_result["f2p_success"],
                f2p_total=eval_result["f2p_total"],
                p2p_success=eval_result["p2p_success"],
                p2p_total=eval_result["p2p_total"],
            )
            logger.info(f"Trajectory {traj_id}: resolved={eval_result['resolved']}, "
                       f"f2p={eval_result['f2p_success']}/{eval_result['f2p_total']}, "
                       f"p2p={eval_result['p2p_success']}/{eval_result['p2p_total']}")
            
        except Exception as e:
            logger.error(f"Error evaluating trajectory {traj_id}: {e}")
            results[traj_id] = EvalResult(
                traj_id=traj_id, resolved=False,
                f2p_success=0, f2p_total=0, p2p_success=0, p2p_total=0,
            )
    
    return results


def select_topk_by_eval(
    instance_id: str,
    traj_files_by_id: dict[int, Path],
    candidate_ids: list[int],
    topk: int,
    dataset: str,
    fallback_scorer: Callable | None = None,
    conda_env: str | None = None,
    swesmith_path: Path = Path("/data/harry/SWE-smith"),
    swebench_path: Path = Path("/data/harry/SWE-bench"),
    report_dir: Path | None = None,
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
        dataset: Dataset name
        fallback_scorer: Fallback scoring function(traj_files_by_id, candidate_ids, topk) -> (ids, scores)
        conda_env: Conda environment for evaluation
        swesmith_path: Path to SWE-smith repository
        swebench_path: Path to SWE-bench repository
        report_dir: Directory to store evaluation reports (instance's eval_logs dir)
        
    Returns:
        Tuple of (selected_ids, scores_dict)
    """
    # Filter to valid candidates
    valid_candidates = {tid: traj_files_by_id[tid] for tid in candidate_ids if tid in traj_files_by_id}
    
    if not valid_candidates:
        return [], {}
    
    # Run evaluation on all candidates
    logger.info(f"Running real evaluation on {len(valid_candidates)} trajectories for {instance_id}")
    eval_results = evaluate_trajectories(
        instance_id=instance_id,
        traj_files_by_id=valid_candidates,
        dataset=dataset,
        conda_env=conda_env,
        swesmith_path=swesmith_path,
        swebench_path=swebench_path,
        report_dir=report_dir,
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
    
    # Then add by combined score
    for tid, result in unresolved:
        if len(selected) < topk:
            selected.append(tid)
            scores[tid] = result.combined_score
    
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


# =============================================================================
# Direct Evaluation (without subprocess) using patch_eval module
# =============================================================================

def evaluate_trajectories_direct(
    instance_id: str,
    traj_files_by_id: dict[int, Path],
    image_name: str,
    repo: str,
    fail_to_pass: list[str],
    pass_to_pass: list[str],
    test_command: str,
    timeout: int = 300,
    checkout_commit: str | None = None,
) -> dict[int, EvalResult]:
    """Run direct evaluation on trajectories using Docker without subprocess.
    
    This is faster than subprocess-based evaluation as it directly uses the
    patch_eval module rather than calling external scripts.
    
    Args:
        instance_id: The instance being evaluated
        traj_files_by_id: Mapping of trajectory ID to trajectory file path
        image_name: Docker image name for evaluation
        repo: Repository name (e.g., "django/django")
        fail_to_pass: List of expected FAIL_TO_PASS test cases
        pass_to_pass: List of expected PASS_TO_PASS test cases
        test_command: Command to run tests
        timeout: Timeout for test execution
        checkout_commit: Optional commit to checkout
        
    Returns:
        Dict mapping trajectory ID to EvalResult
    """
    from minisweagent.se.patch_eval import evaluate_trajectories as _evaluate_direct
    
    return _evaluate_direct(
        instance_id=instance_id,
        traj_files_by_id=traj_files_by_id,
        image_name=image_name,
        repo=repo,
        fail_to_pass=fail_to_pass,
        pass_to_pass=pass_to_pass,
        test_command=test_command,
        timeout=timeout,
        checkout_commit=checkout_commit,
    )


def select_topk_by_direct_eval(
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
    timeout: int = 300,
    checkout_commit: str | None = None,
    log_dir: Path | None = None,
    test_directives: list[str] | None = None,
) -> tuple[list[int], dict[int, float]]:
    """Select top-k trajectories using direct Docker evaluation.
    
    This is faster than `select_topk_by_eval` as it uses the patch_eval module
    directly without subprocess calls to external evaluation scripts.
    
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
        repo: Repository name (e.g., "django/django")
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
    from minisweagent.se.patch_eval import select_topk_by_eval as _select_direct
    
    return _select_direct(
        instance_id=instance_id,
        traj_files_by_id=traj_files_by_id,
        candidate_ids=candidate_ids,
        topk=topk,
        image_name=image_name,
        repo=repo,
        fail_to_pass=fail_to_pass,
        pass_to_pass=pass_to_pass,
        test_command=test_command,
        fallback_scorer=fallback_scorer,
        timeout=timeout,
        checkout_commit=checkout_commit,
        log_dir=log_dir,
        test_directives=test_directives,
    )
