"""
Patch evaluation module for trajectory quality assessment.

This module provides direct evaluation of patches without subprocess calls,
migrated from SWE-bench and SWE-smith evaluation harnesses.

Note: Docker-based evaluation requires the 'docker' package.
Install with: pip install docker

Usage:
    # For grading test outputs (no docker required)
    from minisweagent.se.patch_eval import get_eval_report, EvalResult
    
    # For Docker-based evaluation (requires docker package)
    from minisweagent.se.patch_eval import PatchEvaluator, evaluate_trajectories
"""

from .constants import (
    FAIL_TO_PASS,
    PASS_TO_PASS,
    TestStatus,
    ResolvedStatus,
)
from .grading import (
    EvalResult,
    get_eval_report,
    compute_fail_to_pass,
    compute_pass_to_pass,
)
from .log_parsers import (
    get_log_parser,
    parse_log_pytest,
    parse_log_django,
    parse_log_generic,
)
from .test_commands import get_test_command

# Lazy imports for Docker-based evaluation
def __getattr__(name: str):
    """Lazy import for Docker-related classes to avoid import errors when docker is not installed."""
    if name in ("PatchEvaluator", "evaluate_patch", "evaluate_trajectories", "select_topk_by_eval", "SWESmithEvaluator"):
        from . import evaluator
        return getattr(evaluator, name)
    if name == "DockerRunner":
        from . import runner
        return runner.DockerRunner
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    # Constants
    "FAIL_TO_PASS",
    "PASS_TO_PASS",
    "TestStatus",
    "ResolvedStatus",
    # Grading (no docker required)
    "EvalResult",
    "get_eval_report",
    "compute_fail_to_pass",
    "compute_pass_to_pass",
    # Log parsers (no docker required)
    "get_log_parser",
    "parse_log_pytest",
    "parse_log_django",
    "parse_log_generic",
    # Test commands
    "get_test_command",
    # Evaluator (requires docker)
    "PatchEvaluator",
    "evaluate_patch",
    "evaluate_trajectories",
    "select_topk_by_eval",
    "DockerRunner",
    "SWESmithEvaluator",
]

