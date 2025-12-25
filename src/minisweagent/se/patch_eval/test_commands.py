"""Test command configurations for patch evaluation.

Supports both SWE-bench and SWE-smith datasets.
"""

# =============================================================================
# SWE-bench test commands (no conda activation needed, runs in pre-built image)
# =============================================================================
TEST_PYTEST = "pytest -rA"
TEST_PYTEST_VERBOSE = "pytest -rA --tb=long"
TEST_PYTEST_NO_HEADER = "pytest --no-header -rA --tb=no -p no:cacheprovider"
TEST_ASTROPY = "pytest -rA -vv -o console_output_style=classic --tb=no"
TEST_DJANGO = "./tests/runtests.py --verbosity 2 --settings=test_sqlite --parallel 1"
TEST_DJANGO_NO_PARALLEL = "./tests/runtests.py --verbosity 2"
TEST_SEABORN = "pytest --no-header -rA"
TEST_SPHINX = "tox --current-env -epy39 -v --"
TEST_SYMPY = "PYTHONWARNINGS='ignore::UserWarning,ignore::SyntaxWarning' bin/test -C --verbose"

# SWE-bench repo -> test_cmd mapping
SWEBENCH_REPO_COMMANDS: dict[str, str | dict[str, str]] = {
    "django/django": TEST_DJANGO,
    "astropy/astropy": TEST_ASTROPY,
    "sympy/sympy": TEST_SYMPY,
    "sphinx-doc/sphinx": TEST_SPHINX,
    "mwaskom/seaborn": TEST_SEABORN,
    "scikit-learn/scikit-learn": TEST_PYTEST,
    "matplotlib/matplotlib": TEST_PYTEST,
    "pallets/flask": TEST_PYTEST,
    "psf/requests": TEST_PYTEST,
    "pydata/xarray": TEST_PYTEST,
    "pylint-dev/pylint": TEST_PYTEST,
    "pytest-dev/pytest": TEST_PYTEST,
    "marshmallow-code/marshmallow": TEST_PYTEST,
}

# Version-specific overrides for SWE-bench
SWEBENCH_VERSION_COMMANDS: dict[str, dict[str, str]] = {
    "django/django": {"1.9": TEST_DJANGO_NO_PARALLEL},
}

# =============================================================================
# SWE-smith test commands (needs conda activation, different image structure)
# =============================================================================
SWESMITH_CONDA_PREFIX = "source /opt/miniconda3/bin/activate; conda activate testbed; "
SWESMITH_DEFAULT_PYTEST = SWESMITH_CONDA_PREFIX + "pytest --disable-warnings --color=no --tb=no --verbose"

# SWE-smith repo_name -> test_cmd mapping (repo_name format: owner__repo.commit)
# Most use default pytest, only add exceptions here
SWESMITH_REPO_COMMANDS: dict[str, str] = {
    # Add repo-specific commands as needed, e.g.:
    # "mahmoud__boltons.3bfcfdd0": SWESMITH_CONDA_PREFIX + "pytest tests/ -v",
}


def is_swesmith_instance(instance_id: str) -> bool:
    """Check if instance_id is from SWE-smith (format: owner__repo.commit.hash)."""
    parts = instance_id.split(".")
    return len(parts) >= 2 and "__" in parts[0]


def get_test_command(repo: str, version: str = "", instance_id: str = "") -> str:
    """Get the test command for a given repo and version.
    
    Args:
        repo: Repository name (e.g., "django/django" or "owner__repo.commit")
        version: Optional version string (e.g., "4.0") - SWE-bench only
        instance_id: Optional instance ID to detect SWE-smith format
        
    Returns:
        Test command string
    """
    # Detect SWE-smith by instance_id format or repo format
    if instance_id and is_swesmith_instance(instance_id):
        repo_name = instance_id.rsplit(".", 1)[0]  # owner__repo.commit
        if repo_name in SWESMITH_REPO_COMMANDS:
            return SWESMITH_REPO_COMMANDS[repo_name]
        return SWESMITH_DEFAULT_PYTEST
    
    # Also detect by repo format (owner__repo.commit)
    if "__" in repo and "." in repo:
        if repo in SWESMITH_REPO_COMMANDS:
            return SWESMITH_REPO_COMMANDS[repo]
        return SWESMITH_DEFAULT_PYTEST
    
    # SWE-bench: Check version-specific override first
    if repo in SWEBENCH_VERSION_COMMANDS and version in SWEBENCH_VERSION_COMMANDS[repo]:
        return SWEBENCH_VERSION_COMMANDS[repo][version]
    
    # SWE-bench: Check repo-level command
    if repo in SWEBENCH_REPO_COMMANDS:
        cmd = SWEBENCH_REPO_COMMANDS[repo]
        if isinstance(cmd, dict):
            return cmd.get(version, TEST_PYTEST)
        return cmd
    
    # Default fallback
    return TEST_PYTEST

