"""Alternative strategy operator.

Generates an alternative solution strategy based on a previous attempt.
Supports three evolve modes:
- summary: Generate strategic insights (approach, order, key points)
- abstract: Generate demonstration trajectory (step-by-step actions to follow)
- both: Generate both strategic insights and demonstration trajectory
"""

from .base import TrajectoryInfo, TemplateOperator, EvolveMode
from .registry import register_operator


class AlternativeStrategyOperator(TemplateOperator):
    """Operator that generates alternative strategies based on previous attempts."""

    def get_name(self) -> str:
        return "alternative_strategy"

    def _get_system_prompt(self, mode: EvolveMode) -> str:
        """Get mode-specific system prompt."""
        if mode == EvolveMode.SUMMARY:
            return """You are an expert software engineering strategist specializing in breakthrough problem-solving. Your task is to generate a fundamentally different approach to a software engineering problem, based on analyzing a previous attempt.

You will be given a problem and a previous approach that FAILED (possibly due to cost limits, early termination, or strategic inadequacy). Create a completely orthogonal strategy that (examples, not an exhaustive list):
1. Investigation paradigm (e.g., static code reading vs dynamic test execution)
2. Entry point (e.g., test files vs source code, git history vs current state)
3. Perspective angle (e.g., user impact vs code structure, API behavior vs internal implementation)
4. Logical direction (e.g., backward from error vs forward from entry point)
5. Information gathering (e.g., grep search vs git blame, file reading vs script execution)
6. Overlooked aspects (e.g., edge cases, error handling, dependencies)

CRITICAL: Your strategy must be architecturally dissimilar to avoid the same limitations.

IMPORTANT: 
- Respond with plain text, no markdown formatting
- Keep response under 200 words
- Focus on cognitive framework rather than code specifics
- Provide actionable strategic guidance"""

        elif mode == EvolveMode.ABSTRACT:
            return """You are a debugging trajectory designer. Generate a step-by-step trajectory that takes a FUNDAMENTALLY DIFFERENT cognitive route than the previous attempt.

You will be given a problem and a previous trajectory that may have FAILED. Design an orthogonal trajectory that differs on the MENTAL MODEL level (examples, not an exhaustive list):
- Different starting point (grep vs tests, source vs config, git history vs current state)
- Different information gathering (static reading vs runtime debugging)
- Different validation approach (understand-then-fix vs hypothesis-driven iteration)
- Different fix strategy (local fix vs systemic change)

CRITICAL: Your trajectory must be architecturally dissimilar to avoid the same limitations. Output ONLY the trajectory itself. Do NOT include any analysis, preamble, or meta-commentary. Start directly with "Step 1:".

Output format (respond with ONLY this, nothing else):
Step N: [What you're doing]
Command: [Bash command]
Purpose: [What you'll learn]"""

        else:  # BOTH
            return """You are an expert software engineering strategist. You will be given a problem and a previous strategy and a corresponding trajectory that may have FAILED (due to cost limits, early termination, or strategy). Generate an alternative STRATEGY and a corresponding DEMONSTRATION TRAJECTORY.

The strategy must be genuinely orthogonal to the previous one. (examples, not an exhaustive list):
- Investigation paradigm (static reading vs dynamic execution)
- Entry point (tests/configs/user-facing boundary vs internal implementation)
- Logical direction (backward from symptom vs forward from entry point)
- Search style (breadth vs depth; many hypotheses vs one strong hypothesis)
- Information gathering (grep vs git history/blame vs targeted experiments)

CRITICAL: Your strategy and trajectory must be architecturally dissimilar to avoid the same limitations. Output ONLY the strategy and trajectory. Do NOT include any analysis of the previous approach or meta-commentary.

IMPORTANT:
- Respond with plain text (no markdown formatting)
- Keep it concise and actionable

Output format (respond with ONLY this, nothing else):
STRATEGY:
[The new approach in 2-5 sentences]

DEMONSTRATION TRAJECTORY:
Step N: [What you're doing]
Command: [Bash command]
Purpose: [What you'll learn]"""

    def _get_prompt(self, problem: str, previous: str, mode: EvolveMode) -> str:
        """Get mode-specific prompt."""
        if mode == EvolveMode.SUMMARY:
            return f"""Generate a radically different solution strategy:

PROBLEM:
{problem}

PREVIOUS APPROACH:
{previous}

Provide a concise strategic framework that enables an AI agent to approach this problem through an entirely different methodology. 

Keep response under 200 words."""

        elif mode == EvolveMode.ABSTRACT:
            return f"""Design a trajectory with a DIFFERENT COGNITIVE PATTERN than the previous attempt:

PROBLEM:
{problem}

PREVIOUS TRAJECTORY:
{previous}

OUTPUT your trajectory:
Step N: [What you're doing]
Command: [Bash command]
Purpose: [What you'll learn]"""

        else:  # BOTH
            return f"""Design an alternative approach that is orthogonal to the previous attempt:

PROBLEM:
{problem}

PREVIOUS APPROACH / TRAJECTORY:
{previous}

Output the strategy and the corresponding demonstration trajectory.

STRATEGY:
[Write the alternative strategy in plain text]

DEMONSTRATION TRAJECTORY:
Step N: [What you're doing]
Command: [Bash command]
Purpose: [What you'll learn]""" 

    def _generate_alternative(self, problem: str, previous: str, mode: EvolveMode) -> str:
        """Generate alternative strategy using LLM with mode-specific prompts."""
        system_prompt = self._get_system_prompt(mode)
        prompt = self._get_prompt(problem, previous, mode)
        return self._call_llm(prompt, system_prompt)

    def _generate_content(self, traj_info: TrajectoryInfo, trajectory_data: dict, 
                          pool, mode: EvolveMode) -> str:
        """Generate alternative strategy content for specific evolve mode."""
        # Format previous approach based on mode
        previous_approach = self.format_trajectory(traj_info, mode)
        if not previous_approach:
            return ""

        strategy = self._generate_alternative(traj_info.problem, previous_approach, mode)
        
        if not strategy:
            # Mode-specific fallbacks
            if mode == EvolveMode.SUMMARY:
                strategy = (
                    "Try a more direct approach: focus on the specific error message, "
                    "search for similar issues in the codebase, and make minimal targeted changes "
                    "rather than broad modifications. Start by reproducing the issue with a simple test case, "
                    "then trace backward from the symptom to find the root cause."
                )
            elif mode == EvolveMode.ABSTRACT:
                strategy = (
                    "Orthogonal Demonstration Trajectory:\n\n"
                    "Step 1: Check git history for recent changes\n"
                    "Command: git log --oneline -20 --all -- '*.py'\n"
                    "Purpose: Find recent commits that might have introduced the issue\n\n"
                    "Step 2: Run tests to identify failure patterns\n"
                    "Command: python -m pytest -x -v 2>&1 | head -50\n"
                    "Purpose: Get concrete error messages and stack traces\n\n"
                    "Step 3: Use git blame on suspicious files\n"
                    "Command: git blame -L 1,50 path/to/file.py\n"
                    "Purpose: Understand who changed what and when\n\n"
                    "Step 4: Create minimal reproduction script\n"
                    "Command: python -c \"from module import func; print(func(test_input))\"\n"
                    "Purpose: Isolate the issue with minimal code"
                )
            else:  # BOTH
                strategy = (
                    "STRATEGIC INSIGHTS:\n"
                    "Adopt an orthogonal approach - if previous attempt used grep-based static search, "
                    "try runtime analysis with debugger or test execution. Start from a different entry point "
                    "(tests, configs, git history) and trace the problem through a different logical path.\n\n"
                    "DEMONSTRATION TRAJECTORY:\n"
                    "Step 1: Identify failing tests\n"
                    "Command: python -m pytest --collect-only 2>&1 | grep -i 'test.*error\\|failed'\n"
                    "Purpose: Find concrete test cases related to the issue\n\n"
                    "Step 2: Examine git history\n"
                    "Command: git log --oneline -10 --all\n"
                    "Purpose: Check recent changes that might be relevant\n\n"
                    "Step 3: Run with verbose output\n"
                    "Command: python -m pytest -xvs test_file.py::test_case 2>&1\n"
                    "Purpose: Get detailed error information"
                )
        
        return strategy


register_operator("alternative_strategy", AlternativeStrategyOperator)
