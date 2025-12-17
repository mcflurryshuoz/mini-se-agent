"""Planning operator.

Generates N diverse initial strategies in a single LLM call for the original stage.
Unlike alternative_strategy which requires a previous trajectory,
this operator generates strategies purely based on the problem statement.
"""

import json
import re

from .base import BaseOperator, EvolveMode
from .registry import register_operator
from minisweagent.utils.log import logger


class PlanningOperator(BaseOperator):
    """Operator that generates N diverse initial planning strategies in one call."""

    def get_name(self) -> str:
        return "planning"

    def _get_system_prompt(self, mode: EvolveMode, n: int) -> str:
        """Get mode-specific system prompt for generating N strategies."""
        if mode == EvolveMode.SUMMARY:
            return f"""You are an expert software engineering strategist. Generate EXACTLY {n} distinct solution strategies for a software engineering problem.

Guidelines:
1. **Diversity**: Strategies MUST differ in dimensions such as (not limited to):
   - Investigation paradigm (static code reading vs dynamic test execution vs git history)
   - Entry point (test files vs source code vs configuration vs documentation)
   - Logical direction (backward from error vs forward from entry point vs bisection)
   - Information gathering (grep search vs git blame vs runtime debugging)
   - Fix approach (minimal targeted fix vs refactoring vs adding abstraction)

2. **Content**: Each strategy should be a concise paragraph (under 200 words) with:
   - Core investigation approach
   - Key techniques to use
   - Expected workflow

3. **Format**: Return a JSON object wrapped in ```json code block:
```json
{{"strategies": ["strategy 1 text", "strategy 2 text", ...]}}
```
The array must contain exactly {n} strings. NO text outside the code block."""

        elif mode == EvolveMode.ABSTRACT:
            return f"""You are a debugging trajectory designer. Generate EXACTLY {n} distinct step-by-step trajectories for solving a software engineering problem.

Guidelines:
1. **Diversity**: Trajectories MUST differ in dimensions such as (not limited to):
   - Starting point (grep vs tests vs source vs config vs git history)
   - Information gathering (static reading vs runtime debugging vs experiments)
   - Validation approach (understand-then-fix vs hypothesis-driven iteration)

2. **Content**: Each trajectory should be a COMPLETE workflow to solve the issue, including all necessary steps from investigation to final fix. Use format:
   Step N: [What you're doing]
   Command: [Bash command]
   Purpose: [What you'll learn]

3. **Format**: Return a JSON object wrapped in ```json code block:
```json
{{"strategies": ["trajectory 1", "trajectory 2", ...]}}
```
The array must contain exactly {n} strings. NO text outside the code block."""

        else:  # BOTH
            return f"""You are an expert software engineering strategist. Generate EXACTLY {n} distinct solution approaches, each with a STRATEGY and DEMONSTRATION TRAJECTORY.

Guidelines:
1. **Diversity**: Approaches MUST differ in dimensions such as (not limited to):
   - Investigation paradigm (static reading vs dynamic execution vs git history)
   - Entry point (tests/configs vs internal implementation)
   - Logical direction (backward from symptom vs forward from entry point)
   - Information gathering (grep vs git blame vs targeted experiments)

2. **Content**: Each approach should include:
   STRATEGY: 2-5 sentences describing the approach
   DEMONSTRATION TRAJECTORY: A COMPLETE workflow from investigation to final fix, using format:
   Step N: [What you're doing]
   Command: [Bash command]
   Purpose: [What you'll learn]

3. **Format**: Return a JSON object wrapped in ```json code block:
```json
{{"strategies": ["STRATEGY:\\n...\\n\\nDEMONSTRATION TRAJECTORY:\\n...", ...]}}
```
The array must contain exactly {n} strings. NO text outside the code block."""

    def _get_prompt(self, problem: str, mode: EvolveMode, n: int) -> str:
        """Get mode-specific prompt."""
        return f"""Generate {n} diverse solution strategies for the following problem:

PROBLEM:
{problem}

Return exactly {n} strategies as a JSON array."""

    def _extract_json(self, text: str) -> str:
        """Extract JSON fragment from text (remove ```json ... ``` wrapper)."""
        if not text:
            return ""
        t = text.strip()
        fence = re.search(r"```json\s*(.*?)```", t, re.DOTALL | re.IGNORECASE)
        if fence:
            t = fence.group(1).strip()
        start = t.find("{")
        end = t.rfind("}")
        if start != -1 and end != -1 and end > start:
            return t[start:end + 1]
        return t

    def _parse_strategies(self, message: str, n: int) -> list[str] | None:
        """Parse and validate JSON, ensure array length >= n."""
        frag = self._extract_json(message)
        try:
            data = json.loads(frag)
        except Exception:
            return None
        arr = data.get("strategies") if isinstance(data, dict) else None
        if not isinstance(arr, list):
            return None
        vals = [str(x).strip() for x in arr if isinstance(x, str) and x.strip()]
        return vals if len(vals) >= n else None

    def _generate_strategies(self, problem: str, mode: EvolveMode, n: int, 
                             max_attempts: int = 50) -> list[str]:
        """Generate N strategies using LLM with retry logic."""
        if not self.model:
            return []
        
        system_prompt = self._get_system_prompt(mode, n)
        prompt = self._get_prompt(problem, mode, n)
        
        for attempt in range(1, max_attempts + 1):
            try:
                response = self._call_llm(prompt, system_prompt)
                strategies = self._parse_strategies(response, n)
                if strategies:
                    return strategies[:n]
                # Parsing failed, enhance prompt for retry
                system_prompt += "\n\nStrictly output valid JSON. Do not include any text outside the code block."
                logger.warning(f"Planning: JSON parse failed (attempt {attempt}), retrying...")
            except Exception as e:
                logger.error(f"Planning: LLM call failed (attempt {attempt}): {e}")
        
        return []

    def _get_fallback(self, idx: int, mode: EvolveMode) -> str:
        """Get fallback strategy when LLM fails."""
        if mode == EvolveMode.SUMMARY:
            patterns = [
                "Start with test-driven investigation - run failing tests to understand the failure mode, then trace backward from the error to find the root cause. Focus on minimal targeted changes.",
                "Use git history analysis - examine recent commits with git log and git blame to understand what changed. Look for commits that might have introduced the issue.",
                "Apply grep-based static analysis - search for relevant keywords, error messages, and function names. Build a mental map of the codebase before making changes.",
                "Take a dynamic debugging approach - add print statements or use a debugger to trace execution flow. Understand the runtime behavior before fixing.",
                "Focus on documentation and tests first - read docstrings, comments, and test cases to understand expected behavior, then identify where reality diverges.",
            ]
        elif mode == EvolveMode.ABSTRACT:
            patterns = [
                "Step 1: Run tests to identify failures\nCommand: python -m pytest -x -v 2>&1 | head -50\nPurpose: Get concrete error messages\n\nStep 2: Search for relevant code\nCommand: grep -r 'error_keyword' --include='*.py'\nPurpose: Find related code\n\nStep 3: Read and understand the code\nCommand: cat path/to/file.py\nPurpose: Understand implementation",
                "Step 1: Check git history\nCommand: git log --oneline -20 --all -- '*.py'\nPurpose: Find recent changes\n\nStep 2: Use git blame\nCommand: git blame -L 1,50 path/to/file.py\nPurpose: Understand code history\n\nStep 3: Run tests\nCommand: python -m pytest -xvs\nPurpose: Verify the issue",
                "Step 1: Explore project structure\nCommand: find . -type f -name '*.py' | head -30\nPurpose: Understand layout\n\nStep 2: Search for entry points\nCommand: grep -r 'def main\\|if __name__' --include='*.py'\nPurpose: Find main code\n\nStep 3: Trace execution\nCommand: python -c \"from module import func; func()\"\nPurpose: Debug interactively",
                "Step 1: Find test files\nCommand: find . -name 'test_*.py' -o -name '*_test.py'\nPurpose: Locate tests\n\nStep 2: Run specific test\nCommand: python -m pytest test_file.py -xvs 2>&1\nPurpose: Isolate failure\n\nStep 3: Debug the test\nCommand: python -m pdb -c continue test_file.py\nPurpose: Step through code",
                "Step 1: Check configuration\nCommand: cat setup.py pyproject.toml 2>/dev/null | head -50\nPurpose: Understand project setup\n\nStep 2: List dependencies\nCommand: pip list | grep -i relevant\nPurpose: Check installed packages\n\nStep 3: Search imports\nCommand: grep -r '^import\\|^from' --include='*.py' | sort -u\nPurpose: Map dependencies",
            ]
        else:  # BOTH
            patterns = [
                "STRATEGY:\nStart with test-driven investigation - run failing tests to understand the exact failure mode, then trace backward from the error to the root cause. Focus on minimal changes.\n\nDEMONSTRATION TRAJECTORY:\nStep 1: Identify failing tests\nCommand: python -m pytest --collect-only 2>&1 | grep 'test'\nPurpose: Find test cases\n\nStep 2: Run with verbose output\nCommand: python -m pytest -xvs 2>&1 | head -100\nPurpose: Get error details",
                "STRATEGY:\nUse git history analysis - examine recent commits to understand what changed recently. Use git blame on suspicious files to trace the origin of problematic code.\n\nDEMONSTRATION TRAJECTORY:\nStep 1: Check recent commits\nCommand: git log --oneline -15\nPurpose: Find recent changes\n\nStep 2: Blame suspicious file\nCommand: git blame path/to/file.py | head -30\nPurpose: Trace code origin",
                "STRATEGY:\nApply grep-based static analysis - search for keywords, error messages, and relevant function names. Build understanding before making changes.\n\nDEMONSTRATION TRAJECTORY:\nStep 1: Search for keywords\nCommand: grep -rn 'keyword' --include='*.py'\nPurpose: Find relevant code\n\nStep 2: Read context\nCommand: cat -n file.py | head -100\nPurpose: Understand code",
                "STRATEGY:\nTake a dynamic debugging approach - use print statements or debugger to trace execution. Understand runtime behavior before attempting fixes.\n\nDEMONSTRATION TRAJECTORY:\nStep 1: Find entry point\nCommand: grep -r 'if __name__' --include='*.py'\nPurpose: Find main\n\nStep 2: Run with debugging\nCommand: python -m pdb script.py\nPurpose: Step through",
                "STRATEGY:\nFocus on documentation and tests first - read docstrings and test cases to understand expected behavior, then identify where reality diverges from expectations.\n\nDEMONSTRATION TRAJECTORY:\nStep 1: Read docstrings\nCommand: grep -A5 'def.*:' file.py | head -50\nPurpose: Understand API\n\nStep 2: Find tests\nCommand: find . -name 'test_*.py' -exec head -30 {} \\;\nPurpose: See expected behavior",
            ]
        return patterns[(idx - 1) % len(patterns)]

    def process(self, workspace_dir: str, instance_id: str, 
                n: int = 1) -> list[dict] | None:
        """Process operator to generate N planning strategies in one call.
        
        Args:
            workspace_dir: Workspace directory
            instance_id: Instance ID  
            n: Number of strategies to generate
        
        Returns:
            List of strategy content dicts or None.
        """
        from pathlib import Path
        instance_dir = Path(workspace_dir) / instance_id
        pool = self._get_instance_pool(instance_dir)
        problem = pool.get_problem()
        
        if not problem:
            return None
        
        # Planning always uses SUMMARY mode (other modes preserved for future use)
        mode = EvolveMode.SUMMARY
        
        # Generate N strategies in one call
        strategies = self._generate_strategies(problem, mode, n)
        
        # Fill with fallbacks if needed
        while len(strategies) < n:
            strategies.append(self._get_fallback(len(strategies) + 1, mode))
        
        # Create result for each strategy
        # Use "planning" as evolve_mode for dedicated template (not "summary")
        all_results = [
            {
                "strategy_content": content,
                "operator_name": self.get_name(),
                "evolve_mode": "planning",
                "strategy_index": i + 1,
            }
            for i, content in enumerate(strategies[:n])
        ]
        
        return all_results if all_results else None


register_operator("planning", PlanningOperator)
