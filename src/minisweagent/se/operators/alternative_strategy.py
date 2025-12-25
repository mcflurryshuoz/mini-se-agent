"""Alternative strategy operator.

Generates an alternative solution strategy based on a previous attempt.
Supports three evolve modes:
- summary: Generate strategic insights (approach, order, key points)
- abstract: Generate demonstration trajectory (step-by-step actions to follow)
- both: Generate both strategic insights and demonstration trajectory
"""

import json

from .base import TrajectoryInfo, TemplateOperator, EvolveMode
from .registry import register_operator


class AlternativeStrategyOperator(TemplateOperator):
    """Operator that generates alternative strategies based on previous attempts."""

    def get_name(self) -> str:
        return "alternative_strategy"

    def _get_system_prompt(self, mode: EvolveMode) -> str:
        """Get mode-specific system prompt."""
        if mode == EvolveMode.SUMMARY:
            return """You are an expert software engineering strategist. You will be given:

(1) A PROBLEM statement.
(2) A PREVIOUS APPROACH summary in JSON format. The JSON contains:
- approach_summary: high-level summary of what the first solution did
- modified_files: list of files that were modified
- key_changes: the key logic changes (specific, not vague)
- strategy: the core abstract solution strategy used
- specific_techniques: concrete techniques/patterns used in the first solution
- specific_files_or_functions: which files/functions/sections were changed
- assumptions_made: assumptions the first solution relied on
- component_not_touched: plausible relevant components NOT changed but potentially important
- different_perspective: an alternative framing angle for the same problem

Your job is to propose an alternative solution plan that is fundamentally different from the previous one and can lead to a successful patch.

IMPORTANT: 
- Respond with plain text only (no markdown)
- Keep response under 200 words
- Focus on cognitive framework rather than code specifics
- Provide actionable strategic guidance aimed at a passing patch"""

        elif mode == EvolveMode.ABSTRACT:
            return """You are a debugging trajectory designer. Generate an alternative step-by-step trajectory that takes a FUNDAMENTALLY DIFFERENT cognitive route than the previous attempt.

You will be given:
(1) A PROBLEM statement.
(2) A PREVIOUS TRAJECTORY in JSON format. This is an ALREADY-ABSTRACTED summary of a prior agent run (a condensed list of steps, not raw logs).

## Input Format
A JSON list of objects, where each object contains:
- step: The step number
- reasoning: A summary of WHY this step was taken
- action: The bash command executed (or a concrete summary of the command)
- observation: The output of the command (including failures)

Your task:
- Read the JSON and infer the previous cognitive pattern (starting point, information-gathering style, validation style, fix strategy).
- Design an orthogonal trajectory that differs on the MENTAL MODEL level, e.g.:
  - Different starting point (e.g., tests/error output vs source reading vs git history vs docs/examples)
  - Different information gathering (e.g., runtime reproduction/experiments vs static reading)
  - Different validation approach (e.g., tests-first/regression-driven vs understand-then-fix)
  - Different fix strategy (e.g., systemic/interface-level change vs local patch)
- Avoid repeating the same command patterns unless unavoidable; if unavoidable, change the intent and what you extract.

## Output Format (JSON)
Return ONLY a raw JSON array containing objects with these keys:
- step: (integer) The step number.
- reasoning: (string) A summary of WHY this step was taken.
- action: (string) A summary of WHAT was done. Keep concrete details like key filenames, patterns, and commands.
- observation: (string) A summary of the outcome. CRITICAL: Must capture relevant output content that is most relevant to the problem description and informs the next step.

## Example
Input:
PROBLEM:
"Header.fromstring does not accept Python 3 bytes (and Card.fromstring likely needs similar treatment)."
PREVIOUS TRAJECTORY:
[
  {
    "step": 1,
    "reasoning": "Identify project structure to locate FITS source files mentioned by the problem (Header.fromstring / Card.fromstring).",
    "action": "ls -la",
    "observation": "Located project root and the astropy source tree."
  },
  {
    "step": 2,
    "reasoning": "Find the exact implementations of Header.fromstring and Card.fromstring in the FITS module.",
    "action": "rg -n \"def fromstring\" astropy/io/fits/header.py astropy/io/fits/card.py",
    "observation": "Found Header.fromstring in header.py and Card.fromstring in card.py."
  },
  {
    "step": 3,
    "reasoning": "Inspect Header.fromstring to confirm it assumes str input and does not handle bytes under Python 3.",
    "action": "sed -n '300,420p' astropy/io/fits/header.py",
    "observation": "Docstring and logic assume text input; bytes handling is absent."
  },
  {
    "step": 4,
    "reasoning": "Inspect Card.fromstring to confirm similar assumptions and identify the narrowest place to patch.",
    "action": "sed -n '520,620p' astropy/io/fits/card.py",
    "observation": "Card.fromstring assumes str input; no bytes decoding."
  },
  {
    "step": 5,
    "reasoning": "Patch both fromstring methods directly by decoding bytes at the top of each method.",
    "action": "apply patch to header.py and card.py to add isinstance(x, bytes) then x.decode('ascii')",
    "observation": "Local entry-point decoding added in both methods."
  }
]

Output:
NEW TRAJECTORY:
[
  {
    "step": 1,
    "reasoning": "Reproduce the failure via tests to anchor the work in an observable, repeatable signal.",
    "action": "python -m pytest -q -k \"fromstring and fits\" -x",
    "observation": "Captured the first failure and stack trace showing where bytes reach the parser."
  },
  {
    "step": 2,
    "reasoning": "Start from the I/O boundary instead of the parsing entrypoint: compare Header.fromfile vs Header.fromstring behavior.",
    "action": "rg -n \"def fromfile\\b|def _from_blocks\\b|fileobj_is_binary\\b\" astropy/io/fits/header.py",
    "observation": "Identified the internal read/decoding path used by fromfile and where text/bytes normalization happens."
  },
  {
    "step": 3,
    "reasoning": "Look for existing ASCII encode/decode helpers and reuse them rather than adding per-method bytes checks.",
    "action": "rg -n \"encode_ascii\\b|decode_ascii\\b|decode\\('ascii'\\)\" astropy/io/fits",
    "observation": "Found existing utility helpers suitable for central normalization."
  },
  {
    "step": 4,
    "reasoning": "Choose a different fix location than 'decode bytes at top of fromstring': normalize at a shared helper used by multiple callers (e.g., padding or a common util).",
    "action": "rg -n \"def _pad\\b\" astropy/io/fits/card.py && rg -n \"Card\\.fromstring\\(\" astropy/io/fits/header.py",
    "observation": "Mapped a shared choke point (e.g., _pad or a util) where bytes can be normalized once for all call paths."
  },
  {
    "step": 5,
    "reasoning": "Implement the centralized normalization + add regression coverage for bytes input across both Header and Card paths.",
    "action": "python -m pytest -q && echo \"submit\"",
    "observation": "All tests passed after the centralized fix; ready to submit."
  }
]"""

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
            return f"""Let’s develop a different approach to fix it.

PROBLEM:
{problem}

PREVIOUS APPROACH (JSON):
{previous}

For our alternative solution, explore a completely different approach. Instead of following the same strategy, look at this from a "different_perspective" angle. You might want to investigate component_not_touched as a potential area for your solution.
Remember, your goal is to provide a strategy the next SWE-agent can refer to to produce a successful patch that:
1. Solves the same problem but uses a fundamentally different approach
2. Avoids the techniques used in the previous solution
3. Challenges the assumptions made in the previous solution
4. Still aims to pass all tests, and use the 'submit' command when you believe your modifications are complete
Please analyze the problem again from this new perspective and develop your alternative solution.

Only output your alternative solution strategy (do not repeat the JSON or restate the previous approach).
"""

        elif mode == EvolveMode.ABSTRACT:
            return f"""Let’s design an alternative debugging trajectory (as JSON).

PROBLEM:
{problem}

PREVIOUS TRAJECTORY:
{previous}

Analyze the JSON to identify what the previous attempt emphasized.
Then propose a NEW trajectory that is orthogonal and is aimed at enabling the next SWE-agent run to produce a successful patch.

Only output your new trajectory as raw JSON (no analysis, no restating the input JSON).

[
  {{"step": 1, "reasoning": "...", "action": "...", "observation": "..."}},
  {{"step": 2, "reasoning": "...", "action": "...", "observation": "..."}}
]"""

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
        previous_approach = (
            json.dumps(traj_info.summary, ensure_ascii=False, indent=2)
            if mode == EvolveMode.SUMMARY
            else (
                traj_info.abstracted_text
                if mode == EvolveMode.ABSTRACT
                else self.format_trajectory(traj_info, mode)
            )
        )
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
                    "[\n"
                    "  {\n"
                    "    \"step\": 1,\n"
                    "    \"reasoning\": \"Reproduce the failure quickly to capture an exact error and stack trace\",\n"
                    "    \"action\": \"python -m pytest -x -v 2>&1 | head -80\",\n"
                    "    \"observation\": \"Captured the first failing test output and stack trace\"\n"
                    "  },\n"
                    "  {\n"
                    "    \"step\": 2,\n"
                    "    \"reasoning\": \"Start from a different entry point by examining recent changes that could affect the failing area\",\n"
                    "    \"action\": \"git log --oneline -20 --all\",\n"
                    "    \"observation\": \"Identified recent commits that might be relevant\"\n"
                    "  },\n"
                    "  {\n"
                    "    \"step\": 3,\n"
                    "    \"reasoning\": \"Use blame/history to understand intent around suspicious code paths\",\n"
                    "    \"action\": \"git blame -n path/to/file.py | head -80\",\n"
                    "    \"observation\": \"Located the lines and their change context\"\n"
                    "  },\n"
                    "  {\n"
                    "    \"step\": 4,\n"
                    "    \"reasoning\": \"Create a minimal reproduction to validate hypotheses independently of the full test suite\",\n"
                    "    \"action\": \"python -c \\\"from module import func; print(func(test_input))\\\"\",\n"
                    "    \"observation\": \"Isolated behavior in a small script\"\n"
                    "  }\n"
                    "]"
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
