"""Crossover operator.

Combines two trajectory approaches to generate a hybrid strategy.
Supports three evolve modes:
- summary: Generate strategic insights from combining two approaches
- abstract: Generate demonstration trajectory from combining two action sequences
- both: Generate both strategic insights and demonstration trajectory
"""

import json
from pathlib import Path

from .base import BaseOperator, TrajectoryInfo, EvolveMode
from .registry import register_operator
from minisweagent.utils.log import logger


class CrossoverOperator(BaseOperator):
    """Operator that creates hybrid strategies from two trajectories."""

    def _summary_without_different_perspective(self, summary: dict) -> dict:
        return {
            k: v
            for k, v in summary.items()
            if k not in {"component_not_touched", "different_perspective"}
        }

    def get_name(self) -> str:
        return "crossover"

    def _format_traj_dict(self, traj: dict, mode: EvolveMode) -> str:
        """Format trajectory dict according to mode."""
        parts = []
        summary = traj.get("summary", {})
        
        if mode in (EvolveMode.SUMMARY, EvolveMode.BOTH):
            if approach := summary.get("approach_summary"):
                parts.append(f"Approach: {approach}")
            if strategy := summary.get("strategy"):
                parts.append(f"Strategy: {strategy}")
            
            for key, label in [("modified_files", "Modified Files"), ("key_changes", "Key Changes"),
                               ("commands_used", "Commands Used"), ("specific_techniques", "Techniques"),
                               ("reasoning_pattern", "Reasoning"), ("assumptions_made", "Assumptions"),
                               ("components_touched", "Components"), ("key_insight", "Key Insight")]:
                if val := summary.get(key):
                    parts.append(f"{label}: {self._format_list_value(val)}")
        
        if mode in (EvolveMode.ABSTRACT, EvolveMode.BOTH):
            if abstracted := traj.get("abstracted_text"):
                parts.append(f"\nStep-by-step Actions:\n{abstracted}")
        
        # # Result status
        # if traj.get("patch") and traj["patch"] != "FAILED_NO_PATCH":
        #     parts.append("\nResult: ✓ Patch generated")
        # else:
        #     parts.append("\nResult: ✗ No patch")
        
        return "\n".join(parts)

    def _get_system_prompt(self, mode: EvolveMode) -> str:
        """Get mode-specific system prompt."""
        if mode == EvolveMode.SUMMARY:
            return """You are an expert software engineering strategy consultant specializing in synthesis and optimization.

You will be given:
(1) A PROBLEM statement.
(2) Two prior APPROACH SUMMARIES (T1, T2) in JSON format. Each JSON object may contain:
- approach_summary: high-level summary of what the solution did
- modified_files: list of files modified
- key_changes: key logic changes (specific, not vague)
- strategy: the core abstract strategy used
- specific_techniques: concrete techniques/patterns used
- specific_files_or_functions: what was changed
- assumptions_made: assumptions relied on

Your task:
- Extract the strongest elements from BOTH T1 and T2 (do not just concatenate).
- Identify shared weaknesses/risks and remove them.
- Produce a single HYBRID STRATEGY that is more robust than either approach alone.

CRITICAL OUTPUT RULES:
- Output ONLY the hybrid strategy itself (no analysis of T1/T2, no preamble).
- Plain text only, under 250 words."""

        elif mode == EvolveMode.ABSTRACT:
            return """You are a debugging trajectory designer.

You will be given:
(1) A PROBLEM statement.
(2) Two prior TRAJECTORIES (T1, T2) in JSON format. Each trajectory is a JSON array of objects with:
- step: (integer) step number
- reasoning: (string) why the step was taken
- action: (string) the bash command executed (or a concrete command summary)
- observation: (string) outcome/output (including failures)

Your task:
- Create a single, more efficient HYBRID trajectory by selecting the best steps from BOTH T1 and T2.
- You may reorder/interleave steps, remove redundancy, and add only minimal new steps to bridge gaps.
- Keep the trajectory aimed at enabling the next SWE-agent run to produce a successful patch.

## Output Format (JSON)
Return ONLY a raw JSON array containing objects with these keys:
- step: (integer) The step number.
- reasoning: (string) A summary of WHY this step was taken.
- action: (string) A summary of WHAT was done. Keep concrete details like key filenames, patterns, and commands.
- observation: (string) A summary of the outcome. CRITICAL: Must capture relevant output content that is most relevant to the problem description and informs the next step.

## Example
Input:
PROBLEM:
"ITRS->AltAz transform inaccurate for nearby objects; want direct ITRS<->Observed transforms."

TRAJECTORY 1 (T1):
[
  {
    "step": 1,
    "reasoning": "Start from code structure: locate where coordinate frames live to identify the right place for adding a new direct transform module.",
    "action": "ls astropy/coordinates/",
    "observation": "Found builtin_frames/ which contains the concrete frame implementations and transform modules."
  },
  {
    "step": 2,
    "reasoning": "Narrow to builtin frames to confirm the relevant frame files exist (ITRS/AltAz/HADec) and to see existing observed transform modules to mirror.",
    "action": "ls astropy/coordinates/builtin_frames/",
    "observation": "Found itrs.py, altaz.py, hadec.py and existing *_observed_transforms.py modules."
  },
  {
    "step": 3,
    "reasoning": "Identify the transform registration pattern so a new itrs_observed_transforms module will be discovered and registered consistently.",
    "action": "rg -n \"observed_transforms\" astropy/coordinates/builtin_frames/__init__.py && ls astropy/coordinates/builtin_frames/*observed_transforms.py",
    "observation": "Confirmed __init__.py imports observed transform modules; identified naming/layout conventions to follow."
  }
]

TRAJECTORY 2 (T2):
[
  {
    "step": 1,
    "reasoning": "Start from an observable signal: reproduce/validate the behavior with a targeted test selection to anchor the debugging.",
    "action": "python -m pytest -q -k \"intermediate_transformations or itrs or altaz\" -x",
    "observation": "Reproduced the problematic behavior and captured the first failure/trace."
  },
  {
    "step": 2,
    "reasoning": "Inspect the transform graph to confirm the current ITRS->AltAz path is indirect and identify what needs to be overridden by a direct edge.",
    "action": "python -c \"from astropy.coordinates.baseframe import frame_transform_graph; from astropy.coordinates.builtin_frames import ITRS, AltAz; print(frame_transform_graph.get_transform(ITRS, AltAz))\"",
    "observation": "Confirmed the route goes through intermediate frames rather than a direct ITRS<->Observed transform."
  },
  {
    "step": 3,
    "reasoning": "Find the implementation of the current ITRS time-dependent transforms to understand what the indirect path is doing and what a direct transform must avoid.",
    "action": "rg -n \"ITRS\\b|intermediate_rotation_transforms\" astropy/coordinates/builtin_frames/intermediate_rotation_transforms.py",
    "observation": "Located the ITRS-related transform logic in intermediate_rotation_transforms.py, highlighting the time-dependent behavior to bypass."
  }
]

Output:
NEW TRAJECTORY:
[
  {
    "step": 1,
    "reasoning": "Reproduce/characterize the issue first so later changes can be validated against a concrete signal.",
    "action": "python -m pytest -q -k \"intermediate_transformations or itrs or altaz\" -x",
    "observation": "Captured the first failing test or a clear symptom + stack trace."
  },
  {
    "step": 2,
    "reasoning": "Confirm how the transform graph currently routes ITRS->AltAz/HADec so we know what we must override with a direct transform.",
    "action": "python -c \"from astropy.coordinates.baseframe import frame_transform_graph; from astropy.coordinates.builtin_frames import ITRS, AltAz, HADec; print(frame_transform_graph.get_transform(ITRS, AltAz)); print(frame_transform_graph.get_transform(ITRS, HADec))\"",
    "observation": "Saw the indirect path that motivates adding a direct transform module."
  },
  {
    "step": 3,
    "reasoning": "Locate the correct registration and file layout conventions for observed transforms to ensure the new module is discovered consistently.",
    "action": "rg -n \"observed_transforms\" astropy/coordinates/builtin_frames/__init__.py && ls astropy/coordinates/builtin_frames/*observed_transforms.py",
    "observation": "Identified where *_observed_transforms modules are imported and the naming/layout conventions to follow."
  },
  {
    "step": 4,
    "reasoning": "Implement the direct ITRS<->AltAz/HADec transforms in a dedicated module and register it so the graph can use the new direct edges.",
    "action": "create astropy/coordinates/builtin_frames/itrs_observed_transforms.py; update astropy/coordinates/builtin_frames/__init__.py to import it",
    "observation": "Direct transforms added + registered; the direct path is now available to the transform graph."
  },
  {
    "step": 5,
    "reasoning": "Validate with focused tests, then run the full suite; submit only once green.",
    "action": "python -m pytest -q -k \"intermediate_transformations or itrs or altaz\" && python -m pytest -q && echo \"submit\"",
    "observation": "Focused tests passed; full suite passed; ready to submit."
  }
]"""

        else:  # BOTH
            return """You are an expert software engineering strategist. Your task is to analyze two different approaches with corresponding trajectories to a software engineering problem and create a superior hybrid strategy and trajectory that combines their strengths while avoiding their weaknesses.
            
You will be given a problem and two previous approaches (T1, T2) with corresponding trajectories that have been tried.
Generate a HYBRID STRATEGY synthesized from T1 and T2 and a corresponding DEMONSTRATION TRAJECTORY (proof-by-action) that operationalizes that hybrid.

Create an optimized hybrid by recombining steps/segments from BOTH trajectories into a single, more efficient sequence. 
You may reorder and interleave steps; the final ordering is your choice based on what is most efficient for solving the problem.
- Select the best steps/segments from T1 and T2
- Remove redundancy and wasted exploration
- Add only minimal NEW steps when necessary to bridge gaps
- Phases (discovery/analysis/implementation/validation) can help, but are optional and not exhaustive

CRITICAL: Your strategy should be a thoughtful synthesis, not just a simple combination. Output ONLY the strategy and trajectory. Do NOT include any analysis of T1/T2, preamble, or meta-commentary.

IMPORTANT:
- Respond with plain text (no markdown formatting)
- Keep it concise and actionable

Output format:
STRATEGY:
[Write the hybrid strategy in plain text]

DEMONSTRATION TRAJECTORY:
Step N: [What you're doing]
Command: [Bash command]
Purpose: [What you'll learn]"""

    def _get_prompt(self, problem: str, traj1: str, traj2: str, mode: EvolveMode) -> str:
        """Get mode-specific prompt."""
        if mode == EvolveMode.SUMMARY:
            return f"""Create an OPTIMIZED HYBRID STRATEGY by synthesizing the unique strengths of these two approach summaries (JSON):

PROBLEM:
{problem}

APPROACH 1 (T1):
{traj1}

APPROACH 2 (T2):
{traj2}

Output ONLY the hybrid strategy (plain text, under 250 words)."""

        elif mode == EvolveMode.ABSTRACT:
            return f"""Create a HYBRID TRAJECTORY by recombining steps/segments from T1 and T2 into a single, more efficient sequence.

PROBLEM:
{problem}

TRAJECTORY 1 (T1):
{traj1}

TRAJECTORY 2 (T2):
{traj2}

Analyze the two JSON trajectories to identify what each emphasized and what each is missing.
Then propose a NEW hybrid trajectory that is more efficient and aimed at enabling the next SWE-agent run to produce a successful patch.

Only output your new trajectory as raw JSON.

[
  {{"step": 1, "reasoning": "...", "action": "...", "observation": "..."}},
  {{"step": 2, "reasoning": "...", "action": "...", "observation": "..."}}
]"""

        else:  # BOTH
            return f"""Generate a HYBRID STRATEGY synthesized from T1 and T2 and a corresponding DEMONSTRATION TRAJECTORY (proof-by-action) that operationalizes that hybrid.

PROBLEM:
{problem}

TRAJECTORY 1 (T1):
{traj1}

TRAJECTORY 2 (T2):
{traj2}

OUTPUT the strategy and the corresponding demonstration trajectory.

STRATEGY:
[Write the hybrid strategy in plain text]

DEMONSTRATION TRAJECTORY:
Step N: [What you're doing]
Command: [Bash command]
Purpose: [What you'll learn]"""

    def _generate_crossover(self, problem: str, traj1: str, traj2: str, mode: EvolveMode) -> str:
        """Generate crossover strategy using LLM with mode-specific prompts."""
        system_prompt = self._get_system_prompt(mode)
        prompt = self._get_prompt(problem, traj1, traj2, mode)
        return self._call_llm(prompt, system_prompt)

    def process(self, workspace_dir: str, instance_id: str, traj_id1: int, traj_id2: int) -> list[dict] | dict | None:
        """Process crossover for two trajectories. Returns strategy content(s)."""
        instance_dir = Path(workspace_dir) / instance_id
        pool = self._get_instance_pool(instance_dir)
        
        # Get both trajectories
        traj1 = pool.get_trajectory(traj_id1)
        traj2 = pool.get_trajectory(traj_id2)
        
        if not traj1 or not traj2:
            logger.warning(f"Crossover: trajectory {traj_id1} or {traj_id2} not found")
            return None
        
        problem = pool.get_problem()
        
        # Generate for each mode
        results = []
        for mode in self.evolve_modes:
            if mode == EvolveMode.SUMMARY:
                traj1_str = json.dumps(
                    self._summary_without_different_perspective(traj1.get("summary", {})),
                    ensure_ascii=False,
                    indent=2,
                )
                traj2_str = json.dumps(
                    self._summary_without_different_perspective(traj2.get("summary", {})),
                    ensure_ascii=False,
                    indent=2,
                )
            elif mode == EvolveMode.ABSTRACT:
                traj1_str = traj1.get("abstracted_text", "")
                traj2_str = traj2.get("abstracted_text", "")
            else:
                traj1_str = self._format_traj_dict(traj1, mode)
                traj2_str = self._format_traj_dict(traj2, mode)

            logger.info(f"Crossover: combining trajectories {traj_id1} and {traj_id2} (mode={mode.value})")
            strategy = self._generate_crossover(problem, traj1_str, traj2_str, mode)

            if not strategy:
                if mode == EvolveMode.SUMMARY:
                    strategy = (
                        "Crossover Strategic Synthesis:\n"
                        "1. T1 Strength: Thorough file exploration sequence (steps 1-4 effective)\n"
                        "2. T2 Strength: Direct fix implementation sequence (steps 5-7 effective)\n"
                        "3. Crossover Strategy: Use T1's opening exploration sequence (steps 1-3), "
                        "then switch to T2's resolution sequence (steps 5-7)\n"
                        "4. Crossover Point: After file discovery (where T1 excels), switch to T2's "
                        "faster fix implementation\n"
                        "5. Novel Addition: Insert reproduction step at start (gap in both trajectories)"
                    )
                elif mode == EvolveMode.ABSTRACT:
                    strategy = (
                        "[\n"
                        "  {\n"
                        "    \"step\": 1,\n"
                        "    \"reasoning\": \"Reproduce the issue quickly to anchor work in a concrete failure signal\",\n"
                        "    \"action\": \"python -m pytest -q -x\",\n"
                        "    \"observation\": \"Captured the first failure and stack trace\"\n"
                        "  },\n"
                        "  {\n"
                        "    \"step\": 2,\n"
                        "    \"reasoning\": \"Use targeted search to identify the most relevant implementation files\",\n"
                        "    \"action\": \"rg -n \\\"fromstring|transform\\\" -S .\",\n"
                        "    \"observation\": \"Found candidate files/functions to inspect\"\n"
                        "  },\n"
                        "  {\n"
                        "    \"step\": 3,\n"
                        "    \"reasoning\": \"Implement the minimal high-leverage change and keep it localized\",\n"
                        "    \"action\": \"apply patch (edit the identified function/module)\",\n"
                        "    \"observation\": \"Patch applied\"\n"
                        "  },\n"
                        "  {\n"
                        "    \"step\": 4,\n"
                        "    \"reasoning\": \"Validate with focused + full tests and submit when green\",\n"
                        "    \"action\": \"python -m pytest -q && echo \\\"submit\\\"\",\n"
                        "    \"observation\": \"All tests passed; ready to submit\"\n"
                        "  }\n"
                        "]"
                    )
                else:
                    strategy = (
                        "STRATEGIC INSIGHTS:\n"
                        "Crossover analysis: T1 excels at opening exploration (steps 1-3), T2 excels at "
                        "resolution (steps 5-7). Optimal crossover: Use T1's discovery sequence, then "
                        "switch to T2's fix sequence. Insert reproduction step at crossover point.\n\n"
                        "DEMONSTRATION TRAJECTORY:\n"
                        "(Crossover: T1[1-2] → novel → T2[5-6])\n\n"
                        "Step 1: Search (T1 opening)\n"
                        "Command: grep -r 'keyword' --include='*.py'\n"
                        "Purpose: File discovery (from T1 sequence)\n\n"
                        "Step 2: Reproduce (novel crossover point)\n"
                        "Command: python -c \"reproduction\"\n"
                        "Purpose: Verify before fixing (gap in both)\n\n"
                        "Step 3: Fix (T2 resolution)\n"
                        "Command: sed -i 's/old/new/' file.py && python -m pytest\n"
                        "Purpose: Implementation + verify (from T2 sequence)"
                    )

            results.append({
                "strategy_content": strategy,
                "operator_name": self.get_name(),
                "evolve_mode": mode.value,
            })

        if not results:
            return None
        
        return results[0] if len(results) == 1 else results


register_operator("crossover", CrossoverOperator)
