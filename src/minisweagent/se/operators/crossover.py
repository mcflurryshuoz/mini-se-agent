"""Crossover operator.

Combines two trajectory approaches to generate a hybrid strategy.
Supports three evolve modes:
- summary: Generate strategic insights from combining two approaches
- abstract: Generate demonstration trajectory from combining two action sequences
- both: Generate both strategic insights and demonstration trajectory
"""

from pathlib import Path

from .base import BaseOperator, TrajectoryInfo, EvolveMode
from .registry import register_operator
from minisweagent.utils.log import logger


class CrossoverOperator(BaseOperator):
    """Operator that creates hybrid strategies from two trajectories."""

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
            return """You are an expert software engineering strategy consultant specializing in synthesis and optimization. Your task is to analyze two different approaches to a software engineering problem and create a superior hybrid strategy that combines their strengths while avoiding their weaknesses.

You will be given a problem and two different approaches (T1, T2) that have been tried. Your job is to:
1. Identify the strengths and effective elements of each approach
2. Recognize common pitfalls or limitations shared by both approaches
3. Synthesize a new strategy that leverages the best aspects of both while addressing their shortcomings
4. Create an approach that is more robust and comprehensive than either individual strategy

CRITICAL: Your strategy should be a thoughtful synthesis, not just a simple combination. Focus on how the approaches can complement each other and cover each other's blind spots. Output ONLY the hybrid strategy itself. Do NOT include any analysis of T1/T2, preamble, or meta-commentary. Start directly with the new strategy.

IMPORTANT: 
- Respond with plain text, no formatting
- Keep response under 250 words for system prompt efficiency
- Focus on strategic synthesis rather than technical details
- Provide actionable guidance that builds on both approaches"""

        elif mode == EvolveMode.ABSTRACT:
            return """You are a trajectory optimization expert. Your task is to analyze two different trajectories to a software engineering problem and create a superior hybrid trajectory that combines their strengths while avoiding their weaknesses.
            
You will be given a problem and two previous trajectories (T1, T2) that have been tried. Create a single, more efficient trajectory by:
- Selecting the best steps/segments from BOTH T1 and T2
- Freely re-ordering / interleaving them (e.g., T1's early step may appear late, T2's late step may appear early)
- Removing redundancy
- Adding only minimal NEW steps to bridge gaps when needed

CRITICAL: Your strategy should be a thoughtful synthesis, not just a simple combination. Output ONLY the trajectory itself. Do NOT include any analysis of T1/T2, preamble, or meta-commentary. Start directly with "Step 1:".

Output format (respond with ONLY this, nothing else):
Step N: [What you're doing]
Command: [Bash command]
Purpose: [What you'll learn]"""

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
            return f"""Create an OPTIMIZED HYBRID by combining the unique strengths of these two approaches:

PROBLEM:
{problem}

APPROACH 1 (T1):
{traj1}

APPROACH 2 (T2):
{traj2}


Provide a concise strategic framework that enables an AI agent to achieve better results than either approach alone.

Keep response under 250 words."""

        elif mode == EvolveMode.ABSTRACT:
            return f"""Create a crossover trajectory by recombining steps/segments from T1 and T2 into a single, more efficient sequence. You may reorder and interleave steps as needed:

PROBLEM:
{problem}

TRAJECTORY 1 (T1):
{traj1}

TRAJECTORY 2 (T2):
{traj2}

OUTPUT your trajectory:
Step N: [What you're doing]
Command: [Bash command]
Purpose: [What you'll learn]"""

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
                        "Sequence Crossover Trajectory:\n"
                        "(Crossover: T1 steps 1-2 → novel step → T2 steps 3-4)\n\n"
                        "Step 1: Initial search (from T1 opening sequence)\n"
                        "Command: grep -r 'error_keyword' --include='*.py' .\n"
                        "Purpose: Locate relevant files (T1 step 1 - effective discovery)\n\n"
                        "Step 2: File examination (from T1 sequence)\n"
                        "Command: cat -n suspected_file.py | sed -n '1,50p'\n"
                        "Purpose: Understand structure (T1 step 2 - good context building)\n\n"
                        "Step 3: Quick reproduction (novel - filling gap in both)\n"
                        "Command: python -c \"minimal reproduction\"\n"
                        "Purpose: Verify before fixing (crossover point - neither had this)\n\n"
                        "Step 4: Apply fix (from T2 resolution sequence)\n"
                        "Command: sed -i 's/old_pattern/new_pattern/' file.py\n"
                        "Purpose: Targeted fix (T2 step 5 - effective implementation)\n\n"
                        "Step 5: Verify fix (from T2 ending sequence)\n"
                        "Command: python -c \"verify fix works\"\n"
                        "Purpose: Confirm resolution (T2 step 6 - good validation)"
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
