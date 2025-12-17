"""Trajectory pool manager for SE framework.

Manages trajectory summaries across multiple iterations for each instance.
"""

import json
from dataclasses import dataclass, field
from pathlib import Path

from minisweagent.utils.log import logger


@dataclass
class TrajectorySummary:
    approach_summary: str = ""
    modified_files: list[str] = field(default_factory=list)
    key_changes: list[str] = field(default_factory=list)
    strategy: str = ""
    specific_techniques: list[str] = field(default_factory=list)
    tools_used: list[str] = field(default_factory=list)
    reasoning_pattern: str = ""
    assumptions_made: list[str] = field(default_factory=list)
    components_touched: list[str] = field(default_factory=list)
    strategy_status: str = ""
    failure_reason: str = ""


class TrajPoolManager:
    """Manages trajectory pool for multi-iteration SE execution."""

    def __init__(self, pool_path: Path, model=None):
        self.pool_path = Path(pool_path)
        self.model = model

    def initialize_pool(self) -> None:
        """Initialize trajectory pool file."""
        self.pool_path.parent.mkdir(parents=True, exist_ok=True)
        if not self.pool_path.exists():
            self.pool_path.write_text("{}")
            logger.info(f"Initialized trajectory pool: {self.pool_path}")

    def load_pool(self) -> dict:
        """Load pool data from file."""
        if not self.pool_path.exists():
            return {}
        try:
            return json.loads(self.pool_path.read_text())
        except Exception as e:
            logger.error(f"Failed to load pool: {e}")
            return {}

    def save_pool(self, pool_data: dict) -> None:
        """Save pool data to file."""
        self.pool_path.write_text(json.dumps(pool_data, indent=2, ensure_ascii=False))

    def summarize_trajectory(self, trajectory_content: str, patch_content: str, iteration: int) -> dict:
        """Summarize trajectory using LLM or fallback method."""
        is_failed = patch_content == "FAILED_NO_PATCH"

        if self.model:
            summary = self._llm_summarize(trajectory_content, patch_content, iteration)
            if is_failed:
                summary["strategy_status"] = "NO_PATCH"
                summary["failure_reason"] = "No patch generated (cost limit or early termination)"
            return summary

        return self._fallback_summary(trajectory_content, patch_content, iteration, is_failed)

    def _get_system_prompt(self) -> str:
        """Get system prompt for trajectory summarization."""
        return """You are an AI assistant specialized in analyzing software engineering trajectories. Your task is to analyze execution trajectories from SWE-agent runs and provide structured insights about the solution approach.

You will be provided with:
1. A trajectory file (.tra) in JSON format containing the agent's step-by-step execution
2. A patch/prediction containing the final result

Your goal is to extract and summarize the core solution strategy, techniques, and approaches used.

Return your analysis in JSON format with the following fields:
- approach_summary: A concise summary of the main approach used in this solution
- modified_files: List of files that were modified during execution
- key_changes: Description of the most important code changes made (max 3)
- strategy: The core solution strategy at an abstract level
- specific_techniques: Specific techniques or methods used in this solution
- tools_used: Tools and commands heavily utilized during execution
- reasoning_pattern: The problem-solving pattern observed (e.g., "debug-first", "test-driven", "direct-fix")
- assumptions_made: Key assumptions made during the solution process
- components_touched: Main components, functions, or modules that were modified
- strategy_status: "PATCH_GENERATED" if a patch was produced, "NO_PATCH" otherwise

Focus on extracting actionable insights about the solution methodology rather than implementation details."""

    def _get_user_prompt(self, trajectory: str, patch: str) -> str:
        """Format user prompt for trajectory summarization."""
        return f"""Please analyze the following SWE-agent trajectory and provide insights about the solution approach.

Trajectory Data (.tra file):
{trajectory[:8000]}

Patch/Prediction Result:
{patch[:2000]}

Please provide your analysis in the JSON format specified in the system prompt."""

    def _llm_summarize(self, trajectory: str, patch: str, iteration: int) -> dict:
        """Use LLM to summarize trajectory."""
        try:
            messages = [
                {"role": "system", "content": self._get_system_prompt()},
                {"role": "user", "content": self._get_user_prompt(trajectory, patch)},
            ]
            response = self.model.query(messages)
            content = response.get("content", "{}")

            start = content.find("{")
            end = content.rfind("}") + 1
            if start >= 0 and end > start:
                return json.loads(content[start:end])
        except Exception as e:
            logger.error(f"LLM summarization failed: {e}")

        return self._fallback_summary(trajectory, patch, iteration, False)

    def _fallback_summary(self, trajectory: str, patch: str, iteration: int, is_failed: bool) -> dict:
        """Create fallback summary without LLM."""
        lines = len(trajectory.split("\n")) if trajectory else 0
        patch_len = len(patch) if patch else 0
        has_patch = bool(patch and patch != "FAILED_NO_PATCH")
        summary = {
            "approach_summary": f"Iteration {iteration} execution with {lines} trajectory steps",
            "modified_files": ["unknown"],
            "key_changes": ["Unable to analyze - LLM summarization unavailable"],
            "strategy": f"iteration_{iteration}_strategy",
            "specific_techniques": ["automated_execution"],
            "tools_used": ["swe_agent"],
            "reasoning_pattern": "step_by_step_execution",
            "assumptions_made": ["standard_swe_agent_assumptions"],
            "components_touched": ["unknown_components"],
            "strategy_status": "PATCH_GENERATED" if has_patch else "NO_PATCH",
            "meta": {"is_fallback": True, "trajectory_lines": lines, "patch_length": patch_len, "iteration": iteration},
        }
        if is_failed:
            summary["failure_reason"] = "No patch generated"
        return summary

    def add_iteration_summary(
        self,
        instance_name: str,
        iteration: int,
        trajectory_content: str,
        patch_content: str,
        problem_description: str | None = None,
    ) -> None:
        """Add iteration summary to pool."""
        pool_data = self.load_pool()
        if instance_name not in pool_data:
            pool_data[instance_name] = {}
        if "problem" not in pool_data[instance_name] and problem_description:
            pool_data[instance_name]["problem"] = problem_description

        summary = self.summarize_trajectory(trajectory_content, patch_content, iteration)
        summary["patch"] = patch_content  # Store patch content for later reference
        pool_data[instance_name][str(iteration)] = summary
        self.save_pool(pool_data)
        logger.info(f"Added trajectory summary: {instance_name} iteration {iteration}")

    def get_instance_info(self, instance_name: str) -> tuple[str | None, str | None]:
        """Get problem description and latest patch for an instance.
        
        Returns:
            tuple: (problem_description, latest_patch_content)
        """
        pool_data = self.load_pool()
        instance_data = pool_data.get(instance_name, {})
        problem = instance_data.get("problem")
        
        # Get patch from the latest iteration
        iteration_keys = sorted([k for k in instance_data.keys() if k.isdigit()], key=int, reverse=True)
        latest_patch = None
        if iteration_keys:
            latest_patch = instance_data.get(iteration_keys[0], {}).get("patch")
        
        return problem, latest_patch

    def get_instance_summary(self, instance_name: str) -> dict | None:
        """Get all iteration summaries for an instance."""
        return self.load_pool().get(instance_name)

    def get_pool_stats(self) -> dict:
        """Get pool statistics."""
        pool_data = self.load_pool()
        return {
            "total_instances": len(pool_data),
            "total_iterations": sum(
                len([k for k in v.keys() if k.isdigit()]) for v in pool_data.values() if isinstance(v, dict)
            ),
            "instances": list(pool_data.keys()),
        }

    def add_strategy(self, instance_name: str, iteration: int, operator_name: str, content: str) -> None:
        """Add operator-generated strategy to pool."""
        pool_data = self.load_pool()
        if instance_name not in pool_data:
            pool_data[instance_name] = {}
        if "strategies" not in pool_data[instance_name]:
            pool_data[instance_name]["strategies"] = []
        
        pool_data[instance_name]["strategies"].append({
            "iteration": iteration,
            "operator": operator_name,
            "content": content,
            "used": False,
        })
        self.save_pool(pool_data)
        logger.info(f"Added strategy from {operator_name} for {instance_name} iteration {iteration}")

    def get_unused_strategies(self, instance_name: str) -> list[dict]:
        """Get all unused strategies for an instance."""
        pool_data = self.load_pool()
        instance_data = pool_data.get(instance_name, {})
        strategies = instance_data.get("strategies", [])
        return [s for s in strategies if not s.get("used", False)]

    def mark_strategies_used(self, instance_name: str) -> None:
        """Mark all strategies for an instance as used."""
        pool_data = self.load_pool()
        if instance_name in pool_data and "strategies" in pool_data[instance_name]:
            for s in pool_data[instance_name]["strategies"]:
                s["used"] = True
            self.save_pool(pool_data)

    def build_system_suffix(self, instance_name: str) -> str:
        """Build system prompt suffix from all unused strategies."""
        strategies = self.get_unused_strategies(instance_name)
        if not strategies:
            return ""
        
        parts = ["\n\n" + "="*50 + "\nPREVIOUS ITERATION INSIGHTS:\n" + "="*50]
        for s in strategies:
            parts.append(f"\n[Iteration {s['iteration']} - {s['operator']}]:\n{s['content']}")
        
        return "\n".join(parts)

