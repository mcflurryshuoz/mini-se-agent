"""Base operator classes for SE framework.

Operators generate strategy content from trajectories in the instance pool.
Supports three evolve modes:
- summary: Uses only high-level trajectory summary
- abstract: Uses only step-by-step abstracted trajectory  
- both: Uses both summary and abstracted trajectory
"""

import json
from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

from minisweagent.utils.log import logger


class EvolveMode(Enum):
    """Self-evolve modes for trajectory-based strategy generation."""
    SUMMARY = "summary"      # Use only summary (high-level analysis)
    ABSTRACT = "abstract"    # Use only abstracted trajectory (step-by-step)
    BOTH = "both"            # Use both summary and abstracted trajectory


@dataclass
class TrajectoryInfo:
    """Information about a trajectory for operator processing."""
    traj_id: int
    phase: str
    traj_file: Path
    patch: str
    problem: str
    summary: dict
    abstracted_text: str = ""  # Compressed trajectory text


class BaseOperator(ABC):
    """Base class for SE operators."""

    def __init__(self, config: dict, model=None, pool_path: Path | None = None,
                 evolve_modes: str | list[str] = "both"):
        """Initialize operator.
        
        Args:
            config: Operator configuration
            model: LLM model instance
            pool_path: Path to instance pool
            evolve_modes: Single mode string or list of modes.
                         If list, operator generates multiple strategies per trajectory.
                         Options: "summary", "abstract", "both"
        """
        self.config = config
        self.model = model
        self.pool_path = pool_path
        
        # Parse evolve_modes
        if isinstance(evolve_modes, str):
            self._evolve_modes = [EvolveMode(evolve_modes)]
        else:
            self._evolve_modes = [EvolveMode(m) for m in evolve_modes]

    @property
    def evolve_modes(self) -> list[EvolveMode]:
        """Get list of evolve modes."""
        return self._evolve_modes

    def _call_llm(self, prompt: str, system_prompt: str = "") -> str:
        """Call LLM API."""
        if not self.model:
            return ""
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        try:
            response = self.model.query(messages)
            return response.get("content", "")
        except Exception as e:
            logger.error(f"LLM call failed: {e}")
            return ""

    def _get_instance_pool(self, instance_dir: Path):
        """Get instance pool manager."""
        from minisweagent.se.utils.instance_pool import InstancePoolManager
        pool = InstancePoolManager(instance_dir, model=self.model)
        pool.initialize()
        return pool

    def _load_trajectory_file(self, traj_file: Path) -> dict:
        """Load raw trajectory data from .traj.json file (if needed)."""
        if not traj_file or not traj_file.exists():
            return {}
        try:
            return json.loads(traj_file.read_text())
        except Exception as e:
            logger.error(f"Failed to load trajectory {traj_file}: {e}")
            return {}

    # ===== Mode-specific trajectory formatting =====
    
    def _format_list_value(self, val: list | str) -> str:
        """Format a list or string value, handling dict items like assumptions_made."""
        if not isinstance(val, list):
            return str(val)
        if not val:
            return ""
        # Handle dict items (e.g., assumptions_made with {assumption, correct})
        if isinstance(val[0], dict):
            return ", ".join(str(item.get("assumption", item)) for item in val)
        return ", ".join(str(v) for v in val)
    
    def _format_summary_only(self, traj_info: TrajectoryInfo) -> str:
        """Format trajectory using only summary (high-level analysis)."""
        # parts = [f"Phase: {traj_info.phase}"]
        parts = []
        
        if traj_info.patch:
            parts.append(f"Patch: {'Generated' if traj_info.patch != 'FAILED_NO_PATCH' else 'Not generated'}")
        
        summary = traj_info.summary
        if approach := summary.get("approach_summary"):
            parts.append(f"Approach: {approach}")
        if strategy := summary.get("strategy"):
            parts.append(f"Strategy: {strategy}")
        
        for key, label in [("modified_files", "Modified Files"), ("key_changes", "Key Changes"),
                           ("commands_used", "Commands Used"), ("specific_techniques", "Specific Techniques"),
                           ("reasoning_pattern", "Reasoning Pattern"), ("assumptions_made", "Assumptions"),
                           ("components_touched", "Components"), ("key_insight", "Key Insight")]:
            if val := summary.get(key):
                parts.append(f"{label}: {self._format_list_value(val)}")
        
        return "\n".join(parts)

    def _format_abstract_only(self, traj_info: TrajectoryInfo, max_length: int = 10000) -> str:
        """Format trajectory using only abstracted text (step-by-step actions)."""
        parts = []
        
        if traj_info.patch:
            parts.append(f"Patch: {'Generated' if traj_info.patch != 'FAILED_NO_PATCH' else 'Not generated'}")
        
        parts.append(f"\nStep-by-step Actions:\n{traj_info.abstracted_text}")
        
        return "\n".join(parts)

    def _format_both(self, traj_info: TrajectoryInfo, abstract_max_length: int = 800) -> str:
        """Format trajectory using both summary and abstracted text."""
        parts = []
        
        if traj_info.patch:
            parts.append(f"Patch: {'Generated' if traj_info.patch != 'FAILED_NO_PATCH' else 'Not generated'}")
        
        # Summary section
        summary = traj_info.summary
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
        
        # Abstracted trajectory section
        parts.append(f"\nDetailed Actions:\n{traj_info.abstracted_text}")
        
        return "\n".join(parts)

    def format_trajectory(self, traj_info: TrajectoryInfo, mode: EvolveMode) -> str:
        """Format trajectory according to evolve mode."""
        if mode == EvolveMode.SUMMARY:
            return self._format_summary_only(traj_info)
        elif mode == EvolveMode.ABSTRACT:
            return self._format_abstract_only(traj_info)
        else:  # BOTH
            return self._format_both(traj_info)

    @abstractmethod
    def get_name(self) -> str:
        """Get operator name."""

    @abstractmethod
    def process(self, workspace_dir: str, instance_id: str, traj_id: int) -> list[dict] | dict | None:
        """Process operator. Returns strategy content dict(s) or None.
        
        If multiple evolve_modes are configured, returns a list of strategy dicts.
        """


class TemplateOperator(BaseOperator):
    """Operator that generates strategy content from trajectories."""

    @abstractmethod
    def _generate_content(self, traj_info: TrajectoryInfo, trajectory_data: dict, 
                          pool, mode: EvolveMode) -> str:
        """Generate strategy content for a specific evolve mode."""

    def process(self, workspace_dir: str, instance_id: str, traj_id: int) -> list[dict] | dict | None:
        """Process operator for a trajectory. Returns strategy content(s).
        
        If multiple evolve_modes, returns list of dicts.
        """
        instance_dir = Path(workspace_dir) / instance_id
        pool = self._get_instance_pool(instance_dir)
        
        # Get trajectory info from pool
        traj = pool.get_trajectory(traj_id)
        if not traj:
            logger.warning(f"Operator {self.get_name()}: trajectory {traj_id} not found")
            return None
        
        traj_file = Path(traj["traj_file"]) if traj.get("traj_file") else None
        
        traj_info = TrajectoryInfo(
            traj_id=traj_id,
            phase=traj.get("phase", ""),
            traj_file=traj_file or Path(""),
            patch=traj.get("patch", ""),
            problem=pool.get_problem(),
            summary=traj.get("summary", {}),
            abstracted_text=traj.get("abstracted_text", ""),
        )
        
        trajectory_data = {}  # Only load if specifically needed
        
        # Generate content for each mode
        results = []
        for mode in self.evolve_modes:
            content = self._generate_content(traj_info, trajectory_data, pool, mode)
            if content:
                results.append({
                    "strategy_content": content,
                    "operator_name": self.get_name(),
                    "evolve_mode": mode.value,
                })
                logger.info(f"Operator {self.get_name()}: generated strategy for traj {traj_id} (mode={mode.value})")
        
        if not results:
            return None
        
        # Return single dict if only one mode, else list
        return results[0] if len(results) == 1 else results
