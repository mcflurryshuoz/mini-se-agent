"""Instance-level trajectory and strategy pool management.

Each instance has its own traj.pool and strategy.pool files.
"""

import json
import random
from dataclasses import dataclass, field
from pathlib import Path

from minisweagent.utils.log import logger


@dataclass
class TrajectoryEntry:
    """Single trajectory entry in pool."""
    id: int
    phase: str  # "original", "alternative", "crossover"
    traj_file: str
    patch: str = ""
    parent_ids: list[int] = field(default_factory=list)  # Source trajectory IDs
    operator: str = ""  # Operator that generated this trajectory's strategy
    summary: dict = field(default_factory=dict)


@dataclass
class StrategyEntry:
    """Single strategy entry in pool."""
    id: int
    phase: str  # "alternative", "crossover", "summary"
    operator: str
    source_traj_ids: list[int]
    content: str
    used: bool = False


class InstancePoolManager:
    """Manages trajectory and strategy pools for a single instance."""

    def __init__(self, instance_dir: Path, model=None):
        self.instance_dir = Path(instance_dir)
        self.instance_dir.mkdir(parents=True, exist_ok=True)
        self.traj_pool_path = self.instance_dir / "traj.pool"
        self.strategy_pool_path = self.instance_dir / "strategy.pool"
        self.model = model
        self._traj_counter = 0
        self._strategy_counter = 0

    def initialize(self, problem: str = "") -> None:
        """Initialize pool files."""
        if not self.traj_pool_path.exists():
            self.traj_pool_path.write_text(json.dumps({
                "problem": problem,
                "trajectories": [],
            }, indent=2))
        if not self.strategy_pool_path.exists():
            self.strategy_pool_path.write_text(json.dumps({
                "strategies": [],
            }, indent=2))
        # Load counters
        traj_data = self._load_traj_pool()
        self._traj_counter = max([t.get("id", 0) for t in traj_data.get("trajectories", [])] + [0])
        strat_data = self._load_strategy_pool()
        self._strategy_counter = max([s.get("id", 0) for s in strat_data.get("strategies", [])] + [0])

    def _load_traj_pool(self) -> dict:
        if not self.traj_pool_path.exists():
            return {"problem": "", "trajectories": []}
        try:
            return json.loads(self.traj_pool_path.read_text())
        except Exception as e:
            logger.error(f"Failed to load traj pool: {e}")
            return {"problem": "", "trajectories": []}

    def _save_traj_pool(self, data: dict) -> None:
        self.traj_pool_path.write_text(json.dumps(data, indent=2, ensure_ascii=False))

    def _load_strategy_pool(self) -> dict:
        if not self.strategy_pool_path.exists():
            return {"strategies": []}
        try:
            return json.loads(self.strategy_pool_path.read_text())
        except Exception as e:
            logger.error(f"Failed to load strategy pool: {e}")
            return {"strategies": []}

    def _save_strategy_pool(self, data: dict) -> None:
        self.strategy_pool_path.write_text(json.dumps(data, indent=2, ensure_ascii=False))

    # ===== Trajectory Pool Methods =====

    def add_trajectory(
        self,
        phase: str,
        traj_file: str,
        patch: str = "",
        parent_ids: list[int] | None = None,
        operator: str = "",
        summary: dict | None = None,
        abstracted_text: str = "",
    ) -> int:
        """Add trajectory to pool. Returns trajectory ID.
        
        Args:
            phase: Trajectory phase (original, alternative, crossover)
            traj_file: Path to original .traj.json file
            patch: Generated patch content
            parent_ids: Source trajectory IDs (for derived trajectories)
            operator: Operator that generated the strategy for this run
            summary: LLM-generated summary dict
            abstracted_text: Compressed trajectory text
        """
        self._traj_counter += 1
        entry = {
            "id": self._traj_counter,
            "phase": phase,
            "traj_file": traj_file,
            "patch": patch,
            "parent_ids": parent_ids or [],
            "operator": operator,
            "summary": summary or {},
            "abstracted_text": abstracted_text,
        }
        data = self._load_traj_pool()
        data["trajectories"].append(entry)
        self._save_traj_pool(data)
        logger.info(f"Added trajectory {self._traj_counter} (phase={phase})")
        return self._traj_counter

    def get_trajectories(self, phase: str | None = None) -> list[dict]:
        """Get trajectories, optionally filtered by phase."""
        data = self._load_traj_pool()
        trajs = data.get("trajectories", [])
        if phase:
            trajs = [t for t in trajs if t.get("phase") == phase]
        return trajs

    def get_trajectory(self, traj_id: int) -> dict | None:
        """Get single trajectory by ID."""
        data = self._load_traj_pool()
        for t in data.get("trajectories", []):
            if t.get("id") == traj_id:
                return t
        return None

    def get_problem(self) -> str:
        """Get problem description."""
        data = self._load_traj_pool()
        return data.get("problem", "")

    def set_problem(self, problem: str) -> None:
        """Set problem description."""
        data = self._load_traj_pool()
        data["problem"] = problem
        self._save_traj_pool(data)

    def get_random_pairs(self, n_pairs: int) -> list[tuple[int, int]]:
        """Get random pairs of trajectory IDs for crossover."""
        trajs = self.get_trajectories()
        traj_ids = [t["id"] for t in trajs]
        if len(traj_ids) < 2:
            return []
        all_pairs = [(i, j) for i in traj_ids for j in traj_ids if i < j]
        return random.sample(all_pairs, min(n_pairs, len(all_pairs)))

    def get_random_pairs_from_ids(self, traj_ids: list[int], n_pairs: int) -> list[tuple[int, int]]:
        """Get random pairs from the provided trajectory IDs."""
        unique_ids = list(dict.fromkeys(traj_ids))
        if len(unique_ids) < 2:
            return []
        all_pairs = [(a, b) for i, a in enumerate(unique_ids) for b in unique_ids[i + 1 :]]
        return random.sample(all_pairs, min(n_pairs, len(all_pairs)))

    def get_random_cross_pairs_from_sets(
        self, left_ids: list[int], right_ids: list[int], n_pairs: int
    ) -> list[tuple[int, int]]:
        """Get random pairs between two sets of trajectory IDs (cartesian product)."""
        left_unique = list(dict.fromkeys(left_ids))
        right_unique = [i for i in dict.fromkeys(right_ids) if i not in set(left_unique)]
        if not left_unique or not right_unique:
            return []
        all_pairs = [(a, b) for a in left_unique for b in right_unique]
        return random.sample(all_pairs, min(n_pairs, len(all_pairs)))

    def get_crossover_pairs(self, n_pairs: int, random_mode: bool = False) -> list[tuple[int, int]]:
        """Get pairs for crossover.
        
        Args:
            n_pairs: Number of pairs to return
            random_mode: If True, random pairs; if False, (original, alternative) pairs
        """
        if random_mode:
            return self.get_random_pairs(n_pairs)
        
        trajs = self.get_trajectories()
        original_ids = [t["id"] for t in trajs if t["phase"] == "original"]
        alternative_ids = [t["id"] for t in trajs if "alternative" in t["phase"]]
        
        if not original_ids or not alternative_ids:
            return self.get_random_pairs(n_pairs)  # Fallback to random 
        
        all_pairs = [(o, a) for o in original_ids for a in alternative_ids]
        return random.sample(all_pairs, min(n_pairs, len(all_pairs)))

    def select_trajectories(self, n: int, random_select: bool = False) -> list[dict]:
        """Select trajectories for summary."""
        trajs = self.get_trajectories()
        if n <= 0 or n >= len(trajs):
            return trajs
        if random_select:
            return random.sample(trajs, n)
        # Return the most recent n trajectories
        return sorted(trajs, key=lambda t: t["id"], reverse=True)[:n]

    # ===== Strategy Pool Methods =====

    def add_strategy(
        self,
        phase: str,
        operator: str,
        source_traj_ids: list[int],
        content: str,
    ) -> int:
        """Add strategy to pool. Returns strategy ID."""
        self._strategy_counter += 1
        entry = {
            "id": self._strategy_counter,
            "phase": phase,
            "operator": operator,
            "source_traj_ids": source_traj_ids,
            "content": content,
            "used": False,
        }
        data = self._load_strategy_pool()
        data["strategies"].append(entry)
        self._save_strategy_pool(data)
        logger.info(f"Added strategy {self._strategy_counter} (phase={phase}, operator={operator})")
        return self._strategy_counter

    def get_unused_strategies(self) -> list[dict]:
        """Get all unused strategies."""
        data = self._load_strategy_pool()
        return [s for s in data.get("strategies", []) if not s.get("used", False)]

    def get_strategy(self, strategy_id: int) -> dict | None:
        """Get single strategy by ID."""
        data = self._load_strategy_pool()
        for s in data.get("strategies", []):
            if s.get("id") == strategy_id:
                return s
        return None

    def mark_strategy_used(self, strategy_id: int) -> None:
        """Mark a strategy as used."""
        data = self._load_strategy_pool()
        for s in data["strategies"]:
            if s.get("id") == strategy_id:
                s["used"] = True
                break
        self._save_strategy_pool(data)

    def build_system_suffix(self, strategy_ids: list[int] | None = None) -> str:
        """Build system prompt suffix from strategies."""
        data = self._load_strategy_pool()
        strategies = data.get("strategies", [])
        
        if strategy_ids:
            strategies = [s for s in strategies if s["id"] in strategy_ids]
        else:
            strategies = [s for s in strategies if not s.get("used", False)]
        
        if not strategies:
            return ""
        
        parts = ["\n\n" + "="*50 + "\nSTRATEGY INSIGHTS FROM PREVIOUS ATTEMPTS:\n" + "="*50]
        for s in strategies:
            parts.append(f"\n[{s['phase'].upper()} - {s['operator']}]:\n{s['content']}")
        
        return "\n".join(parts)

    # ===== Summary Methods =====

    def format_trajectories_for_summary(self, traj_ids: list[int] | None = None) -> str:
        """Format trajectories for LLM summary."""
        if traj_ids:
            trajs = [self.get_trajectory(tid) for tid in traj_ids]
            trajs = [t for t in trajs if t]
        else:
            trajs = self.get_trajectories()
        
        parts = []
        for t in trajs:
            summary = t.get("summary", {})
            parts.append(f"\n--- Trajectory {t['id']} ({t['phase']}) ---")
            parts.append(f"Strategy: {summary.get('strategy', 'N/A')}")
            parts.append(f"Status: {summary.get('strategy_status', 'N/A')}")
            if summary.get("modified_files"):
                parts.append(f"Files: {', '.join(summary['modified_files'])}")
            if summary.get("key_changes"):
                changes = summary["key_changes"]
                parts.append(f"Changes: {', '.join(changes) if isinstance(changes, list) else changes}")
        
        return "\n".join(parts)

    def get_stats(self) -> dict:
        """Get pool statistics."""
        traj_data = self._load_traj_pool()
        strat_data = self._load_strategy_pool()
        trajs = traj_data.get("trajectories", [])
        strats = strat_data.get("strategies", [])
        
        return {
            "total_trajectories": len(trajs),
            "by_phase": {
                "original": len([t for t in trajs if t["phase"] == "original"]),
                "alternative": len([t for t in trajs if t["phase"] == "alternative"]),
                "crossover": len([t for t in trajs if t["phase"] == "crossover"]),
            },
            "total_strategies": len(strats),
            "unused_strategies": len([s for s in strats if not s.get("used", False)]),
        }

