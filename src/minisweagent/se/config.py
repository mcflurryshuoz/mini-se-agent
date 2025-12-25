"""SE framework configuration."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import yaml


@dataclass
class SEStageConfig:
    """Configuration for SE execution stages."""
    # Stage 1: Original runs
    original_runs: int = 3
    original_mode: Literal["repeat", "planning"] = "repeat"  # repeat: N runs without strategy; planning: generate N strategies first
    
    # Stage 2 & 3: Evolution iterations (Alternative + Crossover)
    evolution_iterations: int = 1  # Number of evolution rounds (Alternative + Crossover)
    evolution_order: list[Literal["alternative", "crossover"]] = field(
        default_factory=lambda: ["alternative", "crossover"]
    )  # Order of operations in each iteration: ["alternative", "crossover"] or ["crossover", "alternative"]
    
    # Stage 2: Alternative strategy
    alternative_enabled: bool = True
    
    # Stage 3: Crossover
    crossover_enabled: bool = True
    crossover_pairs: int | list[int] = 4  # Number of crossover pairs to generate (can be per-iteration list)
    crossover_random: bool = False  # If True, random pairs; if False, (original, alternative) pairs
    crossover_topk: int | list[int] = 8  # Select top-k trajectories before pairing (can be per-iteration list)
    crossover_weighted: bool = False  # If True, sample pairs weighted by trajectory scores
    crossover_llm_rerank: bool = False  # If True, rerank rule-topk using operator model (LLM) before pairing
    crossover_llm_topm: int | list[int] = 8  # After rerank, keep top-m for pairing (can be per-iteration list)
    # Trajectory selection mode for crossover:
    # - "rule": Use rule-based scoring (default)
    # - "eval": Use real SWE-bench/SWE-smith evaluation results (uses instances.subset as dataset)
    crossover_selection_mode: Literal["rule", "eval"] = "rule"
    # Evaluation method when crossover_selection_mode is "eval":
    # - "subprocess": Call external SWE-bench/SWE-smith scripts (slower, requires conda env)
    # - "direct": Use embedded patch_eval module (faster, requires docker package)
    crossover_eval_method: Literal["subprocess", "direct"] = "direct"
    # Conda environment for evaluation (only used when eval_method is "subprocess")
    crossover_eval_conda_env: str | None = None
    # Timeout for direct evaluation in seconds (only used when eval_method is "direct")
    crossover_eval_timeout: int = 300
    
    # Stage 4: Pool summary
    summary_enabled: bool = True
    summary_runs: int = 1  # Number of summary runs
    summary_trajectories: int = -1  # Trajectories per summary (-1 = all)
    summary_random_select: bool = False  # Random select trajectories
    
    # Evolve modes for operators
    # - "summary": Use only high-level trajectory summary
    # - "abstract": Use only step-by-step abstracted trajectory
    # - "both": Use both summary and abstracted trajectory
    # Can be a single string or list of strings. If list, each trajectory 
    # generates multiple strategies (one per mode).
    evolve_modes: str | list[str] = "both"
    
    # Where to inject strategy content:
    # - "system": Append to system prompt (system_template)
    # - "user": Append to user prompt (instance_template)
    strategy_injection: Literal["system", "user"] = "system"


@dataclass
class SEConfig:
    """Configuration for SE multi-stage execution."""
    base_config: str = ""
    model_name: str = ""
    model_class: str | None = None
    model_kwargs: dict = field(default_factory=dict)
    instances_path: str = ""
    subset: str = "lite"
    split: str = "dev"
    output_dir: str = ""
    num_workers: int = 1  # Instance-level parallelism
    
    # Instance filtering
    filter_spec: str = ""
    slice_spec: str = ""
    shuffle: bool = False
    instance_list: str = ""
    
    # Trajectory processing mode
    # - "summary": LLM-based summarization (more concise, requires LLM)
    # - "abstract": Step-by-step abstraction (thought→action→result, no LLM needed)
    # - "both": Both summary and abstraction
    trajectory_mode: Literal["summary", "abstract", "both"] = "summary"
    
    # Stage configuration
    stages: SEStageConfig = field(default_factory=SEStageConfig)


def crossover_n_pairs(crossover_pairs: int | list[int], iteration: int) -> int:
    if isinstance(crossover_pairs, list):
        return crossover_pairs[iteration] if iteration < len(crossover_pairs) else crossover_pairs[-1]
    return crossover_pairs


def load_se_config(config_path: Path) -> SEConfig:
    """Load SE configuration from YAML file."""
    config_data = yaml.safe_load(config_path.read_text())

    stages_data = config_data.get("stages", {})
    stages = SEStageConfig(
        original_runs=stages_data.get("original_runs", 3),
        original_mode=stages_data.get("original_mode", "repeat"),
        evolution_iterations=stages_data.get("evolution_iterations", 1),
        evolution_order=stages_data.get("evolution_order", ["alternative", "crossover"]),
        alternative_enabled=stages_data.get("alternative_enabled", True),
        crossover_enabled=stages_data.get("crossover_enabled", True),
        crossover_pairs=stages_data.get("crossover_pairs", 4),
        crossover_random=stages_data.get("crossover_random", False),
        crossover_topk=stages_data.get("crossover_topk", 8),
        crossover_weighted=stages_data.get("crossover_weighted", False),
        crossover_llm_rerank=stages_data.get("crossover_llm_rerank", False),
        crossover_llm_topm=stages_data.get("crossover_llm_topm", 8),
        crossover_selection_mode=stages_data.get("crossover_selection_mode", "rule"),
        crossover_eval_method=stages_data.get("crossover_eval_method", "direct"),
        crossover_eval_conda_env=stages_data.get("crossover_eval_conda_env"),
        crossover_eval_timeout=stages_data.get("crossover_eval_timeout", 300),
        summary_enabled=stages_data.get("summary_enabled", True),
        summary_runs=stages_data.get("summary_runs", 1),
        summary_trajectories=stages_data.get("summary_trajectories", -1),
        summary_random_select=stages_data.get("summary_random_select", False),
        evolve_modes=stages_data.get("evolve_modes", "both"),
        strategy_injection=stages_data.get("strategy_injection", "system"),
    )

    instances_data = config_data.get("instances", {})
    return SEConfig(
        base_config=config_data.get("base_config", ""),
        model_name=config_data.get("model", {}).get("model_name", ""),
        model_class=config_data.get("model", {}).get("model_class"),
        model_kwargs=config_data.get("model", {}).get("model_kwargs", {}),
        instances_path=instances_data.get("path", ""),
        subset=instances_data.get("subset", "lite"),
        split=instances_data.get("split", "dev"),
        filter_spec=instances_data.get("filter_spec", ""),
        slice_spec=instances_data.get("slice_spec", ""),
        shuffle=instances_data.get("shuffle", False),
        instance_list=instances_data.get("instance_list", ""),
        output_dir=config_data.get("output_dir", ""),
        num_workers=config_data.get("num_workers", 1),
        trajectory_mode=config_data.get("trajectory_mode", "summary"),
        stages=stages,
    )

