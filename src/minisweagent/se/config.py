"""SE framework configuration."""

from dataclasses import dataclass, field
from typing import Literal


@dataclass
class SEStageConfig:
    """Configuration for SE execution stages."""
    # Stage 1: Original runs
    original_runs: int = 3
    original_mode: Literal["repeat", "planning"] = "repeat"  # repeat: N runs without strategy; planning: generate N strategies first
    
    # Stage 2: Alternative strategy
    alternative_enabled: bool = True
    
    # Stage 3: Crossover
    crossover_enabled: bool = True
    crossover_pairs: int = 4  # Number of crossover pairs to generate
    crossover_random: bool = False  # If True, random pairs; if False, (original, alternative) pairs
    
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

