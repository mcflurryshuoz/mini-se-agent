#!/usr/bin/env python3
"""Self-Evolve (SE) multi-iteration runner for mini-SWE-agent.

Each instance runs through all iterations serially, with operators generating
insights between iterations. Instances are processed in parallel.
"""

import concurrent.futures
import json
import threading
import time
import traceback
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import typer
import yaml
from datasets import load_dataset
from jinja2 import StrictUndefined, Template
from rich.live import Live

from minisweagent.config import builtin_config_dir, get_config_path
from minisweagent.environments import get_environment
from minisweagent.models import get_model
from minisweagent.run.extra.swebench import (
    DATASET_MAPPING,
    ProgressTrackingAgent,
    filter_instances,
    get_swebench_docker_image_name,
    update_preds_file,
    remove_from_preds_file,
)
from minisweagent.run.extra.utils.batch_progress import RunBatchProgressManager
from minisweagent.run.utils.save import save_traj
from minisweagent.utils.log import add_file_handler, logger

from minisweagent.se.operators import create_operator, list_operators
from minisweagent.se.utils.traj_pool_manager import TrajPoolManager
from minisweagent.se.utils.trajectory_processor import TrajectoryProcessor

app = typer.Typer(rich_markup_mode="rich", add_completion=False)

_OUTPUT_FILE_LOCK = threading.Lock()


@dataclass
class SEConfig:
    """Configuration for SE multi-iteration execution."""
    base_config: str = ""
    model_name: str = ""
    model_class: str | None = None
    model_kwargs: dict = field(default_factory=dict)
    instances_path: str = ""
    subset: str = "lite"
    split: str = "dev"
    output_dir: str = ""
    num_workers: int = 1
    iterations: list[dict] = field(default_factory=list)
    # Instance filtering
    filter_spec: str = ""
    slice_spec: str = ""
    shuffle: bool = False
    instance_list: str = ""


def get_sb_environment(config: dict, instance: dict):
    """Get SWEBench environment for an instance."""
    env_config = config.setdefault("environment", {})
    env_config["environment_class"] = env_config.get("environment_class", "docker")
    image_name = get_swebench_docker_image_name(instance)
    if env_config["environment_class"] == "docker":
        env_config["image"] = image_name
    elif env_config["environment_class"] == "singularity":
        env_config["image"] = "docker://" + image_name
    env = get_environment(env_config)
    if startup_command := config.get("run", {}).get("env_startup_command"):
        startup_command = Template(startup_command, undefined=StrictUndefined).render(**instance)
        out = env.execute(startup_command)
        if out["returncode"] != 0:
            raise RuntimeError(f"Startup command error: {out}")
    return env


def run_single_iteration(
    instance: dict,
    iteration_dir: Path,
    config: dict,
    progress_manager: RunBatchProgressManager,
    traj_pool: "TrajPoolManager | None" = None,
) -> tuple[str, str]:
    """Run a single iteration for one instance. Returns (exit_status, result)."""
    instance_id = instance["instance_id"]
    instance_dir = iteration_dir / instance_id
    instance_dir.mkdir(parents=True, exist_ok=True)
    
    model = get_model(config=config.get("model", {}))
    task = instance["problem_statement"]

    agent = None
    extra_info = None
    exit_status, result = "Unknown", ""

    try:
        env = get_sb_environment(config, instance)
        agent_config = config.get("agent", {}).copy()
        
        # Apply strategies from traj_pool (from previous iterations' operators)
        if traj_pool:
            strategy_suffix = traj_pool.build_system_suffix(instance_id)
            if strategy_suffix:
                original = agent_config.get("system_template", "")
                agent_config["system_template"] = original + strategy_suffix
                traj_pool.mark_strategies_used(instance_id)
                logger.info(f"Applied {len(traj_pool.get_unused_strategies(instance_id))} strategies for {instance_id}")

        agent = ProgressTrackingAgent(
            model, env,
            progress_manager=progress_manager,
            instance_id=instance_id,
            **agent_config,
        )
        exit_status, result = agent.run(task)
    except Exception as e:
        logger.error(f"Error processing {instance_id}: {e}", exc_info=True)
        exit_status, result = type(e).__name__, str(e)
        extra_info = {"traceback": traceback.format_exc()}
    finally:
        save_traj(
            agent,
            instance_dir / f"{instance_id}.traj.json",
            exit_status=exit_status,
            result=result,
            extra_info=extra_info,
            instance_id=instance_id,
            print_fct=logger.info,
        )
        update_preds_file(iteration_dir / "preds.json", instance_id, model.config.model_name, result)

    return exit_status, result


def process_instance_all_iterations(
    instance: dict,
    se_config: SEConfig,
    base_agent_config: dict,
    workspace_dir: Path,
    traj_pool: TrajPoolManager,
    operator_model,
    progress_manager: RunBatchProgressManager,
) -> None:
    """Process one instance through all iterations serially."""
    instance_id = instance["instance_id"]
    processor = TrajectoryProcessor()
    
    progress_manager.on_instance_start(instance_id)
    
    for i, iteration_config in enumerate(se_config.iterations, 1):
        iteration_dir = workspace_dir / f"iteration_{i}"
        iteration_dir.mkdir(parents=True, exist_ok=True)
        
        # Build config for this iteration
        config = base_agent_config.copy()
        if not config.get("model", {}).get("model_name"):
            config.setdefault("model", {})
            if se_config.model_name:
                config["model"]["model_name"] = se_config.model_name
            if se_config.model_class:
                config["model"]["model_class"] = se_config.model_class
            if se_config.model_kwargs:
                config["model"]["model_kwargs"] = se_config.model_kwargs

        # Run operator if specified (uses results from previous iterations)
        operator_name = iteration_config.get("operator")
        if operator_name and i > 1:  # Operators only make sense after first iteration
            progress_manager.update_instance_status(instance_id, f"Iter {i}: Running {operator_name}")
            operator = create_operator(operator_name, {"model": se_config.model_name}, operator_model, pool_path=traj_pool.pool_path)
            if operator:
                operator_result = operator.process(str(workspace_dir), instance_id, i)
                if operator_result and "strategy_content" in operator_result:
                    # Store strategy to traj_pool for use in this iteration
                    traj_pool.add_strategy(
                        instance_id, i,
                        operator_result.get("operator_name", operator_name),
                        operator_result["strategy_content"],
                    )
                    logger.info(f"{instance_id}: Operator {operator_name} generated strategy")

        # Run iteration (strategies from traj_pool will be applied)
        progress_manager.update_instance_status(instance_id, f"Iter {i}: Running agent")
        exit_status, result = run_single_iteration(instance, iteration_dir, config, progress_manager, traj_pool)
        
        # Process trajectory and update pool
        instance_dir = iteration_dir / instance_id
        traj_files = list(instance_dir.glob("*.traj.json"))
        if traj_files:
            traj_file = traj_files[0]
            
            # Generate .tra file
            tra_file = instance_dir / f"{instance_id}.tra"
            processor.create_tra_from_traj(traj_file, tra_file)
            
            # Extract patch and problem directly from .traj.json
            patch_content, problem = processor.extract_from_traj(traj_file)
            
            # Update trajectory pool
            if tra_file.exists():
                traj_pool.add_iteration_summary(
                    instance_name=instance_id,
                    iteration=i,
                    trajectory_content=tra_file.read_text(),
                    patch_content=patch_content or "FAILED_NO_PATCH",
                    problem_description=problem,
                )
        
        progress_manager.update_instance_status(instance_id, f"Iter {i}: {exit_status}")
    
    progress_manager.on_instance_end(instance_id, f"Completed {len(se_config.iterations)} iterations")


def load_se_config(config_path: Path) -> SEConfig:
    """Load SE configuration from YAML file."""
    config_data = yaml.safe_load(config_path.read_text())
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
        iterations=config_data.get("strategy", {}).get("iterations", []),
    )


@app.command()
def main(
    config_file: Path = typer.Argument(..., help="Path to SE configuration YAML file"),
) -> None:
    """Run Self-Evolve (SE) multi-iteration execution.

    Each instance goes through all iterations serially (iter1 → operator → iter2 → ...),
    while different instances are processed in parallel.
    """
    if not config_file.exists():
        raise typer.BadParameter(f"Config file not found: {config_file}")

    se_config = load_se_config(config_file)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    workspace_dir = Path(se_config.output_dir.replace("{timestamp}", timestamp))
    workspace_dir.mkdir(parents=True, exist_ok=True)

    add_file_handler(workspace_dir / "se_run.log")
    logger.info(f"SE execution started - workspace: {workspace_dir}")

    # Load base agent configuration
    base_config_path = get_config_path(se_config.base_config) if se_config.base_config else builtin_config_dir / "extra" / "swebench.yaml"
    base_agent_config = yaml.safe_load(base_config_path.read_text())

    # Create model for operators and trajectory summarization (skip global stats to avoid cost limit conflicts)
    operator_model = get_model(config={
        "model_name": se_config.model_name,
        "model_class": se_config.model_class,
        "model_kwargs": se_config.model_kwargs,
        "skip_global_stats": True,
    }) if se_config.model_name else None

    # Initialize trajectory pool with model for summarization
    traj_pool = TrajPoolManager(workspace_dir / "traj.pool", model=operator_model)
    traj_pool.initialize_pool()

    # Load instances
    if se_config.instances_path and Path(se_config.instances_path).exists():
        instances = json.loads(Path(se_config.instances_path).read_text())
        if isinstance(instances, dict):
            instances = list(instances.values())
    else:
        dataset_path = DATASET_MAPPING.get(se_config.subset, se_config.subset)
        logger.info(f"Loading dataset {dataset_path}, split {se_config.split}")
        instances = list(load_dataset(dataset_path, split=se_config.split, cache_dir="/data/harry/mini-swe-agent/datasets"))

    # Filter instances
    instances = filter_instances(
        instances,
        filter_spec=se_config.filter_spec,
        slice_spec=se_config.slice_spec,
        shuffle=se_config.shuffle,
        instance_list=Path(se_config.instance_list) if se_config.instance_list else None,
    )

    logger.info(f"Loaded {len(instances)} instances")

    # Print configuration summary
    print(f"\n📊 SE Configuration:")
    print(f"  Base config: {base_config_path}")
    print(f"  Model: {base_agent_config.get('model', {}).get('model_name') or se_config.model_name}")
    print(f"  Instances: {len(instances)}")
    print(f"  Output: {workspace_dir}")
    print(f"  Iterations per instance: {len(se_config.iterations)}")
    print(f"  Parallel workers: {se_config.num_workers}")
    print(f"  Trajectory pool: {workspace_dir / 'traj.pool'}")
    
    # Show iteration plan
    print(f"\n📋 Iteration plan (per instance):")
    for i, it in enumerate(se_config.iterations, 1):
        op = it.get("operator") or "none"
        print(f"  {i}. operator={op}")

    # Process all instances in parallel, each instance runs all iterations serially
    progress_manager = RunBatchProgressManager(len(instances), workspace_dir / f"exit_statuses_{time.time()}.yaml")

    def process_futures(futures: dict):
        for future in concurrent.futures.as_completed(futures):
            try:
                future.result()
            except concurrent.futures.CancelledError:
                pass
            except Exception as e:
                instance_id = futures[future]
                logger.error(f"Error in future for {instance_id}: {e}", exc_info=True)
                progress_manager.on_uncaught_exception(instance_id, e)

    print(f"\n{'='*60}")
    print(f"🚀 Starting SE execution: {len(instances)} instances × {len(se_config.iterations)} iterations")
    print(f"{'='*60}\n")

    with Live(progress_manager.render_group, refresh_per_second=4):
        with concurrent.futures.ThreadPoolExecutor(max_workers=se_config.num_workers) as executor:
            futures = {
                executor.submit(
                    process_instance_all_iterations,
                    inst, se_config, base_agent_config, workspace_dir,
                    traj_pool, operator_model, progress_manager
                ): inst["instance_id"]
                for inst in instances
            }
            try:
                process_futures(futures)
            except KeyboardInterrupt:
                logger.info("Cancelling pending jobs...")
                for future in futures:
                    if not future.running() and not future.done():
                        future.cancel()
                process_futures(futures)

    # Final summary
    final_stats = traj_pool.get_pool_stats()
    print(f"\n{'='*60}")
    print(f"🎯 SE Execution Complete")
    print(f"{'='*60}")
    print(f"  Instances processed: {final_stats['total_instances']}")
    print(f"  Total iteration runs: {final_stats['total_iterations']}")
    print(f"  Output: {workspace_dir}")
    print(f"  Trajectory pool: {workspace_dir / 'traj.pool'}")


if __name__ == "__main__":
    app()
