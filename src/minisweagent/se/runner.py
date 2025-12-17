#!/usr/bin/env python3
"""SE (Self-Evolve) multi-stage runner.

Implements the full SE pipeline:
1. Original: N parallel SWE-agent runs
2. Alternative: Generate alternative strategies, run N agents
3. Crossover: Generate crossover strategies from pairs, run M agents
4. Summary: Pool summary from all trajectories
"""

import concurrent.futures
import json
import traceback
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
)
from minisweagent.run.extra.utils.batch_progress import RunBatchProgressManager
from minisweagent.run.utils.save import save_traj
from minisweagent.utils.log import add_file_handler, logger

from minisweagent.se.config import SEConfig, SEStageConfig
from minisweagent.se.templates import STRATEGY_REMINDER, STRATEGY_TRANSITIONS
from minisweagent.se.utils.instance_pool import InstancePoolManager
from minisweagent.se.utils.trajectory_abstractor import TrajectoryAbstractor
from minisweagent.se.operators import create_operator

app = typer.Typer(rich_markup_mode="rich", add_completion=False)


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


def run_single_agent(
    instance: dict,
    run_id: int,
    output_dir: Path,
    config: dict,
    pool: InstancePoolManager,
    abstractor: TrajectoryAbstractor,
    trajectory_mode: str = "summary",
    strategy_id: int | None = None,
    strategy_injection: str = "system",
    strategy_evolve_mode: str = "both",
    phase: str = "original",
    parent_ids: list[int] | None = None,
    operator_name: str = "",
    progress_manager: RunBatchProgressManager | None = None,
) -> dict:
    """Run a single SWE-agent. Returns trajectory info."""
    instance_id = instance["instance_id"]
    traj_filename = f"{instance_id}_{run_id}.traj.json"
    traj_path = output_dir / traj_filename
    
    model = get_model(config=config.get("model", {}))
    task = instance["problem_statement"]
    
    agent = None
    exit_status, result = "Unknown", ""
    
    try:
        env = get_sb_environment(config, instance)
        agent_config = config.get("agent", {}).copy()
        
        # Apply strategy if provided
        if strategy_id:
            strategy = pool.get_strategy(strategy_id)
            if strategy:
                content = strategy["content"]
                mode_key = strategy_evolve_mode if strategy_evolve_mode in STRATEGY_TRANSITIONS else "both"
                transition_template = STRATEGY_TRANSITIONS[mode_key][strategy_injection]
                transition = transition_template.format(content=content)
                
                if strategy_injection == "user":
                    original = agent_config.get("instance_template", "")
                    agent_config["instance_template"] = original + transition
                else:  # system (default)
                    original = agent_config.get("system_template", "")
                    agent_config["system_template"] = original + transition
                    # Add reminder to user message
                    original_instance = agent_config.get("instance_template", "")
                    agent_config["instance_template"] = original_instance + STRATEGY_REMINDER
                pool.mark_strategy_used(strategy_id)
        
        if progress_manager:
            progress_manager.update_instance_status(instance_id, f"{phase}[{run_id}]: Running")
        
        agent = ProgressTrackingAgent(
            model, env,
            progress_manager=progress_manager,
            instance_id=instance_id,
            **agent_config,
        )
        exit_status, result = agent.run(task)
        
    except Exception as e:
        logger.error(f"Error in {instance_id}_{run_id}: {e}", exc_info=True)
        exit_status, result = type(e).__name__, str(e)
    finally:
        save_traj(
            agent,
            traj_path,
            exit_status=exit_status,
            result=result,
            instance_id=instance_id,
            print_fct=logger.info,
        )
    
    # Process trajectory using abstractor
    patch = ""
    summary = {}
    abstracted_text = ""
    
    if traj_path.exists():
        # Extract patch
        try:
            traj_data = json.loads(traj_path.read_text())
            patch = traj_data.get("info", {}).get("submission", "")
        except Exception:
            pass
        
        # Process trajectory according to mode
        problem = pool.get_problem()
        traj_result = abstractor.process_trajectory(traj_path, problem, mode=trajectory_mode)
        
        summary = traj_result.get("summary", {})
        abstracted_text = traj_result.get("abstracted_text", "")
    
    # Add to trajectory pool with full info
    traj_id = pool.add_trajectory(
        phase=phase,
        traj_file=str(traj_path),
        patch=patch or "",
        parent_ids=parent_ids or [],
        operator=operator_name,
        summary=summary,
        abstracted_text=abstracted_text,
    )
    
    if progress_manager:
        progress_manager.update_instance_status(instance_id, f"{phase}[{run_id}]: {exit_status}")
    
    return {"traj_id": traj_id, "exit_status": exit_status, "patch": patch}


def run_stage_parallel(
    instance: dict,
    stage_name: str,
    run_configs: list[dict],  # Each contains: run_id, strategy_id, parent_ids, operator_name, evolve_mode
    output_dir: Path,
    base_config: dict,
    pool: InstancePoolManager,
    abstractor: TrajectoryAbstractor,
    trajectory_mode: str = "summary",
    strategy_injection: str = "system",
    progress_manager: RunBatchProgressManager | None = None,
    max_workers: int = 4,
) -> list[dict]:
    """Run multiple agents in parallel for a stage."""
    results = []
    
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(max_workers, 5)) as executor: # max_workers=1 for debugging    
        futures = {}
        for rc in run_configs:
            future = executor.submit(
                run_single_agent,
                instance=instance,
                run_id=rc["run_id"],
                output_dir=output_dir,
                config=base_config.copy(),
                pool=pool,
                abstractor=abstractor,
                trajectory_mode=trajectory_mode,
                strategy_id=rc.get("strategy_id"),
                strategy_injection=strategy_injection,
                strategy_evolve_mode=rc.get("evolve_mode", "both"),
                phase=stage_name,
                parent_ids=rc.get("parent_ids", []),
                operator_name=rc.get("operator_name", ""),
                progress_manager=progress_manager,
            )
            futures[future] = rc["run_id"]
        
        for future in concurrent.futures.as_completed(futures):
            try:
                result = future.result()
                results.append(result)
            except Exception as e:
                run_id = futures[future]
                logger.error(f"Error in run {run_id}: {e}")
                results.append({"run_id": run_id, "error": str(e)})
    
    return results


def process_instance(
    instance: dict,
    se_config: SEConfig,
    base_config: dict,
    workspace_dir: Path,
    operator_model,
    progress_manager: RunBatchProgressManager,
) -> dict:
    """Process a single instance through all SE stages."""
    instance_id = instance["instance_id"]
    instance_dir = workspace_dir / instance_id
    instance_dir.mkdir(parents=True, exist_ok=True)
    
    # Initialize pool and abstractor
    pool = InstancePoolManager(instance_dir, model=operator_model)
    pool.initialize(instance.get("problem_statement", ""))
    
    # Create trajectory abstractor (uses operator model for summarization)
    abstractor = TrajectoryAbstractor(model=operator_model)
    trajectory_mode = se_config.trajectory_mode
    
    stages = se_config.stages
    strategy_injection = stages.strategy_injection
    all_traj_ids = []
    
    progress_manager.on_instance_start(instance_id)
    
    try:
        # ===== Stage 1: Original Runs =====
        if stages.original_mode == "planning":
            # Planning mode: generate N diverse strategies in one LLM call, then run with them
            logger.info(f"{instance_id}: Stage 1 - Planning ({stages.original_runs} runs)")
            progress_manager.update_instance_status(instance_id, f"Stage 1: Planning x{stages.original_runs}")
            
            # Generate all planning strategies in one call
            planning_strategy_ids = []
            evolve_modes = stages.evolve_modes
            operator = create_operator("planning", {}, operator_model,
                                       pool_path=pool.traj_pool_path, evolve_modes=evolve_modes)
            
            results = operator.process(str(workspace_dir), instance_id, stages.original_runs) if operator else None
            if results:
                results_list = results if isinstance(results, list) else [results]
                for r in results_list:
                    if "strategy_content" in r:
                        mode_suffix = f"_{r.get('evolve_mode', '')}"
                        strategy_id = pool.add_strategy(
                            phase="planning",
                            operator=f"planning{mode_suffix}",
                            source_traj_ids=[],
                            content=r["strategy_content"],
                        )
                        planning_strategy_ids.append({
                            "strategy_id": strategy_id,
                            "evolve_mode": r.get("evolve_mode", ""),
                        })
            
            # Run agents with planning strategies
            original_configs = [
                {
                    "run_id": i + 1,
                    "strategy_id": s["strategy_id"],
                    "parent_ids": [],
                    "operator_name": "planning_" + s["evolve_mode"],
                    "evolve_mode": s["evolve_mode"],
                }
                for i, s in enumerate(planning_strategy_ids)
            ]
        else:
            # Repeat mode: run N agents without strategy (original behavior)
            logger.info(f"{instance_id}: Stage 1 - Original ({stages.original_runs} runs)")
            progress_manager.update_instance_status(instance_id, f"Stage 1: Original x{stages.original_runs}")
            original_configs = [{"run_id": i+1} for i in range(stages.original_runs)]
        
        original_results = run_stage_parallel(
            instance, "original", original_configs,
            instance_dir, base_config, pool, abstractor, trajectory_mode,
            strategy_injection, progress_manager, max_workers=len(original_configs),
        )
        original_traj_ids = [r["traj_id"] for r in original_results if "traj_id" in r]
        all_traj_ids.extend(original_traj_ids)
        
        # ===== Stage 2: Alternative Strategy =====
        if stages.alternative_enabled and original_traj_ids:
            logger.info(f"{instance_id}: Stage 2 - Alternative Strategy")
            progress_manager.update_instance_status(instance_id, "Stage 2: Alternative")
            
            # Generate alternative strategies for each original trajectory
            alt_strategy_ids = []
            evolve_modes = stages.evolve_modes
            operator = create_operator("alternative_strategy", {}, operator_model, 
                                       pool_path=pool.traj_pool_path, evolve_modes=evolve_modes)
            
            for traj_id in original_traj_ids:
                traj = pool.get_trajectory(traj_id)
                if not traj:
                    continue
                
                # Run alternative operator (may return single dict or list)
                result = operator.process(str(workspace_dir), instance_id, traj_id) if operator else None
                if result:
                    # Handle single or multiple results
                    results_list = result if isinstance(result, list) else [result]
                    for r in results_list:
                        if "strategy_content" in r:
                            mode_suffix = f"_{r.get('evolve_mode', '')}" 
                            strategy_id = pool.add_strategy(
                                phase="alternative",
                                operator=f"alternative_strategy{mode_suffix}",
                                source_traj_ids=[traj_id],
                                content=r["strategy_content"],
                            )
                            alt_strategy_ids.append({"strategy_id": strategy_id, "parent_id": traj_id, "evolve_mode": r.get("evolve_mode", "")})
            
            # Run agents with alternative strategies
            if alt_strategy_ids:
                alt_configs = [
                    {
                        "run_id": stages.original_runs + i + 1,
                        "strategy_id": s["strategy_id"],
                        "parent_ids": [s["parent_id"]],
                        "operator_name": "alternative_strategy_" + s["evolve_mode"],
                        "evolve_mode": s["evolve_mode"],
                    }
                    for i, s in enumerate(alt_strategy_ids)
                ]
                alt_results = run_stage_parallel(
                    instance, "alternative", alt_configs,
                    instance_dir, base_config, pool, abstractor, trajectory_mode,
                    strategy_injection, progress_manager, max_workers=len(alt_configs),
                )
                alt_traj_ids = [r["traj_id"] for r in alt_results if "traj_id" in r]
                all_traj_ids.extend(alt_traj_ids)
        
        # ===== Stage 3: Crossover =====
        if stages.crossover_enabled and len(all_traj_ids) >= 2:
            logger.info(f"{instance_id}: Stage 3 - Crossover")
            progress_manager.update_instance_status(instance_id, "Stage 3: Crossover")
            
            # Get crossover pairs
            pairs = pool.get_crossover_pairs(stages.crossover_pairs, stages.crossover_random)
            
            # Generate crossover strategies
            cross_strategy_ids = []
            evolve_modes = stages.evolve_modes
            operator = create_operator("crossover", {}, operator_model, 
                                       pool_path=pool.traj_pool_path, evolve_modes=evolve_modes)
            
            for traj_id1, traj_id2 in pairs:
                result = operator.process(str(workspace_dir), instance_id, traj_id1, traj_id2) if operator else None
                if result:
                    # Handle single or multiple results
                    results_list = result if isinstance(result, list) else [result]
                    for r in results_list:
                        if "strategy_content" in r:
                            mode_suffix = f"_{r.get('evolve_mode', '')}" if len(results_list) > 1 else ""
                            strategy_id = pool.add_strategy(
                                phase="crossover",
                                operator=f"crossover{mode_suffix}",
                                source_traj_ids=[traj_id1, traj_id2],
                                content=r["strategy_content"],
                            )
                            cross_strategy_ids.append({
                                "strategy_id": strategy_id,
                                "parent_ids": [traj_id1, traj_id2],
                                "evolve_mode": r.get("evolve_mode", ""),
                            })
            
            # Run agents with crossover strategies
            if cross_strategy_ids:
                cross_configs = [
                    {
                        "run_id": len(all_traj_ids) + i + 1,
                        "strategy_id": s["strategy_id"],
                        "parent_ids": s["parent_ids"],
                        "operator_name": "crossover_" + s["evolve_mode"],
                        "evolve_mode": s["evolve_mode"],
                    }
                    for i, s in enumerate(cross_strategy_ids)
                ]
                cross_results = run_stage_parallel(
                    instance, "crossover", cross_configs,
                    instance_dir, base_config, pool, abstractor, trajectory_mode,
                    strategy_injection, progress_manager, max_workers=len(cross_configs),
                )
                cross_traj_ids = [r["traj_id"] for r in cross_results if "traj_id" in r]
                all_traj_ids.extend(cross_traj_ids)
        
        # ===== Stage 4: Pool Summary =====
        if stages.summary_enabled and all_traj_ids:
            logger.info(f"{instance_id}: Stage 4 - Pool Summary")
            progress_manager.update_instance_status(instance_id, "Stage 4: Summary")
            
            evolve_modes = stages.evolve_modes
            operator = create_operator("traj_pool_summary", {}, operator_model, 
                                       pool_path=pool.traj_pool_path, evolve_modes=evolve_modes)
            
            # Generate summary strategies
            summary_strategy_ids = []
            for run in range(stages.summary_runs):
                # Select trajectories for summary
                n_trajs = stages.summary_trajectories if stages.summary_trajectories > 0 else len(all_traj_ids)
                selected = pool.select_trajectories(n_trajs, stages.summary_random_select)
                selected_ids = [t["id"] for t in selected]
                
                result = operator.process(str(workspace_dir), instance_id, run + 1) if operator else None
                if result:
                    # Handle single or multiple results
                    results_list = result if isinstance(result, list) else [result]
                    for r in results_list:
                        if "strategy_content" in r:
                            mode_suffix = f"_{r.get('evolve_mode', '')}" if len(results_list) > 1 else ""
                            strategy_id = pool.add_strategy(
                                phase="summary",
                                operator=f"traj_pool_summary{mode_suffix}",
                                source_traj_ids=selected_ids,
                                content=r["strategy_content"],
                            )
                            summary_strategy_ids.append({
                                "strategy_id": strategy_id,
                                "parent_ids": selected_ids,
                                "evolve_mode": r.get("evolve_mode", ""),
                            })
            
            # Run agents with summary strategies
            if summary_strategy_ids:
                summary_configs = [
                    {
                        "run_id": len(all_traj_ids) + i + 1,
                        "strategy_id": s["strategy_id"],
                        "parent_ids": s["parent_ids"],
                        "operator_name": "traj_pool_summary_" + s["evolve_mode"],
                        "evolve_mode": s["evolve_mode"],
                    }
                    for i, s in enumerate(summary_strategy_ids)
                ]
                summary_results = run_stage_parallel(
                    instance, "summary", summary_configs,
                    instance_dir, base_config, pool, abstractor, trajectory_mode,
                    strategy_injection, progress_manager, max_workers=len(summary_configs),
                )
                summary_traj_ids = [r["traj_id"] for r in summary_results if "traj_id" in r]
                all_traj_ids.extend(summary_traj_ids)
        
        # Final stats
        stats = pool.get_stats()
        progress_manager.on_instance_end(instance_id, f"Done: {stats['total_trajectories']} trajs, {stats['total_strategies']} strategies")
        
        return {"instance_id": instance_id, "stats": stats, "traj_ids": all_traj_ids}
        
    except Exception as e:
        logger.error(f"Error processing {instance_id}: {e}", exc_info=True)
        progress_manager.on_uncaught_exception(instance_id, e)
        return {"instance_id": instance_id, "error": str(e)}


def load_se_config(config_path: Path) -> SEConfig:
    """Load SE configuration from YAML file."""
    config_data = yaml.safe_load(config_path.read_text())
    
    stages_data = config_data.get("stages", {})
    stages = SEStageConfig(
        original_runs=stages_data.get("original_runs", 3),
        original_mode=stages_data.get("original_mode", "repeat"),
        alternative_enabled=stages_data.get("alternative_enabled", True),
        crossover_enabled=stages_data.get("crossover_enabled", True),
        crossover_pairs=stages_data.get("crossover_pairs", 4),
        crossover_random=stages_data.get("crossover_random", False),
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


@app.command()
def main(
    config_file: Path = typer.Argument(..., help="Path to SE configuration YAML file"),
) -> None:
    """Run SE (Self-Evolve) multi-stage execution."""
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
    base_config = yaml.safe_load(base_config_path.read_text())

    # Create operator model (skip global stats)
    operator_model = get_model(config={
        "model_name": se_config.model_name,
        "model_class": se_config.model_class,
        "model_kwargs": se_config.model_kwargs,
        "skip_global_stats": True,
    }) if se_config.model_name else None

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

    # Print configuration
    stages = se_config.stages
    evolve_modes_str = stages.evolve_modes if isinstance(stages.evolve_modes, str) else ", ".join(stages.evolve_modes)
    print(f"\n{'='*60}")
    print(f"🚀 SE Configuration")
    print(f"{'='*60}")
    print(f"  Instances: {len(instances)}")
    print(f"  Output: {workspace_dir}")
    print(f"  Instance parallelism: {se_config.num_workers}")
    print(f"  Trajectory mode: {se_config.trajectory_mode}")
    print(f"  Evolve modes: {evolve_modes_str}")
    print(f"  Strategy injection: {stages.strategy_injection}")
    print(f"\n📋 Stage Configuration:")
    print(f"  1. Original runs: {stages.original_runs} (mode: {stages.original_mode})")
    print(f"  2. Alternative: {'enabled' if stages.alternative_enabled else 'disabled'}")
    print(f"  3. Crossover: {'enabled' if stages.crossover_enabled else 'disabled'} ({stages.crossover_pairs} pairs)")
    print(f"  4. Summary: {'enabled' if stages.summary_enabled else 'disabled'} ({stages.summary_runs} runs, {stages.summary_trajectories} trajs)")
    print(f"{'='*60}\n")

    # Process instances in parallel
    progress_manager = RunBatchProgressManager(len(instances), workspace_dir / "exit_statuses.yaml")
    results = []

    def process_futures(futures: dict):
        for future in concurrent.futures.as_completed(futures):
            try:
                result = future.result()
                results.append(result)
            except Exception as e:
                instance_id = futures[future]
                logger.error(f"Error in {instance_id}: {e}", exc_info=True)
                progress_manager.on_uncaught_exception(instance_id, e)

    with Live(progress_manager.render_group, refresh_per_second=4):
        with concurrent.futures.ThreadPoolExecutor(max_workers=se_config.num_workers) as executor:
            futures = {
                executor.submit(
                    process_instance,
                    inst, se_config, base_config, workspace_dir,
                    operator_model, progress_manager
                ): inst["instance_id"]
                for inst in instances
            }
            try:
                process_futures(futures)
            except KeyboardInterrupt:
                logger.info("Cancelling...")
                for future in futures:
                    if not future.running() and not future.done():
                        future.cancel()
                process_futures(futures)

    # Final summary
    print(f"\n{'='*60}")
    print(f"🎯 SE Execution Complete")
    print(f"{'='*60}")
    print(f"  Instances processed: {len(results)}")
    total_trajs = sum(len(r.get("traj_ids", [])) for r in results if "traj_ids" in r)
    print(f"  Total trajectories: {total_trajs}")
    print(f"  Output: {workspace_dir}")


if __name__ == "__main__":
    app()

