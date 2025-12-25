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
import random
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
from minisweagent.se.config import crossover_n_pairs, load_se_config
from minisweagent.se.templates import STRATEGY_REMINDER, STRATEGY_TRANSITIONS
from minisweagent.se.utils.instance_pool import InstancePoolManager
from minisweagent.se.utils.trajectory_abstractor import TrajectoryAbstractor
from minisweagent.se.utils.trajectory_scoring import (
    TrajectoryScoringConfig,
    select_topk_by_score,
    weighted_sample_without_replacement,
)
from minisweagent.se.utils.trajectory_eval_selection import (
    select_topk_by_eval,
    select_topk_by_direct_eval,
)
from minisweagent.se.utils.trajectory_rerank import llm_rerank_trajectories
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


def _get_test_command(instance: dict) -> str:
    """Get test command for an instance."""
    from minisweagent.se.patch_eval.test_commands import get_test_command
    return get_test_command(
        repo=instance.get("repo", ""),
        version=instance.get("version", ""),
        instance_id=instance.get("instance_id", ""),
    )


def _get_test_directives(instance: dict) -> list[str]:
    """Get test directives from instance's test_patch."""
    from minisweagent.se.patch_eval.evaluator import get_test_directives_from_patch
    test_patch = instance.get("test_patch", "")
    return get_test_directives_from_patch(test_patch, instance.get("repo", ""))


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
    
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(max_workers, 10)) as executor: # max_workers=1 for debugging min(max_workers, 10)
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


def run_alternative_stage(
    instance: dict,
    instance_id: str,
    iteration: int,
    iteration_traj_ids: list[int],
    all_traj_ids: list[int],
    instance_dir: Path,
    base_config: dict,
    pool: InstancePoolManager,
    abstractor: TrajectoryAbstractor,
    operator_model,
    stages: SEStageConfig,
    trajectory_mode: str,
    strategy_injection: str,
    progress_manager: RunBatchProgressManager,
    workspace_dir: Path,
) -> list[int]:
    """Run alternative strategy stage. Returns new trajectory IDs."""
    if not stages.alternative_enabled or not iteration_traj_ids:
        return []
    
    logger.info(f"{instance_id}: Iteration {iteration + 1} - Alternative Strategy")
    progress_manager.update_instance_status(instance_id, f"Iteration {iteration + 1}: Alternative")
    
    # Generate alternative strategies for each trajectory from previous iteration
    alt_strategy_ids = []
    evolve_modes = stages.evolve_modes
    operator = create_operator("alternative_strategy", {}, operator_model, 
                               pool_path=pool.traj_pool_path, evolve_modes=evolve_modes)
    
    for traj_id in iteration_traj_ids:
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
                        phase=f"alternative_iter{iteration + 1}",
                        operator=f"alternative_strategy{mode_suffix}",
                        source_traj_ids=[traj_id],
                        content=r["strategy_content"],
                    )
                    alt_strategy_ids.append({"strategy_id": strategy_id, "parent_id": traj_id, "evolve_mode": r.get("evolve_mode", "")})
    
    # Run agents with alternative strategies
    if alt_strategy_ids:
        alt_configs = [
            {
                "run_id": len(all_traj_ids) + i + 1,
                "strategy_id": s["strategy_id"],
                "parent_ids": [s["parent_id"]],
                "operator_name": f"alternative_strategy_iter{iteration + 1}_{s['evolve_mode']}",
                "evolve_mode": s["evolve_mode"],
            }
            for i, s in enumerate(alt_strategy_ids)
        ]
        alt_results = run_stage_parallel(
            instance, f"alternative_iter{iteration + 1}", alt_configs,
            instance_dir, base_config, pool, abstractor, trajectory_mode,
            strategy_injection, progress_manager, max_workers=len(alt_configs),
        )
        alt_traj_ids = [r["traj_id"] for r in alt_results if "traj_id" in r]
        return alt_traj_ids
    
    return []


def run_crossover_stage(
    instance: dict,
    instance_id: str,
    iteration: int,
    left_traj_ids: list[int],
    right_traj_ids: list[int] | None,
    all_traj_ids: list[int],
    instance_dir: Path,
    base_config: dict,
    pool: InstancePoolManager,
    abstractor: TrajectoryAbstractor,
    operator_model,
    stages: SEStageConfig,
    trajectory_mode: str,
    strategy_injection: str,
    progress_manager: RunBatchProgressManager,
    workspace_dir: Path,
    eval_dataset: str = "",
) -> list[int]:
    """Run crossover stage. Returns new trajectory IDs."""
    if not stages.crossover_enabled:
        return []
    
    logger.info(f"{instance_id}: Iteration {iteration + 1} - Crossover")
    progress_manager.update_instance_status(instance_id, f"Iteration {iteration + 1}: Crossover")
    
    n_pairs = crossover_n_pairs(stages.crossover_pairs, iteration)
    candidate_ids = left_traj_ids + (right_traj_ids or [])

    traj_files_by_id: dict[int, Path] = {}
    for tid in set(candidate_ids):
        traj = pool.get_trajectory(tid)
        if traj and traj.get("traj_file"):
            traj_files_by_id[tid] = Path(traj["traj_file"])

    topk = crossover_n_pairs(stages.crossover_topk, iteration)
    scoring_cfg = TrajectoryScoringConfig(topk=topk)
    
    # Select trajectories based on configured mode
    if stages.crossover_selection_mode == "eval":
        # Evaluation-based selection: use real SWE-bench/SWE-smith evaluation
        logger.info(f"{instance_id}: Using evaluation-based trajectory selection (method={stages.crossover_eval_method})")
        
        def fallback_scorer(files, ids, k):
            return select_topk_by_score(files, ids, topk=k, config=scoring_cfg)
        
        if stages.crossover_eval_method == "direct":
            # Direct evaluation using patch_eval module (faster)
            image_name = get_swebench_docker_image_name(instance)
            repo = instance.get("repo", "")
            fail_to_pass = instance.get("FAIL_TO_PASS", [])
            pass_to_pass = instance.get("PASS_TO_PASS", [])
            # SWE-bench stores these as JSON strings, need to parse
            if isinstance(fail_to_pass, str):
                fail_to_pass = json.loads(fail_to_pass)
            if isinstance(pass_to_pass, str):
                pass_to_pass = json.loads(pass_to_pass)
            # Build test command from instance
            test_command = _get_test_command(instance)
            
            # SWE-bench uses base_commit, SWE-smith uses instance_id as branch name
            checkout_commit = instance.get("base_commit") or instance_id
            
            # Extract test directives from test_patch
            test_directives = _get_test_directives(instance)
            
            top_ids, scores = select_topk_by_direct_eval(
                instance_id=instance_id,
                traj_files_by_id=traj_files_by_id,
                candidate_ids=candidate_ids,
                topk=topk,
                image_name=image_name,
                repo=repo,
                fail_to_pass=fail_to_pass if isinstance(fail_to_pass, list) else [],
                pass_to_pass=pass_to_pass if isinstance(pass_to_pass, list) else [],
                test_command=test_command,
                fallback_scorer=fallback_scorer,
                timeout=stages.crossover_eval_timeout,
                checkout_commit=checkout_commit,
                log_dir=instance_dir / "eval_logs",
                test_directives=test_directives,
            )
        else:
            # Subprocess evaluation (slower, requires conda env)
            top_ids, scores = select_topk_by_eval(
                instance_id=instance_id,
                traj_files_by_id=traj_files_by_id,
                candidate_ids=candidate_ids,
                topk=topk,
                dataset=eval_dataset,
                fallback_scorer=fallback_scorer,
                conda_env=stages.crossover_eval_conda_env,
                report_dir=instance_dir / "eval_logs",
            )
    else:
        # Rule-based selection (default)
        top_ids, scores = select_topk_by_score(traj_files_by_id, candidate_ids, topk=topk, config=scoring_cfg)
    
    if len(top_ids) < 2:
        top_ids = [tid for tid in dict.fromkeys(candidate_ids) if tid in traj_files_by_id]

    if stages.crossover_llm_rerank and operator_model and len(top_ids) > 1:
        topm = crossover_n_pairs(stages.crossover_llm_topm, iteration)
        problem = pool.get_problem()
        candidates = []
        for tid in top_ids:
            traj = pool.get_trajectory(tid) or {}
            candidates.append(
                {
                    "id": tid,
                    "rule_score": scores.get(tid, 0.0),
                    "abstracted_text": traj.get("abstracted_text", ""),
                }
            )
        reranked = llm_rerank_trajectories(model=operator_model, problem=problem, candidates=candidates, topm=topm)
        if reranked.ranked_ids:
            top_ids = [tid for tid in reranked.ranked_ids if tid in set(top_ids)]

    all_pairs = [(a, b) for i, a in enumerate(top_ids) for b in top_ids[i + 1 :]]
    if not all_pairs:
        return []

    if stages.crossover_weighted:
        weights = [max(scores.get(a, 0.0), 0.01) * max(scores.get(b, 0.0), 0.01) for a, b in all_pairs]
        pairs = weighted_sample_without_replacement(all_pairs, weights, n_pairs, rng=random)
    else:
        pairs = random.sample(all_pairs, min(n_pairs, len(all_pairs)))
    if not pairs:
        return []
    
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
                        phase=f"crossover_iter{iteration + 1}",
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
                "operator_name": f"crossover_iter{iteration + 1}_{s['evolve_mode']}",
                "evolve_mode": s["evolve_mode"],
            }
            for i, s in enumerate(cross_strategy_ids)
        ]
        cross_results = run_stage_parallel(
            instance, f"crossover_iter{iteration + 1}", cross_configs,
            instance_dir, base_config, pool, abstractor, trajectory_mode,
            strategy_injection, progress_manager, max_workers=len(cross_configs),
        )
        cross_traj_ids = [r["traj_id"] for r in cross_results if "traj_id" in r]
        return cross_traj_ids
    
    return []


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
        
        # ===== Stage 2 & 3: Evolution Iterations (Alternative + Crossover) =====
        iteration_traj_ids = original_traj_ids.copy()  # Start with original trajectories
        
        for iteration in range(stages.evolution_iterations):
            logger.info(f"{instance_id}: Evolution Iteration {iteration + 1}/{stages.evolution_iterations}")
            progress_manager.update_instance_status(instance_id, f"Iteration {iteration + 1}: Evolution")
            
            base_ids = iteration_traj_ids
            alt_ids: list[int] = []
            cross_ids: list[int] = []
            
            # Execute stages in configured order
            for stage_type in stages.evolution_order:
                if stage_type == "alternative":
                    # ===== Alternative Strategy =====
                    new_traj_ids = run_alternative_stage(
                        instance, instance_id, iteration, base_ids,
                        all_traj_ids, instance_dir, base_config, pool, abstractor,
                        operator_model, stages, trajectory_mode, strategy_injection,
                        progress_manager, workspace_dir
                    )
                    if new_traj_ids:
                        alt_ids = new_traj_ids
                    all_traj_ids.extend(new_traj_ids)
                
                elif stage_type == "crossover":
                    # ===== Crossover =====
                    # If we already produced alternative trajectories in this iteration,
                    # cross them with the base (previous-iteration) trajectories.
                    right_ids = alt_ids or None
                    left_ids = base_ids if right_ids is not None else (alt_ids or base_ids)
                    new_traj_ids = run_crossover_stage(
                        instance, instance_id, iteration, left_ids, right_ids, all_traj_ids,
                        instance_dir, base_config, pool, abstractor,
                        operator_model, stages, trajectory_mode, strategy_injection,
                        progress_manager, workspace_dir, eval_dataset=se_config.subset,
                    )
                    if new_traj_ids:
                        cross_ids = new_traj_ids
                    all_traj_ids.extend(new_traj_ids)
            
            # Update trajectory pool for next iteration
            # Next iteration should be based on the most recent crossover outputs if present,
            # otherwise fall back to alternative outputs, otherwise keep the base ids.
            iteration_traj_ids = cross_ids or alt_ids or base_ids
            
            # Stop if no new trajectories were generated
            if not iteration_traj_ids:
                logger.info(f"{instance_id}: No new trajectories in iteration {iteration + 1}, stopping evolution")
                break
        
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

    # Save original config file for reference
    original_config_content = config_file.read_text()
    (workspace_dir / "config.yaml").write_text(original_config_content)
    
    add_file_handler(workspace_dir / "se_run.log")
    logger.info(f"SE execution started - workspace: {workspace_dir}")
    logger.info(f"Config saved to: {workspace_dir / 'config.yaml'}")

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

    # Save runtime configuration info
    stages = se_config.stages
    evolve_modes_str = stages.evolve_modes if isinstance(stages.evolve_modes, str) else ", ".join(stages.evolve_modes)
    evolution_order_str = " → ".join(stages.evolution_order)
    
    runtime_info = {
        "run_metadata": {
            "timestamp": timestamp,
            "config_file": str(config_file.absolute()),
            "workspace_dir": str(workspace_dir.absolute()),
        },
        "instances": {
            "total_count": len(instances),
            "instance_ids": [inst["instance_id"] for inst in instances],
            "subset": se_config.subset,
            "split": se_config.split,
            "filter_spec": se_config.filter_spec,
            "slice_spec": se_config.slice_spec,
            "shuffle": se_config.shuffle,
            "instance_list": se_config.instance_list,
        },
        "execution": {
            "num_workers": se_config.num_workers,
            "trajectory_mode": se_config.trajectory_mode,
            "base_config": se_config.base_config,
        },
        "model": {
            "model_name": se_config.model_name,
            "model_class": se_config.model_class,
            "model_kwargs": se_config.model_kwargs,
        },
        "stages": {
            "original": {
                "runs": stages.original_runs,
                "mode": stages.original_mode,
            },
            "evolution": {
                "iterations": stages.evolution_iterations,
                "order": stages.evolution_order,
                "order_display": evolution_order_str,
            },
            "alternative": {
                "enabled": stages.alternative_enabled,
            },
            "crossover": {
                "enabled": stages.crossover_enabled,
                "pairs": stages.crossover_pairs,
                "random": stages.crossover_random,
                "selection_mode": stages.crossover_selection_mode,
            },
            "summary": {
                "enabled": stages.summary_enabled,
                "runs": stages.summary_runs,
                "trajectories": stages.summary_trajectories,
                "random_select": stages.summary_random_select,
            },
            "evolve_modes": stages.evolve_modes,
            "strategy_injection": stages.strategy_injection,
        },
    }
    
    # Save runtime info as YAML
    (workspace_dir / "run_info.yaml").write_text(yaml.dump(runtime_info, sort_keys=False, allow_unicode=True))
    logger.info(f"Runtime info saved to: {workspace_dir / 'run_info.yaml'}")

    # Print configuration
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
    print(f"  2-3. Evolution: {stages.evolution_iterations} iterations (order: {evolution_order_str})")
    print(f"      - Alternative: {'enabled' if stages.alternative_enabled else 'disabled'}")
    crossover_mode_str = f", selection={stages.crossover_selection_mode}" if stages.crossover_selection_mode == "eval" else ""
    print(f"      - Crossover: {'enabled' if stages.crossover_enabled else 'disabled'} ({stages.crossover_pairs} pairs{crossover_mode_str})")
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

