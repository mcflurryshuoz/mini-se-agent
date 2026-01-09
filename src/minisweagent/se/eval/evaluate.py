#!/usr/bin/env python3
"""
Evaluation script for SE agent outputs.

This script:
1. Scans trajectory folders for .traj.json files
2. Extracts predictions (patches) from trajectories
3. Generates a preds.json file in SWE-bench format
4. Runs SWE-bench evaluation

Usage:
    python -m minisweagent.se.evaluate <trajectory_dir> [OPTIONS]
    
Examples:
    # Generate single preds.json with best trajectory per instance
    python -m minisweagent.se.evaluate /path/to/trajectories --skip-eval
    
    # Generate multiple preds files (preds_1.json, preds_2.json, ...) by trajectory index
    python -m minisweagent.se.evaluate /path/to/trajectories --by-index --skip-eval
"""

import json
import re
import subprocess
from pathlib import Path

import typer

app = typer.Typer()


def extract_traj_index(filename: str) -> int:
    """Extract trajectory index from filename like 'instance_id_3.traj.json' -> 3."""
    match = re.search(r"_(\d+)\.traj\.json$", filename)
    return int(match.group(1)) if match else 0


def group_trajectories_by_instance(trajectory_dir: Path) -> dict[str, list[tuple[Path, dict, int]]]:
    """Group trajectory files by instance_id with their index.
    
    Returns:
        Dict mapping instance_id to list of (traj_file, traj_data, traj_index)
    """
    traj_files = list(trajectory_dir.rglob("*.traj.json"))
    print(f"Found {len(traj_files)} trajectory files")
    
    instance_trajs: dict[str, list[tuple[Path, dict, int]]] = {}
    
    for traj_file in traj_files:
        try:
            traj_data = json.loads(traj_file.read_text())
            instance_id = traj_data.get("instance_id") or traj_data.get("info", {}).get("instance_id")
            
            if not instance_id:
                print(f"  Warning: No instance_id in {traj_file.name}")
                continue
            
            traj_index = extract_traj_index(traj_file.name)
            
            if instance_id not in instance_trajs:
                instance_trajs[instance_id] = []
            instance_trajs[instance_id].append((traj_file, traj_data, traj_index))
            
        except Exception as e:
            print(f"  Error processing {traj_file.name}: {e}")
    
    # Sort each instance's trajectories by index
    for instance_id in instance_trajs:
        instance_trajs[instance_id].sort(key=lambda x: x[2])
    
    return instance_trajs


def generate_preds_by_index(
    trajectory_dir: Path,
    model_name: str = "SE-Agent"
) -> dict[int, dict]:
    """Generate multiple prediction dicts grouped by trajectory index.
    
    For example, if instance A has 5 trajectories and B has 3:
    - index 1: {A: traj1, B: traj1}
    - index 2: {A: traj2, B: traj2}
    - index 3: {A: traj3, B: traj3}
    - index 4: {A: traj4}
    - index 5: {A: traj5}
    
    Returns:
        Dict mapping traj_index to predictions dict
    """
    instance_trajs = group_trajectories_by_instance(trajectory_dir)
    print(f"\nFound {len(instance_trajs)} unique instances")
    
    # Find max trajectory count
    max_trajs = max(len(trajs) for trajs in instance_trajs.values()) if instance_trajs else 0
    print(f"Max trajectories per instance: {max_trajs}")
    
    # Build predictions by index
    preds_by_index: dict[int, dict] = {}
    
    for idx in range(max_trajs):
        preds_by_index[idx + 1] = {}  # 1-indexed
        
        for instance_id, trajs in instance_trajs.items():
            if idx < len(trajs):
                traj_file, traj_data, traj_index = trajs[idx]
                patch = traj_data.get("info", {}).get("submission", "")
                
                preds_by_index[idx + 1][instance_id] = {
                    "model_name_or_path": model_name,
                    "instance_id": instance_id,
                    "model_patch": patch,
                }
    
    # Print summary
    for idx, preds in preds_by_index.items():
        non_empty = sum(1 for p in preds.values() if p["model_patch"])
        print(f"  preds_{idx}.json: {len(preds)} instances ({non_empty} non-empty patches)")
    
    return preds_by_index


def extract_predictions_from_trajectories(trajectory_dir: Path, model_name: str = "SE-Agent") -> dict:
    """Extract predictions from all trajectory files in the directory.
    
    Args:
        trajectory_dir: Directory containing trajectory folders/files
        model_name: Model name to use in predictions
        
    Returns:
        Dictionary mapping instance_id to prediction dict
    """
    predictions = {}
    
    # Find all .traj.json files recursively
    traj_files = list(trajectory_dir.rglob("*.traj.json"))
    
    print(f"Found {len(traj_files)} trajectory files")
    
    for traj_file in traj_files:
        try:
            traj_data = json.loads(traj_file.read_text())
            
            # Extract instance_id - first try from root level, then from info
            instance_id = traj_data.get("instance_id")
            if not instance_id:
                instance_id = traj_data.get("info", {}).get("instance_id")
            
            if not instance_id:
                print(f"  Warning: No instance_id found in {traj_file.name}")
                continue
            
            # Extract patch from info.submission
            patch = traj_data.get("info", {}).get("submission", "")
            
            # Only add if we have a valid instance_id
            # If same instance has multiple trajectories, use the one with a non-empty patch
            if instance_id not in predictions or (patch and not predictions[instance_id]["model_patch"]):
                predictions[instance_id] = {
                    "model_name_or_path": model_name,
                    "instance_id": instance_id,
                    "model_patch": patch,
                }
                
            print(f"  Extracted: {instance_id} (patch: {len(patch)} chars)")
            
        except json.JSONDecodeError as e:
            print(f"  Error parsing {traj_file.name}: {e}")
        except Exception as e:
            print(f"  Error processing {traj_file.name}: {e}")
    
    return predictions


def find_best_trajectory_per_instance(trajectory_dir: Path, model_name: str = "SE-Agent") -> dict:
    """Find the best trajectory for each instance (prioritize non-empty patches).
    
    For SE runs with multiple trajectories per instance, select the best one.
    Priority: non-empty patch > exit_status == "Submitted" > latest trajectory
    
    Args:
        trajectory_dir: Directory containing trajectory folders/files
        model_name: Model name to use in predictions
        
    Returns:
        Dictionary mapping instance_id to prediction dict
    """
    predictions = {}
    instance_trajs = {}  # instance_id -> list of (traj_file, traj_data)
    
    # Find all .traj.json files recursively
    traj_files = list(trajectory_dir.rglob("*.traj.json"))
    
    print(f"Found {len(traj_files)} trajectory files")
    
    # Group trajectories by instance
    for traj_file in traj_files:
        try:
            traj_data = json.loads(traj_file.read_text())
            
            # Extract instance_id
            instance_id = traj_data.get("instance_id")
            if not instance_id:
                instance_id = traj_data.get("info", {}).get("instance_id")
            
            if not instance_id:
                print(f"  Warning: No instance_id found in {traj_file.name}")
                continue
            
            if instance_id not in instance_trajs:
                instance_trajs[instance_id] = []
            instance_trajs[instance_id].append((traj_file, traj_data))
            
        except Exception as e:
            print(f"  Error processing {traj_file.name}: {e}")
    
    print(f"\nFound {len(instance_trajs)} unique instances")
    
    # Select best trajectory per instance
    for instance_id, trajs in instance_trajs.items():
        best_traj = None
        best_patch = ""
        
        for traj_file, traj_data in trajs:
            patch = traj_data.get("info", {}).get("submission", "")
            exit_status = traj_data.get("info", {}).get("exit_status", "")
            
            # Prefer trajectories with non-empty patches
            if patch and not best_patch:
                best_traj = traj_file
                best_patch = patch
            # If no patch yet, prefer "Submitted" exit status
            elif not best_patch and exit_status == "Submitted" and best_traj is None:
                best_traj = traj_file
                best_patch = patch
            # Otherwise keep first one
            elif best_traj is None:
                best_traj = traj_file
                best_patch = patch
        
        predictions[instance_id] = {
            "model_name_or_path": model_name,
            "instance_id": instance_id,
            "model_patch": best_patch,
        }
        
        print(f"  {instance_id}: selected from {len(trajs)} trajectories (patch: {len(best_patch)} chars)")
    
    return predictions


def is_swesmith_dataset(dataset: str) -> bool:
    """Check if dataset is SWE-smith (requires different evaluation harness)."""
    return "smith" in dataset.lower() or "swesmith" in dataset.lower()


DEFAULT_SWESMITH_ENV = "swesmith"
DEFAULT_SWEBENCH_ENV = "swebench"


def run_swesmith_eval(
    preds_path: Path,
    trajectory_dir: Path,
    max_workers: int,
    run_id: str,
    conda_env: str | None = None,
) -> int:
    """Run SWE-smith evaluation on a predictions file.
    
    Uses: python -m swesmith.harness.eval --predictions_path <path> --run_id <id> --workers <n>
    """
    env = conda_env or DEFAULT_SWESMITH_ENV
    eval_cmd = [
        "conda", "run", "-n", env,
        "python", "-m", "swesmith.harness.eval",
        "--predictions_path", str(preds_path),
        "--run_id", run_id,
        "--workers", str(max_workers),
    ]
    
    print(f"\nRunning: {' '.join(eval_cmd)}")
    print("-" * 60)
    
    result = subprocess.run(eval_cmd, cwd=trajectory_dir, check=False)
    
    # After evaluation completes, copy report to root directory
    if result.returncode == 0:
        report_path = trajectory_dir / "logs" / "run_evaluation" / run_id / "report.json"
        if report_path.exists():
            try:
                report = json.loads(report_path.read_text())
                output_path = trajectory_dir / f"SE-Agent.{run_id}.json"
                output_path.write_text(json.dumps(report, indent=2))
                print(f"\n{'=' * 60}")
                print(f"Generated report: {output_path.name}")
                print(f"  Total: {report['total']}")
                print(f"  Resolved: {report['resolved']}")
                print(f"  Unresolved: {report['unresolved']}")
            except Exception as e:
                print(f"\nWarning: Failed to copy report: {e}")
    
    return result.returncode


def run_swebench_eval(
    preds_path: Path,
    trajectory_dir: Path,
    dataset: str,
    split: str,
    max_workers: int,
    run_id: str,
    conda_env: str | None = None,
) -> int:
    """Run SWE-bench evaluation on a predictions file."""
    env = conda_env or DEFAULT_SWEBENCH_ENV
    eval_cmd = [
        "conda", "run", "-n", env,
        "python", "-m", "swebench.harness.run_evaluation",
        "--dataset_name", dataset,
        "--split", split,
        "--predictions_path", str(preds_path),
        "--max_workers", str(max_workers),
        "--run_id", run_id,
    ]
    
    print(f"\nRunning: {' '.join(eval_cmd)}")
    print("-" * 60)
    
    result = subprocess.run(eval_cmd, cwd=trajectory_dir, check=False)
    return result.returncode


def run_eval(
    preds_path: Path,
    trajectory_dir: Path,
    dataset: str,
    split: str,
    max_workers: int,
    run_id: str,
    conda_env: str | None = None,
) -> int:
    """Run evaluation using appropriate harness (swesmith or swebench).
    
    Automatically selects the correct conda environment if not specified:
    - swesmith dataset -> swesmith env
    - swebench dataset -> swebench env
    """
    if is_swesmith_dataset(dataset):
        return run_swesmith_eval(preds_path, trajectory_dir, max_workers, run_id, conda_env)
    else:
        return run_swebench_eval(preds_path, trajectory_dir, dataset, split, max_workers, run_id, conda_env)


@app.command()
def main(
    trajectory_dir: Path = typer.Argument(
        Path("."),
        help="Directory containing trajectory files (default: current directory)"
    ),
    output_file: Path = typer.Option(
        None,
        "--output", "-o",
        help="Output preds.json file path (default: trajectory_dir/preds.json)"
    ),
    model_name: str = typer.Option(
        "SE-Agent",
        "--model-name", "-m",
        help="Model name to use in predictions"
    ),
    max_workers: int = typer.Option(
        8,
        "--max-workers", "-w",
        help="Number of workers for SWE-bench evaluation"
    ),
    run_id: str = typer.Option(
        "se_eval",
        "--run-id",
        help="Run ID for SWE-bench evaluation"
    ),
    dataset: str = typer.Option(
        "swesmith",
        "--dataset", "-d",
        help="Dataset name for SWE-bench evaluation"
    ),
    split: str = typer.Option(
        "train",
        "--split", "-s",
        help="Dataset split (default: train)"
    ),
    skip_eval: bool = typer.Option(
        False,
        "--skip-eval",
        help="Skip running SWE-bench evaluation (only generate preds.json)"
    ),
    best_only: bool = typer.Option(
        True,
        "--best-only/--all",
        help="Select best trajectory per instance (default) or include all"
    ),
    by_index: bool = typer.Option(
        False,
        "--by-index",
        help="Generate multiple preds files grouped by trajectory index (preds_1.json, preds_2.json, ...)"
    ),
    conda_env: str = typer.Option(
        None,
        "--conda-env",
        help="Conda environment (default: 'swesmith' for SWE-smith, 'swebench' for others)"
    ),
):
    """Evaluate SE agent outputs using SWE-bench harness."""
    
    trajectory_dir = trajectory_dir.resolve()
    
    if not trajectory_dir.exists():
        print(f"Error: Trajectory directory does not exist: {trajectory_dir}")
        raise typer.Exit(1)
    
    print(f"Scanning trajectory directory: {trajectory_dir}")
    print("=" * 60)
    
    # Mode: Generate multiple preds files by trajectory index
    if by_index:
        preds_by_index = generate_preds_by_index(trajectory_dir, model_name)
        
        if not preds_by_index:
            print("Error: No predictions found!")
            raise typer.Exit(1)
        
        print(f"\n{'=' * 60}")
        print(f"Writing {len(preds_by_index)} prediction files...")
        
        output_files = []
        for idx, preds in preds_by_index.items():
            out_path = trajectory_dir / f"preds_{idx}.json"
            out_path.write_text(json.dumps(preds, indent=2))
            output_files.append(out_path)
            print(f"  Wrote: {out_path.name} ({len(preds)} instances)")
        
        if skip_eval:
            print("\nSkipping SWE-bench evaluation (--skip-eval)")
            return
        
        # Run evaluation for each preds file
        print(f"\n{'=' * 60}")
        harness_type = "SWE-smith" if is_swesmith_dataset(dataset) else "SWE-bench"
        print(f"Running {harness_type} evaluation for each preds file...")
        
        for idx, out_path in enumerate(output_files, 1):
            print(f"\n[{idx}/{len(output_files)}] Evaluating {out_path.name}...")
            run_eval(
                out_path, trajectory_dir, dataset, split,
                max_workers, f"{run_id}_{idx}", conda_env
            )
        
        print(f"\nResults should be in: {trajectory_dir}/logs/")
        return
    
    # Mode: Single preds.json (best or all)
    if best_only:
        predictions = find_best_trajectory_per_instance(trajectory_dir, model_name)
    else:
        predictions = extract_predictions_from_trajectories(trajectory_dir, model_name)
    
    if not predictions:
        print("Error: No predictions found!")
        raise typer.Exit(1)
    
    # Write preds.json
    if output_file is None:
        output_file = trajectory_dir / "preds.json"
    
    output_file.write_text(json.dumps(predictions, indent=2))
    print(f"\n{'=' * 60}")
    print(f"Wrote {len(predictions)} predictions to: {output_file}")
    
    # Count non-empty patches
    non_empty = sum(1 for p in predictions.values() if p["model_patch"])
    print(f"  Non-empty patches: {non_empty}/{len(predictions)}")
    
    if skip_eval:
        print("\nSkipping SWE-bench evaluation (--skip-eval)")
        return
    
    # Run evaluation
    harness_type = "SWE-smith" if is_swesmith_dataset(dataset) else "SWE-bench"
    print(f"\n{'=' * 60}")
    print(f"Running {harness_type} evaluation...")
    print(f"  Dataset: {dataset}")
    if not is_swesmith_dataset(dataset):
        print(f"  Split: {split}")
    print(f"  Max workers: {max_workers}")
    print(f"  Run ID: {run_id}")
    print("=" * 60)
    
    try:
        returncode = run_eval(
            output_file, trajectory_dir, dataset, split,
            max_workers, run_id, conda_env
        )
        
        if returncode != 0:
            print(f"\nWarning: Evaluation returned non-zero exit code: {returncode}")
        else:
            print("\nEvaluation completed successfully!")
            
        print(f"\nResults should be in: {trajectory_dir}/logs/")
            
    except FileNotFoundError:
        env_name = conda_env or (DEFAULT_SWESMITH_ENV if is_swesmith_dataset(dataset) else DEFAULT_SWEBENCH_ENV)
        print(f"\nError: Could not find conda or evaluation harness. Make sure:")
        print(f"  1. Conda is installed and in PATH")
        print(f"  2. The '{env_name}' environment has the evaluation harness installed")
        raise typer.Exit(1)


if __name__ == "__main__":
    app()



