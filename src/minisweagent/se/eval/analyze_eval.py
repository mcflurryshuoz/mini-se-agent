#!/usr/bin/env python3
"""Analyze evaluation results comparing original vs self-evolve runs."""
import json
from pathlib import Path
import typer

app = typer.Typer()

# Mapping: self-evolve eval -> original eval
EVAL_MAPPING = {
    4: 1,
    5: 2,
    6: 3,
}


def load_report(base_path: Path, eval_num: int) -> dict:
    report_path = base_path / "logs" / "run_evaluation" / f"se_eval_{eval_num}" / "report.json"
    return json.loads(report_path.read_text())


def get_available_evals(base_path: Path) -> list[int]:
    """Find all available evaluation numbers."""
    eval_dir = base_path / "logs" / "run_evaluation"
    return sorted(
        int(d.name.split("_")[-1])
        for d in eval_dir.iterdir()
        if d.is_dir() and d.name.startswith("se_eval_")
    )


def aggregate_results(base_path: Path, eval_nums: list[int]) -> tuple[set, set]:
    """Aggregate resolved/unresolved IDs across multiple evals.
    
    Returns: (ever_resolved, never_resolved)
    - ever_resolved: IDs that were resolved in at least one eval
    - never_resolved: IDs that were never resolved in any eval
    """
    ever_resolved = set()
    all_ids = set()
    
    for num in eval_nums:
        try:
            report = load_report(base_path, num)
            ever_resolved.update(report["ids_resolved"])
            all_ids.update(report["ids_resolved"])
            all_ids.update(report["ids_unresolved"])
        except FileNotFoundError:
            continue
    
    return ever_resolved, all_ids - ever_resolved


def analyze_aggregated(base_path: Path, original_nums: list[int], evolve_nums: list[int]) -> dict:
    """Compare aggregated original vs self-evolve results."""
    orig_resolved, orig_never = aggregate_results(base_path, original_nums)
    evolve_resolved, evolve_never = aggregate_results(base_path, evolve_nums)
    
    all_ids = orig_resolved | orig_never | evolve_resolved | evolve_never
    
    return {
        "both_resolved": sorted(orig_resolved & evolve_resolved),
        "both_never": sorted(orig_never & evolve_never),
        "improved": sorted(orig_never & evolve_resolved),
        "regressed": sorted(orig_resolved & evolve_never),
        "only_in_original": sorted((orig_resolved | orig_never) - (evolve_resolved | evolve_never)),
        "only_in_evolve": sorted((evolve_resolved | evolve_never) - (orig_resolved | orig_never)),
        "orig_resolved": orig_resolved,
        "evolve_resolved": evolve_resolved,
    }


def analyze_pair(base_path: Path, original_num: int, evolve_num: int) -> dict:
    """Compare original vs self-evolve results."""
    original = load_report(base_path, original_num)
    evolve = load_report(base_path, evolve_num)
    
    orig_resolved = set(original["ids_resolved"])
    orig_unresolved = set(original["ids_unresolved"])
    evolve_resolved = set(evolve["ids_resolved"])
    evolve_unresolved = set(evolve["ids_unresolved"])
    
    return {
        "both_correct": sorted(orig_resolved & evolve_resolved),
        "both_wrong": sorted(orig_unresolved & evolve_unresolved),
        "improved": sorted(orig_unresolved & evolve_resolved),
        "regressed": sorted(orig_resolved & evolve_unresolved),
        "only_in_original": sorted((orig_resolved | orig_unresolved) - (evolve_resolved | evolve_unresolved)),
        "only_in_evolve": sorted((evolve_resolved | evolve_unresolved) - (orig_resolved | orig_unresolved)),
    }


def print_list(title: str, items: list):
    print(f"\n{title} ({len(items)}):")
    for id_ in items:
        print(f"  - {id_}")


def print_aggregated_analysis(result: dict, original_nums: list[int], evolve_nums: list[int]):
    print(f"\n{'='*70}")
    print(f"AGGREGATED ANALYSIS: Original (evals {original_nums}) vs Self-Evolve (evals {evolve_nums})")
    print(f"{'='*70}")
    
    print(f"\nOriginal: {len(result['orig_resolved'])} ever resolved")
    print(f"Self-Evolve: {len(result['evolve_resolved'])} ever resolved")
    
    print_list("✅ Both Ever Resolved (原始和evolve都至少做对过一次)", result['both_resolved'])
    print_list("❌ Both Never Resolved (原始和evolve都从没做对过)", result['both_never'])
    print_list("📈 Improved (原始从没对过, evolve至少对过一次)", result['improved'])
    print_list("📉 Regressed (原始至少对过一次, evolve从没对过)", result['regressed'])
    
    if result['only_in_original']:
        print_list("⚠️ Only in Original dataset", result['only_in_original'])
    if result['only_in_evolve']:
        print_list("⚠️ Only in Self-Evolve dataset", result['only_in_evolve'])


def print_pair_analysis(pair_name: str, result: dict):
    print(f"\n{'='*60}")
    print(f"Analysis: {pair_name}")
    print(f"{'='*60}")
    
    print_list("✅ Both Correct", result['both_correct'])
    print_list("❌ Both Wrong", result['both_wrong'])
    print_list("📈 Improved (wrong → correct)", result['improved'])
    print_list("📉 Regressed (correct → wrong)", result['regressed'])
    
    if result['only_in_original']:
        print_list("⚠️ Only in Original", result['only_in_original'])
    if result['only_in_evolve']:
        print_list("⚠️ Only in Self-Evolve", result['only_in_evolve'])


def print_pair_summary(all_results: dict):
    print(f"\n{'='*60}")
    print("PAIR COMPARISON SUMMARY")
    print(f"{'='*60}")
    
    print("\n| Pair | Both Correct | Both Wrong | Improved | Regressed |")
    print("|------|--------------|------------|----------|-----------|")
    for pair_name, result in all_results.items():
        print(f"| {pair_name} | {len(result['both_correct'])} | {len(result['both_wrong'])} | {len(result['improved'])} | {len(result['regressed'])} |")


def print_eval_stats(base_path: Path, available_evals: list[int]):
    print(f"\n{'='*60}")
    print("ALL EVALUATION STATS")
    print(f"{'='*60}")
    print("\n| Eval | Type | Resolved | Unresolved | Total |")
    print("|------|------|----------|------------|-------|")
    for i in available_evals:
        try:
            report = load_report(base_path, i)
            eval_type = "original" if i <= 3 else "self-evolve"
            print(f"| {i} | {eval_type} | {report['resolved']} | {report['unresolved']} | {report['total']} |")
        except FileNotFoundError:
            pass


@app.command()
def analyze(
    base_path: str = typer.Argument(..., help="Path to evaluation folder (e.g., se_full_20251211_133246)"),
    original_end: int = typer.Option(3, help="Last eval number for original group (1 to this)"),
):
    """Analyze original vs self-evolve evaluation results."""
    base = Path(base_path)
    available = get_available_evals(base)
    
    original_nums = [n for n in available if n <= original_end]
    evolve_nums = [n for n in available if n > original_end]
    
    print(f"Found {len(available)} evaluations: {available}")
    print(f"Original: {original_nums}")
    print(f"Self-Evolve: {evolve_nums}")
    
    # 1. Aggregated analysis (main focus)
    agg_result = analyze_aggregated(base, original_nums, evolve_nums)
    print_aggregated_analysis(agg_result, original_nums, evolve_nums)
    
    # 2. Pair-wise analysis
    pair_results = {}
    for evolve_num, original_num in EVAL_MAPPING.items():
        if original_num in original_nums and evolve_num in evolve_nums:
            pair_name = f"eval_{original_num} vs eval_{evolve_num}"
            pair_results[pair_name] = analyze_pair(base, original_num, evolve_num)
            print_pair_analysis(pair_name, pair_results[pair_name])
    
    if pair_results:
        print_pair_summary(pair_results)
    
    # 3. Individual eval stats
    print_eval_stats(base, available)


if __name__ == "__main__":
    app()

