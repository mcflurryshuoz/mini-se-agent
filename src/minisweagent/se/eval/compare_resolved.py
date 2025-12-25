#!/usr/bin/env python3
"""Compare resolved_ids between two trajectory runs."""
import json
from collections import Counter
from pathlib import Path
import typer

app = typer.Typer()


def load_eval_reports(base_path: Path) -> dict[int, dict]:
    """Load all SE-Agent.se_eval_*.json files, return dict[eval_num -> report]."""
    reports = {}
    for f in sorted(base_path.glob("SE-Agent.se_eval_*.json")):
        eval_num = int(f.stem.split("_")[-1])
        reports[eval_num] = json.loads(f.read_text())
    return reports


def get_stats(reports: dict[int, dict]) -> tuple[Counter[str], int]:
    """Return (resolve_counter, total_resolved_trajectories)."""
    counter: Counter[str] = Counter()
    total = 0
    for report in reports.values():
        resolved_ids = report.get("resolved_ids", [])
        counter.update(resolved_ids)
        total += len(resolved_ids)
    return counter, total


@app.command()
def compare(
    path_a: str = typer.Argument(..., help="Path to first trajectory folder"),
    path_b: str = typer.Argument(..., help="Path to second trajectory folder"),
):
    """Compare resolved_ids between two trajectory runs."""
    base_a, base_b = Path(path_a), Path(path_b)
    reports_a, reports_b = load_eval_reports(base_a), load_eval_reports(base_b)

    if not reports_a or not reports_b:
        print("Error: Missing SE-Agent.se_eval_*.json files")
        raise typer.Exit(1)

    counter_a, total_a = get_stats(reports_a)
    counter_b, total_b = get_stats(reports_b)
    
    ids_a, ids_b = set(counter_a.keys()), set(counter_b.keys())
    
    name_a, name_b = base_a.name, base_b.name

    print(f"{'='*70}")
    print(f"COMPARISON: {name_a} vs {name_b}")
    print(f"{'='*70}\n")

    # Summary
    print(f"{'Metric':<30} {'A':>15} {'B':>15}")
    print(f"{'-'*60}")
    print(f"{'Total evals':<30} {len(reports_a):>15} {len(reports_b):>15}")
    print(f"{'Total resolved trajectories':<30} {total_a:>15} {total_b:>15}")
    print(f"{'Unique resolved IDs':<30} {len(ids_a):>15} {len(ids_b):>15}")
    print(f"{'Avg resolved per eval':<30} {total_a/len(reports_a):>15.2f} {total_b/len(reports_b):>15.2f}")
    print()

    # Both resolved
    both = ids_a & ids_b
    only_a = ids_a - ids_b
    only_b = ids_b - ids_a

    print(f"{'='*70}")
    print(f"BOTH RESOLVED ({len(both)})")
    print(f"{'='*70}")
    for id_ in sorted(both):
        print(f"  {counter_a[id_]:2d}x vs {counter_b[id_]:2d}x  {id_}")

    if only_a:
        print(f"\n{'='*70}")
        print(f"ONLY IN A ({len(only_a)}): {name_a}")
        print(f"{'='*70}")
        for id_ in sorted(only_a):
            print(f"  {counter_a[id_]:2d}x  {id_}")

    if only_b:
        print(f"\n{'='*70}")
        print(f"ONLY IN B ({len(only_b)}): {name_b}")
        print(f"{'='*70}")
        for id_ in sorted(only_b):
            print(f"  {counter_b[id_]:2d}x  {id_}")

    # Combined stats
    all_ids = ids_a | ids_b
    print(f"\n{'='*70}")
    print(f"ALL IDS BY TOTAL SUCCESS COUNT ({len(all_ids)})")
    print(f"{'='*70}")
    combined = [(id_, counter_a.get(id_, 0), counter_b.get(id_, 0)) for id_ in all_ids]
    combined.sort(key=lambda x: -(x[1] + x[2]))
    for id_, cnt_a, cnt_b in combined:
        total = cnt_a + cnt_b
        print(f"  {total:2d}x ({cnt_a:2d}+{cnt_b:2d})  {id_}")


if __name__ == "__main__":
    app()
