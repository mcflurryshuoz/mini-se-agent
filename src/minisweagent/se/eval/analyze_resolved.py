#!/usr/bin/env python3
"""Analyze `resolved_ids` from evaluation JSON files.

Supports files like:
- `SE-Agent.se_eval_1.json`
- `anything.eval_12.json`

Typical usage:
    python -m minisweagent.se.eval.analyze_resolved analyze /path/to/run --k 3 --filter-ids-file ids_30.txt
"""

import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import typer

app = typer.Typer()

_EVAL_FILE_RE = re.compile(r"(?:^|[._])(?:se_)?eval_(\d+)$")


@dataclass(frozen=True, slots=True)
class EvalResolved:
    eval_num: int
    path: Path
    resolved_ids: list[str]


def _read_id_filter(path: Path) -> set[str]:
    return {line.strip() for line in path.read_text().splitlines() if line.strip() and not line.strip().startswith("#")}


def _discover_eval_files(base_path: Path) -> list[tuple[int, Path]]:
    """Discover eval json files in `base_path` and return (eval_num, path) sorted by eval_num.

    Matches any `*.json` file whose stem ends with `.se_eval_<n>` or `.eval_<n>` or `_eval_<n>`.
    """
    candidates: dict[int, list[Path]] = defaultdict(list)
    for p in base_path.glob("*.json"):
        m = _EVAL_FILE_RE.search(p.stem)
        if not m:
            continue
        candidates[int(m.group(1))].append(p)

    out: list[tuple[int, Path]] = []
    for eval_num in sorted(candidates):
        paths = sorted(candidates[eval_num])
        out.append((eval_num, paths[0]))
    return out


def _load_eval_resolved(path: Path) -> list[str]:
    data = json.loads(path.read_text())
    resolved = data.get("resolved_ids", [])
    if not isinstance(resolved, list):
        raise TypeError(f"Expected 'resolved_ids' to be a list in {path}")
    return [str(x) for x in resolved]


def load_eval_resolved(base_path: Path, filter_ids: set[str] | None = None) -> list[EvalResolved]:
    """Load all eval files in `base_path`, optionally filtering resolved ids by `filter_ids`."""
    out: list[EvalResolved] = []
    for eval_num, path in _discover_eval_files(base_path):
        resolved_ids = _load_eval_resolved(path)
        if filter_ids is not None:
            resolved_ids = [x for x in resolved_ids if x in filter_ids]
        out.append(EvalResolved(eval_num=eval_num, path=path, resolved_ids=resolved_ids))
    return out


def _format_ids(ids: list[str]) -> str:
    if not ids:
        return "[]"
    return "\n".join(f"  - {x}" for x in sorted(set(ids)))


@app.command()
def analyze(
    base_path: Path = typer.Argument(..., help="Directory containing eval json files (e.g. SE-Agent.se_eval_*.json)"),
    k: int | None = typer.Option(None, help="Aggregate stats over the last K eval files (by eval index)"),
    filter_ids_file: Path | None = typer.Option(
        None, help="Optional file with allowed instance IDs (one per line). Only these IDs are considered."
    ),
):
    """Analyze resolved_ids from eval json files in a directory."""
    if not base_path.exists():
        raise typer.BadParameter(f"Directory does not exist: {base_path}")

    filter_ids = _read_id_filter(filter_ids_file) if filter_ids_file else None
    evals = load_eval_resolved(base_path, filter_ids=filter_ids)
    if not evals:
        print(f"No eval json files found in {base_path}")
        raise typer.Exit(1)

    if filter_ids_file:
        print(f"Filter IDs file: {filter_ids_file} ({len(filter_ids or set())} ids)")
    print(f"Directory: {base_path}")
    print(f"Found {len(evals)} eval files\n")

    resolve_counter: Counter[str] = Counter()
    total_hits = 0
    for item in evals:
        resolve_counter.update(item.resolved_ids)
        total_hits += len(item.resolved_ids)
        print(f"=== Eval {item.eval_num}: {len(item.resolved_ids)} resolved ({item.path.name}) ===")
        print(_format_ids(item.resolved_ids))
        print()

    print("=" * 70)
    print("SUMMARY (all eval files)")
    print("=" * 70)
    print(f"Total eval files: {len(evals)}")
    print(f"Total resolved hits (with duplicates across evals): {total_hits}")
    print(f"Unique resolved IDs: {len(resolve_counter)}")
    print(f"Average resolved per eval: {total_hits / len(evals):.2f}")
    print()

    if k is not None:
        if k <= 0:
            raise typer.BadParameter("--k must be >= 1")
        k = min(k, len(evals))
        last = evals[-k:]
        last_total_hits = sum(len(x.resolved_ids) for x in last)
        last_unique = sorted({y for x in last for y in x.resolved_ids})
        print("=" * 70)
        print(f"LAST {k} EVAL FILES (by eval index)")
        print("=" * 70)
        print(f"Eval indices: {[x.eval_num for x in last]}")
        print(f"Total resolved hits (with duplicates): {last_total_hits}")
        print(f"Unique resolved IDs: {len(last_unique)}")
        print("IDs:")
        print(_format_ids(last_unique))
        print()

    print("=" * 70)
    print("RESOLVED IDS BY SUCCESS COUNT (descending)")
    print("=" * 70)
    for id_, count in resolve_counter.most_common():
        print(f"  {count:2d}x  {id_}")


if __name__ == "__main__":
    app()

