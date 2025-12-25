"""Analyze trajectory diversity and strategy injection for mini-SWE-agent runs.

This script is intended for folders like:
- /data/harry/mini-se-agent/trajectories/se_full_verified_YYYYMMDD_HHMMSS
- /data/harry/mini-se-agent/trajectories/se_repeat_only_YYYYMMDD_HHMMSS

It summarizes, per instance, across k runs (typically 12):
- command diversity (Jaccard distance over observed bash blocks)
- patch diversity (Jaccard distance over modified files in the final diff)
- number of unique patches (by a lightweight fingerprint)
- whether `<follow_strategy>` was injected

Run:
  python -m minisweagent.se.eval.analyze_trajectories diversity \\
    --full-dir /abs/path/to/se_full_verified... \\
    --repeat-dir /abs/path/to/se_repeat_only... \\
    --out /abs/path/to/out.json
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Any

import typer

app = typer.Typer(add_completion=False)


_FOLLOW_STRATEGY_RE = re.compile(r"<follow_strategy>\n?(.*?)\n?</follow_strategy>", re.DOTALL)
_BASH_BLOCK_RE = re.compile(r"```bash\s*\n(.*?)\n```", re.DOTALL)
_TRAJ_K_RE = re.compile(r"_(\d+)\.traj\.json$")
_PATH_TOKEN_RE = re.compile(r"^[A-Za-z0-9_./<>\-]+$")


@dataclass(frozen=True)
class TrajSummary:
    k: int
    n_cmds: int
    cmd_set: set[str]
    cmd_type_seq: list[str]
    accessed_paths: set[str]
    diff_files: set[str]
    diff_fp: str | None
    diff_stats: dict[str, int]
    strategy_present: bool
    strategy_label: str | None
    exit_status: str | None


def _iter_instance_dirs(root: Path) -> list[Path]:
    return sorted([p for p in root.iterdir() if p.is_dir() and "__" in p.name])


def _traj_k(path: Path) -> int:
    m = _TRAJ_K_RE.search(path.name)
    if not m:
        raise ValueError(f"Cannot parse k from trajectory filename: {path.name}")
    return int(m.group(1))


def _extract_follow_strategy(system_content: str) -> str | None:
    m = _FOLLOW_STRATEGY_RE.search(system_content)
    return m.group(1).strip() if m else None


def _strategy_label(text: str | None) -> str | None:
    if not text:
        return None
    return text.strip().splitlines()[0].strip()[:120]


def _extract_bash_commands(text: str) -> list[str]:
    return [b.strip() for b in _BASH_BLOCK_RE.findall(text) if b.strip()]


def _normalize_cmd(cmd: str) -> str:
    cmd = re.sub(r"\s+", " ", cmd.strip())
    return cmd.replace("/testbed", "<TESTBED>").replace("/data/harry/mini-se-agent", "<WS>")


def _cmd_type(cmd: str) -> str:
    c = _normalize_cmd(cmd)
    first = c.split("&&")[0].split("|")[0].strip()
    return first.split(" ", 1)[0] if first else ""


def _diff_modified_files(diff_text: str) -> set[str]:
    files: set[str] = set()
    for line in diff_text.splitlines():
        if line.startswith("diff --git "):
            parts = line.split(" ")
            if len(parts) >= 4:
                b = parts[3]
                files.add(b[2:] if b.startswith("b/") else b)
    return files


def _diff_stats(diff_text: str) -> dict[str, int]:
    # Lightweight, order-invariant semantic features of the final patch.
    if not diff_text.strip():
        return {
            "files": 0,
            "hunks": 0,
            "added_lines": 0,
            "removed_lines": 0,
            "new_files": 0,
            "adds_def": 0,
            "adds_class": 0,
            "adds_import": 0,
            "adds_docstring": 0,
        }

    files = 0
    hunks = 0
    added = 0
    removed = 0
    new_files = 0
    adds_def = 0
    adds_class = 0
    adds_import = 0
    adds_docstring = 0

    for ln in diff_text.splitlines():
        if ln.startswith("diff --git "):
            files += 1
            continue
        if ln.startswith("@@ "):
            hunks += 1
            continue
        if ln.startswith("new file mode "):
            new_files += 1
            continue
        if ln.startswith("+") and not ln.startswith("+++ "):
            added += 1
            s = ln[1:].lstrip()
            if s.startswith("def "):
                adds_def += 1
            elif s.startswith("class "):
                adds_class += 1
            elif s.startswith("import ") or s.startswith("from "):
                adds_import += 1
            elif '"""' in s:
                adds_docstring += 1
            continue
        if ln.startswith("-") and not ln.startswith("--- "):
            removed += 1

    return {
        "files": files,
        "hunks": hunks,
        "added_lines": added,
        "removed_lines": removed,
        "new_files": new_files,
        "adds_def": adds_def,
        "adds_class": adds_class,
        "adds_import": adds_import,
        "adds_docstring": adds_docstring,
    }


def _diff_fingerprint(diff_text: str) -> str | None:
    if not diff_text.strip():
        return None
    keep: list[str] = []
    for ln in diff_text.splitlines():
        if ln.startswith("index "):
            continue
        if ln.startswith("--- ") or ln.startswith("+++ "):
            keep.append(ln.split("\t")[0])
            continue
        keep.append(ln)
    data = "\n".join(keep).encode("utf-8", "ignore")
    return hashlib.sha256(data).hexdigest()[:16]


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def _mean(xs: list[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def _extract_paths_from_cmd(cmd: str) -> set[str]:
    # Heuristic: extract path-like tokens from commands (relative or under <TESTBED>/).
    # This is intentionally conservative to avoid pulling in patterns/flags.
    out: set[str] = set()
    for raw in re.split(r"\s+", cmd):
        tok = raw.strip().strip(",;:()[]{}")
        tok = tok.strip("\"'`")
        if not tok or tok.startswith("-"):
            continue
        if "=" in tok and not tok.startswith(("http://", "https://")):
            # e.g. --dir=/path
            _, rhs = tok.split("=", 1)
            tok = rhs.strip("\"'`")
        if not tok:
            continue
        if not _PATH_TOKEN_RE.match(tok):
            continue
        if tok in {"&&", "||", "|"}:
            continue
        # Require at least one slash or a known file extension
        if "/" not in tok and not re.search(r"\.[A-Za-z0-9]{1,4}$", tok):
            continue
        # Skip common placeholders and non-path pseudo tokens
        if tok in {"<TESTBED>", "<WS>"}:
            continue
        out.add(tok)
    return out


def _feature_distance(a: dict[str, int], b: dict[str, int]) -> float:
    # Normalized L1 distance over aligned keys.
    keys = sorted(set(a) | set(b))
    num = 0.0
    den = 0.0
    for k in keys:
        av = float(a.get(k, 0))
        bv = float(b.get(k, 0))
        num += abs(av - bv)
        den += max(av, bv, 1.0)
    return num / den if den else 0.0


def _entropy(counts: dict[str, int]) -> float:
    total = sum(counts.values())
    if total <= 0:
        return 0.0
    import math

    h = 0.0
    for c in counts.values():
        if c <= 0:
            continue
        p = c / total
        h -= p * math.log(p)
    return h


def _norm_entropy(counts: dict[str, int], *, max_categories: int | None = None) -> float:
    # Normalize entropy to [0, 1] by dividing by log(K).
    # If max_categories is provided, normalize by log(max_categories) instead.
    import math

    if not counts:
        return 0.0
    k = max_categories if max_categories is not None else sum(1 for c in counts.values() if c > 0)
    if k <= 1:
        return 0.0
    return _entropy(counts) / math.log(k)


def _edit_distance(a: list[str], b: list[str]) -> int:
    # Levenshtein distance over token sequences.
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, av in enumerate(a, start=1):
        cur = [i]
        for j, bv in enumerate(b, start=1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (av != bv)))
        prev = cur
    return prev[-1]


def _norm_edit_distance(a: list[str], b: list[str]) -> float:
    denom = max(len(a), len(b), 1)
    return _edit_distance(a, b) / denom


def _bigrams(xs: list[str]) -> set[tuple[str, str]]:
    return set(zip(xs, xs[1:]))


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def _summarize_instance(inst_dir: Path) -> dict[str, Any] | None:
    trajs = sorted(inst_dir.glob(f"{inst_dir.name}_*.traj.json"), key=_traj_k)
    if not trajs:
        return None

    per: list[TrajSummary] = []
    for tp in trajs:
        j = _read_json(tp)
        system0 = next((m for m in j.get("messages", []) if m.get("role") == "system"), None)
        follow = _extract_follow_strategy(system0.get("content", "")) if system0 else None

        cmds: list[str] = []
        cmd_type_seq: list[str] = []
        accessed_paths: set[str] = set()
        for m in j.get("messages", []):
            if m.get("role") != "assistant":
                continue
            for c in _extract_bash_commands(m.get("content", "")):
                nc = _normalize_cmd(c)
                cmds.append(nc)
                cmd_type_seq.append(_cmd_type(nc))
                accessed_paths |= _extract_paths_from_cmd(nc)

        diff = j.get("info", {}).get("submission", "") or ""
        d_stats = _diff_stats(diff)
        per.append(
            TrajSummary(
                k=_traj_k(tp),
                n_cmds=len(cmds),
                cmd_set=set(cmds),
                cmd_type_seq=cmd_type_seq,
                accessed_paths=accessed_paths,
                diff_files=_diff_modified_files(diff),
                diff_fp=_diff_fingerprint(diff),
                diff_stats=d_stats,
                strategy_present=follow is not None,
                strategy_label=_strategy_label(follow),
                exit_status=j.get("info", {}).get("exit_status"),
            )
        )

    cmd_sims = [_jaccard(a.cmd_set, b.cmd_set) for a, b in combinations(per, 2)]
    cmd_seq_dists = [_norm_edit_distance(a.cmd_type_seq, b.cmd_type_seq) for a, b in combinations(per, 2)]
    cmd_bigram_sims = [_jaccard(_bigrams(a.cmd_type_seq), _bigrams(b.cmd_type_seq)) for a, b in combinations(per, 2)]
    access_sims = [_jaccard(a.accessed_paths, b.accessed_paths) for a, b in combinations(per, 2)]
    file_sims = [_jaccard(a.diff_files, b.diff_files) for a, b in combinations(per, 2)]
    patch_feat_dists = [_feature_distance(a.diff_stats, b.diff_stats) for a, b in combinations(per, 2)]

    exit_counts: dict[str, int] = {}
    for t in per:
        k = t.exit_status or "unknown"
        exit_counts[k] = exit_counts.get(k, 0) + 1

    # Entropy-based diversity (order-invariant, distributional)
    cmd_type_counts: dict[str, int] = {}
    for t in per:
        for ct in t.cmd_type_seq:
            if not ct:
                continue
            cmd_type_counts[ct] = cmd_type_counts.get(ct, 0) + 1

    accessed_path_counts: dict[str, int] = {}
    for t in per:
        for p in t.accessed_paths:
            accessed_path_counts[p] = accessed_path_counts.get(p, 0) + 1

    modified_file_counts: dict[str, int] = {}
    for t in per:
        for f in t.diff_files:
            modified_file_counts[f] = modified_file_counts.get(f, 0) + 1

    patch_fp_counts: dict[str, int] = {}
    for t in per:
        fp = t.diff_fp or "none"
        patch_fp_counts[fp] = patch_fp_counts.get(fp, 0) + 1

    return {
        "n_trajs": len(per),
        "strategy_present_any": any(t.strategy_present for t in per),
        "strategy_present_all": all(t.strategy_present for t in per),
        "mean_cmd_distance": 1 - _mean(cmd_sims) if cmd_sims else 0.0,
        "mean_cmd_seq_distance": _mean(cmd_seq_dists),
        "mean_cmd_bigram_distance": 1 - _mean(cmd_bigram_sims) if cmd_bigram_sims else 0.0,
        "mean_accessed_paths_distance": 1 - _mean(access_sims) if access_sims else 0.0,
        "mean_patch_files_distance": 1 - _mean(file_sims) if file_sims else 0.0,
        "mean_patch_feature_distance": _mean(patch_feat_dists),
        "unique_patch_fps": len({t.diff_fp for t in per if t.diff_fp}),
        "unique_commands": len({c for t in per for c in t.cmd_set}),
        "unique_accessed_paths": len({p for t in per for p in t.accessed_paths}),
        "unique_exit_statuses": len(exit_counts),
        "exit_status_entropy": _entropy(exit_counts),
        "exit_status_norm_entropy": _norm_entropy(exit_counts),
        "cmd_type_entropy": _entropy(cmd_type_counts),
        "cmd_type_norm_entropy": _norm_entropy(cmd_type_counts),
        "accessed_paths_entropy": _entropy(accessed_path_counts),
        "accessed_paths_norm_entropy": _norm_entropy(accessed_path_counts),
        "modified_files_entropy": _entropy(modified_file_counts),
        "modified_files_norm_entropy": _norm_entropy(modified_file_counts),
        "patch_fp_entropy": _entropy(patch_fp_counts),
        "patch_fp_norm_entropy": _norm_entropy(patch_fp_counts, max_categories=len(per)),
        "trajs": [
            {
                "k": t.k,
                "n_cmds": t.n_cmds,
                "diff_fp": t.diff_fp,
                "diff_files": sorted(t.diff_files),
                "diff_stats": t.diff_stats,
                "n_accessed_paths": len(t.accessed_paths),
                "strategy_present": t.strategy_present,
                "strategy_label": t.strategy_label,
                "exit_status": t.exit_status,
            }
            for t in per
        ],
    }


def _summarize_root(root: Path) -> dict[str, Any]:
    instances: dict[str, Any] = {}
    for inst in _iter_instance_dirs(root):
        s = _summarize_instance(inst)
        if s is not None:
            instances[inst.name] = s
    return {"root": str(root), "n_instances": len(instances), "instances": instances}


def _aggregate(instances: dict[str, Any]) -> dict[str, float]:
    if not instances:
        return {}
    vals = list(instances.values())
    return {
        "n_instances": float(len(vals)),
        "mean_cmd_distance": sum(v["mean_cmd_distance"] for v in vals) / len(vals),
        "mean_cmd_seq_distance": sum(v["mean_cmd_seq_distance"] for v in vals) / len(vals),
        "mean_cmd_bigram_distance": sum(v["mean_cmd_bigram_distance"] for v in vals) / len(vals),
        "mean_accessed_paths_distance": sum(v["mean_accessed_paths_distance"] for v in vals) / len(vals),
        "mean_patch_files_distance": sum(v["mean_patch_files_distance"] for v in vals) / len(vals),
        "mean_patch_feature_distance": sum(v["mean_patch_feature_distance"] for v in vals) / len(vals),
        "mean_unique_patch_fps": sum(v["unique_patch_fps"] for v in vals) / len(vals),
        "mean_unique_commands": sum(v["unique_commands"] for v in vals) / len(vals),
        "mean_unique_accessed_paths": sum(v["unique_accessed_paths"] for v in vals) / len(vals),
        "mean_unique_exit_statuses": sum(v["unique_exit_statuses"] for v in vals) / len(vals),
        "mean_exit_status_entropy": sum(v["exit_status_entropy"] for v in vals) / len(vals),
        "mean_exit_status_norm_entropy": sum(v["exit_status_norm_entropy"] for v in vals) / len(vals),
        "mean_cmd_type_norm_entropy": sum(v["cmd_type_norm_entropy"] for v in vals) / len(vals),
        "mean_accessed_paths_norm_entropy": sum(v["accessed_paths_norm_entropy"] for v in vals) / len(vals),
        "mean_modified_files_norm_entropy": sum(v["modified_files_norm_entropy"] for v in vals) / len(vals),
        "mean_patch_fp_norm_entropy": sum(v["patch_fp_norm_entropy"] for v in vals) / len(vals),
        "strategy_present_all_frac": sum(1 for v in vals if v["strategy_present_all"]) / len(vals),
    }


@app.callback()
def _main() -> None:
    """Analyze trajectory folders produced by mini-swe-agent."""


@app.command()
def diversity(
    full_dir: Path = typer.Option(..., exists=True, file_okay=False, dir_okay=True),
    repeat_dir: Path | None = typer.Option(None, exists=True, file_okay=False, dir_okay=True),
    out: Path = typer.Option(..., dir_okay=False),
) -> None:
    """Compute per-instance diversity metrics (and compare two runs if provided)."""
    full = _summarize_root(full_dir)
    repeat = _summarize_root(repeat_dir) if repeat_dir is not None else None

    summary: dict[str, Any] = {"full": _aggregate(full["instances"])}
    common_ids: list[str] = []
    if repeat is not None:
        summary["repeat"] = _aggregate(repeat["instances"])
        common_ids = sorted(set(full["instances"]) & set(repeat["instances"]))
        summary["common"] = {
            "n_instances": len(common_ids),
            "full": _aggregate({i: full["instances"][i] for i in common_ids}),
            "repeat": _aggregate({i: repeat["instances"][i] for i in common_ids}),
        }
        # extra interpretable counts on the intersection
        summary["common"]["full_12_of_12"] = sum(1 for i in common_ids if full["instances"][i]["unique_patch_fps"] == 12)
        summary["common"]["repeat_12_of_12"] = sum(1 for i in common_ids if repeat["instances"][i]["unique_patch_fps"] == 12)
        summary["common"]["full_ge_11_of_12"] = sum(1 for i in common_ids if full["instances"][i]["unique_patch_fps"] >= 11)
        summary["common"]["repeat_ge_11_of_12"] = sum(1 for i in common_ids if repeat["instances"][i]["unique_patch_fps"] >= 11)

    payload: dict[str, Any] = {
        "summary": summary,
        "common_ids": common_ids,
        "full": full,
        "repeat": repeat,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2))

    typer.echo(f"Wrote: {out}")
    typer.echo(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    app()


