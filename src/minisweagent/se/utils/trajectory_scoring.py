import json
import re
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class TrajectoryScoringConfig:
    min_steps: int = 3
    max_steps: int = 80
    max_repeat: int = 3
    topk: int = 8
    reward_patch: float = 5.0
    reward_git_diff: float = 2.0
    reward_edit_ratio: float = 4.0
    penalty_error_step: float = 2.0
    penalty_long_repetition: float = 3.0
    penalty_too_short: float = 4.0
    penalty_too_long: float = 2.0


def load_traj_messages(traj_file: Path) -> list[dict]:
    data = json.loads(traj_file.read_text())
    if isinstance(data, list):
        return [m for m in data if isinstance(m, dict)]
    if isinstance(data, dict):
        messages = data.get("messages") or data.get("history") or []
        return [m for m in messages if isinstance(m, dict)]
    return []


def _extract_actions(messages: list[dict]) -> list[str]:
    actions: list[str] = []
    for m in messages:
        if m.get("role") != "assistant":
            continue
        content = m.get("content", "")
        if not isinstance(content, str):
            continue
        match = re.search(r"```bash\s*\n(.*?)\n```", content, re.DOTALL)
        if match:
            actions.append(match.group(1).strip())
    return actions


def _extract_returncodes(messages: list[dict]) -> list[int]:
    rcs: list[int] = []
    for m in messages:
        if m.get("role") != "user":
            continue
        content = m.get("content", "")
        if not isinstance(content, str):
            continue
        match = re.search(r"<returncode>(\d+)</returncode>", content)
        if match:
            rcs.append(int(match.group(1)))
    return rcs


def _has_patch(traj_file: Path, messages: list[dict]) -> bool:
    data = json.loads(traj_file.read_text())
    if isinstance(data, dict) and data.get("info", {}).get("submission"):
        return True
    text = "\n".join(m.get("content", "") for m in messages if isinstance(m.get("content", ""), str))
    return "diff --git" in text


def _has_long_repetition(actions: list[str], max_repeat: int) -> bool:
    last = None
    rep = 1
    for a in actions:
        cur = a.strip()
        if cur and cur == last:
            rep += 1
            if rep > max_repeat:
                return True
        else:
            rep = 1
        last = cur
    return False


def score_trajectory(traj_file: Path, config: TrajectoryScoringConfig) -> float:
    """Score a raw *_*.traj.json file (do not use pool summaries)."""
    messages = load_traj_messages(traj_file)
    actions = _extract_actions(messages)
    steps = len(actions)
    rcs = _extract_returncodes(messages)
    error_steps = sum(1 for rc in rcs if rc != 0)

    score = 0.0

    if _has_patch(traj_file, messages):
        score += config.reward_patch

    text = "\n".join(actions)
    if "git diff" in text or "git diff --cached" in text:
        score += config.reward_git_diff

    edit_cmds = ("apply_patch", "sed -i", "cat <<", "perl -pi", "git apply", "str_replace_editor")
    edit_steps = sum(1 for a in actions if any(k in a for k in edit_cmds))
    if steps:
        score += config.reward_edit_ratio * (edit_steps / steps)

    if steps < config.min_steps:
        score -= config.penalty_too_short
    if steps > config.max_steps:
        score -= config.penalty_too_long

    score -= config.penalty_error_step * error_steps

    if _has_long_repetition(actions, config.max_repeat):
        score -= config.penalty_long_repetition

    return score


def select_topk_by_score(
    traj_files_by_id: dict[int, Path],
    candidate_ids: list[int],
    *,
    topk: int,
    config: TrajectoryScoringConfig,
) -> tuple[list[int], dict[int, float]]:
    scores = {tid: score_trajectory(traj_files_by_id[tid], config) for tid in candidate_ids if tid in traj_files_by_id}
    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    return [tid for tid, _ in ranked[:topk]], scores


def weighted_sample_without_replacement(
    items: list[tuple[int, int]],
    weights: list[float],
    k: int,
    rng,
) -> list[tuple[int, int]]:
    selected: list[tuple[int, int]] = []
    pool = list(zip(items, weights))
    for _ in range(min(k, len(pool))):
        total = sum(w for _, w in pool)
        if total <= 0:
            break
        r = rng.random() * total
        acc = 0.0
        for i, (item, w) in enumerate(pool):
            acc += w
            if acc >= r:
                selected.append(item)
                pool.pop(i)
                break
    return selected

