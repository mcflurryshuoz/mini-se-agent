import json
from pathlib import Path

from minisweagent.se.utils.trajectory_scoring import (
    TrajectoryScoringConfig,
    score_trajectory,
    select_topk_by_score,
)


def _write_traj(path: Path, messages: list[dict]) -> None:
    path.write_text(json.dumps({"messages": messages}, ensure_ascii=False))


def test_score_trajectory_prefers_patch_and_edits(tmp_path: Path) -> None:
    good = tmp_path / "good.traj.json"
    bad = tmp_path / "bad.traj.json"

    _write_traj(
        good,
        [
            {"role": "assistant", "content": "THOUGHT: x\n```bash\nsed -i 's/a/b/' f.py\n```"},
            {"role": "user", "content": "<returncode>0</returncode>\n<output></output>"},
            {"role": "assistant", "content": "THOUGHT: x\n```bash\necho MINI_SWE_AGENT_FINAL_OUTPUT && git diff --cached\n```"},
            {"role": "user", "content": "<returncode>0</returncode>\n<output>diff --git a/f.py b/f.py</output>"},
        ],
    )
    _write_traj(
        bad,
        [
            {"role": "assistant", "content": "THOUGHT: x\n```bash\npython -c '1/0'\n```"},
            {"role": "user", "content": "<returncode>1</returncode>\n<output>Traceback</output>"},
        ],
    )

    cfg = TrajectoryScoringConfig()
    assert score_trajectory(good, cfg) > score_trajectory(bad, cfg)


def test_select_topk_by_score_orders_by_score(tmp_path: Path) -> None:
    t1 = tmp_path / "t1.traj.json"
    t2 = tmp_path / "t2.traj.json"
    _write_traj(t1, [{"role": "assistant", "content": "THOUGHT: x\n```bash\necho hi\n```"}])
    _write_traj(
        t2,
        [
            {"role": "assistant", "content": "THOUGHT: x\n```bash\necho MINI_SWE_AGENT_FINAL_OUTPUT && git diff --cached\n```"},
            {"role": "user", "content": "<returncode>0</returncode>\n<output>diff --git a/x b/x</output>"},
        ],
    )

    top_ids, scores = select_topk_by_score(
        {1: t1, 2: t2}, [1, 2], topk=1, config=TrajectoryScoringConfig(topk=1)
    )
    assert top_ids == [2]
    assert scores[2] >= scores[1]

