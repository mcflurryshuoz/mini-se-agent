import json
from pathlib import Path

from minisweagent.se.eval.analyze_resolved import _discover_eval_files, load_eval_resolved


def _write_eval(path: Path, resolved_ids: list[str]) -> None:
    path.write_text(json.dumps({"resolved_ids": resolved_ids}))


def test_discover_eval_files_on_tmpdir(tmp_path: Path) -> None:
    _write_eval(tmp_path / "SE-Agent.se_eval_2.json", ["b"])
    _write_eval(tmp_path / "foo.eval_1.json", ["a"])
    _write_eval(tmp_path / "bar_eval_10.json", ["c"])
    # noise
    (tmp_path / "preds.json").write_text(json.dumps({"x": 1}))

    assert _discover_eval_files(tmp_path) == [
        (1, tmp_path / "foo.eval_1.json"),
        (2, tmp_path / "SE-Agent.se_eval_2.json"),
        (10, tmp_path / "bar_eval_10.json"),
    ]


def test_load_eval_resolved_applies_filter_ids(tmp_path: Path) -> None:
    _write_eval(tmp_path / "SE-Agent.se_eval_1.json", ["id-a", "id-b"])
    _write_eval(tmp_path / "SE-Agent.se_eval_2.json", ["id-b", "id-c"])

    evals = load_eval_resolved(tmp_path, filter_ids={"id-b"})
    assert [e.eval_num for e in evals] == [1, 2]
    assert [e.resolved_ids for e in evals] == [["id-b"], ["id-b"]]


def test_last_k_aggregation_example(tmp_path: Path) -> None:
    _write_eval(tmp_path / "SE-Agent.se_eval_1.json", ["id-a"])
    _write_eval(tmp_path / "SE-Agent.se_eval_2.json", ["id-a", "id-b"])
    _write_eval(tmp_path / "SE-Agent.se_eval_3.json", [])

    evals = load_eval_resolved(tmp_path)
    k = 2
    last = evals[-k:]
    total_hits = sum(len(x.resolved_ids) for x in last)
    unique = {y for x in last for y in x.resolved_ids}

    assert [x.eval_num for x in last] == [2, 3]
    assert total_hits == 2
    assert unique == {"id-a", "id-b"}


