from minisweagent.se.utils.trajectory_rerank import llm_rerank_trajectories


class _FakeModel:
    def __init__(self, content: str):
        self._content = content

    def query(self, messages):
        return {"content": self._content}


def test_llm_rerank_parses_json_list_and_limits_topm() -> None:
    model = _FakeModel("[3, 1, 2]")
    out = llm_rerank_trajectories(
        model=model,
        problem="x",
        candidates=[
            {"id": 1, "rule_score": 0.0, "abstracted_text": "a"},
            {"id": 2, "rule_score": 0.0, "abstracted_text": "b"},
            {"id": 3, "rule_score": 0.0, "abstracted_text": "c"},
        ],
        topm=2,
    )
    assert out.ranked_ids == [3, 1]


def test_llm_rerank_fenced_or_extra_text_fallback() -> None:
    model = _FakeModel("Ranked:\n[2, 1]\nThanks")
    out = llm_rerank_trajectories(
        model=model,
        problem="x",
        candidates=[
            {"id": 1, "rule_score": 0.0, "abstracted_text": "a"},
            {"id": 2, "rule_score": 0.0, "abstracted_text": "b"},
        ],
        topm=10,
    )
    assert out.ranked_ids == [2, 1]





