import json
from dataclasses import dataclass


@dataclass(frozen=True)
class LLMRerankResult:
    ranked_ids: list[int]


def llm_rerank_trajectories(
    *,
    model,
    problem: str,
    candidates: list[dict],
    topm: int,
) -> LLMRerankResult:
    """Rerank candidate trajectories with an LLM.

    candidates: list of dicts, each must include:
      - id: int
      - rule_score: float
      - abstracted_text: str
    """
    if not candidates or topm <= 0:
        return LLMRerankResult(ranked_ids=[])

    system = (
        "You are an expert evaluator of software engineering agent trajectories.\n"
        "Given a problem statement and several candidate trajectories, return a JSON array of trajectory ids\n"
        "ordered best-to-worst.\n"
        "Return ONLY raw valid JSON (e.g. [3,1,2]). No extra text."
    )

    payload = [
        {
            "id": c["id"],
            "rule_score": c.get("rule_score", 0.0),
            "trajectory": c.get("abstracted_text", ""),
        }
        for c in candidates
    ]
    user = (
        f"PROBLEM:\n{problem}\n\n"
        f"CANDIDATES (JSON):\n{json.dumps(payload, ensure_ascii=False)}\n\n"
        f"Return the ranked id list now. Prefer trajectories that show correct localization, effective edits, and verification.\n"
        f"Limit to top {topm} ids in the returned list."
    )

    resp = model.query([{"role": "system", "content": system}, {"role": "user", "content": user}])
    content = resp.get("content", "") if isinstance(resp, dict) else ""
    try:
        ranked = json.loads(content)
    except Exception:
        start = content.find("[")
        end = content.rfind("]") + 1
        ranked = json.loads(content[start:end]) if start >= 0 and end > start else []

    if not isinstance(ranked, list):
        ranked = []
    ids = [int(x) for x in ranked if isinstance(x, int) or (isinstance(x, str) and x.isdigit())]
    return LLMRerankResult(ranked_ids=ids[:topm])

