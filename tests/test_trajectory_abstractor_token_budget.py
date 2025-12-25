import json
from pathlib import Path

from minisweagent.se.utils.trajectory_abstractor import TrajectoryAbstractor, estimate_tokens


def test_compress_trajectory_rules_enforces_48k_by_truncating_middle_intents(tmp_path: Path) -> None:
    steps = 600
    thought = "t" * 200
    action = "echo " + ("a" * 135)
    output = "o" * 250
    messages: list[dict[str, str]] = []

    for _ in range(steps):
        messages.append(
            {
                "role": "assistant",
                "content": f"THOUGHT: {thought}\n```bash\n{action}\n```",
            }
        )
        messages.append(
            {
                "role": "user",
                "content": f"<returncode>0</returncode>\n<output>{output}</output>\n",
            }
        )

    traj_file = tmp_path / "big.traj.json"
    traj_file.write_text(json.dumps({"messages": messages}, ensure_ascii=False))

    abstractor = TrajectoryAbstractor(model=None)
    raw_steps = abstractor._extract_steps_from_messages(messages)
    initial_text = abstractor.format_compressed_trajectory(
        [abstractor._fallback_compress_step(s, truncate=False) for s in raw_steps]
    )
    assert estimate_tokens(initial_text) > 48_000

    text = abstractor._compress_trajectory_rules(traj_file)

    assert estimate_tokens(text) <= 48_000

    lines = text.splitlines()
    intents = [line.removeprefix("  INTENT: ") for line in lines if line.startswith("  INTENT: ")]
    actions = [line.removeprefix("  ACTION: ") for line in lines if line.startswith("  ACTION: ")]
    results = [line.removeprefix("  RESULT: ") for line in lines if line.startswith("  RESULT: ")]

    assert len(intents) == steps
    assert len(actions) == steps
    assert len(results) == steps

    assert "truncated" in intents[0].lower()
    assert "truncated" in actions[0].lower()
    assert "truncated" in results[0].lower()

