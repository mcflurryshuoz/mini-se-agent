from pathlib import Path

from minisweagent.se.config import crossover_n_pairs, load_se_config


def test_load_se_config_accepts_crossover_pairs_list(tmp_path: Path) -> None:
    cfg = tmp_path / "se.yaml"
    cfg.write_text(
        """
stages:
  original_runs: 4
  evolution_iterations: 3
  evolution_order: ["alternative", "crossover"]
  crossover_pairs: [4, 4, 8]
""".lstrip()
    )
    assert load_se_config(cfg).stages.crossover_pairs == [4, 4, 8]


def test_crossover_n_pairs_list_falls_back_to_last_value() -> None:
    assert crossover_n_pairs([4, 4, 8], 0) == 4
    assert crossover_n_pairs([4, 4, 8], 1) == 4
    assert crossover_n_pairs([4, 4, 8], 2) == 8
    assert crossover_n_pairs([4, 4, 8], 3) == 8

