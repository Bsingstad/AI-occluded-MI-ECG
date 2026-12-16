from pathlib import Path

import pytest

from omi_ecg.config import load_config, set_value
from omi_ecg.models.classifier import build_model

CONFIGS = Path(__file__).parents[1] / "configs"
BENCHMARK = sorted((CONFIGS / "benchmark").glob("*.yaml"))


def test_benchmark_has_every_backbone_and_head():
    configs = [load_config(path) for path in BENCHMARK]
    found = {(config["model"]["name"], config["head"]["name"]) for config in configs}
    assert found == {(b, h) for b in ("ecgfounder", "inceptiontime") for h in ("binary", "categorical", "ordinal")}
    assert all(config["name"] == path.stem for config, path in zip(configs, BENCHMARK, strict=True))


@pytest.mark.parametrize("path", BENCHMARK, ids=lambda path: path.stem)
def test_every_tuning_setting_exists_in_the_config(path):
    config = load_config(path)
    for key, options in config["tuning"]["space"].items():
        set_value(config, key, options[0] if isinstance(options, list) else options["low"])
    if config["model"]["name"] == "ecgfounder":
        config["model"]["pretrained"] = None
    build_model(config["model"], config["head"])


def test_final_model_settings():
    """The settings of coral_ordinal_inference_3class.py, the final model of the study."""
    config = load_config(CONFIGS / "benchmark" / "ecgfounder_ordinal.yaml")
    assert config["head"] == {"name": "ordinal"}
    assert config["optimizer"] == {"lr": 0.067}
    assert config["training"]["batch_size"] == 32 and config["training"]["grad_clip"] == 1.0
    assert [(stage["epochs"], stage["unfreeze"]) for stage in config["training"]["stages"]] == [
        (2, []), (2, ["conv2", "conv3"]), (1, ["se_fc1", "se_fc2"]), (2, "all")]


def test_overrides_and_typos():
    path = CONFIGS / "benchmark" / "ecgfounder_ordinal.yaml"
    config = load_config(path, ["optimizer.lr=1e-3", "training.stages.0.epochs=5", "preprocessing.leads=[1]"])
    assert config["optimizer"]["lr"] == 0.001
    assert config["training"]["stages"][0]["epochs"] == 5
    assert config["preprocessing"]["leads"] == [1]
    with pytest.raises(KeyError, match="batchsize"):
        load_config(path, ["training.batchsize=8"])


def test_a_typo_in_a_file_is_an_error(tmp_path):
    (tmp_path / "base.yaml").write_text("name: null\ntraining: {batch_size: 32}\n")
    (tmp_path / "experiment.yaml").write_text("extends: base.yaml\ntraining: {batchsize: 8}\n")
    with pytest.raises(KeyError, match="training.batchsize"):
        load_config(tmp_path / "experiment.yaml")
