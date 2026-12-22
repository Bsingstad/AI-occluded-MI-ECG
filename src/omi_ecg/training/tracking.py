"""Weights & Biases logging. Only settings, metrics and figures are sent, never ECGs or patient rows."""

from pathlib import Path

import wandb


def start_run(config, name, job_type, group=None):
    """Start a run; use it as a context manager. File paths in `data` are left out of the logged config."""
    settings = config["wandb"]
    logged = {key: value for key, value in config.items() if key not in ("data", "wandb", "tuning")}
    extra_train = config["data"]["extra_train"]
    logged["extra_train"] = extra_train and Path(extra_train).name
    tags = [config[section]["name"] for section in ("model", "head") if "name" in config[section]]
    return wandb.init(project=settings["project"], entity=settings["entity"], mode=settings["mode"],
                      name=name, group=group, job_type=job_type, config=logged, tags=tags)


def log_figure(run, key, figure):
    run.log({key: wandb.Image(figure)})
