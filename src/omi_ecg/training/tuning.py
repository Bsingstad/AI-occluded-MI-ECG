"""Hyperparameter search with Optuna. The search space is part of the config (`tuning.space`)."""

import os
from copy import deepcopy
from pathlib import Path

import optuna
import yaml
from optuna.trial import TrialState

from omi_ecg.config import set_value
from omi_ecg.training.cross_validation import DevelopmentData, train_fold
from omi_ecg.training.tracking import start_run
from omi_ecg.training.trainer import TrainingDiverged


def tune(config, out_dir="configs/tuned"):
    """Search for the settings with the highest OMI AUROC on one fold and save them as a new config file.

    Trials are stored in reports/tuning/<name>.db, so a stopped search continues where it was. The score is
    the AUROC after the last epoch, as in cross-validation. Trials that stopped with an error are run again.
    """
    settings, name = config["tuning"], config["name"]
    storage = Path("reports/tuning") / f"{name}.db"
    storage.parent.mkdir(parents=True, exist_ok=True)

    def objective(trial):
        trial_config = deepcopy(config)
        for key, options in settings["space"].items():
            set_value(trial_config, key, _suggest(trial, key, options))
        data = DevelopmentData(trial_config)
        fold = settings["fold"] or list(data.folds)[-1]
        with start_run(trial_config, f"{name}/trial_{trial.number}", "tuning", group=f"tune_{name}") as run:
            try:
                metrics, _ = train_fold(trial_config, data, fold, run)
            except TrainingDiverged as error:
                print(error)
                raise optuna.TrialPruned from error
        return metrics["omi/auroc"]

    study = optuna.create_study(study_name=name, direction="maximize", storage=f"sqlite:///{storage.as_posix()}",
                                load_if_exists=True, sampler=optuna.samplers.TPESampler(seed=config["seed"]))
    finished = [trial for trial in study.trials if trial.state in (TrialState.COMPLETE, TrialState.PRUNED)]
    failed = sum(trial.state == TrialState.FAIL for trial in study.trials)
    if failed and len(finished) < settings["n_trials"]:
        print(f"{failed} earlier trial(s) of {name} stopped with an error and are not counted: running "
              f"{settings['n_trials'] - len(finished)} more, so that {settings['n_trials']} trials are scored")
    if study.trials:  # a continued search: a new seed, or the sampler would repeat the settings of the first trials
        study.sampler = optuna.samplers.TPESampler(seed=config["seed"] + len(study.trials))
    study.optimize(objective, n_trials=max(0, settings["n_trials"] - len(finished)))
    print(f"Best OMI AUROC {study.best_value:.4f} with {study.best_params}")
    return _save_tuned_config(config, study.best_params, Path(out_dir))


def _suggest(trial, key, options):
    """options: a list of choices, or {low, high} with optional `log: true`. Whole numbers give integers."""
    if isinstance(options, list):
        return trial.suggest_categorical(key, options)
    low, high, log = options["low"], options["high"], options.get("log", False)
    suggest = trial.suggest_int if isinstance(low, int) and isinstance(high, int) else trial.suggest_float
    return suggest(key, low, high, log=log)


def _save_tuned_config(config, best_params, out_dir):
    tuned = deepcopy({key: value for key, value in config.items() if key not in ("tuning", "data", "wandb")})
    if config["data"]["extra_train"]:  # part of the experiment, unlike the paths to the study data
        tuned["data"] = {"extra_train": config["data"]["extra_train"]}
    for key, value in best_params.items():
        set_value(tuned, key, value)
    tuned["name"] = f"{config['name']}_tuned"
    path = out_dir / f"{config['name']}.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    base = Path(os.path.relpath("configs/base.yaml", path.parent)).as_posix()
    header = f"# Written by `omi-ecg tune`\nextends: {base}\n"
    path.write_text(header + yaml.safe_dump(tuned, sort_keys=False), encoding="utf-8")
    print(f"Saved {path}")
    return path
