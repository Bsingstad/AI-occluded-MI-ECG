"""Cross-validate several experiments and publish one leaderboard."""

from pathlib import Path

import wandb

from omi_ecg.evaluation.comparison import compare_experiments, read_fold_metrics
from omi_ecg.training.cross_validation import cross_validate
from omi_ecg.training.tracking import log_figure, start_run
from omi_ecg.training.trainer import TrainingDiverged
from omi_ecg.visualization.performance import plot_leaderboard


def run_benchmark(configs, results_dir, overwrite=False):
    """Run every experiment, then compare them. A diverged experiment is reported and left out."""
    names = [config["name"] for config in configs]
    if len(set(names)) < len(names):
        raise ValueError(f"Experiment names must be unique: {names}")
    failed = {}
    for config in configs:
        print(f"\n=== {config['name']} ===")
        try:
            cross_validate(config, results_dir, overwrite)
        except TrainingDiverged as error:
            failed[config["name"]] = str(error)
    finished = [name for name in names if name not in failed]
    if finished:
        publish_leaderboard(configs[0], results_dir, finished)
    if failed:
        raise TrainingDiverged("Not all experiments finished: " + "; ".join(
            f"{name}: {reason}" for name, reason in failed.items()))


def publish_leaderboard(config, results_dir, names=None):
    """Save the leaderboard as CSV and PNG and log it to Weights & Biases."""
    results_dir = Path(results_dir)
    leaderboard = compare_experiments(results_dir, names)
    leaderboard.to_csv(results_dir / "leaderboard.csv", index=False)
    fold_aurocs = {name: read_fold_metrics(results_dir / name)["omi/auroc"] for name in leaderboard["experiment"]}
    figure = plot_leaderboard(leaderboard, fold_aurocs)
    figure.savefig(results_dir / "leaderboard.png", dpi=200)
    with start_run({**config, "model": {}, "head": {}}, "leaderboard", "leaderboard") as run:
        run.log({"leaderboard": wandb.Table(dataframe=leaderboard)})
        log_figure(run, "leaderboard_plot", figure)
        run.summary["best_experiment"] = leaderboard["experiment"][0]
        run.summary["best_omi_auroc"] = leaderboard["auroc"][0]
    print(leaderboard[["experiment", "auroc", "auroc_sd", "ci_low", "ci_high", "difference_to_best",
                       "clearly_worse_than_best", "auroc_vs_acute",
                       "vs_acute_clearly_worse_than_best"]].round(4).to_string(index=False))
    return leaderboard
