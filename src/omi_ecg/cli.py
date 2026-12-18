"""Command line interface: `omi-ecg <command> --help`."""

import argparse
from pathlib import Path

import pandas as pd

from omi_ecg.config import load_config
from omi_ecg.data.chongqing import import_chongqing
from omi_ecg.data.ecg_files import load_ecgs, scan_ecg_files
from omi_ecg.data.labels import read_labels
from omi_ecg.training.benchmark import publish_leaderboard, run_benchmark
from omi_ecg.training.final import train_final
from omi_ecg.training.troponin import train_troponin_model
from omi_ecg.training.tuning import tune
from omi_ecg.visualization.ecg import plot_misclassified

BASE_CONFIG = "configs/base.yaml"
RESULTS_DIR = "reports/benchmark"


def main(arguments=None):
    args = _parser().parse_args(arguments)
    args.command(args)


def _benchmark(args):
    files = [file for path in map(Path, args.configs)
             for file in (sorted(path.glob("*.yaml")) if path.is_dir() else [path])]
    run_benchmark([load_config(file, args.set) for file in files], args.results, args.overwrite)


def _compare(args):
    publish_leaderboard(load_config(args.config, args.set), args.results, args.only)


def _tune(args):
    tune(load_config(args.config, args.set))


def _final(args):
    train_final(load_config(args.config, args.set), args.weights, args.test_data)


def _troponin(args):
    train_troponin_model(load_config(args.config, args.set))


def _prepare(args):
    data = load_config(args.config, args.set)["data"]
    for split in ("dev", "test"):
        ecgs = load_ecgs(data, split, read_labels(data[f"{split}_labels"]))
        print(f"{split}: {ecgs.shape}")


def _scan(args):
    table = scan_ecg_files(args.ecg_dir, pd.read_csv(args.job_ids, dtype={"jobID": str})["jobID"])
    table.to_csv(args.out, index=False)
    print(table[["found", "include", "has_test_pulse"]].sum().to_string())


def _import_chongqing(args):
    import_chongqing(args.source, args.out, args.labels, fs=args.fs, max_minutes=args.max_hours * 60,
                     units_per_mv=args.units_per_mv)


def _plot_errors(args):
    plot_misclassified(args.predictions, args.ecg_dir, args.out)


def _parser():
    parser = argparse.ArgumentParser(prog="omi-ecg", description=__doc__)
    commands = parser.add_subparsers(required=True, metavar="command")

    def add(name, function, description, config=None):
        command = commands.add_parser(name, help=description, description=description)
        command.set_defaults(command=function)
        if config == "required":
            command.add_argument("config", help="experiment YAML file")
        elif config:
            command.add_argument("--config", default=config, help="YAML file (default: %(default)s)")
        if config or name == "benchmark":
            command.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                                 help="change a setting, e.g. --set optimizer.lr=0.01 (can be repeated)")
        return command

    benchmark = add("benchmark", _benchmark, "Cross-validate experiments and rank them on one leaderboard.")
    benchmark.add_argument("configs", nargs="+", help="YAML files or folders with YAML files")
    benchmark.add_argument("--results", default=RESULTS_DIR, help="results folder (default: %(default)s)")
    benchmark.add_argument("--overwrite", action="store_true", help="also repeat folds that are finished")

    compare = add("compare", _compare, "Rebuild the leaderboard from finished experiments.", BASE_CONFIG)
    compare.add_argument("--results", default=RESULTS_DIR,
                         help="results folder (default: %(default)s; use reports/final for the test set)")
    compare.add_argument("--only", nargs="+", metavar="NAME", help="compare only these experiments")

    add("tune", _tune, "Search hyperparameters and save the best ones in configs/tuned.", "required")

    final = add("final", _final, "Train on all development data and evaluate on the test set.", "required")
    final.add_argument("--weights", help="evaluate these trained weights instead of training")
    final.add_argument("--test-data", metavar="FOLDER",
                       help="test on this imported dataset instead of the test set (needs --weights)")

    add("troponin", _troponin, "Train the ECG-only troponin model that a fusion model needs (5 folds + all data).",
        "required")

    add("prepare", _prepare, "Build the ECG caches from the raw CSV files.", BASE_CONFIG)

    scan = add("scan", _scan, "List which ECG files exist and can be included in the study.")
    scan.add_argument("job_ids", help="CSV file with a jobID column")
    scan.add_argument("ecg_dir", help="folder with raw ECG CSV files")
    scan.add_argument("out", help="output CSV file")

    chongqing = add("import-chongqing", _import_chongqing, "Convert the open Chongqing dataset to extra training data.")
    chongqing.add_argument("source", help="dataset folder with the .hea and .dat files (also in subfolders)")
    chongqing.add_argument("out", help="output folder, such as data/external/chongqing")
    chongqing.add_argument("--labels", metavar="FILE",
                           help="label table (default: CSV/CSV/train.csv in the dataset folder)")
    chongqing.add_argument("--max-hours", type=float, default=72,
                           help="leave out acute cases with an ECG this long before angiography (default: %(default)s)")
    chongqing.add_argument("--units-per-mv", type=float, default=1000,
                           help="unit of the saved ECGs (default: %(default)s, microvolts)")
    chongqing.add_argument("--fs", type=int, default=500,
                           help="sampling rate to save after resampling (default: %(default)s Hz)")

    errors = add("plot-errors", _plot_errors, "Plot the ECGs that a final model classified wrongly.")
    errors.add_argument("predictions", help="test_predictions.csv from `omi-ecg final`")
    errors.add_argument("ecg_dir", help="folder with raw ECG CSV files")
    errors.add_argument("out", help="output folder")
    return parser


if __name__ == "__main__":
    main()
