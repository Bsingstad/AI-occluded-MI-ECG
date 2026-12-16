#!/usr/bin/env bash
# Does adding the open Chongqing dataset to the training data improve OMI detection?
#
# Trains the final model with and without the extra data. Both models are scored on the same patients as before: the
# five validation folds and the held-out test set. No Chongqing ECG is used for validation or testing.
#
# Run from the repository folder on the server:
#     bash scripts/chongqing_experiment.sh "/path/to/Chongqing Medical University Data"
#
# Extra arguments are passed on to every training run, for example: --set seed=1
# A run with other settings replaces the earlier results in reports/chongqing and reports/final. Copy them first.
set -euo pipefail

source_arg=${1:?"Give the path to the Chongqing dataset"}
shift
if [ ! -d "$source_arg" ]; then
    echo "Chongqing dataset folder not found: $source_arg" >&2
    exit 1
fi
source_dir=$(cd -- "$source_arg" && pwd)
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo_root=$(cd -- "$script_dir/.." && pwd)
cd "$repo_root"

fs=$(python - "$source_dir" "$@" <<'PY'
import sys
from pathlib import Path

from omi_ecg.config import load_config

source = Path(sys.argv[1])
table = source / "CSV" / "CSV" / "train.csv"
ecg_dir = source / "ECG_row_data" / "row_data"
if not table.is_file():
    raise SystemExit(f"Chongqing labels file is missing: {table}")
if not ecg_dir.is_dir():
    raise SystemExit(f"Chongqing ECG folder is missing: {ecg_dir}")

args = sys.argv[2:]
overrides = [args[i + 1] for i, arg in enumerate(args[:-1]) if arg == "--set"]
config = load_config("configs/benchmark/ecgfounder_ordinal.yaml", overrides)
data = config["data"]
required = [data["dev_labels"], data["test_labels"], data["folds"]]
if config["model"].get("pretrained"):
    required.append(config["model"]["pretrained"])
for value in required:
    path = Path(value)
    if not path.exists():
        raise SystemExit(f"Required study file is missing: {path}")
if not Path(data["ecg_dir"]).is_dir():
    raise SystemExit(f"Original ECG folder is missing: {data['ecg_dir']}")
print(data["fs"])
PY
)

extra_data=data/external/chongqing
without=configs/benchmark/ecgfounder_ordinal.yaml
with=configs/ecgfounder_ordinal_chongqing.yaml

if [ ! -f "$extra_data/import_summary.csv" ] || [ ! -f "$extra_data/labels.csv" ] || \
   [ ! -f "$extra_data/ecgs_${fs}hz.npy" ]; then
    python -m omi_ecg import-chongqing "$source_dir" "$extra_data" --fs "$fs"
fi

# 5-fold cross-validation
python -m omi_ecg benchmark "$without" "$with" --results reports/chongqing "$@"

# Held-out test set
python -m omi_ecg final "$without" "$@"
python -m omi_ecg final "$with" "$@"
python -m omi_ecg compare --results reports/final --only ecgfounder_ordinal ecgfounder_ordinal_chongqing
