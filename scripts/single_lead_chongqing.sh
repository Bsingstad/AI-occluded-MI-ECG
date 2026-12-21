#!/usr/bin/env bash
# Single-lead ECGFounder (lead I, ordinal head), trained on the study data plus the open Chongqing data.
#
#   1. Tune the hyperparameters on the last fold, as for the 12-lead models   (omi-ecg tune)
#   2. 5-fold cross-validation with the tuned settings                        (omi-ecg benchmark)
#   3. Train on all development ECGs plus the Chongqing ECGs, test once on
#      the held-out test set, and save the weights as a .pth file            (omi-ecg final)
#
# The Chongqing ECGs are only used for training, never for validation, tuning scores or testing.
#
# Run from the repository folder:
#     bash scripts/single_lead_chongqing.sh
# The paths below are those of the Linux server, relative to the repository folder. Change them with environment
# variables, for example:
#     N_TRIALS=50 PRETRAINED=1_lead_ECGFounder.pth bash scripts/single_lead_chongqing.sh
# Extra arguments are passed on to every step, for example: --set wandb.mode=disabled
#
# A stopped run can be started again: finished tuning trials and cross-validation folds are kept. Step 3 always
# trains again and replaces the saved model. Tuning continues the study saved under the name of the config, so for
# another experiment (such as another lead) make a new config file and run with CONFIG=configs/<new file>.yaml.
# To compare such experiments, run them with FINAL=false: the leaderboard in $RESULTS then covers all of them, and the
# test set is used only for the one you choose (run that one again with FINAL=true).
set -euo pipefail

DEV_LABELS=${DEV_LABELS:-../train_data100626_2.csv}
TEST_LABELS=${TEST_LABELS:-../test_data100626_2.csv}
FOLDS=${FOLDS:-../grouped_kfold_splits100626_2.json}
CHONGQING_SOURCE=${CHONGQING_SOURCE:-../ChongqingMedicalUniversityData}   # folder with the .hea and .dat files
CHONGQING_LABELS=${CHONGQING_LABELS:-../trainCMUD.csv}
CHONGQING=${CHONGQING:-data/external/chongqing}     # the imported data; made from the two above if missing
PRETRAINED=${PRETRAINED:-models/1_lead_ECGFounder.pth}
N_TRIALS=${N_TRIALS:-20}                            # the same number as for the 12-lead models
TUNED_DIR=${TUNED_DIR:-configs/tuned_1lead}         # apart from configs/tuned, which the 12-lead benchmark runs
RESULTS=${RESULTS:-reports/benchmark_1lead}         # cross-validation results and leaderboard
FINAL=${FINAL:-true}                                # false: stop after cross-validation, without the test set
ANALYSIS=${ANALYSIS:-false}                         # true: UMAP and OMI subtype figures after testing
PYTHON=${PYTHON:-python}

config=${CONFIG:-configs/ecgfounder_ordinal_1lead_chongqing.yaml}
if [ ! -f "$config" ]; then
    echo "Run this script from the repository folder ($config not found)" >&2
    exit 1
fi

missing=0
for file in "$DEV_LABELS" "$TEST_LABELS" "$FOLDS"; do
    if [ ! -f "$file" ]; then
        echo "Not found: $file" >&2
        missing=1
    fi
done
if [ ! -s "$PRETRAINED" ]; then
    echo "Single-lead ECGFounder weights not found (or empty): $PRETRAINED" >&2
    echo "If 1_lead_ECGFounder.pth is already in the repository folder, link it:" >&2
    echo "    ln -s ../1_lead_ECGFounder.pth models/1_lead_ECGFounder.pth" >&2
    echo "Otherwise download it:" >&2
    echo "    wget -O $PRETRAINED https://huggingface.co/PKUDigitalHealth/ECGFounder/resolve/main/1_lead_ECGFounder.pth" >&2
    echo "or set PRETRAINED to the file." >&2
    missing=1
fi
[ "$missing" = 0 ] || exit 1

settings=(--set "data.dev_labels=$DEV_LABELS" --set "data.test_labels=$TEST_LABELS" --set "data.folds=$FOLDS"
          --set "data.extra_train=$CHONGQING" --set "model.pretrained=$PRETRAINED" "$@")

# Name and sampling rate after the extra arguments; this also stops early on a mistyped setting
read -r name fs < <("$PYTHON" - "$config" "${settings[@]}" <<'PY'
import sys

from omi_ecg.config import load_config

args = sys.argv[2:]
overrides = [value for flag, value in zip(args, args[1:]) if flag == "--set"]
if any(value.startswith("name=") for value in overrides):
    raise SystemExit("Do not set name: the tuned config and the results are named after the config file")
if any(value.startswith("tuning.n_trials=") for value in overrides):
    raise SystemExit("Set the number of trials with N_TRIALS=..., not --set tuning.n_trials")
config = load_config(sys.argv[1], overrides)
print(config["name"], config["data"]["fs"])
PY
)
tuned=$TUNED_DIR/$name.yaml

if [ ! -f "$CHONGQING/labels.csv" ] || [ ! -f "$CHONGQING/ecgs_${fs}hz.npy" ]; then
    echo "=== Importing the Chongqing data to $CHONGQING ==="
    for path in "$CHONGQING_SOURCE" "$CHONGQING_LABELS"; do
        if [ ! -e "$path" ]; then
            echo "Not found: $path (needed to import the Chongqing data)" >&2
            exit 1
        fi
    done
    "$PYTHON" -m omi_ecg import-chongqing "$CHONGQING_SOURCE" "$CHONGQING" --labels "$CHONGQING_LABELS" --fs "$fs"
fi

echo "=== 1/3 Tuning: $N_TRIALS trials on the last fold ==="
"$PYTHON" -m omi_ecg tune "$config" "${settings[@]}" --set "tuning.n_trials=$N_TRIALS" --out "$TUNED_DIR"

echo "=== 2/3 5-fold cross-validation with the tuned settings ==="
"$PYTHON" -m omi_ecg benchmark "$tuned" "${settings[@]}" --results "$RESULTS"
# Leaderboard of all experiments in $RESULTS, such as other leads. Not needed for step 3, so a failure only warns.
"$PYTHON" -m omi_ecg compare --config "$tuned" --results "$RESULTS" "${settings[@]}" ||
    echo "WARNING: leaderboard of all experiments in $RESULTS not updated (see above); it shows ${name}_tuned only" >&2

echo
echo "Tuned settings:          $tuned"
echo "Cross-validation:        $RESULTS/${name}_tuned (leaderboard: $RESULTS/leaderboard.csv)"
if [ "$FINAL" != true ]; then
    echo "Stopped before the test set (FINAL=$FINAL)."
    exit 0
fi

echo "=== 3/3 Training on all development ECGs, testing on the test set ==="
"$PYTHON" -m omi_ecg final "$tuned" "${settings[@]}" --set "analysis.enabled=$ANALYSIS"

echo
echo "Test results:            reports/final/${name}_tuned"
echo "Model:                   models/${name}_tuned/final_model.pth"
