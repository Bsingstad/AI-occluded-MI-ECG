# OMI detection from the 12-lead ECG

[![Preprint](https://img.shields.io/badge/preprint-10.21203%2Frs.3.rs--11708325%2Fv1-b31b1b)](https://doi.org/10.21203/rs.3.rs-11708325/v1)
[![Python](https://img.shields.io/badge/python-%E2%89%A53.10-3776ab?logo=python&logoColor=white)](pyproject.toml)
[![PyTorch](https://img.shields.io/badge/PyTorch-%E2%89%A52.1-ee4c2c?logo=pytorch&logoColor=white)](https://pytorch.org)
[![Code style: Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![Research use only](https://img.shields.io/badge/use-research%20only-orange)](#limitations)
[![Open issues](https://img.shields.io/github/issues/Bsingstad/AI-occluded-MI-ECG)](https://github.com/Bsingstad/AI-occluded-MI-ECG/issues)
[![Last commit](https://img.shields.io/github/last-commit/Bsingstad/AI-occluded-MI-ECG)](https://github.com/Bsingstad/AI-occluded-MI-ECG/commits/main)
[![Contributors](https://img.shields.io/github/contributors/Bsingstad/AI-occluded-MI-ECG)](#contributors)

Deep learning models that detect occlusion myocardial infarction (OMI) from a 12-lead ECG. The repository compares two
backbones (ECGFounder and InceptionTime) with three classification heads (binary, categorical and ordinal), using
5-fold cross-validation and Weights & Biases (W&B). ECGFounder with the ordinal head is the final model of the study.

This is research code. It is not a medical device and must not be used for patient care.

## Layout

```
configs/            experiments; base.yaml explains every setting
  benchmark/        the six combinations of backbone and head, plus binary and categorical with a plain or class-weighted loss
  tuned/            written by `omi-ecg tune`
data/               label files, folds and ECGs (never in git)
models/             pre-trained and trained weights (never in git)
reports/            results and figures (never in git)
notebooks/          your own explorations
src/omi_ecg/        the Python package
  data/             read labels, ECG files and folds
  features/         filters and median heartbeats
  models/           backbones, heads and losses
  training/         cross-validation, tuning, final training
  evaluation/       metrics and comparison of models
  visualization/    figures
scripts/            experiments with several steps
tests/              run on simulated ECGs, no patient data needed
docs/migration.md   where the old scripts went, and known problems in earlier results
archive/            earlier experiments that are not part of the package
```

## Install

Python 3.10 or newer. For a GPU, first install [PyTorch](https://pytorch.org/get-started/locally/) with CUDA.

```bash
pip install -e ".[dev]"
pytest            # about three minutes on a laptop CPU
wandb login       # saves your key outside the repository; never write keys in code
```

If Windows blocks the `omi-ecg` command, write `python -m omi_ecg` instead. It takes the same arguments.

## Data

Put these files in place, or change the paths in `configs/base.yaml`:

| File | Content |
| --- | --- |
| `data/raw/labels_dev.csv`, `data/raw/labels_test.csv` | `jobID`, `label` (0-3), and optionally `Indikasjon` (STEMI, NSTEMI, UAP or ingen) |
| `data/raw/folds.json` | `{"Fold_1": {"Train": [...], "Val": [...]}, ...}` with row numbers in `labels_dev.csv`, from 0 |
| `data/raw/ecgs/<jobID>.csv` | 10 seconds with 12 leads (I, II, III, aVR, aVL, aVF, V1-V6) at 250, 500 or 1000 Hz |
| `models/12_lead_ECGFounder.pth` | Published ECGFounder weights |

The original labels are merged into three classes. All models are trained and scored on the same patients and labels.

| Label | Meaning | Class |
| --- | --- | --- |
| 0 | Control | 0 |
| 1, 2 | Current routines, urgent evaluation | 1 |
| 3 | Emergent reperfusion (OMI) | 2 |

If the label file has a patient ID, set `data.group_column` to its name. The program then stops if a patient is in both
the training and the validation part of a fold. The confidence intervals also take repeated ECGs into account.

## Find the best model

**1. Tune every combination with the same number of trials.** Only the two ECGFounder models with a binary or ordinal
head have settings that were tuned for that head. Without this step the benchmark favours those two.

The binary and categorical heads use a focal loss, and tuning searches its settings. Eight extra configs keep the plain
loss, so you can see whether the focal loss helps, for both backbones:

* `*_binary_bce.yaml` and `*_categorical_ce.yaml`: binary cross-entropy and cross-entropy.
* `*_binary_weighted_bce.yaml` and `*_categorical_weighted_ce.yaml`: the same, with each class weighted in inverse
  proportion to its prevalence (`head.class_weights: balanced`). The weight of class c is N / (K · N_c): N training
  ECGs, N_c of them in class c, and K classes (2 for binary: not OMI and OMI), as `class_weight="balanced"` in
  scikit-learn. In cross-validation the training ECGs are the training part of each fold; in `omi-ecg final` they are
  all development ECGs. Both include any extra training ECGs. The weights are printed at the start of training.

Their tuning space has no loss settings.

```bash
for config in configs/benchmark/*.yaml; do omi-ecg tune $config; done
```

**2. Cross-validate all fourteen.** A stopped run continues where it was.

```bash
omi-ecg benchmark configs/tuned          # or configs/benchmark for the settings in the repository
```

**3. Read the leaderboard**, in W&B (run `leaderboard`) or in `reports/benchmark/leaderboard.csv` and `.png`.

* `auroc` is the AUROC for OMI against all other patients, averaged over the folds. This is the number to rank by,
  because it means the same for all three heads.
* `difference_to_best` has a 95% confidence interval from the same patients for both models. If the interval includes
  zero, the data do not show which of the two is better. `clearly_worse_than_best` summarises this.
* Also look at AUPRC, the Brier score, and the AUROC for STEMI and NSTEMI separately.
* Sensitivity, specificity, PPV, NPV and the Brier score also depend on the loss, not only on how well a model
  separates the classes. They are measured at the most probable class (P(OMI) ≥ 0.5 for the binary head). Class
  weights raise P(OMI) on purpose: with balanced weights, P(OMI) = 0.5 means an OMI risk of about the OMI prevalence in
  the training ECGs. `alpha` and the focal loss shift it too, but less. A weighted model therefore gets a higher
  sensitivity, a lower specificity and a worse Brier score from its loss alone. Compare those columns only between
  models with the same loss, or at the same specificity. AUROC and AUPRC depend only on the order of the predictions,
  so this shift does not change them.

**4. Test the chosen model once.**

```bash
omi-ecg final configs/tuned/ecgfounder_ordinal.yaml
```

This trains on all development data and saves the weights, test predictions, UMAP and subtype figures.

In W&B, every experiment is a group with one run per fold and a `summary` run with the mean and SD.

## Add the Chongqing data to the training data

[This open dataset](https://doi.org/10.6084/m9.figshare.29925314) (CC0, described in
[Du et al. 2026](https://doi.org/10.1038/s41597-026-07278-0)) has 17,960 labelled ECGs from one hospital. The script
trains the final model with and without them:

```bash
bash scripts/chongqing_experiment.sh "/path/to/Chongqing Medical University Data"
```

Run this from the GCP VM after installing the repository with `pip install -e .`. Pass the extracted dataset directory
that contains `CSV/CSV/train.csv` and `ECG_row_data/row_data/`. Before importing ECGs or starting training, the script
checks those paths, your configured original label/fold files, the original ECG folder, and
`models/12_lead_ECGFounder.pth`. It uses the sampling rate in the base config when it creates the imported ECG array.

The script expects the original folder layout (`CSV/CSV/train.csv` and `ECG_row_data/row_data`). If the label table is
somewhere else, import the data with `--labels` and then run `final` with `configs/ecgfounder_ordinal_chongqing.yaml`:

```bash
omi-ecg import-chongqing ../ChongqingMedicalUniversityData data/external/chongqing --labels ../trainCMUD.csv
omi-ecg final configs/ecgfounder_ordinal_chongqing.yaml
```

Both models are scored on the same patients as before: the five validation folds (`reports/chongqing/leaderboard.csv`)
and the test set (`reports/final/leaderboard.csv`). The Chongqing ECGs are only used for training. Settings
at the end of the command apply to both models, for example `--set seed=1`.

| Class | Included label definition | ECGs used |
| --- | --- | --- |
| 0 | No positive diagnosis or finding | 7,275 |
| 1 | STEMI, NSTEMI, AMI or unstable angina, without OMI | 6,218 |
| 2 | OMI | 1,006 |

The other 3,461 ECGs are left out: 1,680 with another finding but no acute diagnosis (such as PCI, chronic occlusion or
pacemaker), 1,569 acute cases recorded 72 hours or more before angiography, and 212 with a technical problem. The
rules are in `src/omi_ecg/data/chongqing.py`.

Keep in mind:

* **The labels do not mean exactly the same.** OMI is TIMI flow 0 or 1 in that dataset. If your own definition includes
  TIMI 2, such patients are in class 1 there. All Chongqing patients had angiography, so class 0 is not healthy controls.
* **A model trained on these data cannot use them as external validation.** For that, test a model trained without them:

```bash
omi-ecg import-chongqing "/path/to/Chongqing Medical University Data" data/external/chongqing
omi-ecg final configs/benchmark/ecgfounder_ordinal.yaml --weights model.pth --test-data data/external/chongqing
```

* A better score on your own test set does not show that the model works better at other hospitals.

To add another dataset, make a folder with `labels.csv` and `ecgs_500hz.npy` (format in
`src/omi_ecg/data/extra_training.py`) and set `data.extra_train` to it.

### Single-lead model with the Chongqing data

`scripts/single_lead_chongqing.sh` runs the whole process for the single-lead model
(`configs/ecgfounder_ordinal_1lead_chongqing.yaml`, lead I):

1. Tuning on the last fold, with the same search space as the 12-lead ordinal model (20 trials by default). The
   tuned config is saved in `configs/tuned_1lead`, so the 12-lead `omi-ecg benchmark configs/tuned` does not run it.
2. 5-fold cross-validation with the tuned settings.
3. Training on all development ECGs plus the Chongqing ECGs, one test on the test set, and the weights saved as
   `models/ecgfounder_ordinal_1lead_chongqing_tuned/final_model.pth`.

It first imports the Chongqing data if `data/external/chongqing` does not have it. The Chongqing ECGs are only used for
training, as above.

```bash
wget -O models/1_lead_ECGFounder.pth \
    https://huggingface.co/PKUDigitalHealth/ECGFounder/resolve/main/1_lead_ECGFounder.pth
bash scripts/single_lead_chongqing.sh
```

If `1_lead_ECGFounder.pth` is already in the repository folder, link it instead of downloading it again:
`ln -s ../1_lead_ECGFounder.pth models/1_lead_ECGFounder.pth`.

The paths at the top of the script are those of the server. Change them with environment variables, for example
`N_TRIALS=50 bash scripts/single_lead_chongqing.sh`. Results: `reports/benchmark_1lead` (cross-validation) and
`reports/final/ecgfounder_ordinal_1lead_chongqing_tuned` (test set).

The model uses lead I, because the published single-lead ECGFounder was pretrained mainly on lead I: section 2.4 of
the [ECGFounder paper](https://arxiv.org/abs/2410.04133) describes a lead I model, with lead II among the leads
sometimes added during pretraining. The earlier single-lead script used lead II. To compare the two leads:

1. Make a config that extends `ecgfounder_ordinal_1lead_chongqing.yaml` with `preprocessing: {leads: [1]}` (lead II).
   A new file name keeps its tuning and results apart from those of lead I.
2. Run both with `FINAL=false`, for example `FINAL=false CONFIG=configs/<that file>.yaml bash
   scripts/single_lead_chongqing.sh`. This stops after cross-validation, and `reports/benchmark_1lead/leaderboard.csv`
   then compares all models in that folder on the same patients.
3. Run the script again with `FINAL=true` for the chosen lead only. Tuning and cross-validation are not repeated. This
   way the test set is not used to choose the lead.

With one lead, the tuned `preprocessing.minmax` and `preprocessing.zscore_leads` have no effect: the z-score of the
whole ECG that follows them (`preprocessing.zscore`, not tuned) undoes them when there is only one lead. Their values
in the tuned config are therefore arbitrary and should not be reported as tuned choices.

## Other commands

```bash
omi-ecg benchmark configs/benchmark/ecgfounder_*.yaml --set optimizer.lr=0.01   # change any setting
omi-ecg final configs/benchmark/ecgfounder_ordinal.yaml --weights model.pth     # evaluate existing weights
omi-ecg compare                                                                 # rebuild the leaderboard
omi-ecg scan jobs.csv data/raw/ecgs scan.csv                                    # find missing or unusable ECG files
omi-ecg plot-errors reports/final/ecgfounder_ordinal/test_predictions.csv data/raw/ecgs reports/errors
omi-ecg --help
```

For a new experiment, add a YAML file that extends another one and lists only what is different. The functions can also
be imported:

```python
from omi_ecg.config import load_config
from omi_ecg.models.classifier import build_model

config = load_config("configs/benchmark/inceptiontime_ordinal.yaml")
model = build_model(config["model"], config["head"])
```

## Limitations

* Every fold is trained for a fixed number of epochs and scored after the last one, so the validation patients do not
  influence the model. Tuning uses one of the five folds, which makes the cross-validated scores slightly optimistic.
* The test set was used repeatedly in earlier experiments (see [docs/migration.md](docs/migration.md)). Data from
  another hospital would give stronger evidence.
* The confidence intervals cover the selection of patients, not the randomness of training. Repeat the benchmark with
  another `seed` when two models are close.
* Performance can differ between groups, for example by sex, age or hospital. This is not analysed here.
* The subtype clusters are exploratory.

## Privacy

ECGs, label files, predictions and trained weights are personal data or derived from it. They are ignored by git.
W&B receives settings, summary metrics and figures without IDs, but no ECG files or predictions. The final model's
figures include one UMAP point per test patient and mean heartbeats of small groups. Set `wandb.mode: offline` if your
data agreement does not allow this. Weights are only uploaded if you set `wandb.upload_model: true`.

## Contributors

Everyone who has contributed code to this repository. The list updates itself from the commit history.

<a href="https://github.com/Bsingstad/AI-occluded-MI-ECG/graphs/contributors">
  <img src="https://contrib.rocks/image?repo=Bsingstad/AI-occluded-MI-ECG" alt="Contributors" />
</a>

## Use of AI

In December 2026 the repository was restructured with Claude Code (Anthropic, model Claude Opus 5.5). Based on the
original research scripts, the AI tool wrote most of the code now in `src/omi_ecg`, the config files, the tests and this
documentation. It also translated InceptionTime from Keras to PyTorch, designed the benchmark and the statistical
comparison, and wrote the import of the Chongqing data, including the rules for its labels and exclusions. It compared
the new code with the old; the results are in [docs/migration.md](docs/migration.md). The researchers are responsible for the code and its use.
