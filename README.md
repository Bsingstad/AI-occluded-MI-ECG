# OMI detection from the 12-lead ECG

Deep learning models that detect occlusion myocardial infarction (OMI) from a 12-lead ECG. The repository compares two
backbones (ECGFounder and InceptionTime) with three classification heads (binary, categorical and ordinal), using
5-fold cross-validation and Weights & Biases (W&B). ECGFounder with the ordinal head is the final model of the study.

This is research code. It is not a medical device and must not be used for patient care.

## Layout

```
configs/            experiments; base.yaml explains every setting
  benchmark/        the six combinations of backbone and head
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

```bash
for config in configs/benchmark/*.yaml; do omi-ecg tune $config; done
```

**2. Cross-validate all six.** A stopped run continues where it was.

```bash
omi-ecg benchmark configs/tuned          # or configs/benchmark for the settings in the repository
```

**3. Read the leaderboard**, in W&B (run `leaderboard`) or in `reports/benchmark/leaderboard.csv` and `.png`.

* `auroc` is the AUROC for OMI against all other patients, averaged over the folds. This is the number to rank by,
  because it means the same for all three heads.
* `difference_to_best` has a 95% confidence interval from the same patients for both models. If the interval includes
  zero, the data do not show which of the two is better. `clearly_worse_than_best` summarises this.
* Also look at AUPRC, the Brier score, and the AUROC for STEMI and NSTEMI separately.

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

## Add troponin (late fusion)

`configs/ecgfounder_ordinal_troponin.yaml` is the final model with troponin added to its output. Where troponin was
not measured, it uses the troponin that a second, ECG-only ECGFounder predicts. Set the name of your troponin column
in both config files (`troponin_1h` in the files), then:

```bash
omi-ecg troponin configs/ecgfounder_troponin.yaml                 # the ECG-only troponin model, 5 folds + all data
omi-ecg benchmark configs/benchmark/ecgfounder_ordinal.yaml configs/ecgfounder_ordinal_troponin.yaml
omi-ecg final configs/ecgfounder_ordinal_troponin.yaml
```

`omi-ecg troponin` splits the training patients of every fold in two. A share of the patients with a measured
troponin (`troponin.share`, default 0.5) trains that fold's troponin model. All other training ECGs, including the
extra training ECGs if `data.extra_train` is set, train the fusion model. So every troponin prediction that the
fusion model sees, in training, validation and testing, comes from a model that did not train on that patient. The
final model is split the same way over all development ECGs. Use the same data settings (labels, folds,
`group_column`, `extra_train`) for both commands; the program stops if the split does not match the folds.

The fusion model sees the measured value when there is one, otherwise the prediction, together with a flag that says
which. `troponin.dropout` replaces a share of the measured values with the prediction during training, so the model
also learns to use predictions for ECGs like those with a measured value. Try a few values, such as 0, 0.2 and 0.5,
and compare them in the benchmark.

Keep in mind when you read the results:

* **If a class was defined with troponin**, such as troponin-negative controls, the model partly learns that
  definition, and `auroc` favours it. Then compare the models with `auroc_vs_acute` (OMI against acute cases without
  OMI) in the leaderboard. `vs_acute_clearly_worse_than_best` is its paired comparison.
* **Whether troponin was measured can itself tell the class.** The program prints how well troponin alone, and the
  flag alone, separate the classes. `troponin_measured/omi_auroc` and `troponin_predicted/omi_auroc` in each fold's
  `metrics.json` give the results for the two groups of ECGs. They exist only for the fusion model; for the model
  without troponin, compute them from its `predictions.csv` (`row` is the row in the label file).
* **The fusion model trains on fewer ECGs** than the model without troponin, because the troponin model's patients
  are left out. This works against the fusion model, so a gain is not caused by more training data.
* Extra training ECGs, such as the Chongqing data, have no measured troponin, so they always use the prediction. If
  they make up most of the ECGs without troponin, the flag also tells the hospital.
* **Troponin measured after the ECG** is not available when the ECG is read. Describe in the paper at what moment
  the model is meant to be used.
* Where troponin is missing, the model uses only the ECG, through two networks. Part of any gain there can come from
  combining two models rather than from troponin.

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

## Use of AI

In December 2026 the repository was restructured with Claude Code (Anthropic, model Claude Opus 5.5). Based on the
original research scripts, the AI tool wrote most of the code now in `src/omi_ecg`, the config files, the tests and this
documentation. It also translated InceptionTime from Keras to PyTorch, designed the benchmark and the statistical
comparison, and wrote the import of the Chongqing data, including the rules for its labels and exclusions. For the
troponin fusion, the researcher chose to use predicted troponin where it is missing, the peak within 1 hour of the ECG,
fusion trained end to end, and splitting the training patients of each fold between the troponin model and the
classifier. The AI tool designed and wrote the rest: how troponin is added to the output of the head, the
measured/predicted flag, the ECG-only troponin model (log scale, Huber loss), `troponin.dropout`, the metrics
`auroc_vs_acute` and `troponin_*/omi_auroc`, and the advice on reading them. It compared the new code with the old; the
results are in [docs/migration.md](docs/migration.md). The researchers are responsible for the code and its use.
