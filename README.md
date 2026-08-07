# AI-occluded-MI-ECG

Research code for detecting occluded myocardial infarction (occlusion MI / STEMI-equivalent) and related
coronary artery disease endpoints (culprit segment, stenosis degree) from 12-lead ECG signals using deep
learning (TensorFlow/Keras and PyTorch).

> **Status:** active research repository. Many scripts at the repository root are experimental variants
> (different losses, architectures, or training strategies) kept for comparison and are not all
> maintained equally — see [Repository layout](#repository-layout) below.

## Repository layout

```
src/
  data/
    ecg/         # ECG loading, preprocessing, augmentation, PTB-XL helpers
    labels/      # Label construction and metrics
  models/        # Model definitions, training loop, losses, optimizers, tuning utilities
  visualization/ # Plotting helpers
data/            # raw / interim / processed / external data (not tracked in git)
eval/            # saved model weights used for evaluation
reports/         # generated reports/figures
plot_ecgs/       # example ECG plots
```

The repository root holds many experimental scripts from different iterations of the project. The
sections below describe every Python file, grouped by what it does.

## Script inventory

### Core config/YAML-driven pipeline (TensorFlow, `src/models/model.py` architectures)

| Script | Description |
| --- | --- |
| `train.py` | Canonical CLI entry point; reads a YAML task config, loads ECGs/labels, applies inclusion/exclusion, trains a model and saves it to `./models/`. |
| `train_basic.py` | Config-driven pipeline variant with flat-ECG exclusion, extra signal preprocessing, and cleanlab-based label-quality reporting. |
| `train_balanced_batch.py` | Trains using a balanced batch generator (`BalancedBatchGeneratorECG`/`BalancedBatchGeneratorBinary`) to counter class imbalance during training. |
| `train_balanced_dataset.py` | Trains on a dataset rebalanced up front (`balance_classes_simple`) instead of balancing per-batch. |
| `train_coronary_model.py` | Trains `build_inception_model_coronary` to predict coronary/culprit-vessel labels. |
| `train_coronary_model_improved.py` | Refined version of `train_coronary_model.py` with updated preprocessing/augmentation. |
| `train_final_model.py` | Trains and persists a selected "final" model configuration, saving a fitted `StandardScaler` alongside it. |
| `train_tf_model.py` | General TensorFlow InceptionTime/ConvNeXt training script with wandb logging. |
| `icd10_pytorch.py` | TensorFlow script (name notwithstanding) that trains/evaluates against ICD-10-coded ECG labels. |
| `inception_next_time.py` | Trains `build_inception_model`/`build_convNeXt_model` using the newer augmentation pipeline (`src/data/ecg/augmentation.py`). |
| `inference.py` | Runs a trained TF model (InceptionTime/ConvNeXt) on a held-out test set and reports ROC/AUC. |
| `explore_ecg_size.py` | `train.py` variant used to inspect/validate ECG array shapes (`read_data_shape`) before committing to a training run. |
| `model_selection.py` | Keras-Tuner + cross-validation model search (`src/models/tuning.py`) over the config-driven architectures. |
| `prediction_testset.py` | Loads a trained model and a PTB-XL/held-out test set to produce predictions and ROC-AUC. |

### Foundation-model fine-tuning pipeline (PyTorch, ECGFounder backbone)

| Script | Description |
| --- | --- |
| `binary_5fold.py` | 5-fold CV fine-tuning of the ECGFounder backbone (`ft_12lead_ECGFounder`) for binary occlusion-MI classification, using `AsymmetricFocalLossMultiLabel` and the `AdamMuon` optimizer. |
| `binary_inference.py` | Loads a fine-tuned binary ECGFounder model and evaluates/predicts on new data. |
| `categorical_5fold.py` | 5-fold CV fine-tuning of ECGFounder with a categorical (multi-class) head and `MultiClassFocalLoss`. |
| `categorical_inference_3class.py` | Inference/evaluation of the categorical (3-class) ECGFounder model, with ROC/PR curves and UMAP embedding plots. |
| `coral_ordinal_5fold.py` | 5-fold CV fine-tuning of ECGFounder with a CORAL ordinal-regression head (`CoralFocalLoss`). |
| `coral_ordinal_cumulative_training.py` | CORAL ordinal fine-tuning using a cumulative training strategy across folds. |
| `coral_ordinal_inference.py` | Inference/evaluation for the CORAL ordinal ECGFounder model. |
| `coral_ordinal_inference_3class.py` | Inference/evaluation for the CORAL ordinal model collapsed to 3 severity classes. |
| `train_ecg_stenosis.py` | ECGFounder + coronary-stenosis alignment training: MI classification loss + a CLIP-style InfoNCE alignment loss + an auxiliary stenosis-regression MSE loss (see the file's own docstring for the full architecture). |
| `model_test.py` | Small smoke-test script that loads the ordinal ECGFounder model and checks it runs end-to-end. |

### Hyperparameter tuning (Optuna / Keras-Tuner)

| Script | Description |
| --- | --- |
| `tune_binary_optuna.py` | Optuna search over hyperparameters for the binary ECGFounder fine-tuning task. |
| `tune_categorical_optuna.py` | Optuna search for the categorical ECGFounder fine-tuning task. |
| `tune_coral_optuna.py` | Optuna search for the CORAL ordinal ECGFounder fine-tuning task. |
| `tune_coral_optuna_new.py` | Updated/second version of the CORAL ordinal Optuna search. |
| `tune_tf_optuna.py` | Optuna search for the TensorFlow InceptionTime model's hyperparameters. |
| `inspect_optuna.py` | Loads a saved Optuna study (`sqlite:///ecg_ordinal_optuna.db`) and filters/inspects completed trials. |
| `plot_tuning.py` | Plots metrics extracted from Keras-Tuner trial folders (via `src/visualization/visualize_tuning.py`). |

### TensorFlow InceptionTime pipeline (standalone)

| Script | Description |
| --- | --- |
| `tf_inception_5fold.py` | 5-fold CV training of a TF InceptionTime model with asymmetric focal loss and dynamic-threshold evaluation. |
| `tf_inception_inference.py` | Inference/evaluation of a trained TF InceptionTime model, including UMAP plots of embeddings. |

### Early/experimental PyTorch scripts (the "basic_*" family — cleanlab + UMAP based)

| Script | Description |
| --- | --- |
| `basic_pytorch.py` | Baseline PyTorch binary occlusion-MI classifier with cleanlab label-quality checks and a wandb hyperparameter sweep. |
| `basic_pytorch_improved.py` | Improved/tuned version of `basic_pytorch.py`. |
| `basic_pytorch_balanced.py` | Binary classifier trained with a `WeightedRandomSampler` for class balance. |
| `basic_pytorch_categorical.py` | Multi-class (categorical) variant of the basic PyTorch pipeline. |
| `basic_pytorch_categorical_inference.py` | Inference script for the categorical basic-PyTorch model. |
| `basic_categorical_inference_improve.py` | Refined inference/label-quality-review script for the categorical model (cleanlab `find_label_issues`, `OutOfDistribution`). |
| `basic_pytorch_inference.py` | Inference script for the baseline binary basic-PyTorch model. |
| `basic_pytorch_inference_improved.py` | Inference for `basic_pytorch_improved.py`; adds cleanlab label-quality scoring. |
| `basic_pytorch_inference_old.py` | Earlier/legacy version of the binary inference script, kept for reference. |
| `basic_pytorch_ordinal.py` | Ordinal (CORAL-style) variant of the basic PyTorch pipeline. |
| `basic_pytorch_ordinal_inference.py` | Inference script for the ordinal basic-PyTorch model. |
| `basic_pytorch_ordinal_inference_improved.py` | Refined inference script for the ordinal model. |
| `basic_pytorch_ordinal_unfreeze.py` | Ordinal training variant that progressively unfreezes backbone layers. |
| `basic_pytorch_triplet_loss.py` | Trains an embedding model with triplet loss, then a binary occlusion-MI head on top of the learned embeddings. |
| `basic_contrastive.py` | Contrastive-learning training script for ECG embeddings. |
| `basic_contrastive_inference.py` | Trains the contrastive model and evaluates it on a held-out test set in one run. |
| `basic_contrastive_ordinal.py` | Combines contrastive pretraining with an ordinal classification head. |
| `basic_contrastive_ordinal_v2.py` | Second iteration of the contrastive + ordinal approach. |
| `contrastive_stemi_nstemi.py` | Contrastive model trained to separate STEMI vs. NSTEMI presentations. |
| `contrastive_stemi_nstemi_balanced.py` | Class-balanced version of the STEMI/NSTEMI contrastive script. |
| `train_sd_pytorch_model.py` | Trains an S4D (diagonal structured state-space) sequence model (`S4ECGClassifier`) as an alternative to the CNN/foundation-model backbones. |

### Data exploration & matching utilities

| Script | Description |
| --- | --- |
| `exclude_ecgs.py` | Flags recordings with problematic/known ECG lengths (e.g. 66000-sample recordings) for exclusion. |
| `explore_included_ecg_values.py` | Scans included ECGs for all-zero-value recordings (sensor/export failures). |
| `find_data.py` | CLI tool that searches a data folder for ECGs matching entries in a label file. |
| `inspect_ecgs_fs.py` | Plots a histogram of heart rate grouped by ECG sampling length. |
| `inspect_folds.py` | Prints train/validation sample counts for each fold in a saved grouped k-fold split JSON. |
| `noric_gcp_ecg_match.py` | Matches local ECG files on disk against a NORIC/GCP job-ID list and records their sample lengths. |
| `load_single_ecg.py` | Loads and plots a single 12-lead ECG file by name, for ad-hoc inspection. |
| `error_analysis.py` | Renders false-negative ECGs (from a saved test-results CSV) to PNGs for manual review. |
| `interpret_misclassified_samples.py` | Inspects/plots ECGs the model misclassified, using the InceptionTime hyperparameter constants. |

### Plotting & visualization

| Script | Description |
| --- | --- |
| `plot_ecgs.py` | Loads and plots a specific raw 12-lead ECG recording by filename. |
| `plot_MI_cases.py` | Plots 12-lead ECGs for confirmed MI cases from the label file. |
| `plot_median_beats.py` | Computes and plots the median heartbeat waveform per lead for a recording. |
| `plot_median_beat_category.py` | Median-beat plotting grouped/colored by class category. |
| `plot_median_beats_OMI.py` | Median-beat plotting focused on occlusion-MI (OMI) vs. non-OMI cases, with baseline-wander filtering. |
| `plot_median_beats_class.py` | Median-beat plotting split out per predicted/true class. |
| `plot_median_beats_probability.py` | Median-beat plotting colored/annotated by predicted probability. |
| `plot_single_median_beat.py` | Plots the median beat for a single chosen ECG. |

### `src/` package

**`src/data/ecg/`**
| Module | Description |
| --- | --- |
| `augmentation.py` | Signal augmentation/preprocessing: scaling, standardization, baseline-wander removal, notch/lowpass filtering, noise injection, random time-shift, and a PyTorch `Dataset`/`DataLoader` builder for augmented ECGs. |
| `load_data.py` | ECG loading from disk, `BalancedBatchGeneratorECG`/`BalancedBatchGeneratorBinary` Keras sequence generators, a generic `batch_generator`, k-fold split file reading, and the PyTorch `ECGDataset`. |
| `preprocess.py` | Label-file parsing, ECG-ID/label merging, per-task inclusion/exclusion criteria, label preprocessing, and YAML config loading. |
| `ptbxl.py` | Helpers for loading and evaluating on the public PTB-XL/ICBEB datasets (label aggregation, optimal-threshold search, challenge metrics). |

**`src/data/labels/`**
| Module | Description |
| --- | --- |
| `make_labels.py` | Label-construction script (currently empty/placeholder). |
| `metrics.py` | `compute_metrics` helper for per-class evaluation metrics. |

**`src/models/`**
| Module | Description |
| --- | --- |
| `foundation_model.py` | The ECGFounder backbone (`Net1D`, `BasicBlock`, `BasicStage`) plus `ft_12lead_ECGFounder`/`_categorical`/`_ordinal` fine-tuning wrappers, evaluation utilities (bootstrap CI, dynamic-threshold search), and checkpointing helpers. |
| `inference.py` | Currently empty. |
| `losses.py` | Custom losses: asymmetric focal loss (PyTorch and TensorFlow), multi-class focal loss, and CORAL ordinal focal loss. |
| `model.py` | TensorFlow model builders: InceptionTime (`build_inception_model`, plus a coronary-specific variant), ConvNeXt1D, and xResNet101. |
| `model_new.py` | A newer/alternate InceptionTime-style builder with squeeze-excite blocks and temporal attention. |
| `optimizers.py` | The Muon optimizer and an `AdamMuon` hybrid optimizer. |
| `train_model.py` | `run_training`, the shared training-loop entry point used by the config-driven (`train.py`-style) scripts. |
| `tuning.py` | Keras-Tuner `model_builder`/`build_model` and a `cross_val_score` helper used by `model_selection.py`. |
| `utils.py` | Misc utilities: date formatting, data loading, and reading the best hyperparameters found by a tuning run. |

**`src/visualization/`**
| Module | Description |
| --- | --- |
| `visualize.py` | Plotting helpers: ROC/PR curves, confusion-matrix heatmaps, and 12-lead ECG plotting (to screen or to a file). |
| `visualize_tuning.py` | `extract_trial_data_safe`, used by `plot_tuning.py` to pull metrics out of Keras-Tuner trial directories. |

## Setup

This project uses TensorFlow and PyTorch. `requirements.txt` is currently empty — install the
dependencies your chosen script needs (TensorFlow/Keras, PyTorch, scikit-learn, PyYAML, Optuna, pandas,
numpy) into your environment before running anything.

## Usage

### Training

The canonical entry point is `train.py`, which reads a YAML config describing the task, loads ECGs and
labels, applies inclusion/exclusion criteria, trains a model, and saves it under `./models/`.

```bash
python train.py -d data_folder -l label_file_path -c config_file -p hyperparam_folder -r results_folder -m model_folder -t task
```

Example with real paths used during development:

```bash
python train.py \
  -d "../../bjorn_jostein_singstad/data/npy_ecg_ahus_100hz/" \
  -l "../../bjorn_jostein_singstad/labels.csv" \
  -c "./configs/task1.yaml" \
  -p "../bayesian_tuning/" \
  -r "../Results/" \
  -m "../Models/" \
  -t "task1"
```

Arguments:
| Flag | Description |
| --- | --- |
| `-d` | Folder containing the ECG data (`.npy` files) |
| `-l` | Path to the label CSV file |
| `-c` | Path to the task/model config YAML file |
| `-p` | Folder containing hyperparameter tuning results |
| `-r` | Folder to write results to |
| `-m` | Folder to save trained models to |
| `-t` | Task name, matching a key in the config file (default: `task1`) |
| `-n` | Model name suffix used when saving (default: `model1`) |

The other `train_*.py` and `basic_*.py` scripts at the repository root implement alternative
training setups (e.g. contrastive learning, ordinal/CORAL loss, balanced batching); check each
script's `argparse` section for its specific options.

### Prediction / evaluation on a test set

```bash
python prediction_testset.py -d "../npy_ecg_ahus_100hz/" -s "ahus" -l "../labels_test.csv" -t "task1"
```

## Data notes

ECG signals used during development were split by dataset/sampling-rate as follows:

- **Held out for testing:** signal group `66000` — has a test segment at the end of the timeseries
  (n=9451, 500Hz/11s or 550Hz/10s)
- **Included in train and test:** groups `30000` (n=1187, 250Hz), `60000` (n=27697, 500Hz), and
  `120000` (n=147448, 1000Hz)
- **Excluded:** 715 recordings total

Raw data paths are environment-specific and not included in this repository; see `find_data.py` and
`exclude_ecgs.py` for how inclusion/exclusion is derived.
