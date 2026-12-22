# Archive

Experiments that the `omi_ecg` package does not cover, and records of earlier runs. They are kept for reference and
**do not run from here**, because the modules they import have been replaced. To run one, check out the code from
before the restructuring (tag `pre-cleanup`).

| File | Content |
| --- | --- |
| `coral_ordinal_inference_3class_tnt.py` | Final model combined with troponin values |
| `basic_tnt_estimation.py` | Estimation of the highest troponin value from the ECG |
| `tf_inception_5fold_troponin.py`, `model_priv.py` | InceptionTime that uses troponin during training only |
| `train_ecg_stenosis.py` | ECGFounder aligned with the degree of stenosis per coronary segment |
| `train_coronary_model.py` | Prediction of the culprit coronary segment |
| `evaluation_results.txt` | Confusion matrices of the culprit segment model |
| `train_sd_pytorch_model.py` | State-space model (S4D) as backbone |
| `coral_ordinal_cumulative_training.py` | Ordinal model trained on a growing number of folds |
| `optuna_trials.csv` | Tuning trials of the ordinal ECGFounder model, with the original four classes |
