# From the old scripts to the `omi_ecg` package

78 scripts in the repository root and the old `src` folder were replaced by one package and a set of config files in
December 2026. The old code is at the tag `pre-cleanup`.

## Where to find things now

| Old script | Now |
| --- | --- |
| `coral_ordinal_inference_3class.py` (the final model) | `omi-ecg final configs/benchmark/ecgfounder_ordinal.yaml` |
| `coral_ordinal_inference_3class_1lead.py` | `omi-ecg final configs/ecgfounder_ordinal_1lead.yaml` |
| `binary_5fold.py`, `categorical_5fold.py`, `coral_ordinal_5fold.py`, `tf_inception_5fold.py` | `omi-ecg benchmark configs/benchmark` |
| `binary_inference.py`, `categorical_inference_3class.py`, `tf_inception_inference.py` | `omi-ecg final <config>` |
| `tune_*_optuna*.py`, `model_selection.py` | `omi-ecg tune <config>` |
| `basic_*.py`, `train*.py`, `coral_ordinal_inference.py`, `inception_next_time.py`, `icd10_pytorch.py` | Earlier versions of the above. Make a config file instead of a new script |
| `noric_gcp_ecg_match.py`, `exclude_ecgs.py`, `explore_*.py`, `find_data.py`, `inspect_ecgs_fs.py` | `omi-ecg scan` |
| `make_median_beats.py`, `src/data/ecg/median_beats.py` | `omi_ecg.features.median_beats`, run by `omi-ecg final` |
| `plot_median_*.py`, `nstemi_subtyping.py` | `omi_ecg.visualization.subtyping`, run by `omi-ecg final` |
| `error_analysis.py`, `interpret_misclassified_samples.py` | `omi-ecg plot-errors` |
| `plot_ecgs.py`, `plot_MI_cases.py`, `load_single_ecg.py` | `omi_ecg.visualization.ecg.plot_ecg` |
| `venn_12lead_vs_1lead.py` | `omi_ecg.visualization.performance.plot_detection_overlap` |
| Troponin, stenosis, culprit segment and state-space experiments | [archive](../archive/README.md) |

A `final_model.pth` trained with the old final script can still be used:
`omi-ecg final configs/benchmark/ecgfounder_ordinal.yaml --weights final_model.pth`. Use the same scaling as when it was
trained (see the next section). The program cannot see a difference, and the predictions would be wrong.

## The scaling of the final model

`coral_ordinal_inference_3class.py` scales each lead to 0-1 (min-max), although a comment in the script says that this
setting was "egentlig false" (really false). The trained model `final_model_170926.pth` gives its saved predictions only
when each lead is standardised (z-score) instead. `configs/benchmark/ecgfounder_ordinal.yaml` therefore uses the z-score.
Check that the text of any manuscript describes the same version. To get the min-max version, add to any command:

```bash
--set preprocessing.minmax=true --set preprocessing.zscore_leads=false
```

## Problems found in the earlier experiments

Check whether any of these results are used in a manuscript or presentation.

1. **The categorical 5-fold and tuning results are not valid.** `categorical_5fold.py` and
   `tune_categorical_optuna.py` passed ordinal targets to a loss that expects class targets. Every label (0, 1, 2
   and 3) became class 0. `categorical_inference_3class.py` did not have this error, but gave the OMI class a weight
   of only 0.01, against 0.75 for controls.
2. **The InceptionTime test results are too optimistic.** `tf_inception_inference.py` used the test set to choose
   the best epoch, to lower the learning rate and to stop training.
3. **The old 5-fold scores are too optimistic.** `best_auroc` was the best epoch on the validation fold.
4. **The old scores cannot be compared with each other.** The binary, ordinal and final models used different label
   definitions (two, four and three classes).
5. **Contrastive pre-training did not change the model.** The encoder ran without gradients and the projection head
   was discarded, so none of its 61 weight tensors changed. It was left out of the package.

## Choices that can change results

* AUPRC is now average precision. The main scripts used the trapezoid rule, which is usually slightly higher.
* InceptionTime now runs in PyTorch, so all models share one training loop.
* Two versions of the subtyping script differed in the probability groups used for plotting. The package uses
  0, 0.1, 0.3, 0.5, 0.7, 0.9, 1. The other version used three equal groups. Change `PROBABILITY_BINS` in
  `omi_ecg/visualization/subtyping.py` if you want those.

## How the new code was checked against the old

The researcher trained the final model with the new code on the study data and reports that it matches the best original
model. The other models have not been run on the study data. Of the checks below, the first two used ECGs from the open
Chongqing dataset and the others used simulated ECGs.

| Part | Result |
| --- | --- |
| Predictions of `final_model_170926.pth` for 800 Chongqing ECGs, against the predictions saved earlier | Same class for every ECG; largest difference in probability 0.0012 (the earlier run used 16-bit numbers on a GPU) |
| Reading and filtering of 200 Chongqing ECGs, against the earlier inference script | Same signals; filtered signals differ by at most 0.00006 SD |
| Filters, scaling and standardisation | Same output (difference below 2e-7) |
| ECGFounder with old `final_model.pth` weights | Same output (3e-8) |
| Losses: CORAL, cross-entropy and the focal versions | Same values |
| Full training of the ordinal model (all four stages, a smaller network) | Same loss in every epoch (5e-7) |
| Median beats and waveform features | Identical |
| InceptionTime with the five sets of trained Keras weights | Same output as a separate NumPy version of the network (5e-8). TensorFlow could not run on the computer used, so there was no comparison with Keras itself, and the training was not compared |
