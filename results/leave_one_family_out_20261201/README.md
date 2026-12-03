# Leave-one-family-out and duplicate removal — 2026-12-01 (rows 4m, 4n, 4p, 4q)

Xingkai. Development subjects only (68 subjects, 133 recordings, 360,621 epochs); the
hold-out subjects were never loaded. P1 preprocessing, seed 0, and the five subject-wise
folds saved in `results/real__P1_20261029T161038916244Z/checkpoint_manifest.json`
(the fold plan of row 2j), so every number here is paired with rows 2j and 4a–4l.

## What was run

The rule was written down before any score was seen: see [PROTOCOL.md](PROTOCOL.md).

1. **Duplicate removal (4m).** Inside each training fold, walk the 119 features in the order
   baseline, Lucas, Lili, new, and drop a feature when its absolute Spearman ρ with an already
   kept feature is ≥ 0.95 pooled and ≥ 0.90 in every stage. 93–97 features remain per fold.
   The lists are in `dedup_features.json`.
2. **Nested family selection (4n).** Family contributions are measured with an inner 3-fold
   split of the training subjects only; families are dropped while the loss stays within
   1 SE. Outer predictions are stored as `rf__selected`.
3. **Leave-one-family-out (4p, 4q), descriptive.** From each fold's deduplicated set, remove
   one of 11 families at a time and score the outer test fold. Random Forest (supplied
   baseline pipeline, 200 trees), class-weighted XGBoost, logistic regression and RBF-SVM
   (fitted on the same 30,000 random training epochs per fold for every feature set). These
   runs use the evaluation folds and were **not** used to choose features.

Families: baseline 11, Lucas 6, moments 6, sigma envelope 4, spindles 4, slow waves 6,
K-complex 6, new Fpz 19, new Pz 25, new EOG 28, new EMG 4.

## Main result

κ lost when the family is removed (mean of paired per-subject differences, SD across 68
subjects). Positive means the model is worse without the family.

| Family removed | Random Forest | XGBoost | Logistic regression | RBF-SVM |
|---|---|---|---|---|
| new EOG | +0.0154 (0.024) | +0.0134 (0.021) | +0.0155 (0.032) | +0.0158 (0.029) |
| moments | +0.0045 (0.010) | +0.0090 (0.014) | +0.0027 (0.008) | +0.0052 (0.011) |
| new Fpz | +0.0033 (0.013) | +0.0054 (0.015) | +0.0042 (0.016) | +0.0051 (0.014) |
| new Pz | +0.0022 (0.042) | +0.0051 (0.036) | +0.0097 (0.038) | +0.0136 (0.034) |
| sigma envelope | +0.0008 (0.006) | +0.0043 (0.012) | +0.0041 (0.019) | +0.0052 (0.014) |
| baseline | +0.0022 (0.007) | −0.0011 (0.009) | −0.0009 (0.017) | −0.0016 (0.028) |
| slow waves | +0.0004 (0.007) | +0.0010 (0.005) | −0.0005 (0.006) | +0.0008 (0.005) |
| Lucas | −0.0001 (0.005) | +0.0002 (0.003) | +0.0019 (0.008) | +0.0004 (0.004) |
| K-complex | −0.0003 (0.005) | +0.0001 (0.003) | +0.0006 (0.004) | +0.0000 (0.004) |
| spindles | −0.0008 (0.005) | +0.0002 (0.003) | +0.0003 (0.003) | +0.0001 (0.003) |
| new EMG | −0.0001 (0.006) | +0.0004 (0.003) | −0.0019 (0.008) | −0.0003 (0.007) |

No family's effect is larger than its SD in any model. Families overlap (for example the
baseline band powers and the new log band powers), so a small value means the family can
be replaced by the others, not that it carries no information. All values, with macro-F1,
N1 recall and the number of subjects worse without each family, are in `summary.csv`.

## Files

| File | Content |
|---|---|
| `PROTOCOL.md` | The selection rule, fixed before scoring |
| `predictions.npz` | Out-of-fold stage predictions for every development epoch: arrays `<model>__<feature set>` (models `rf`, `xgb`, `logreg`, `svm`; sets `all119`, `dedup`, `no_<family>`, and `selected` for `rf`), coded by `stage_codes` (W, N1, N2, N3, REM), plus `y_true`, `subject`, `recording`, `epoch`, `fold` and `in_sleep_period` (first to last expert non-Wake epoch ± 60 epochs) |
| `per_subject.csv` | Per-subject κ, macro-F1, balanced accuracy and N1 recall for every model and feature set |
| `summary.csv` | Leave-one-family-out summary for each model, and the deduplicated set against all 119 |
| `dedup_features.json` | Feature order, family of each feature, and the kept features and test subjects of each fold |
| `logs/` | Console logs of the runs. In `lofo_models.log` the SVM pool failed on the first attempt (argument parsing in the worker processes); it was fixed and the SVM part was rerun (`lofo_svm.log`). Finished folds were checkpointed and not recomputed |

## Code

`scripts/leave_one_family_out/` holds the scripts exactly as they were run
(`run.py`: data assembly, duplicate removal, nested selection and Random Forest runs;
`lofo_models.py`: the other three models; `score.py`, `score_models.py`: scoring) and
`export_results.py`, which wrote the files above from the run checkpoints.

They ran from a working folder that also held the 43-feature extraction (`parts43/`) and
the 76 new features (`new/all.pkl`, extracted with the code now in
`tests/test_features_all2.py`); `run.py` merges these into one 360,621 × 119 matrix and
checks that every epoch and label matches. Those inputs (about 900 MB) and the 366 MB
merged matrix are not committed. To rerun, recreate that folder layout and adjust the paths
at the top of `run.py`.

Checks done: the Random Forest `all119` predictions agree with `results/model_feature_grid_20261201/rf_119`
epoch for epoch, and the XGBoost and logistic regression `all119` predictions agree with their grid runs.
The SVM draws of 30,000 training epochs differ from the grid's, giving about 96% agreement, so the
SVM numbers here should be compared with each other only.
