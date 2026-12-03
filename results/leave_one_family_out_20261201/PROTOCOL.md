# Fixed before any score was seen (2026-12-01, 12:36 local)
Data: 68 development subjects, 119 features, P1; hold-out files never opened. Outer folds: saved fold plan of real__P1_20261029T161038916244Z.
Model: supplied baseline pipeline (StandardScaler + RandomForest, balanced, seed 0); 200 trees on outer folds, 100 trees in inner folds.
Families (11): baseline 11, lucas 6, moments 6, sigma_env 4, spindles 4, slow_waves 6, k_complex 6, new_fpz 19, new_pz 25, new_eog 28, new_emg 4.
In each outer training fold only:
1. Dedup (no labels needed except stage-wise check on training epochs): walk features in order baseline, Lucas, Lili, new; drop a feature when |Spearman| >= 0.95 pooled AND >= 0.90 in every stage against an already kept feature.
2. Inner 3-fold by subject (sorted subjects, index mod 3). Train on every 3rd epoch, score all inner-test epochs. Score = per-subject Cohen kappa (and macro-F1).
3. Contribution of family f = mean per-subject kappa(full) - kappa(without f).
4. Drop families in order of ascending contribution, cumulatively, stopping before the first set whose mean paired loss vs full exceeds 1 SE (SD/sqrt(n)) in kappa OR in macro-F1.
5. Refit on the whole outer training fold (200 trees) with the remaining features and score the outer test fold once.
Reported: full-119, dedup, nested-selected, plus descriptive leave-one-family-out of the dedup set on the outer folds (not used for selection).
