from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# Configuration
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RESULTS_DIR = PROJECT_ROOT / "results"

CSV_PATH = RESULTS_DIR / "sleepedf_features_20261130_193625.csv"

OUTPUT_DIR = RESULTS_DIR / "feature_analysis_20261130_193625"

STAGES = ["W", "N1", "N2", "N3", "REM"]

HOLDOUT_SUBJECTS = {
    "SC408", "SC416", "SC424", "SC432", "SC440",
    "SC448", "SC456", "SC464", "SC472", "SC480",
}


# ============================================================
# Feature families
# ============================================================

FEATURE_FAMILIES = {
    "existing": [
        "eeg_rel_delta",
        "eeg_rel_sigma",
        "eeg_sef_95",
        "eeg_zcr",
        "eeg_dwt_d2_energy",
        "emg_wl",
    ],

    "statistical_moments": [
        "fpz_skew",
        "fpz_kurt",
        "pz_skew",
        "pz_kurt",
        "eog_skew",
        "eog_kurt",
    ],

    "sigma_envelope": [
        "fpz_sigma_hilbert_env_mean",
        "fpz_sigma_hilbert_env_p95",
        "pz_sigma_hilbert_env_mean",
        "pz_sigma_hilbert_env_p95",
    ],

    "sleep_spindles": [
        "fpz_spindle_hilbert_count",
        "fpz_spindle_hilbert_frac",
        "pz_spindle_hilbert_count",
        "pz_spindle_hilbert_frac",
    ],

    "slow_waves": [
        "fpz_sw_frac75",
        "fpz_sw_frac_rel",
        "fpz_sw_log_ptp",
        "pz_sw_frac75",
        "pz_sw_frac_rel",
        "pz_sw_log_ptp",
    ],

    "k_complexes": [
        "fpz_kc_count",
        "fpz_kc_max_amp",
        "fpz_kc_spindle",
        "pz_kc_count",
        "pz_kc_max_amp",
        "pz_kc_spindle",
    ],
}


FEATURE_COLUMNS = [
    feature
    for features in FEATURE_FAMILIES.values()
    for feature in features
]


METADATA_COLUMNS = [
    "stage",
    "flag_broken",
    "flag_clipping",
    "recording",
    "subject",
    "epoch",
]


# ============================================================
# Dataset loading
# ============================================================

def load_feature_dataset(csv_path: Path) -> pd.DataFrame:
    """
    Load the extracted Sleep-EDF feature dataset.

    Parameters
    ----------
    csv_path : Path
        Path to the feature CSV file.

    Returns
    -------
    pd.DataFrame
        Dataset containing numerical features and metadata.
    """

    csv_path = Path(csv_path)

    if not csv_path.is_file():
        raise FileNotFoundError(
            f"Feature dataset not found: {csv_path}"
        )

    print("\n" + "=" * 70)
    print("LOADING FEATURE DATASET")
    print("=" * 70)

    print(f"Input file: {csv_path}")

    df = pd.read_csv(csv_path)

    print(f"Dataset shape: {df.shape}")

    return df


# ============================================================
# Dataset integrity checks
# ============================================================

def validate_feature_dataset(df: pd.DataFrame) -> None:
    """
    Validate the structure and integrity of the feature dataset.

    Checks include:
    - Expected feature and metadata columns.
    - Numerical feature types.
    - Missing and infinite values.
    - Duplicate epochs.
    - Valid sleep-stage labels.
    - Valid quality-control flags.
    - Exclusion of holdout subjects.
    """

    print("\n" + "=" * 70)
    print("DATASET INTEGRITY CHECKS")
    print("=" * 70)

    # Check that the dataset is not empty
    if df.empty:
        raise ValueError("The dataset is empty.")

    # Check expected columns
    expected_columns = FEATURE_COLUMNS + METADATA_COLUMNS

    missing_columns = [
        col for col in expected_columns
        if col not in df.columns
    ]

    unexpected_columns = [
        col for col in df.columns
        if col not in expected_columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing columns: {missing_columns}"
        )

    if unexpected_columns:
        raise ValueError(
            f"Unexpected columns: {unexpected_columns}"
        )

    print("[PASS] All expected columns are present.")

    # Check feature inventory
    if len(FEATURE_COLUMNS) != 32:
        raise ValueError(
            "Expected exactly 32 features."
        )

    if len(FEATURE_COLUMNS) != len(set(FEATURE_COLUMNS)):
        raise ValueError(
            "Duplicate feature names in FEATURE_FAMILIES."
        )

    print("[PASS] 32 unique features identified.")

    # Check numerical feature types
    non_numeric_columns = [
        col for col in FEATURE_COLUMNS
        if not pd.api.types.is_numeric_dtype(df[col])
    ]

    if non_numeric_columns:
        raise TypeError(
            f"Non-numerical features: {non_numeric_columns}"
        )

    print("[PASS] All features are numerical.")

    # Check missing values
    missing_values = df.isna().sum()

    if missing_values.sum() > 0:
        raise ValueError(
            "Missing values detected:\n"
            f"{missing_values[missing_values > 0]}"
        )

    print("[PASS] No missing values.")

    # Check infinite values
    feature_values = df[FEATURE_COLUMNS].to_numpy(
        dtype=float
    )

    n_infinite = int(
        np.isinf(feature_values).sum()
    )

    if n_infinite > 0:
        raise ValueError(
            f"{n_infinite} infinite feature values detected."
        )

    print("[PASS] No infinite values.")

    # Check duplicate epochs
    n_duplicates = int(
        df.duplicated(
            subset=["recording", "epoch"]
        ).sum()
    )

    if n_duplicates > 0:
        raise ValueError(
            f"{n_duplicates} duplicate epochs detected."
        )

    print("[PASS] No duplicate recording-epoch pairs.")

    # Check recording-subject consistency
    subjects_per_recording = (
        df.groupby("recording")["subject"].nunique()
    )

    if (subjects_per_recording != 1).any():
        raise ValueError(
            "A recording is associated with multiple subjects."
        )

    print("[PASS] Consistent recording-subject identifiers.")

    # Check sleep-stage labels
    observed_stages = set(df["stage"].unique())

    invalid_stages = observed_stages - set(STAGES)

    if invalid_stages:
        raise ValueError(
            f"Invalid sleep stages: {invalid_stages}"
        )

    print("[PASS] Valid sleep-stage labels.")

    # Check quality-control flags
    for flag in ["flag_broken", "flag_clipping"]:

        if not df[flag].isin([True, False]).all():
            raise ValueError(
                f"Invalid values in {flag}."
            )

    print("[PASS] Valid quality-control flags.")

    # Check holdout exclusion
    observed_subjects = set(df["subject"].unique())

    holdout_overlap = (
        observed_subjects & HOLDOUT_SUBJECTS
    )

    if holdout_overlap:
        raise ValueError(
            f"Holdout subjects detected: {holdout_overlap}"
        )

    print("[PASS] No holdout subjects detected.")

    print("\nAll dataset integrity checks passed.")


# ============================================================
# Dataset overview
# ============================================================

def print_dataset_overview(df: pd.DataFrame) -> None:
    """
    Display the main characteristics of the feature dataset.
    """

    print("\n" + "=" * 70)
    print("DATASET OVERVIEW")
    print("=" * 70)

    n_epochs = len(df)
    n_subjects = df["subject"].nunique()
    n_recordings = df["recording"].nunique()

    total_hours = n_epochs * 30 / 3600

    print(f"Subjects:       {n_subjects:,}")
    print(f"Recordings:     {n_recordings:,}")
    print(f"Epochs:         {n_epochs:,}")
    print(f"Features:       {len(FEATURE_COLUMNS)}")
    print(f"Metadata:       {len(METADATA_COLUMNS)}")
    print(f"Duration:       {total_hours:,.2f} hours")

    # Feature families
    print("\nFeature families:")

    for family, features in FEATURE_FAMILIES.items():
        print(f"  {family:<25} {len(features):>3}")

    # Sleep-stage distribution
    stage_counts = (
        df["stage"]
        .value_counts()
        .reindex(STAGES, fill_value=0)
    )

    stage_distribution = pd.DataFrame({
        "epochs": stage_counts,
        "percentage": 100 * stage_counts / n_epochs,
    })

    print("\nSleep-stage distribution:")

    print(
        stage_distribution.to_string(
            float_format=lambda x: f"{x:.2f}"
        )
    )

    # Quality-control overview
    broken_mask = df["flag_broken"].astype(bool)
    clipping_mask = df["flag_clipping"].astype(bool)

    flagged_mask = broken_mask | clipping_mask
    clean_mask = ~flagged_mask

    n_broken = int(broken_mask.sum())
    n_clipping = int(clipping_mask.sum())

    n_both = int(
        (broken_mask & clipping_mask).sum()
    )

    n_flagged = int(flagged_mask.sum())
    n_clean = int(clean_mask.sum())

    print("\nQuality-control overview:")

    print(f"  Broken epochs:       {n_broken:,}")
    print(f"  Clipping epochs:     {n_clipping:,}")
    print(f"  Both flags:          {n_both:,}")
    print(f"  Total flagged:       {n_flagged:,}")
    print(f"  Unflagged epochs:    {n_clean:,}")

    print(
        f"  Flagged percentage:  "
        f"{100 * n_flagged / n_epochs:.4f}%"
    )

    print(
        f"  Unflagged percentage:"
        f" {100 * n_clean / n_epochs:.4f}%"
    )

# ============================================================
# Global descriptive statistics
# ============================================================

def compute_descriptive_statistics(
    df: pd.DataFrame,
    output_dir: Path,
) -> pd.DataFrame:
    """
    Compute global descriptive statistics for all features.

    Statistics are calculated across all epochs, including
    epochs flagged by quality control.

    Parameters
    ----------
    df : pd.DataFrame
        Validated feature dataset.

    output_dir : Path
        Directory used to save the statistical results.

    Returns
    -------
    pd.DataFrame
        Descriptive statistics for each feature.
    """

    print("\n" + "=" * 70)
    print("GLOBAL DESCRIPTIVE STATISTICS")
    print("=" * 70)

    features = df[FEATURE_COLUMNS]

    # Basic descriptive statistics
    stats = features.describe(
        percentiles=[0.01, 0.25, 0.50, 0.75, 0.99]
    ).T

    # Rename columns
    stats = stats.rename(columns={
        "25%": "q1",
        "50%": "median",
        "75%": "q3",
        "1%": "p1",
        "99%": "p99",
    })

    # Interquartile range
    stats["iqr"] = stats["q3"] - stats["q1"]

    # Distribution shape
    stats["skewness"] = features.skew()

    stats["excess_kurtosis"] = features.kurt()

    # Percentage of exact zero values
    stats["zero_percentage"] = (
        features.eq(0).mean() * 100
    )

    # Add feature family
    feature_to_family = {
        feature: family
        for family, family_features in FEATURE_FAMILIES.items()
        for feature in family_features
    }

    stats.insert(
        0,
        "family",
        stats.index.map(feature_to_family),
    )

    # Reorder columns
    stats = stats[
        [
            "family",
            "count",
            "mean",
            "std",
            "min",
            "p1",
            "q1",
            "median",
            "q3",
            "p99",
            "max",
            "iqr",
            "skewness",
            "excess_kurtosis",
            "zero_percentage",
        ]
    ]

    stats["count"] = stats["count"].astype(int)

    stats.index.name = "feature"

    # Save results
    output_path = (
        output_dir / "global_descriptive_statistics.csv"
    )

    stats.to_csv(output_path)

    # Display a compact summary
    display_columns = [
        "mean",
        "std",
        "median",
        "iqr",
        "min",
        "max",
        "zero_percentage",
    ]

    print(
        stats[display_columns].to_string(
            float_format=lambda x: f"{x:.6g}"
        )
    )

    print(f"\nStatistics saved to: {output_path}")

    return stats

# ============================================================
# Stage-wise descriptive statistics
# ============================================================

def compute_stage_statistics(
    df: pd.DataFrame,
    output_dir: Path,
) -> pd.DataFrame:
    """
    Compute descriptive feature statistics separately
    for each sleep stage.

    All epochs are included, including QC-flagged epochs.

    Statistics are epoch-weighted, not subject-weighted.
    """

    print("\n" + "=" * 70)
    print("STAGE-WISE DESCRIPTIVE STATISTICS")
    print("=" * 70)

    feature_to_family = {
        feature: family
        for family, family_features in FEATURE_FAMILIES.items()
        for feature in family_features
    }

    stage_results = []

    for stage in STAGES:

        stage_df = df.loc[
            df["stage"] == stage,
            FEATURE_COLUMNS,
        ]

        if stage_df.empty:
            raise ValueError(
                f"No epochs available for stage {stage}."
            )

        print(
            f"Processing stage {stage}: "
            f"{len(stage_df):,} epochs"
        )

        # Basic descriptive statistics
        stats = stage_df.describe(
            percentiles=[
                0.01,
                0.25,
                0.50,
                0.75,
                0.99,
            ]
        ).T

        stats = stats.rename(columns={
            "1%": "p1",
            "25%": "q1",
            "50%": "median",
            "75%": "q3",
            "99%": "p99",
        })

        # Robust dispersion
        stats["iqr"] = (
            stats["q3"] - stats["q1"]
        )

        # Distribution shape
        stats["skewness"] = stage_df.skew()

        stats["excess_kurtosis"] = (
            stage_df.kurt()
        )

        # Sparsity
        stats["zero_percentage"] = (
            stage_df.eq(0).mean() * 100
        )

        stats["nonzero_count"] = (
            stage_df.ne(0).sum()
        )

        # Feature metadata
        stats.insert(
            0,
            "family",
            stats.index.map(feature_to_family),
        )

        stats.insert(0, "stage", stage)

        stats["count"] = stats["count"].astype(int)

        stats.index.name = "feature"

        stage_results.append(
            stats.reset_index()
        )

    # Combine all sleep stages
    stage_stats = pd.concat(
        stage_results,
        ignore_index=True,
    )

    # Reorder columns
    stage_stats = stage_stats[
        [
            "feature",
            "family",
            "stage",
            "count",
            "mean",
            "std",
            "min",
            "p1",
            "q1",
            "median",
            "q3",
            "p99",
            "max",
            "iqr",
            "skewness",
            "excess_kurtosis",
            "zero_percentage",
            "nonzero_count",
        ]
    ]

    # Check output dimensions
    expected_rows = (
        len(FEATURE_COLUMNS) * len(STAGES)
    )

    if len(stage_stats) != expected_rows:
        raise ValueError(
            f"Expected {expected_rows} rows, "
            f"obtained {len(stage_stats)}."
        )

    # Save complete statistics
    output_path = (
        output_dir / "stage_descriptive_statistics.csv"
    )

    stage_stats.to_csv(
        output_path,
        index=False,
    )

    # Generate compact comparison tables
    for statistic in [
        "mean",
        "median",
        "iqr",
        "zero_percentage",
    ]:

        comparison = stage_stats.pivot(
            index="feature",
            columns="stage",
            values=statistic,
        )

        comparison = comparison.reindex(
            index=FEATURE_COLUMNS,
            columns=STAGES,
        )

        comparison.to_csv(
            output_dir / f"stage_{statistic}.csv"
        )

        print(f"\nStage-wise {statistic}:")

        print(
            comparison.to_string(
                float_format=lambda x: f"{x:.5g}"
            )
        )

    print(
        f"\nStage-wise statistics saved to: "
        f"{output_path}"
    )

    return stage_stats

# ============================================================
# Stage-wise feature visualization
# ============================================================

def plot_stage_distributions(
    stage_stats: pd.DataFrame,
    output_dir: Path,
) -> None:
    """
    Plot feature distributions by sleep stage.

    Boxes represent Q1, median and Q3.
    Whiskers represent the 1st and 99th percentiles.

    Extreme individual observations are not displayed.
    """

    print("\n" + "=" * 70)
    print("STAGE-WISE DISTRIBUTION PLOTS")
    print("=" * 70)

    plots_dir = output_dir / "plots"

    plots_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    stage_colors = {
        "W": "#D3A45D",
        "N1": "#A4B8CD",
        "N2": "#5488B7",
        "N3": "#405E8C",
        "REM": "#8776B1",
    }

    for family, features in FEATURE_FAMILIES.items():

        n_features = len(features)

        n_cols = 2
        n_rows = (n_features + n_cols - 1) // n_cols

        fig, axes = plt.subplots(
            n_rows,
            n_cols,
            figsize=(12, 4 * n_rows),
            squeeze=False,
        )

        axes = axes.ravel()

        for ax, feature in zip(axes, features):

            feature_stats = (
                stage_stats.loc[
                    stage_stats["feature"] == feature
                ]
                .set_index("stage")
                .reindex(STAGES)
            )

            box_stats = []

            for stage in STAGES:

                row = feature_stats.loc[stage]

                box_stats.append({
                    "label": stage,
                    "med": row["median"],
                    "q1": row["q1"],
                    "q3": row["q3"],
                    "whislo": row["p1"],
                    "whishi": row["p99"],
                    "fliers": [],
                })

            artists = ax.bxp(
                box_stats,
                showfliers=False,
                patch_artist=True,
                widths=0.6,
                medianprops={
                    "color": "black",
                    "linewidth": 1.5,
                },
            )

            for patch, stage in zip(
                artists["boxes"],
                STAGES,
            ):

                patch.set_facecolor(
                    stage_colors[stage]
                )

                patch.set_alpha(0.75)

            # Add stage-wise means
            ax.scatter(
                np.arange(1, len(STAGES) + 1),
                feature_stats["mean"],
                marker="D",
                s=18,
                color="black",
                zorder=3,
                label="Mean",
            )

            ax.set_title(
                feature,
                fontsize=10,
            )

            ax.set_xlabel("Sleep stage")

            ax.set_ylabel("Feature value")

            ax.grid(
                axis="y",
                alpha=0.25,
            )

            ax.legend(
                loc="best",
                fontsize=8,
            )

        # Hide unused axes
        for ax in axes[n_features:]:
            ax.set_visible(False)

        fig.suptitle(
            family.replace("_", " ").title()
            + " — distributions by sleep stage",
            fontsize=15,
        )

        fig.text(
            0.5,
            0.015,
            "Boxes: Q1–Q3 | Line: median | "
            "Diamond: mean | Whiskers: P1–P99",
            ha="center",
            fontsize=9,
        )

        fig.tight_layout(
            rect=[0, 0.04, 1, 0.95]
        )

        output_path = (
            plots_dir / f"{family}_by_stage.png"
        )

        fig.savefig(
            output_path,
            dpi=200,
            bbox_inches="tight",
        )

        plt.close(fig)

        print(f"Saved: {output_path.name}")

# ============================================================
# Subject-level descriptive statistics
# ============================================================

def compute_subject_statistics(
    df: pd.DataFrame,
    output_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Compute subject-level feature statistics by sleep stage.

    Epochs from all available recordings of each subject
    are grouped together.

    Each subject contributes one mean value per available
    sleep stage and feature.

    QC-flagged epochs are retained.
    """

    print("\n" + "=" * 70)
    print("SUBJECT-LEVEL DESCRIPTIVE STATISTICS")
    print("=" * 70)

    # --------------------------------------------------------
    # 1. Group epochs by subject and sleep stage
    # --------------------------------------------------------

    grouped = df.groupby(
        ["subject", "stage"],
        sort=False,
    )

    # Mean feature value for each subject-stage combination
    subject_means = grouped[FEATURE_COLUMNS].mean()

    # Number of epochs contributing to each mean
    subject_means.insert(
        0,
        "n_epochs",
        grouped.size(),
    )

    # Number of recordings contributing to each mean
    subject_means.insert(
        1,
        "n_recordings",
        grouped["recording"].nunique(),
    )

    subject_means = subject_means.reset_index()

    # Sort rows by subject and sleep stage
    subject_means["stage"] = pd.Categorical(
        subject_means["stage"],
        categories=STAGES,
        ordered=True,
    )

    subject_means = (
        subject_means
        .sort_values(["subject", "stage"])
        .reset_index(drop=True)
    )

    # --------------------------------------------------------
    # 2. Validate subject-stage aggregation
    # --------------------------------------------------------

    if subject_means.duplicated(
        subset=["subject", "stage"]
    ).any():
        raise ValueError(
            "Duplicate subject-stage combinations."
        )

    if subject_means["n_epochs"].sum() != len(df):
        raise ValueError(
            "Epoch count mismatch after subject aggregation."
        )

    if subject_means[FEATURE_COLUMNS].isna().any().any():
        raise ValueError(
            "Missing values in subject-level means."
        )

    print("[PASS] Subject-stage aggregation validated.")

    print(
        f"Subject-stage combinations: "
        f"{len(subject_means)}"
    )

    # --------------------------------------------------------
    # 3. Check subject availability by sleep stage
    # --------------------------------------------------------

    n_subjects = df["subject"].nunique()

    subjects_per_stage = (
        subject_means
        .groupby("stage", observed=True)["subject"]
        .nunique()
        .reindex(STAGES, fill_value=0)
    )

    availability = pd.DataFrame({
        "n_subjects": subjects_per_stage,
        "missing_subjects": (
            n_subjects - subjects_per_stage
        ),
        "percentage": (
            100 * subjects_per_stage / n_subjects
        ),
    })

    print("\nSubject availability by sleep stage:")

    print(
        availability.to_string(
            float_format=lambda x: f"{x:.2f}"
        )
    )

    availability.to_csv(
        output_dir / "subject_stage_availability.csv"
    )

    # --------------------------------------------------------
    # 4. Compute between-subject statistics
    # --------------------------------------------------------

    feature_to_family = {
        feature: family
        for family, features in FEATURE_FAMILIES.items()
        for feature in features
    }

    summary_results = []

    for stage in STAGES:

        stage_subjects = subject_means.loc[
            subject_means["stage"] == stage,
            FEATURE_COLUMNS,
        ]

        if stage_subjects.empty:
            raise ValueError(
                f"No subjects available for stage {stage}."
            )

        stats = stage_subjects.describe(
            percentiles=[0.25, 0.50, 0.75]
        ).T

        stats = stats.rename(columns={
            "count": "n_subjects",
            "25%": "q1",
            "50%": "median",
            "75%": "q3",
        })

        stats["n_subjects"] = (
            stats["n_subjects"].astype(int)
        )

        stats["iqr"] = (
            stats["q3"] - stats["q1"]
        )

        stats.insert(
            0,
            "family",
            stats.index.map(feature_to_family),
        )

        stats.insert(0, "stage", stage)

        stats.index.name = "feature"

        summary_results.append(
            stats.reset_index()
        )

    subject_summary = pd.concat(
        summary_results,
        ignore_index=True,
    )

    subject_summary = subject_summary[
        [
            "feature",
            "family",
            "stage",
            "n_subjects",
            "mean",
            "std",
            "min",
            "q1",
            "median",
            "q3",
            "max",
            "iqr",
        ]
    ]

    # --------------------------------------------------------
    # 5. Save results
    # --------------------------------------------------------

    means_path = (
        output_dir / "subject_stage_means.csv"
    )

    summary_path = (
        output_dir / "subject_stage_summary.csv"
    )

    subject_means.to_csv(
        means_path,
        index=False,
    )

    subject_summary.to_csv(
        summary_path,
        index=False,
    )

    print(f"\nSubject means saved to: {means_path}")

    print(f"Subject summary saved to: {summary_path}")

    # --------------------------------------------------------
    # 6. Generate compact comparison tables
    # --------------------------------------------------------

    for statistic in ["mean", "median", "std", "iqr"]:

        comparison = subject_summary.pivot(
            index="feature",
            columns="stage",
            values=statistic,
        )

        comparison = comparison.reindex(
            index=FEATURE_COLUMNS,
            columns=STAGES,
        )

        comparison.to_csv(
            output_dir
            / f"subject_stage_{statistic}.csv"
        )

        print(f"\nSubject-level {statistic}:")

        print(
            comparison.to_string(
                float_format=lambda x: f"{x:.5g}"
            )
        )

    return subject_means, subject_summary

# ============================================================
# Epoch-weighted versus subject-weighted comparison
# ============================================================

def compare_weighting_methods(
    stage_stats: pd.DataFrame,
    subject_summary: pd.DataFrame,
    output_dir: Path,
) -> pd.DataFrame:
    """
    Compare epoch-weighted and subject-weighted means
    for each feature and sleep stage.
    """

    print("\n" + "=" * 70)
    print("COMPARISON OF WEIGHTING METHODS")
    print("=" * 70)

    epoch_stats = stage_stats[
        [
            "feature",
            "family",
            "stage",
            "count",
            "mean",
            "std",
        ]
    ].rename(columns={
        "count": "n_epochs",
        "mean": "epoch_weighted_mean",
        "std": "epoch_std",
    })

    subject_stats = subject_summary[
        [
            "feature",
            "stage",
            "n_subjects",
            "mean",
            "std",
        ]
    ].rename(columns={
        "mean": "subject_weighted_mean",
        "std": "between_subject_std",
    })

    comparison = epoch_stats.merge(
        subject_stats,
        on=["feature", "stage"],
        how="inner",
        validate="one_to_one",
    )

    # Signed difference
    comparison["mean_difference"] = (
        comparison["subject_weighted_mean"]
        - comparison["epoch_weighted_mean"]
    )

    # Absolute difference
    comparison["absolute_difference"] = (
        comparison["mean_difference"].abs()
    )

    # Difference relative to the epoch-level SD
    valid_std = comparison["epoch_std"].replace(
        0,
        np.nan,
    )

    comparison["standardized_difference"] = (
        comparison["mean_difference"] / valid_std
    )

    expected_rows = (
        len(FEATURE_COLUMNS) * len(STAGES)
    )

    if len(comparison) != expected_rows:
        raise ValueError(
            "Unexpected number of comparison rows."
        )

    output_path = (
        output_dir / "weighting_comparison.csv"
    )

    comparison.to_csv(
        output_path,
        index=False,
    )

    # Display the largest standardized differences
    ranked = comparison.assign(
        absolute_standardized_difference=(
            comparison["standardized_difference"].abs()
        )
    ).sort_values(
        "absolute_standardized_difference",
        ascending=False,
    )

    print("\nLargest standardized differences:")

    print(
        ranked[
            [
                "feature",
                "stage",
                "epoch_weighted_mean",
                "subject_weighted_mean",
                "standardized_difference",
            ]
        ].head(15).to_string(
            index=False,
            float_format=lambda x: f"{x:.5g}",
        )
    )

    print(f"\nComparison saved to: {output_path}")

    return comparison

# ============================================================
# Subject-level feature visualization
# ============================================================

def plot_subject_distributions(
    subject_means: pd.DataFrame,
    output_dir: Path,
) -> None:
    """
    Plot subject-level feature distributions.

    Each point represents the mean feature value
    of one subject for one sleep stage.

    Horizontal black lines represent the mean
    across subjects.
    """

    print("\n" + "=" * 70)
    print("SUBJECT-LEVEL DISTRIBUTION PLOTS")
    print("=" * 70)

    plots_dir = output_dir / "plots"

    plots_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    stage_colors = {
        "W": "#D3A45D",
        "N1": "#A4B8CD",
        "N2": "#5488B7",
        "N3": "#405E8C",
        "REM": "#8776B1",
    }

    # Reproducible horizontal jitter
    rng = np.random.default_rng(42)

    for family, features in FEATURE_FAMILIES.items():

        n_features = len(features)

        n_cols = 2
        n_rows = (n_features + n_cols - 1) // n_cols

        fig, axes = plt.subplots(
            n_rows,
            n_cols,
            figsize=(12, 4 * n_rows),
            squeeze=False,
        )

        axes = axes.ravel()

        for ax, feature in zip(axes, features):

            for position, stage in enumerate(
                STAGES,
                start=1,
            ):

                values = subject_means.loc[
                    subject_means["stage"] == stage,
                    feature,
                ].to_numpy(dtype=float)

                if len(values) == 0:
                    continue

                # Horizontal jitter to reduce overlap
                jitter = rng.uniform(
                    -0.18,
                    0.18,
                    size=len(values),
                )

                x = position + jitter

                # Individual subject means
                ax.scatter(
                    x,
                    values,
                    color=stage_colors[stage],
                    alpha=0.65,
                    s=18,
                    edgecolors="none",
                )

                # Mean across subjects
                ax.hlines(
                    y=np.mean(values),
                    xmin=position - 0.25,
                    xmax=position + 0.25,
                    color="black",
                    linewidth=2,
                    zorder=4,
                )

            ax.set_xticks(
                np.arange(1, len(STAGES) + 1)
            )

            ax.set_xticklabels(STAGES)

            ax.set_xlim(
                0.5,
                len(STAGES) + 0.5,
            )

            ax.set_title(
                feature,
                fontsize=10,
            )

            ax.set_xlabel("Sleep stage")

            ax.set_ylabel("Subject mean feature value")

            ax.grid(
                axis="y",
                alpha=0.25,
            )

        # Hide unused axes
        for ax in axes[n_features:]:
            ax.set_visible(False)

        fig.suptitle(
            family.replace("_", " ").title()
            + " — subject-level distributions",
            fontsize=15,
        )

        fig.text(
            0.5,
            0.015,
            "Each point: one subject-stage mean | "
            "Black line: mean across subjects",
            ha="center",
            fontsize=9,
        )

        fig.tight_layout(
            rect=[0, 0.04, 1, 0.95]
        )

        output_path = (
            plots_dir
            / f"{family}_by_subject.png"
        )

        fig.savefig(
            output_path,
            dpi=200,
            bbox_inches="tight",
        )

        plt.close(fig)

        print(f"Saved: {output_path.name}")

def analyze_quality_control(df, feature_names, output_dir):
    """
    Assess the sensitivity of feature distributions to the
    exclusion of epochs flagged by quality control.

    The original dataset is not modified.
    """

    print("\n" + "=" * 70)
    print("QUALITY CONTROL SENSITIVITY ANALYSIS")
    print("=" * 70)

    stage_order = ["W", "N1", "N2", "N3", "REM"]

    qc_dir = output_dir / "quality_control"
    qc_dir.mkdir(parents=True, exist_ok=True)

    # ---------------------------------------------------------
    # 1. Identify flagged and unflagged epochs
    # ---------------------------------------------------------

    broken = df["flag_broken"].astype(bool)
    clipping = df["flag_clipping"].astype(bool)

    flagged = broken | clipping

    clean_df = df.loc[~flagged]
    flagged_df = df.loc[flagged]

    print(f"\nAll epochs:       {len(df):,}")
    print(f"Flagged epochs:   {len(flagged_df):,}")
    print(f"Unflagged epochs: {len(clean_df):,}")

    qc_df = df[["subject", "stage"]].copy()

    qc_df["broken"] = broken.astype(int)
    qc_df["clipping"] = clipping.astype(int)
    qc_df["flagged"] = flagged.astype(int)

    # ---------------------------------------------------------
    # 2. Quality-control flags by sleep stage
    # ---------------------------------------------------------

    qc_by_stage = qc_df.groupby("stage").agg(
        n_epochs=("flagged", "size"),
        n_broken=("broken", "sum"),
        n_clipping=("clipping", "sum"),
        n_flagged=("flagged", "sum")
    ).reindex(stage_order)

    qc_by_stage["flagged_percentage"] = (
        100 * qc_by_stage["n_flagged"]
        / qc_by_stage["n_epochs"]
    )

    qc_by_stage.to_csv(qc_dir / "qc_by_stage.csv")

    print("\nQuality-control flags by sleep stage:")
    print(qc_by_stage.round(4).to_string())

    # ---------------------------------------------------------
    # 3. Quality-control flags by subject
    # ---------------------------------------------------------

    qc_by_subject = qc_df.groupby("subject").agg(
        n_epochs=("flagged", "size"),
        n_broken=("broken", "sum"),
        n_clipping=("clipping", "sum"),
        n_flagged=("flagged", "sum")
    )

    qc_by_subject["flagged_percentage"] = (
        100 * qc_by_subject["n_flagged"]
        / qc_by_subject["n_epochs"]
    )

    qc_by_subject = qc_by_subject.sort_values(
        "flagged_percentage",
        ascending=False
    )

    qc_by_subject.to_csv(qc_dir / "qc_by_subject.csv")

    print("\nTen subjects with the highest flagged percentages:")
    print(qc_by_subject.head(10).round(4).to_string())

    # ---------------------------------------------------------
    # 4. Global feature comparison
    # ---------------------------------------------------------

    comparison_rows = []

    for feature in feature_names:

        all_values = df[feature]
        clean_values = clean_df[feature]
        flagged_values = flagged_df[feature]

        mean_all = all_values.mean()
        mean_clean = clean_values.mean()

        std_all = all_values.std()
        std_clean = clean_values.std()

        mean_difference = mean_clean - mean_all

        standardized_change = (
            mean_difference / std_all
            if std_all > 0 else np.nan
        )

        comparison_rows.append({
            "feature": feature,

            "mean_all": mean_all,
            "mean_unflagged": mean_clean,
            "mean_flagged": flagged_values.mean(),

            "std_all": std_all,
            "std_unflagged": std_clean,

            "median_all": all_values.median(),
            "median_unflagged": clean_values.median(),

            "iqr_all": (
                all_values.quantile(0.75)
                - all_values.quantile(0.25)
            ),

            "iqr_unflagged": (
                clean_values.quantile(0.75)
                - clean_values.quantile(0.25)
            ),

            "max_all": all_values.max(),
            "max_unflagged": clean_values.max(),

            "mean_difference": mean_difference,
            "standardized_mean_change": standardized_change,

            "absolute_standardized_change": abs(
                standardized_change
            )
        })

    comparison = pd.DataFrame(comparison_rows)

    comparison = comparison.sort_values(
        "absolute_standardized_change",
        ascending=False
    )

    comparison.to_csv(
        qc_dir / "qc_global_feature_comparison.csv",
        index=False
    )

    print("\nFeatures most affected by QC exclusion:")

    print(
        comparison[[
            "feature",
            "mean_all",
            "mean_unflagged",
            "mean_flagged",
            "standardized_mean_change"
        ]].head(15).to_string(
            index=False,
            float_format=lambda x: f"{x:.6g}"
        )
    )

    # ---------------------------------------------------------
    # 5. Feature comparison by sleep stage
    # ---------------------------------------------------------

    stage_rows = []

    for stage in stage_order:

        all_stage = df.loc[df["stage"] == stage]

        clean_stage = clean_df.loc[
            clean_df["stage"] == stage
        ]

        flagged_stage = flagged_df.loc[
            flagged_df["stage"] == stage
        ]

        for feature in feature_names:

            mean_all = all_stage[feature].mean()
            mean_clean = clean_stage[feature].mean()

            std_all = all_stage[feature].std()

            mean_difference = mean_clean - mean_all

            standardized_change = (
                mean_difference / std_all
                if std_all > 0 else np.nan
            )

            stage_rows.append({
                "stage": stage,
                "feature": feature,

                "n_all": len(all_stage),
                "n_unflagged": len(clean_stage),
                "n_flagged": len(flagged_stage),

                "mean_all": mean_all,
                "mean_unflagged": mean_clean,
                "mean_flagged": flagged_stage[feature].mean(),

                "median_all": all_stage[feature].median(),
                "median_unflagged": clean_stage[feature].median(),

                "mean_difference": mean_difference,

                "standardized_mean_change": standardized_change,

                "absolute_standardized_change": abs(
                    standardized_change
                )
            })

    stage_comparison = pd.DataFrame(stage_rows)

    stage_comparison.to_csv(
        qc_dir / "qc_stage_feature_comparison.csv",
        index=False
    )

    print("\nLargest stage-specific changes:")

    print(
        stage_comparison.sort_values(
            "absolute_standardized_change",
            ascending=False
        )[[
            "stage",
            "feature",
            "mean_all",
            "mean_unflagged",
            "standardized_mean_change"
        ]].head(15).to_string(
            index=False,
            float_format=lambda x: f"{x:.6g}"
        )
    )

    # ---------------------------------------------------------
    # 6. Plot flagged percentages by sleep stage
    # ---------------------------------------------------------

    fig, ax = plt.subplots(figsize=(8, 5))

    bars = ax.bar(
        stage_order,
        qc_by_stage["flagged_percentage"],
        color="#6489B3",
        edgecolor="black",
        linewidth=0.5
    )

    global_percentage = 100 * flagged.mean()

    ax.axhline(
        global_percentage,
        color="black",
        linestyle="--",
        label=f"Overall: {global_percentage:.3f}%"
    )

    ax.bar_label(
        bars,
        fmt="%.3f%%",
        padding=3
    )

    ax.set_title("Quality-control flags by sleep stage")
    ax.set_xlabel("Sleep stage")
    ax.set_ylabel("Flagged epochs (%)")

    ax.set_ylim(
        0,
        max(
            qc_by_stage["flagged_percentage"].max() * 1.2,
            0.1
        )
    )

    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)
    ax.legend()

    fig.tight_layout()

    fig.savefig(
        qc_dir / "qc_flags_by_stage.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    # ---------------------------------------------------------
    # 7. Plot flagged percentages by subject
    # ---------------------------------------------------------

    fig, ax = plt.subplots(figsize=(15, 5))

    ax.bar(
        qc_by_subject.index.astype(str),
        qc_by_subject["flagged_percentage"],
        color="#6489B3"
    )

    ax.axhline(
        global_percentage,
        color="black",
        linestyle="--",
        label=f"Overall: {global_percentage:.3f}%"
    )

    ax.set_title("Quality-control flags by subject")
    ax.set_xlabel("Subject")
    ax.set_ylabel("Flagged epochs (%)")

    ax.tick_params(axis="x", rotation=90, labelsize=7)

    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)
    ax.legend()

    fig.tight_layout()

    fig.savefig(
        qc_dir / "qc_flags_by_subject.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    # ---------------------------------------------------------
    # 8. Plot standardized changes in global feature means
    # ---------------------------------------------------------

    plot_df = comparison.sort_values(
        "absolute_standardized_change",
        ascending=True
    )

    fig, ax = plt.subplots(figsize=(10, 11))

    colors = [
        "#6489B3" if value >= 0 else "#D5A153"
        for value in plot_df["standardized_mean_change"]
    ]

    ax.barh(
        plot_df["feature"],
        plot_df["standardized_mean_change"],
        color=colors
    )

    ax.axvline(0, color="black", linewidth=1)

    ax.set_title("Effect of QC exclusion on feature means")

    ax.set_xlabel(
        "(Mean unflagged - Mean all) / SD all"
    )

    ax.grid(axis="x", alpha=0.25)
    ax.set_axisbelow(True)

    fig.tight_layout()

    fig.savefig(
        qc_dir / "qc_standardized_mean_changes.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    # ---------------------------------------------------------
    # 9. Heatmap of stage-specific changes
    # ---------------------------------------------------------

    heatmap = stage_comparison.pivot(
        index="feature",
        columns="stage",
        values="standardized_mean_change"
    ).reindex(
        index=feature_names,
        columns=stage_order
    )

    max_abs = np.nanmax(
        np.abs(heatmap.to_numpy())
    )

    max_abs = max(max_abs, 1e-12)

    fig, ax = plt.subplots(figsize=(9, 12))

    im = ax.imshow(
        heatmap.to_numpy(),
        cmap="RdBu_r",
        vmin=-max_abs,
        vmax=max_abs,
        aspect="auto"
    )

    ax.set_xticks(range(len(stage_order)))
    ax.set_xticklabels(stage_order)

    ax.set_yticks(range(len(feature_names)))
    ax.set_yticklabels(feature_names, fontsize=9)

    ax.set_title(
        "Effect of QC exclusion by feature and sleep stage"
    )

    for i in range(len(feature_names)):
        for j in range(len(stage_order)):

            value = heatmap.iloc[i, j]

            if np.isfinite(value):
                ax.text(
                    j,
                    i,
                    f"{value:.3f}",
                    ha="center",
                    va="center",
                    fontsize=7,
                    color=(
                        "white"
                        if abs(value) > 0.6 * max_abs
                        else "black"
                    )
                )

    cbar = fig.colorbar(im, ax=ax)

    cbar.set_label("Standardized mean change")

    fig.tight_layout()

    fig.savefig(
        qc_dir / "qc_stage_feature_heatmap.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(f"\nQuality-control results saved to: {qc_dir}")

    # ---------------------------------------------------------
    # 10. Subject-level QC sensitivity
    # ---------------------------------------------------------

    all_subject_means = (
        df.groupby(["subject", "stage"])[feature_names]
        .mean()
    )

    clean_subject_means = (
        clean_df.groupby(["subject", "stage"])[feature_names]
        .mean()
    )

    # Compare only matching subject-stage combinations

    common_index = all_subject_means.index.intersection(
        clean_subject_means.index
    )

    all_subject_means = all_subject_means.loc[common_index]
    clean_subject_means = clean_subject_means.loc[common_index]

    subject_comparison = (
        all_subject_means.stack()
        .rename("mean_all")
        .to_frame()
        .join(
            clean_subject_means.stack()
            .rename("mean_unflagged")
        )
    )

    subject_comparison.index.names = [
        "subject", "stage", "feature"
    ]

    subject_comparison["mean_difference"] = (
        subject_comparison["mean_unflagged"]
        - subject_comparison["mean_all"]
    )

    subject_comparison.to_csv(
        qc_dir / "qc_subject_stage_comparison.csv"
    )

    print("\nMatched subject-stage combinations:")
    print(len(common_index))

    print("\nSC476 - REM - Fpz kurtosis:")

    sc476_rem = df.loc[
        (df["subject"] == "SC476")
        & (df["stage"] == "REM")
    ]

    sc476_rem_clean = clean_df.loc[
        (clean_df["subject"] == "SC476")
        & (clean_df["stage"] == "REM")
    ]

    for name, subset in [
        ("All", sc476_rem),
        ("Unflagged", sc476_rem_clean)
    ]:
        print(f"\n{name} epochs: {len(subset)}")

        print(
            subset["fpz_kurt"]
            .describe()
            .to_string()
        )

    return comparison, stage_comparison

def analyze_feature_sparsity(df, feature_names, output_dir):
    """
    Analyze feature sparsity at global, stage, subject,
    and subject-stage levels.

    Zero values are treated as valid feature values.
    The original dataset is not modified.
    """

    print("\n" + "=" * 70)
    print("DETAILED FEATURE SPARSITY ANALYSIS")
    print("=" * 70)

    stage_order = ["W", "N1", "N2", "N3", "REM"]

    sparsity_dir = output_dir / "sparsity"
    sparsity_dir.mkdir(parents=True, exist_ok=True)

    # ---------------------------------------------------------
    # 1. Feature families
    # ---------------------------------------------------------

    feature_to_family = {
        feature: family
        for family, features in FEATURE_FAMILIES.items()
        for feature in features
    }

    event_families = [
        "sleep_spindles",
        "slow_waves",
        "k_complexes"
    ]

    event_features = [
        feature
        for feature in feature_names
        if feature_to_family[feature] in event_families
    ]

    print(f"\nTotal features: {len(feature_names)}")
    print(f"Event-based features: {len(event_features)}")

    # ---------------------------------------------------------
    # 2. Helper function for sparsity statistics
    # ---------------------------------------------------------

    def compute_sparsity_statistics(values):

        values = values.dropna()

        n_total = len(values)

        nonzero = values.loc[values != 0]

        n_nonzero = len(nonzero)
        n_zero = n_total - n_nonzero

        return {
            "n_epochs": n_total,
            "n_zero": n_zero,
            "n_nonzero": n_nonzero,

            "zero_percentage": (
                100 * n_zero / n_total
                if n_total > 0 else np.nan
            ),

            "nonzero_percentage": (
                100 * n_nonzero / n_total
                if n_total > 0 else np.nan
            ),

            "mean_all": values.mean(),
            "median_all": values.median(),

            "nonzero_mean": nonzero.mean(),
            "nonzero_median": nonzero.median(),
            "nonzero_std": nonzero.std(),

            "nonzero_q1": nonzero.quantile(0.25),
            "nonzero_q3": nonzero.quantile(0.75),

            "nonzero_iqr": (
                nonzero.quantile(0.75)
                - nonzero.quantile(0.25)
            ),

            "nonzero_min": nonzero.min(),
            "nonzero_max": nonzero.max(),

            "n_unique": values.nunique(),
            "n_unique_nonzero": nonzero.nunique()
        }

    # ---------------------------------------------------------
    # 3. Global sparsity
    # ---------------------------------------------------------

    global_rows = []

    for feature in feature_names:

        statistics = compute_sparsity_statistics(
            df[feature]
        )

        global_rows.append({
            "family": feature_to_family[feature],
            "feature": feature,
            **statistics
        })

    global_sparsity = pd.DataFrame(global_rows)

    global_sparsity = global_sparsity.sort_values(
        "zero_percentage",
        ascending=False
    )

    global_sparsity.to_csv(
        sparsity_dir / "global_sparsity.csv",
        index=False
    )

    print("\nGlobal sparsity:")

    print(
        global_sparsity[[
            "feature",
            "n_nonzero",
            "zero_percentage",
            "nonzero_mean",
            "nonzero_median",
            "n_unique"
        ]].round(5).to_string(index=False)
    )

    # ---------------------------------------------------------
    # 4. Sparsity by sleep stage
    # ---------------------------------------------------------

    stage_rows = []

    for stage in stage_order:

        stage_df = df.loc[df["stage"] == stage]

        for feature in feature_names:

            statistics = compute_sparsity_statistics(
                stage_df[feature]
            )

            stage_rows.append({
                "family": feature_to_family[feature],
                "feature": feature,
                "stage": stage,
                **statistics
            })

    stage_sparsity = pd.DataFrame(stage_rows)

    # Proportion of all non-zero epochs belonging to each stage

    total_nonzero = (
        global_sparsity
        .set_index("feature")["n_nonzero"]
    )

    denominator = stage_sparsity["feature"].map(
        total_nonzero
    )

    stage_sparsity["share_of_nonzero_epochs"] = (
        100 * stage_sparsity["n_nonzero"]
        / denominator.replace(0, np.nan)
    )

    stage_sparsity.to_csv(
        sparsity_dir / "stage_sparsity.csv",
        index=False
    )

    print("\nNon-zero percentage by sleep stage:")

    stage_table = stage_sparsity.pivot(
        index="feature",
        columns="stage",
        values="nonzero_percentage"
    ).reindex(
        index=event_features,
        columns=stage_order
    )

    print(stage_table.round(4).to_string())

    # ---------------------------------------------------------
    # 5. Subject coverage
    # ---------------------------------------------------------

    nonzero_mask = df[feature_names].ne(0)

    subject_nonzero_counts = (
        nonzero_mask
        .groupby(df["subject"])
        .sum()
    )

    subject_epoch_counts = (
        df.groupby("subject").size()
    )

    subject_nonzero_rates = (
        subject_nonzero_counts
        .div(subject_epoch_counts, axis=0)
        * 100
    )

    subject_rows = []

    for feature in feature_names:

        counts = subject_nonzero_counts[feature]
        rates = subject_nonzero_rates[feature]

        n_subjects = len(counts)

        n_subjects_nonzero = int(
            (counts > 0).sum()
        )

        subject_rows.append({
            "family": feature_to_family[feature],
            "feature": feature,

            "n_subjects": n_subjects,

            "n_subjects_nonzero": n_subjects_nonzero,

            "n_subjects_all_zero": (
                n_subjects - n_subjects_nonzero
            ),

            "subject_coverage_percentage": (
                100 * n_subjects_nonzero / n_subjects
            ),

            "n_subjects_at_least_5_nonzero": int(
                (counts >= 5).sum()
            ),

            "n_subjects_at_least_10_nonzero": int(
                (counts >= 10).sum()
            ),

            "mean_subject_nonzero_percentage": (
                rates.mean()
            ),

            "median_subject_nonzero_percentage": (
                rates.median()
            ),

            "iqr_subject_nonzero_percentage": (
                rates.quantile(0.75)
                - rates.quantile(0.25)
            ),

            "min_subject_nonzero_percentage": (
                rates.min()
            ),

            "max_subject_nonzero_percentage": (
                rates.max()
            )
        })

    subject_coverage = pd.DataFrame(subject_rows)

    subject_coverage.to_csv(
        sparsity_dir / "subject_coverage.csv",
        index=False
    )

    print("\nSubject coverage:")

    print(
        subject_coverage.loc[
            subject_coverage["feature"].isin(
                event_features
            ),
            [
                "feature",
                "n_subjects_nonzero",
                "n_subjects_all_zero",
                "n_subjects_at_least_5_nonzero",
                "n_subjects_at_least_10_nonzero",
                "subject_coverage_percentage"
            ]
        ].round(3).to_string(index=False)
    )

    # ---------------------------------------------------------
    # 6. Subject-stage coverage
    # ---------------------------------------------------------

    subject_stage_counts = (
        nonzero_mask
        .groupby([df["subject"], df["stage"]])
        .sum()
    )

    subject_stage_epoch_counts = (
        df.groupby(["subject", "stage"]).size()
    )

    subject_stage_rates = (
        subject_stage_counts
        .div(subject_stage_epoch_counts, axis=0)
        * 100
    )

    subject_stage_rows = []

    for stage in stage_order:

        stage_counts = subject_stage_counts.xs(
            stage,
            level="stage"
        )

        stage_rates = subject_stage_rates.xs(
            stage,
            level="stage"
        )

        for feature in feature_names:

            counts = stage_counts[feature]
            rates = stage_rates[feature]

            n_subjects = len(counts)

            n_subjects_nonzero = int(
                (counts > 0).sum()
            )

            subject_stage_rows.append({
                "family": feature_to_family[feature],
                "feature": feature,
                "stage": stage,

                "n_subjects_with_stage": n_subjects,

                "n_subjects_nonzero": n_subjects_nonzero,

                "n_subjects_all_zero": (
                    n_subjects - n_subjects_nonzero
                ),

                "subject_coverage_percentage": (
                    100 * n_subjects_nonzero / n_subjects
                ),

                "n_subjects_at_least_5_nonzero": int(
                    (counts >= 5).sum()
                ),

                "n_subjects_at_least_10_nonzero": int(
                    (counts >= 10).sum()
                ),

                "mean_subject_nonzero_percentage": (
                    rates.mean()
                ),

                "median_subject_nonzero_percentage": (
                    rates.median()
                ),

                "iqr_subject_nonzero_percentage": (
                    rates.quantile(0.75)
                    - rates.quantile(0.25)
                )
            })

    subject_stage_coverage = pd.DataFrame(
        subject_stage_rows
    )

    subject_stage_coverage.to_csv(
        sparsity_dir / "subject_stage_coverage.csv",
        index=False
    )

    print("\nSubject coverage by sleep stage (%):")

    coverage_table = subject_stage_coverage.pivot(
        index="feature",
        columns="stage",
        values="subject_coverage_percentage"
    ).reindex(
        index=event_features,
        columns=stage_order
    )

    print(coverage_table.round(2).to_string())

    # ---------------------------------------------------------
    # 7. Global sparsity plot
    # ---------------------------------------------------------

    plot_df = global_sparsity.sort_values(
        "zero_percentage",
        ascending=True
    )

    fig, ax = plt.subplots(figsize=(11, 12))

    colors = [
        "#D5A153" if value >= 95 else "#6489B3"
        for value in plot_df["zero_percentage"]
    ]

    bars = ax.barh(
        plot_df["feature"],
        plot_df["zero_percentage"],
        color=colors
    )

    ax.bar_label(
        bars,
        fmt="%.2f%%",
        padding=3,
        fontsize=8
    )

    ax.set_xlim(0, 112)

    ax.axvline(
        95,
        color="black",
        linestyle="--",
        linewidth=1,
        label="95% zero values"
    )

    ax.set_title("Global feature sparsity")
    ax.set_xlabel("Zero-valued epochs (%)")

    ax.grid(axis="x", alpha=0.25)
    ax.set_axisbelow(True)
    ax.legend()

    fig.tight_layout()

    fig.savefig(
        sparsity_dir / "global_sparsity.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    # ---------------------------------------------------------
    # 8. Stage-wise non-zero percentage heatmap
    # ---------------------------------------------------------

    fig, ax = plt.subplots(figsize=(9, 9))

    im = ax.imshow(
        stage_table.to_numpy(),
        cmap="Blues",
        vmin=0,
        vmax=100,
        aspect="auto"
    )

    ax.set_xticks(range(len(stage_order)))
    ax.set_xticklabels(stage_order)

    ax.set_yticks(range(len(event_features)))
    ax.set_yticklabels(event_features, fontsize=9)

    ax.set_title(
        "Non-zero event-based features by sleep stage"
    )

    for i in range(len(event_features)):
        for j in range(len(stage_order)):

            value = stage_table.iloc[i, j]

            if np.isfinite(value):

                ax.text(
                    j,
                    i,
                    f"{value:.2f}%",
                    ha="center",
                    va="center",
                    fontsize=8,
                    color=(
                        "white" if value > 55 else "black"
                    )
                )

    cbar = fig.colorbar(im, ax=ax)

    cbar.set_label("Non-zero epochs (%)")

    fig.tight_layout()

    fig.savefig(
        sparsity_dir / "stage_sparsity_heatmap.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    # ---------------------------------------------------------
    # 9. Subject coverage plot
    # ---------------------------------------------------------

    plot_df = (
        subject_coverage.loc[
            subject_coverage["feature"].isin(
                event_features
            )
        ]
        .sort_values("subject_coverage_percentage")
    )

    fig, ax = plt.subplots(figsize=(11, 8))

    y_positions = np.arange(len(plot_df))

    ax.barh(
        y_positions - 0.18,
        plot_df["n_subjects_nonzero"],
        height=0.35,
        color="#6489B3",
        label="At least 1 non-zero epoch"
    )

    ax.barh(
        y_positions + 0.18,
        plot_df["n_subjects_at_least_10_nonzero"],
        height=0.35,
        color="#459D91",
        label="At least 10 non-zero epochs"
    )

    ax.set_yticks(y_positions)
    ax.set_yticklabels(plot_df["feature"])

    ax.set_xlim(0, df["subject"].nunique() + 2)

    ax.set_title("Subject coverage of event-based features")
    ax.set_xlabel("Number of subjects")

    ax.grid(axis="x", alpha=0.25)
    ax.set_axisbelow(True)
    ax.legend()

    fig.tight_layout()

    fig.savefig(
        sparsity_dir / "subject_coverage.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    # ---------------------------------------------------------
    # 10. Subject-stage coverage heatmap
    # ---------------------------------------------------------

    fig, ax = plt.subplots(figsize=(9, 9))

    im = ax.imshow(
        coverage_table.to_numpy(),
        cmap="Blues",
        vmin=0,
        vmax=100,
        aspect="auto"
    )

    ax.set_xticks(range(len(stage_order)))
    ax.set_xticklabels(stage_order)

    ax.set_yticks(range(len(event_features)))
    ax.set_yticklabels(event_features, fontsize=9)

    ax.set_title(
        "Subject coverage by feature and sleep stage"
    )

    for i in range(len(event_features)):
        for j in range(len(stage_order)):

            value = coverage_table.iloc[i, j]

            if np.isfinite(value):

                ax.text(
                    j,
                    i,
                    f"{value:.1f}%",
                    ha="center",
                    va="center",
                    fontsize=8,
                    color=(
                        "white" if value > 55 else "black"
                    )
                )

    cbar = fig.colorbar(im, ax=ax)

    cbar.set_label(
        "Subjects with at least one non-zero epoch (%)"
    )

    fig.tight_layout()

    fig.savefig(
        sparsity_dir / "subject_stage_coverage_heatmap.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(f"\nSparsity results saved to: {sparsity_dir}")

    return (
        global_sparsity,
        stage_sparsity,
        subject_coverage,
        subject_stage_coverage
    )

def compute_spearman_matrix(df, feature_columns):
    """
    Compute the Spearman correlation matrix for the
    selected features.

    Constant features produce undefined correlations (NaN).
    """

    correlation_matrix = df[feature_columns].corr(
        method="spearman"
    )

    return correlation_matrix

def extract_high_correlations(
    correlation_matrix,
    threshold=0.85,
):
    """
    Extract unique feature pairs with an absolute
    Spearman correlation above the selected threshold.
    """

    rows = []

    features = correlation_matrix.columns.tolist()

    feature_to_family = {
        feature: family
        for family, family_features in FEATURE_FAMILIES.items()
        for feature in family_features
    }

    for i, feature_a in enumerate(features):

        for feature_b in features[i + 1:]:

            rho = correlation_matrix.loc[
                feature_a, feature_b
            ]

            if pd.isna(rho):
                continue

            if abs(rho) >= threshold:

                rows.append({
                    "feature_a": feature_a,
                    "feature_b": feature_b,
                    "family_a": feature_to_family[feature_a],
                    "family_b": feature_to_family[feature_b],
                    "spearman_rho": rho,
                    "absolute_rho": abs(rho),
                    "same_family": (
                        feature_to_family[feature_a]
                        == feature_to_family[feature_b]
                    ),
                })

    columns = [
        "feature_a",
        "feature_b",
        "family_a",
        "family_b",
        "spearman_rho",
        "absolute_rho",
        "same_family",
    ]

    results = pd.DataFrame(rows, columns=columns)

    return results.sort_values(
        "absolute_rho",
        ascending=False,
    ).reset_index(drop=True)

def plot_spearman_heatmap(
    correlation_matrix,
    title,
    output_path,
):
    """
    Plot a Spearman correlation matrix with visual
    separation between feature families.
    """

    fig, ax = plt.subplots(figsize=(16, 14))

    cmap = plt.get_cmap("RdBu_r").copy()
    cmap.set_bad("lightgray")

    image = ax.imshow(
        correlation_matrix.to_numpy(),
        cmap=cmap,
        vmin=-1,
        vmax=1,
        aspect="equal",
    )

    features = correlation_matrix.columns.tolist()

    ax.set_xticks(range(len(features)))
    ax.set_yticks(range(len(features)))

    ax.set_xticklabels(
        features,
        rotation=90,
        fontsize=8,
    )

    ax.set_yticklabels(
        features,
        fontsize=8,
    )

    # Separate feature families
    boundary = 0

    for family_features in FEATURE_FAMILIES.values():

        boundary += len(family_features)

        if boundary < len(features):

            ax.axhline(
                boundary - 0.5,
                color="black",
                linewidth=0.8,
            )

            ax.axvline(
                boundary - 0.5,
                color="black",
                linewidth=0.8,
            )

    colorbar = fig.colorbar(
        image,
        ax=ax,
        fraction=0.046,
        pad=0.04,
    )

    colorbar.set_label("Spearman correlation")

    ax.set_title(title, fontsize=14)

    fig.tight_layout()

    fig.savefig(
        output_path,
        dpi=200,
        bbox_inches="tight",
    )

    plt.close(fig)

def analyze_feature_correlations(df, output_dir):
    """
    Analyze feature redundancy using Spearman correlations
    at epoch and subject-stage levels.
    """

    print("\n" + "=" * 70)
    print("SPEARMAN FEATURE CORRELATION ANALYSIS")
    print("=" * 70)

    correlation_dir = output_dir / "correlations"
    correlation_dir.mkdir(parents=True, exist_ok=True)

    stages = ["W", "N1", "N2", "N3", "REM"]

    threshold = 0.85

    all_high_correlations = []
    analysis_summary = []

    # --------------------------------------------------------
    # Subject-stage means
    # --------------------------------------------------------

    subject_stage_means = (
        df.groupby(
            ["subject", "stage"],
            observed=True,
        )[FEATURE_COLUMNS]
        .mean()
        .reset_index()
    )

    # --------------------------------------------------------
    # Define analysis subsets
    # --------------------------------------------------------

    subsets = {
        "epoch_global": df,
        "subject_stage_global": subject_stage_means,
    }

    for stage in stages:

        subsets[f"epoch_{stage}"] = df[
            df["stage"] == stage
        ]

        subsets[f"subject_{stage}"] = subject_stage_means[
            subject_stage_means["stage"] == stage
        ]

    # --------------------------------------------------------
    # Compute correlation matrices
    # --------------------------------------------------------

    for analysis_name, subset in subsets.items():

        print(f"\nAnalysis: {analysis_name}")
        print(f"Number of observations: {len(subset)}")

        correlation_matrix = compute_spearman_matrix(
            subset,
            FEATURE_COLUMNS,
        )

        correlation_matrix.to_csv(
            correlation_dir
            / f"spearman_{analysis_name}.csv"
        )

        high_correlations = extract_high_correlations(
            correlation_matrix,
            threshold=threshold,
        )

        high_correlations.insert(
            0,
            "analysis",
            analysis_name,
        )

        high_correlations.insert(
            1,
            "n_observations",
            len(subset),
        )

        all_high_correlations.append(high_correlations)

        high_correlations.to_csv(
            correlation_dir
            / f"high_correlations_{analysis_name}.csv",
            index=False,
        )

        plot_spearman_heatmap(
            correlation_matrix,
            title=f"Spearman correlation - {analysis_name}",
            output_path=(
                correlation_dir
                / f"spearman_{analysis_name}.png"
            ),
        )

        n_undefined = sum(
            pd.isna(correlation_matrix.iloc[i, j])
            for i in range(len(FEATURE_COLUMNS))
            for j in range(i + 1, len(FEATURE_COLUMNS))
        )

        analysis_summary.append({
            "analysis": analysis_name,
            "n_observations": len(subset),
            "n_high_correlations": len(high_correlations),
            "n_undefined_pairs": n_undefined,
            "threshold": threshold,
        })

        print(
            f"Pairs with |rho| >= {threshold}: "
            f"{len(high_correlations)}"
        )

        print(f"Undefined pairs: {n_undefined}")

        if not high_correlations.empty:

            print(
                high_correlations[
                    [
                        "feature_a",
                        "feature_b",
                        "spearman_rho",
                    ]
                ]
                .head(10)
                .to_string(index=False)
            )

    # --------------------------------------------------------
    # Combined results
    # --------------------------------------------------------

    combined_results = pd.concat(
        all_high_correlations,
        ignore_index=True,
    )

    combined_results.to_csv(
        correlation_dir / "all_high_correlations.csv",
        index=False,
    )

    summary_df = pd.DataFrame(analysis_summary)

    summary_df.to_csv(
        correlation_dir / "correlation_summary.csv",
        index=False,
    )

    print("\nCorrelation analysis summary:")

    print(summary_df.to_string(index=False))

    print(
        f"\nCorrelation results saved to: "
        f"{correlation_dir}"
    )

def analyze_event_conditional_correlations(df, output_dir):
    """
    Compare global and conditional Spearman correlations
    for selected event-based feature pairs.
    """

    print("\n" + "=" * 70)
    print("CONDITIONAL EVENT FEATURE CORRELATIONS")
    print("=" * 70)

    correlation_dir = output_dir / "correlations"
    correlation_dir.mkdir(parents=True, exist_ok=True)

    pairs = []

    for channel in ["fpz", "pz"]:

        pairs.extend([
            (
                f"{channel}_spindle_hilbert_count",
                f"{channel}_spindle_hilbert_frac",
            ),
            (
                f"{channel}_kc_count",
                f"{channel}_kc_max_amp",
            ),
            (
                f"{channel}_sw_frac75",
                f"{channel}_sw_frac_rel",
            ),
            (
                f"{channel}_kc_count",
                f"{channel}_kc_spindle",
            ),
            (
                f"{channel}_spindle_hilbert_count",
                f"{channel}_kc_spindle",
            ),
        ])

    rows = []

    subsets = {"global": df}

    for stage in ["W", "N1", "N2", "N3", "REM"]:

        subsets[stage] = df[df["stage"] == stage]

    for subset_name, subset in subsets.items():

        for feature_a, feature_b in pairs:

            a = subset[feature_a]
            b = subset[feature_b]

            both_nonzero = (a != 0) & (b != 0)
            both_zero = (a == 0) & (b == 0)

            conditional = subset.loc[
                both_nonzero,
                [feature_a, feature_b],
            ]

            global_rho = a.corr(
                b,
                method="spearman",
            )

            conditional_rho = float("nan")

            if (
                len(conditional) >= 10
                and conditional[feature_a].nunique() > 1
                and conditional[feature_b].nunique() > 1
            ):

                conditional_rho = conditional[
                    feature_a
                ].corr(
                    conditional[feature_b],
                    method="spearman",
                )

            rows.append({
                "subset": subset_name,
                "feature_a": feature_a,
                "feature_b": feature_b,
                "n_epochs": len(subset),
                "n_both_zero": int(both_zero.sum()),
                "both_zero_percentage": (
                    100 * both_zero.mean()
                ),
                "n_both_nonzero": int(both_nonzero.sum()),
                "both_nonzero_percentage": (
                    100 * both_nonzero.mean()
                ),
                "global_rho": global_rho,
                "conditional_rho": conditional_rho,
            })

    results = pd.DataFrame(rows)

    results.to_csv(
        correlation_dir
        / "conditional_event_correlations.csv",
        index=False,
    )

    print("\nGlobal conditional correlations:")

    print(
        results[
            results["subset"] == "global"
        ][
            [
                "feature_a",
                "feature_b",
                "n_both_nonzero",
                "both_zero_percentage",
                "global_rho",
                "conditional_rho",
            ]
        ].round(4).to_string(index=False)
    )

# ============================================================
# Main
# ============================================================

def main() -> None:

    df = load_feature_dataset(CSV_PATH)

    validate_feature_dataset(df)

    print_dataset_overview(df)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # 1. Global descriptive statistics
    global_stats = compute_descriptive_statistics(
        df,
        OUTPUT_DIR,
    )

    # 2. Stage-wise descriptive statistics
    stage_stats = compute_stage_statistics(
        df,
        OUTPUT_DIR,
    )

    # 3. Stage-wise visualization
    plot_stage_distributions(
        stage_stats,
        OUTPUT_DIR,
    )

    # 4. Subject-level descriptive statistics
    subject_means, subject_summary = (
        compute_subject_statistics(
            df,
            OUTPUT_DIR,
        )
    )

    # 5. Compare weighting methods
    weighting_comparison = compare_weighting_methods(
        stage_stats,
        subject_summary,
        OUTPUT_DIR,
    )

    # 6. Subject-level visualization
    plot_subject_distributions(
        subject_means,
        OUTPUT_DIR,
    )

    #7. Quality control analysis
    qc_comparison, qc_stage_comparison = analyze_quality_control(
        df,
        FEATURE_COLUMNS,
        OUTPUT_DIR
    )

    #8. Feature sparsity analysis
    (
        global_sparsity,
        stage_sparsity,
        subject_coverage,
        subject_stage_coverage
    ) = analyze_feature_sparsity(
        df,
        FEATURE_COLUMNS,
        OUTPUT_DIR
    )

    #9. Spearman correlation analysis
    analyze_feature_correlations(
        df,
        OUTPUT_DIR,
    )

    #10. Conditional event-based correlations
    analyze_event_conditional_correlations(
        df,
        OUTPUT_DIR,
    )

    print("\n" + "=" * 70)
    print("FEATURE ANALYSIS COMPLETE")
    print("=" * 70)

    print(f"Output directory: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()