import sys
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import pywt
from scipy.signal import welch
import json
from datetime import datetime
from scipy.stats import skew, kurtosis
from scipy.signal import butter, sosfiltfilt, hilbert

# ---------------------------------------------------------
# Path setup & imports
# ---------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Updated imports to pull SleepEDFTrack directly from sleepedf
try:
    from sleepedf import SleepEDFTrack
    from sleepedf.reference.adapter import Recording
except ImportError:
    try:
        from reference.sleep_edf import SleepEDFTrack
        from reference.adapter import Recording
    except ImportError:
        from sleepedf import SleepEDFTrack, Recording

DATA_DIR = Path(r"G:\My Drive\CM2013\data_cache\sleep_edf\physionet-sleep-data")

FEATURE_NAMES = (
    "eeg_rel_delta",
    "eeg_rel_sigma",
    "eeg_sef_95",
    "eeg_zcr",
    "eeg_dwt_d2_energy",
    "emg_wl",
    "emg_median_freq",
    "fpz_skew",
    "pz_skew",
    "eog_skew",
    "fpz_kurt",
    "pz_kurt",
    "eog_kurt",
    "fpz_sigma_hilbert_env_mean",
    "fpz_sigma_hilbert_env_p95",
    "pz_sigma_hilbert_env_mean",
    "pz_sigma_hilbert_env_p95",
    "fpz_spindle_hilbert_count",
    "fpz_spindle_hilbert_frac",
    "pz_spindle_hilbert_count",
    "pz_spindle_hilbert_frac",
    "fpz_sw_frac75",
    "fpz_sw_frac_rel",
    "fpz_sw_log_ptp",
    "pz_sw_frac75",
    "pz_sw_frac_rel",
    "pz_sw_log_ptp",
    "fpz_kc_count",
    "fpz_kc_max_amp",
    "fpz_kc_spindle",
    "pz_kc_count",
    "pz_kc_max_amp",
    "pz_kc_spindle",
    # Extended spectral, EOG and EMG features
    "fpz_log_sdelta",
    "fpz_log_fdelta",
    "fpz_log_theta",
    "fpz_log_alpha",
    "fpz_log_sigma",
    "fpz_log_beta",
    "fpz_rel_sdelta",
    "fpz_rel_fdelta",
    "fpz_rel_theta",
    "fpz_rel_alpha",
    "fpz_rel_beta",
    "fpz_theta_delta",
    "fpz_alpha_theta",
    "fpz_sigma_ad",
    "fpz_slow_fast",
    "fpz_sef50",
    "fpz_peak_freq",
    "fpz_slope",
    "fpz_log_sd",
    "pz_log_sdelta",
    "pz_log_fdelta",
    "pz_log_theta",
    "pz_log_alpha",
    "pz_log_sigma",
    "pz_log_beta",
    "pz_rel_sdelta",
    "pz_rel_fdelta",
    "pz_rel_theta",
    "pz_rel_alpha",
    "pz_rel_sigma",
    "pz_rel_beta",
    "pz_theta_delta",
    "pz_alpha_theta",
    "pz_sigma_ad",
    "pz_slow_fast",
    "pz_sef50",
    "pz_sef95",
    "pz_spec_entropy",
    "pz_peak_freq",
    "pz_slope",
    "pz_log_sd",
    "pz_hjorth_mob",
    "pz_hjorth_comp",
    "pz_zcr",
    "eog_log_sdelta",
    "eog_log_fdelta",
    "eog_log_theta",
    "eog_log_alpha",
    "eog_log_sigma",
    "eog_log_beta",
    "eog_rel_sdelta",
    "eog_rel_fdelta",
    "eog_rel_theta",
    "eog_rel_alpha",
    "eog_rel_sigma",
    "eog_rel_beta",
    "eog_theta_delta",
    "eog_alpha_theta",
    "eog_sigma_ad",
    "eog_slow_fast",
    "eog_sef50",
    "eog_sef95",
    "eog_spec_entropy",
    "eog_peak_freq",
    "eog_slope",
    "eog_log_sd",
    "eog_hjorth_mob",
    "eog_hjorth_comp",
    "eog_zcr",
    "eog_rem_count",
    "eog_fast_frac",
    "eog_fpz_corr",
    "emg_log_mean",
    "emg_log_sd",
    "emg_log_min",
    "emg_log_max",
)
# Recordings to analyse. None = every *PSG.edf file in DATA_DIR.
# To restrict the run, give a list of file prefixes, e.g. ["SC4001", "SC4002"].
#SUBJECTS =  None
#SUBJECTS = ["SC4001E0"]
SUBJECTS = [
    "SC4001E0",
    "SC4011E0",
    "SC4021E0",
    "SC4031E0",
    "SC4041E0",
]
HOLDOUT_SUBJECTS = {
    "SC408", "SC416", "SC424", "SC432", "SC440",
    "SC448", "SC456", "SC464", "SC472", "SC480",
}

PREPROCESSING_CFG = {
    "preprocess": "bandpass",
    "filter_channels": ("eeg", "eeg_pz"),
    "quality_control": True,
}

# Spindles
def compute_sigma_envelope(
    eeg: np.ndarray,
    fs: float,
    sigma_band=(11.0, 16.0),
) -> np.ndarray:
    """
    Compute the Hilbert amplitude envelope in the sigma band.
    Filtering is done separately on each epoch which can introduce edge effects. 
    For the final detection of spindles, we will use a continuous treatment when epochs are stitched together.

    Parameters
    ----------
    eeg : array, shape (n_epochs, n_samples)
        Preprocessed EEG signal.
    fs : float
        Sampling frequency in Hz.

    Returns
    -------
    envelope : array, shape (n_epochs, n_samples)
        Instantaneous sigma-band amplitude.
    """

    if eeg.ndim != 2:
        raise ValueError("EEG must have shape (n_epochs, n_samples).")

    if not (0 < sigma_band[0] < sigma_band[1] < fs / 2):
        raise ValueError("Invalid sigma band for the sampling frequency.")

    sos = butter(
        4,
        sigma_band,
        btype="bandpass",
        fs=fs,
        output="sos",
    )

    sigma_filtered = sosfiltfilt(sos, eeg, axis=-1)

    envelope = np.abs(
        hilbert(sigma_filtered, axis=-1)
    )

    return envelope

def compute_sigma_envelope_features(
    envelope: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute log-normalized sigma envelope features.

    Normalization uses the median envelope
    across the complete recording.
    """

    night_median = np.median(envelope)

    if not np.isfinite(night_median) or night_median <= 0:
        raise ValueError("Invalid night median.")

    normalized = envelope / night_median

    eps = np.finfo(float).tiny

    env_mean = np.log(
        np.maximum(np.mean(normalized, axis=1), eps)
    )

    env_p95 = np.log(
        np.maximum(np.percentile(normalized, 95, axis=1), eps)
    )

    return env_mean, env_p95

def compute_segmented_sigma_envelope(
    eeg_epochs: np.ndarray,
    fs: float,
    epoch_onsets: np.ndarray,
    sigma_band=(11.0, 16.0),
) -> np.ndarray:
    """
    Compute sigma Hilbert envelope across contiguous epochs,
    without filtering across missing temporal intervals.
    """

    n_epochs, n_samples = eeg_epochs.shape

    if len(epoch_onsets) != n_epochs:
        raise ValueError("Mismatch between epochs and onset positions.")

    if n_epochs == 0:
        return np.empty_like(eeg_epochs, dtype=float)

    differences = np.diff(epoch_onsets)

    if np.any(differences <= 0):
        raise ValueError("Epoch onsets must be strictly increasing.")

    # Identify boundaries between non-consecutive epochs
    breaks = np.where(differences != n_samples)[0] + 1

    starts = np.r_[0, breaks]
    ends = np.r_[breaks, n_epochs]

    sos = butter(
        4,
        sigma_band,
        btype="bandpass",
        fs=fs,
        output="sos",
    )

    envelope = np.empty_like(eeg_epochs, dtype=float)

    for start, end in zip(starts, ends):

        segment = eeg_epochs[start:end].reshape(-1)

        filtered = sosfiltfilt(sos, segment)

        segment_envelope = np.abs(hilbert(filtered))

        envelope[start:end] = segment_envelope.reshape(
            end - start, n_samples
        )

    return envelope

def detect_spindles_from_envelope(
    envelope: np.ndarray,
    fs: float,
    min_duration: float = 0.5,
    max_duration: float = 2.0,
    merge_gap: float = 1.0,
) -> list[tuple[int, int]]:
    """
    Detect sleep spindles from a 1D Hilbert amplitude envelope.

    Returns:
        List of (start, end) sample indices.
        End indices are exclusive.
    """
    envelope = np.asarray(envelope, dtype=np.float64)

    if envelope.ndim != 1:
        raise ValueError("Envelope must be 1D.")

    if fs <= 0:
        raise ValueError("Sampling frequency must be positive.")

    if not np.all(np.isfinite(envelope)):
        raise ValueError("Envelope contains non-finite values.")

    if envelope.size == 0:
        return []

    mean_amp = np.mean(envelope)
    std_amp = np.std(envelope)

    low_threshold = mean_amp + std_amp
    high_threshold = mean_amp + 3.0 * std_amp

    # Identify intervals above the lower threshold.
    above_low = envelope > low_threshold

    changes = np.diff(
        np.concatenate(([False], above_low, [False])).astype(int)
    )

    starts = np.where(changes == 1)[0]
    ends = np.where(changes == -1)[0]

    # Keep only intervals reaching the higher threshold.
    candidates = []

    for start, end in zip(starts, ends):
        if np.any(envelope[start:end] > high_threshold):
            candidates.append((int(start), int(end)))

    # Merge candidates separated by less than merge_gap.
    merged = []

    for start, end in candidates:
        if merged and (start - merged[-1][1]) / fs < merge_gap:
            previous_start, previous_end = merged[-1]
            merged[-1] = (previous_start, end)
        else:
            merged.append((start, end))

    # Apply duration criteria after merging.
    spindles = []

    for start, end in merged:
        duration = (end - start) / fs

        if min_duration <= duration <= max_duration:
            spindles.append((start, end))

    return spindles

def compute_spindle_epoch_features(
    spindles: list[tuple[int, int]],
    n_epochs: int,
    n_samples: int,
) -> tuple[np.ndarray, np.ndarray]:

    spindle_count = np.zeros(n_epochs, dtype=int)
    spindle_frac = np.zeros(n_epochs, dtype=float)

    for start, end in spindles:

        # Assign spindle count to the epoch where it starts
        start_epoch = start // n_samples

        if start_epoch >= n_epochs:
            raise ValueError("Spindle starts outside the recording.")

        spindle_count[start_epoch] += 1

        # Distribute spindle duration across overlapping epochs
        first_epoch = start // n_samples
        last_epoch = (end - 1) // n_samples

        for epoch_idx in range(first_epoch, last_epoch + 1):

            epoch_start = epoch_idx * n_samples
            epoch_end = epoch_start + n_samples

            overlap = max(
                0,
                min(end, epoch_end) - max(start, epoch_start)
            )

            spindle_frac[epoch_idx] += overlap / n_samples

    return spindle_count, spindle_frac

def find_continuous_epoch_runs(
    epoch_onsets: np.ndarray,
    n_samples: int,
) -> list[tuple[int, int]]:

    epoch_onsets = np.asarray(epoch_onsets)

    if epoch_onsets.ndim != 1:
        raise ValueError("epoch_onsets must be 1D.")

    if n_samples <= 0:
        raise ValueError("n_samples must be positive.")

    if len(epoch_onsets) == 0:
        return []

    differences = np.diff(epoch_onsets)

    if np.any(differences <= 0):
        raise ValueError("Epoch onsets must be strictly increasing.")

    # A break occurs when consecutive epochs are not adjacent.
    breaks = np.where(differences != n_samples)[0] + 1

    starts = np.concatenate(([0], breaks))
    ends = np.concatenate((breaks, [len(epoch_onsets)]))

    return list(zip(starts.tolist(), ends.tolist()))

def compute_spindle_features_from_envelope(
    envelope: np.ndarray,
    epoch_onsets: np.ndarray,
    fs: float,
    return_events: bool = False,
) -> (
    tuple[np.ndarray, np.ndarray]
    | tuple[np.ndarray, np.ndarray, list[tuple[int, int]]]
):

    n_epochs, n_samples = envelope.shape

    runs = find_continuous_epoch_runs(
        epoch_onsets,
        n_samples,
    )

    spindle_count = np.zeros(n_epochs, dtype=int)
    spindle_frac = np.zeros(n_epochs, dtype=float)

    all_spindles = []

    for run_start, run_end in runs:

        # Extract the envelope of one continuous segment.
        run_envelope = envelope[run_start:run_end].reshape(-1)

        # Detect spindles on the continuous segment.
        spindles = detect_spindles_from_envelope(
            run_envelope,
            fs,
        )

        # Convert detected events into epoch-level features.
        run_count, run_frac = compute_spindle_epoch_features(
            spindles,
            n_epochs=run_end - run_start,
            n_samples=n_samples,
        )

        spindle_count[run_start:run_end] = run_count
        spindle_frac[run_start:run_end] = run_frac

        # Convert local event indices into global indices.
        if return_events:
            offset = run_start * n_samples

            for start, end in spindles:
                all_spindles.append((
                    start + offset,
                    end + offset,
                ))

    if return_events:
        return spindle_count, spindle_frac, all_spindles

    return spindle_count, spindle_frac


def test_spindle_detector():
    fs = 100.0
    envelope = np.ones(3000)

    # Artificial spindle: 10.0 to 11.0 seconds
    envelope[1000:1100] = 10.0
    spindles = detect_spindles_from_envelope(envelope, fs)

    assert spindles == [(1000, 1100)]

    # Two events separated by 0.4 seconds
    envelope = np.ones(3000)

    envelope[1000:1060] = 10.0
    envelope[1100:1160] = 10.0

    spindles = detect_spindles_from_envelope(envelope, fs)

    assert spindles == [(1000, 1160)]

    # Artificial spindle crossing the 30-second epoch boundary
    envelope = np.ones(6000)

    # Spindle from 29.6 s to 30.5 s
    envelope[2960:3050] = 10.0

    spindles = detect_spindles_from_envelope(envelope, fs)

    assert spindles == [(2960, 3050)]
    
    # Test spindle attribution to epochs
    counts, fractions = compute_spindle_epoch_features(
        spindles=[(2960, 3050)],
        n_epochs=2,
        n_samples=3000,
    )

    assert np.array_equal(counts, [1, 0])
    assert np.allclose(
        fractions,
        [40 / 3000, 50 / 3000]
    )

    # Test identification of continuous epoch runs
    epoch_onsets = np.array([0, 3000, 6000, 12000, 15000])

    runs = find_continuous_epoch_runs(
        epoch_onsets,
        n_samples=3000,
    )

    assert runs == [(0, 3), (3, 5)]

    # Test spindle feature extraction on continuous epochs
    envelope = np.ones((2, 3000))

    # One spindle crossing the epoch boundary
    envelope.reshape(-1)[2960:3050] = 10.0

    epoch_onsets = np.array([0, 3000])

    counts, fractions = compute_spindle_features_from_envelope(
        envelope,
        epoch_onsets,
        fs=100.0,
    )

    assert np.array_equal(counts, [1, 0])
    assert np.allclose(
        fractions,
        [40 / 3000, 50 / 3000],
    )

    print("Spindle detector tests passed.")

# Slow waves

def detect_slow_wave_candidates(
    filtered_eeg: np.ndarray,
    fs: float,
    min_duration: float = 0.25,
    max_duration: float = 1.0,
) -> list[tuple[int, int, float]]:
    """
    Detect negative half-waves using zero crossings.

    Returns
    -------
    candidates : list of (start, end, negative_peak)
        Start and end sample indices (end exclusive).
        negative_peak is the minimum value of the filtered
        signal within the negative half-wave, in input units.
    """

    x = np.asarray(filtered_eeg, dtype=np.float64)

    if x.ndim != 1:
        raise ValueError("Expected a 1D EEG signal.")

    if not np.isfinite(fs) or fs <= 0:
        raise ValueError("Invalid sampling frequency.")

    if not np.all(np.isfinite(x)):
        raise ValueError("EEG contains non-finite values.")

    if x.size < 3:
        return []

    # Positive-to-negative crossings
    neg_crossings = np.where(
        (x[:-1] >= 0) & (x[1:] < 0)
    )[0] + 1

    # Negative-to-positive crossings
    pos_crossings = np.where(
        (x[:-1] < 0) & (x[1:] >= 0)
    )[0] + 1

    candidates = []

    for start in neg_crossings:

        # Find the next negative-to-positive crossing
        idx = np.searchsorted(pos_crossings, start)

        if idx >= len(pos_crossings):
            continue

        end = pos_crossings[idx]

        duration = (end - start) / fs

        if not min_duration <= duration <= max_duration:
            continue

        segment = x[start:end]

        negative_peak = np.min(segment)

        candidates.append(
            (int(start), int(end), float(negative_peak))
        )

    return candidates

def compute_segmented_slow_wave_signal(
    eeg_epochs: np.ndarray,
    fs: float,
    epoch_onsets: np.ndarray,
    sw_band=(0.5, 4.0),
) -> np.ndarray:
    """
    Bandpass-filter EEG for slow-wave detection.

    Filtering is performed separately on each
    continuous run of epochs to avoid filtering
    across missing temporal intervals.
    """

    eeg_epochs = np.asarray(eeg_epochs, dtype=np.float64)

    if eeg_epochs.ndim != 2:
        raise ValueError("Expected EEG shape (n_epochs, n_samples).")

    if not np.isfinite(fs) or fs <= 0:
        raise ValueError("Invalid sampling frequency.")

    if not (0 < sw_band[0] < sw_band[1] < fs / 2):
        raise ValueError("Invalid slow-wave frequency band.")

    n_epochs, n_samples = eeg_epochs.shape

    if len(epoch_onsets) != n_epochs:
        raise ValueError("Mismatch between EEG and epoch onsets.")

    if not np.all(np.isfinite(eeg_epochs)):
        raise ValueError("EEG contains non-finite values.")

    if n_epochs == 0:
        return np.empty_like(eeg_epochs)

    runs = find_continuous_epoch_runs(
        epoch_onsets,
        n_samples,
    )

    sos = butter(
        4,
        sw_band,
        btype="bandpass",
        fs=fs,
        output="sos",
    )

    filtered_eeg = np.empty_like(eeg_epochs)

    for run_start, run_end in runs:

        continuous_segment = eeg_epochs[
            run_start:run_end
        ].reshape(-1)

        filtered_segment = sosfiltfilt(
            sos,
            continuous_segment,
        )

        filtered_eeg[run_start:run_end] = (
            filtered_segment.reshape(
                run_end - run_start,
                n_samples,
            )
        )

    return filtered_eeg

def detect_segmented_slow_waves(
    filtered_epochs: np.ndarray,
    fs: float,
    epoch_onsets: np.ndarray,
) -> list[tuple[int, int, float]]:
    """
    Detect slow-wave candidates within continuous EEG runs.

    Returns
    -------
    list of (start, end, ptp)
        Start and end are sample indices relative to
        the flattened epoch array (end exclusive).
        ptp is expressed in the input signal's units.
    """

    filtered_epochs = np.asarray(
        filtered_epochs, dtype=np.float64
    )

    if filtered_epochs.ndim != 2:
        raise ValueError("Expected (n_epochs, n_samples).")

    n_epochs, n_samples = filtered_epochs.shape

    if len(epoch_onsets) != n_epochs:
        raise ValueError("Mismatch between epochs and onsets.")

    if n_epochs == 0:
        return []

    runs = find_continuous_epoch_runs(
        epoch_onsets,
        n_samples,
    )

    all_candidates = []

    for run_start, run_end in runs:

        segment = filtered_epochs[
            run_start:run_end
        ].reshape(-1)

        # 1. Detect negative half-waves
        negative_half_waves = detect_slow_wave_candidates(
            segment,
            fs,
        )

        # 2. Associate each negative half-wave with
        #    the following positive half-wave
        events = compute_slow_wave_ptp(
            segment,
            negative_half_waves,
        )

        # 3. Convert local indices into global indices
        offset = run_start * n_samples

        for start, end, ptp in events:
            all_candidates.append(
                (start + offset, end + offset, ptp)
            )

    return all_candidates

def test_slow_wave_filter():
    fs = 100.0
    n_samples = 3000  # 30 seconds per epoch

    t = np.arange(n_samples) / fs

    # Test 1: Preserve slow waves at 1 Hz
    slow_signal = 50e-6 * np.sin(2 * np.pi * 1.0 * t)
    eeg_epochs = slow_signal.reshape(1, -1)

    filtered = compute_segmented_slow_wave_signal(
        eeg_epochs,
        fs,
        epoch_onsets=np.array([0]),
    )

    # Ignore filter edge effects
    original_rms = np.sqrt(np.mean(slow_signal[500:-500] ** 2))
    filtered_rms = np.sqrt(np.mean(filtered[0, 500:-500] ** 2))

    ratio_1hz = filtered_rms / original_rms

    print(f"1 Hz amplitude ratio: {ratio_1hz:.3f}")

    assert 0.90 < ratio_1hz < 1.10

    # Test 2: Attenuate 10 Hz oscillations
    fast_signal = 50e-6 * np.sin(2 * np.pi * 10.0 * t)

    filtered_fast = compute_segmented_slow_wave_signal(
        fast_signal.reshape(1, -1),
        fs,
        epoch_onsets=np.array([0]),
    )

    original_rms = np.sqrt(np.mean(fast_signal[500:-500] ** 2))
    filtered_rms = np.sqrt(np.mean(filtered_fast[0, 500:-500] ** 2))

    ratio_10hz = filtered_rms / original_rms

    print(f"10 Hz amplitude ratio: {ratio_10hz:.3f}")

    assert ratio_10hz < 0.10

    # Test 3: Respect discontinuities between epochs
    eeg_epochs = np.vstack([
        slow_signal,
        2 * slow_signal,
        3 * slow_signal,
    ])

    # Epoch 3 is not adjacent to epoch 2
    epoch_onsets = np.array([0, 3000, 9000])

    filtered = compute_segmented_slow_wave_signal(
        eeg_epochs,
        fs,
        epoch_onsets,
    )

    # Filtering all epochs together would incorrectly
    # connect epochs 2 and 3.
    separate_epoch = compute_segmented_slow_wave_signal(
        eeg_epochs[2:3],
        fs,
        epoch_onsets=np.array([9000]),
    )

    assert np.allclose(
        filtered[2],
        separate_epoch[0],
        rtol=1e-6,
        atol=1e-12,
    )

    print("Slow-wave filtering tests passed.")

def test_segmented_slow_wave_detector():
    fs = 100.0
    n_samples = 3000  # 30 seconds

    # Continuous 60-second signal: two consecutive epochs
    t = np.arange(2 * n_samples) / fs

    # 1 Hz oscillation, 100 µV peak-to-peak
    signal = 50e-6 * np.sin(2 * np.pi * (t - 0.25))

    eeg_epochs = signal.reshape(2, n_samples)

    # Test 1: Consecutive epochs
    candidates = detect_segmented_slow_waves(
        eeg_epochs,
        fs,
        epoch_onsets=np.array([0, 3000]),
    )
    # All detected events must have positive ptp amplitudes
    assert all(ptp > 0 for _, _, ptp in candidates)

    # For a +/-50 µV sine wave, expected ptp is 100 µV
    assert all(
        np.isclose(ptp * 1e6, 100.0, atol=1.0)
        for _, _, ptp in candidates
    )
    # A wave must be allowed to cross the epoch boundary.
    crossing_waves = [
        (start, end, ptp)
        for start, end, ptp in candidates
        if start < 3000 < end
    ]

    assert len(crossing_waves) >= 1

    print(
        "Waves crossing consecutive epoch boundary:",
        len(crossing_waves),
    )

    # Test 2: Non-consecutive epochs
    candidates_gap = detect_segmented_slow_waves(
        eeg_epochs,
        fs,
        epoch_onsets=np.array([0, 9000]),
    )

    # No wave may cross the discontinuity.
    crossing_gap = [
        (start, end, ptp)
        for start, end, ptp in candidates_gap
        if start < 3000 < end
    ]

    assert len(crossing_gap) == 0

    print("Waves crossing temporal gap:", len(crossing_gap))

    # Test 3: Check global sample indices
    for start, end, ptp in candidates_gap:
        assert 0 <= start < end <= 6000
        assert ptp > 0

    print("Segmented slow-wave detector tests passed.")

def test_negative_half_wave_detector():
    fs = 100.0
    t = np.arange(0, 3, 1 / fs)

    # 1 Hz sine wave, amplitude +/- 50 µV
    signal = 50e-6 * np.sin(2 * np.pi * t)

    candidates = detect_slow_wave_candidates(
        signal,
        fs,
    )

    assert len(candidates) >= 1

    for start, end, negative_peak in candidates:
        duration = (end - start) / fs

        assert np.isclose(duration, 0.5, atol=0.02)
        assert np.isclose(
            negative_peak * 1e6,
            -50.0,
            atol=1.0,
        )

    # 10 Hz oscillations should be rejected
    fast_signal = 50e-6 * np.sin(2 * np.pi * 10 * t)

    fast_candidates = detect_slow_wave_candidates(
        fast_signal,
        fs,
    )

    assert len(fast_candidates) == 0

    print("Negative half-wave detector tests passed.")

def compute_slow_wave_ptp(
    filtered_eeg: np.ndarray,
    candidates: list[tuple[int, int, float]],
) -> list[tuple[int, int, float]]:
    """
    Associate each negative half-wave with the following
    positive half-wave and compute peak-to-peak amplitude.

    Parameters
    ----------
    filtered_eeg : 1D array
        Filtered continuous EEG signal.
    candidates : list
        (start, end, negative_peak) from the detector.

    Returns
    -------
    events : list of (start, end, ptp)
        Complete events spanning a negative half-wave
        followed by a positive half-wave.
        ptp is expressed in the input signal's units.
    """

    x = np.asarray(filtered_eeg, dtype=np.float64)

    # Positive-to-negative zero crossings
    neg_crossings = np.where(
        (x[:-1] >= 0) & (x[1:] < 0)
    )[0] + 1

    events = []

    for start, neg_end, negative_peak in candidates:

        # Find the next positive-to-negative crossing,
        # which closes the following positive half-wave.
        idx = np.searchsorted(
            neg_crossings,
            neg_end,
        )

        if idx >= len(neg_crossings):
            continue

        event_end = int(neg_crossings[idx])

        if event_end <= neg_end:
            continue

        positive_segment = x[neg_end:event_end]

        if positive_segment.size == 0:
            continue

        positive_peak = float(np.max(positive_segment))

        ptp = positive_peak - negative_peak

        events.append(
            (int(start), event_end, float(ptp))
        )

    return events

def test_slow_wave_ptp():
    fs = 100.0
    t = np.arange(0, 4, 1 / fs)

    # 1 Hz sine wave, +/- 50 µV
    signal = 50e-6 * np.sin(2 * np.pi * t)

    candidates = detect_slow_wave_candidates(
        signal,
        fs,
    )

    events = compute_slow_wave_ptp(
        signal,
        candidates,
    )

    assert len(events) >= 1

    for start, end, ptp in events:
        duration = (end - start) / fs

        assert np.isclose(
            duration,
            1.0,
            atol=0.02,
        )

        assert np.isclose(
            ptp * 1e6,
            100.0,
            atol=1.0,
        )

    print("Slow-wave peak-to-peak tests passed.")

def aggregate_slow_wave_features(
    candidates,
    n_epochs,
    n_samples,
    fs,
):
    """
    Convert slow-wave events into epoch-level features.

    Returns three arrays:
        sw_frac75
        sw_frac_rel
        sw_log_ptp
    """
    covered75 = np.zeros(
        (n_epochs, n_samples),
        dtype=bool,
    )

    threshold75 = 75e-6
    amplitudes = np.array(
        [ptp for start, end, ptp in candidates],
        dtype=float,
    )

    threshold_rel = (
        2.0 * np.median(amplitudes)
        if len(amplitudes) > 0
        else np.inf
    )

    covered_rel = np.zeros(
        (n_epochs, n_samples),
        dtype=bool,
    )
    ptp_sum = np.zeros(n_epochs, dtype=float)
    ptp_count = np.zeros(n_epochs, dtype=int)
    for start, end, ptp in candidates:

        first_epoch = start // n_samples
        last_epoch = (end - 1) // n_samples
        # Assign the amplitude to the epoch where the event starts
        ptp_sum[first_epoch] += ptp * 1e6
        ptp_count[first_epoch] += 1
        for epoch_idx in range(first_epoch, last_epoch + 1):

            local_start = max(
                start,
                epoch_idx * n_samples,
            ) - epoch_idx * n_samples

            local_end = min(
                end,
                (epoch_idx + 1) * n_samples,
            ) - epoch_idx * n_samples

            # Fixed threshold: 75 µV
            if ptp > threshold75:
                covered75[
                    epoch_idx,
                    local_start:local_end,
                ] = True

            # Relative threshold: 2 × median amplitude
            if ptp > threshold_rel:
                covered_rel[
                    epoch_idx,
                    local_start:local_end,
                ] = True

    sw_frac75 = covered75.mean(axis=1)
    sw_frac_rel = covered_rel.mean(axis=1)

    mean_ptp = np.divide(
        ptp_sum,
        ptp_count,
        out=np.zeros(n_epochs, dtype=float),
        where=ptp_count > 0,
    )

    sw_log_ptp = np.log1p(mean_ptp)

    return sw_frac75, sw_frac_rel, sw_log_ptp

def compute_slow_wave_features(raw_rec):
    """
    Compute six slow-wave features from raw EEG.
    """

    fs = float(raw_rec.fs)
    epoch_onsets = np.asarray(raw_rec.meta["epoch_onsets"])

    features = {}

    for prefix, channel in {
        "fpz": "eeg",
        "pz": "eeg_pz",
    }.items():

        raw_eeg = np.asarray(
            raw_rec.epochs[channel],
            dtype=np.float64,
        )

        n_epochs, n_samples = raw_eeg.shape

        filtered = compute_segmented_slow_wave_signal(
            raw_eeg,
            fs,
            epoch_onsets,
        )

        candidates = detect_segmented_slow_waves(
            filtered,
            fs,
            epoch_onsets,
        )

        frac75, frac_rel, log_ptp = aggregate_slow_wave_features(
            candidates,
            n_epochs,
            n_samples,
            fs,
        )

        features[f"{prefix}_sw_frac75"] = frac75
        features[f"{prefix}_sw_frac_rel"] = frac_rel
        features[f"{prefix}_sw_log_ptp"] = log_ptp

    return features


def test_slow_wave_frac75():

    fs = 100.0
    n_samples = 3000
    n_epochs = 2

    candidates = [
        (200, 500, 100e-6),
        (2800, 3200, 90e-6),
        (3500, 3800, 50e-6),
    ]

    frac75, frac_rel, log_ptp = aggregate_slow_wave_features(
        candidates,
        n_epochs,
        n_samples,
        fs,
    )

    expected = np.array([
        500 / 3000,
        200 / 3000,
    ])

    np.testing.assert_allclose(
        frac75,
        expected,
        rtol=1e-6,
    )

    print("Slow-wave frac75 test passed.")

def test_slow_wave_frac_rel():
    candidates = [
        (200, 500, 100e-6),
        (2800, 3200, 90e-6),
        (3500, 3800, 50e-6),
    ]

    frac75, frac_rel, log_ptp = aggregate_slow_wave_features(
        candidates,
        n_epochs=2,
        n_samples=3000,
        fs=100.0,
    )

    np.testing.assert_allclose(
        frac_rel,
        [0.0, 0.0],
    )

    # Additional test: one event exceeds twice the median.
    candidates = [
        (200, 500, 200e-6),
        (1000, 1200, 40e-6),
        (3500, 3800, 30e-6),
    ]

    # Median = 40 µV, relative threshold = 80 µV.
    # Only the first event qualifies.
    frac75, frac_rel, log_ptp = aggregate_slow_wave_features(
        candidates,
        n_epochs=2,
        n_samples=3000,
        fs=100.0,
    )

    np.testing.assert_allclose(
        frac_rel,
        [300 / 3000, 0.0],
    )

    print("Slow-wave frac_rel test passed.")

def test_slow_wave_log_ptp():

    candidates = [
        (200, 500, 40e-6),
        (1000, 1200, 80e-6),
        (2800, 3200, 120e-6),
    ]

    frac75, frac_rel, log_ptp = aggregate_slow_wave_features(
        candidates,
        n_epochs=3,
        n_samples=3000,
        fs=100.0,
    )

    expected = np.array([
        np.log1p(80.0),
        0.0,
        0.0,
    ])

    np.testing.assert_allclose(
        log_ptp,
        expected,
        rtol=1e-6,
        atol=1e-10,
    )

    print("Slow-wave log_ptp test passed.")


# K complexes
def detect_k_complex_candidates(
    filtered_eeg: np.ndarray,fs: float,min_neg_duration: float = 0.1,max_neg_duration: float = 0.5,min_total_duration: float = 0.5,
    max_total_duration: float = 1.5,min_neg_amp: float = 30e-6,min_pos_amp: float = 20e-6,min_ptp: float = 75e-6,
    min_peak_delay: float = 0.1,max_peak_delay: float = 0.5,) -> list[tuple[int, int, float]]:
    """
    Detect K-complex candidates in a continuous
    EEG signal filtered between 0.5 and 4 Hz.

    Returns
    -------
    events : list of (start, end, ptp)
        Start and end sample indices (end exclusive).
        Peak-to-peak amplitude in volts.
    """

    x = np.asarray(filtered_eeg, dtype=np.float64)

    if x.ndim != 1:
        raise ValueError("Expected a 1D EEG signal.")

    if not np.isfinite(fs) or fs <= 0:
        raise ValueError("Invalid sampling frequency.")

    if not np.all(np.isfinite(x)):
        raise ValueError("EEG contains non-finite values.")

    if x.size < 3:
        return []

    # 1. Detect negative half-waves
    negative_half_waves = detect_slow_wave_candidates(
        x,
        fs,
        min_duration=min_neg_duration,
        max_duration=max_neg_duration,
    )

    # 2. Identify positive-to-negative zero crossings
    neg_crossings = np.where(
        (x[:-1] >= 0) & (x[1:] < 0)
    )[0] + 1

    events = []

    # 3. Analyse each negative half-wave
    for start, neg_end, negative_peak in negative_half_waves:

        if negative_peak > -min_neg_amp:
            continue

        # Find the end of the following positive half-wave
        idx = np.searchsorted(
            neg_crossings,
            neg_end,
        )

        if idx >= len(neg_crossings):
            continue

        event_end = int(neg_crossings[idx])

        if event_end <= neg_end:
            continue

        # Check total event duration
        total_duration = (event_end - start) / fs

        if not min_total_duration <= total_duration <= max_total_duration:
            continue

        # Extract negative and positive components
        negative_segment = x[start:neg_end]
        positive_segment = x[neg_end:event_end]

        if negative_segment.size == 0 or positive_segment.size == 0:
            continue

        # Locate negative and positive peaks
        negative_peak_idx = (
            start + np.argmin(negative_segment)
        )

        positive_peak_idx = (
            neg_end + np.argmax(positive_segment)
        )

        positive_peak = float(x[positive_peak_idx])

        # Check positive peak amplitude
        if positive_peak < min_pos_amp:
            continue

        # Compute peak-to-peak amplitude
        ptp = positive_peak - negative_peak

        if ptp < min_ptp:
            continue

        # Check trough-to-peak delay
        peak_delay = (
            positive_peak_idx - negative_peak_idx
        ) / fs

        if not min_peak_delay <= peak_delay <= max_peak_delay:
            continue

        # Store accepted K-complex
        events.append(
            (int(start), event_end, float(ptp))
        )

    return events

def detect_segmented_k_complexes(
    filtered_epochs: np.ndarray,
    fs: float,
    epoch_onsets: np.ndarray,
) -> list[tuple[int, int, float]]:
    """
    Detect K-complex candidates within continuous EEG runs.

    Returns
    -------
    list of (start, end, ptp)
        Start and end are sample indices relative to
        the flattened epoch array (end exclusive).
        Peak-to-peak amplitude is expressed in volts.
    """

    filtered_epochs = np.asarray(
        filtered_epochs, dtype=np.float64
    )

    if filtered_epochs.ndim != 2:
        raise ValueError("Expected (n_epochs, n_samples).")

    n_epochs, n_samples = filtered_epochs.shape

    if len(epoch_onsets) != n_epochs:
        raise ValueError("Mismatch between epochs and onsets.")

    if n_epochs == 0:
        return []

    runs = find_continuous_epoch_runs(
        epoch_onsets,
        n_samples,
    )

    all_candidates = []

    for run_start, run_end in runs:

        segment = filtered_epochs[
            run_start:run_end
        ].reshape(-1)

        candidates = detect_k_complex_candidates(
            segment,
            fs,
        )

        offset = run_start * n_samples

        for start, end, ptp in candidates:

            all_candidates.append(
                (start + offset, end + offset, ptp)
            )

    return all_candidates

def characterize_k_complex_candidates(
    filtered_epochs: np.ndarray,
    filtered_eog_epochs: np.ndarray,
    fs: float,
    epoch_onsets: np.ndarray,
    candidates: list[tuple[int, int, float]],
    context_duration: float = 2.0,
    eog_context_duration: float = 0.5,
) -> list[dict]:
    """Characterize K-complex candidates using morphology,
    EEG context and EOG activity.
    """

    # Convert input arrays
    eeg = np.asarray(filtered_epochs, dtype=np.float64)
    eog = np.asarray(filtered_eog_epochs, dtype=np.float64)

    # Validate inputs
    if eeg.ndim != 2:
        raise ValueError("Expected 2D EEG epochs.")

    if eeg.shape != eog.shape:
        raise ValueError("EEG and EOG must have the same shape.")

    if not np.isfinite(fs) or fs <= 0:
        raise ValueError("Invalid sampling frequency.")

    if not np.isfinite(context_duration) or context_duration <= 0:
        raise ValueError("Invalid context duration.")

    if (
        not np.isfinite(eog_context_duration)
        or eog_context_duration < 0
    ):
        raise ValueError("Invalid EOG context duration.")

    n_epochs, n_samples = eeg.shape

    if len(epoch_onsets) != n_epochs:
        raise ValueError("Invalid number of epoch onsets.")

    if n_epochs == 0 or n_samples == 0:
        return []

    # Flatten signals
    eeg_flat = eeg.reshape(-1)
    eog_flat = eog.reshape(-1)

    # Identify continuous epoch runs
    runs = find_continuous_epoch_runs(
        epoch_onsets,
        n_samples,
    )

    run_bounds = {}

    for run_start, run_end in runs:
        for epoch_idx in range(run_start, run_end):

            run_bounds[epoch_idx] = (
                run_start * n_samples,
                run_end * n_samples,
            )

    # Convert context durations to samples
    context_samples = int(
        round(context_duration * fs)
    )

    eog_context_samples = int(
        round(eog_context_duration * fs)
    )

    rows = []

    # Characterize each candidate
    for start, end, ptp in candidates:

        epoch_idx = start // n_samples

        if not 0 <= epoch_idx < n_epochs:
            continue

        run_start, run_end = run_bounds[epoch_idx]

        # Ensure candidate does not cross a temporal gap
        if not run_start <= start < end <= run_end:
            continue

        event = eeg_flat[start:end]

        if event.size < 3:
            continue

        # -----------------------------------------
        # 1. K-complex morphology
        # -----------------------------------------

        # Negative peak
        neg_peak_idx = int(np.argmin(event))

        # Find negative-to-positive zero crossings
        pos_crossings = np.where(
            (event[:-1] < 0)
            & (event[1:] >= 0)
        )[0] + 1

        pos_crossings = pos_crossings[
            pos_crossings > neg_peak_idx
        ]

        if pos_crossings.size == 0:
            continue

        neg_end = int(pos_crossings[0])

        # Positive peak
        pos_peak_idx = neg_end + int(
            np.argmax(event[neg_end:])
        )

        # Duration metrics
        negative_duration = neg_end / fs

        positive_duration = (
            len(event) - neg_end
        ) / fs

        total_duration = len(event) / fs

        peak_delay = (
            pos_peak_idx - neg_peak_idx
        ) / fs

        negative_ratio = (
            negative_duration / total_duration
        )

        # Negative slope in microvolts per second
        if neg_peak_idx > 0:

            negative_slope = (
                (event[0] - event[neg_peak_idx])
                * 1e6
                / (neg_peak_idx / fs)
            )

        else:
            negative_slope = np.nan

        # Candidate peak-to-peak amplitude
        kc_ptp_uv = float(ptp * 1e6)

        # -----------------------------------------
        # 2. EEG context characterization
        # -----------------------------------------

        # Background before candidate
        before = eeg_flat[
            max(run_start, start - context_samples):start
        ]

        # Background after candidate
        after = eeg_flat[
            end:min(run_end, end + context_samples)
        ]

        # Combine background segments
        background = np.concatenate(
            [before, after]
        )

        # Robust background amplitude
        if background.size >= max(1, context_samples):

            background_ptp = (
                np.percentile(background, 95)
                - np.percentile(background, 5)
            )

            context_ratio = ptp / max(
                background_ptp,
                1e-6,
            )

        else:
            context_ratio = np.nan

        # -----------------------------------------
        # 3. EOG activity during candidate
        # -----------------------------------------

        eog_event = eog_flat[start:end]

        eog_ptp_uv = float(
            np.ptp(eog_event) * 1e6
        )

        # NEW: EOG-to-EEG amplitude ratio
        if kc_ptp_uv > 0:

            eog_eeg_ratio = (
                eog_ptp_uv / kc_ptp_uv
            )

        else:
            eog_eeg_ratio = np.nan

        # -----------------------------------------
        # 4. EOG activity around candidate
        # -----------------------------------------

        # NEW: Extended EOG window
        eog_window_start = max(
            run_start,
            start - eog_context_samples,
        )

        eog_window_end = min(
            run_end,
            end + eog_context_samples,
        )

        eog_context = eog_flat[
            eog_window_start:eog_window_end
        ]

        # NEW: Contextual EOG peak-to-peak amplitude
        eog_context_ptp_uv = float(
            np.ptp(eog_context) * 1e6
        )

        # -----------------------------------------
        # 5. EEG-EOG correlation
        # -----------------------------------------

        if (
            np.std(event) > 1e-12
            and np.std(eog_event) > 1e-12
        ):

            eeg_eog_corr = float(
                np.corrcoef(event, eog_event)[0, 1]
            )

        else:
            eeg_eog_corr = np.nan

        # NEW: Absolute EEG-EOG correlation
        abs_eeg_eog_corr = float(
            np.abs(eeg_eog_corr)
        )

        # -----------------------------------------
        # 6. Store candidate characteristics
        # -----------------------------------------

        rows.append({
            "epoch_idx": int(epoch_idx),
            "start": int(start),
            "end": int(end),

            # Morphology
            "kc_ptp_uv": kc_ptp_uv,
            "negative_duration": negative_duration,
            "positive_duration": positive_duration,
            "total_duration": total_duration,
            "peak_delay": peak_delay,
            "negative_ratio": negative_ratio,
            "negative_slope": negative_slope,

            # EEG context
            "context_ratio": context_ratio,

            # EOG activity
            "eog_ptp_uv": eog_ptp_uv,
            "eog_eeg_ratio": eog_eeg_ratio,
            "eog_context_ptp_uv": eog_context_ptp_uv,

            # EEG-EOG correlation
            "eeg_eog_corr": eeg_eog_corr,
            "abs_eeg_eog_corr": abs_eeg_eog_corr,
        })

    return rows

def select_k_complex_candidates(
    candidates: list[dict],
    min_context_ratio: float = 1.3,
    max_eog_eeg_ratio: float = 1.0,
    max_eog_context_ptp_uv: float = 100.0,
) -> list[dict]:
    """Select K-complex candidates using EEG
    context and EOG activity.
    """

    selected = []

    for candidate in candidates:

        context_ratio = candidate["context_ratio"]
        eog_eeg_ratio = candidate["eog_eeg_ratio"]
        eog_context_ptp_uv = candidate["eog_context_ptp_uv"]

        # Reject candidates with invalid characteristics
        if not np.all(np.isfinite([
            context_ratio,
            eog_eeg_ratio,
            eog_context_ptp_uv,
        ])):
            continue

        # Reject candidates with insufficient EEG contrast
        if context_ratio < min_context_ratio:
            continue

        # Reject candidates with excessive relative EOG activity
        if eog_eeg_ratio > max_eog_eeg_ratio:
            continue

        # Reject candidates with excessive contextual EOG activity
        if eog_context_ptp_uv > max_eog_context_ptp_uv:
            continue

        selected.append(candidate)

    return selected

def aggregate_k_complex_features(
    candidates: list[dict],
    n_epochs: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Aggregate selected K-complex candidates into epoch-level features.

    Returns
    -------
    kc_count : np.ndarray
        Number of K-complexes starting in each epoch.

    kc_max_amp : np.ndarray
        Log-transformed maximum peak-to-peak amplitude
        in microvolts for each epoch.
    """

    if n_epochs < 0:
        raise ValueError("Invalid number of epochs.")

    kc_count = np.zeros(n_epochs, dtype=np.int64)
    kc_max_amp = np.zeros(n_epochs, dtype=np.float64)

    for candidate in candidates:

        epoch_idx = candidate["epoch_idx"]
        ptp_uv = candidate["kc_ptp_uv"]

        if not 0 <= epoch_idx < n_epochs:
            raise ValueError("Invalid candidate epoch index.")

        if not np.isfinite(ptp_uv) or ptp_uv <= 0:
            raise ValueError("Invalid K-complex amplitude.")

        # Count K-complexes starting in this epoch
        kc_count[epoch_idx] += 1

        # Keep the maximum peak-to-peak amplitude
        kc_max_amp[epoch_idx] = max(
            kc_max_amp[epoch_idx],
            ptp_uv,
        )

    # Log-transform amplitudes expressed in microvolts
    kc_max_amp = np.log1p(kc_max_amp)

    return kc_count, kc_max_amp

def compute_k_complex_spindle_features(
    candidates: list[dict],
    spindles: list[tuple[int, int]],
    epoch_onsets: np.ndarray,
    n_samples: int,
    fs: float,
    max_delay: float = 1.0,
) -> np.ndarray:
    """Count K-complexes followed by a spindle within
    the specified delay, without crossing temporal gaps.
    """

    if not np.isfinite(fs) or fs <= 0:
        raise ValueError("Invalid sampling frequency.")

    if not np.isfinite(max_delay) or max_delay < 0:
        raise ValueError("Invalid maximum delay.")

    n_epochs = len(epoch_onsets)

    kc_spindle = np.zeros(n_epochs, dtype=np.int64)

    runs = find_continuous_epoch_runs(
        epoch_onsets,
        n_samples,
    )

    # Associate each epoch with its continuous segment.
    run_bounds = {}

    for run_start, run_end in runs:
        for epoch_idx in range(run_start, run_end):
            run_bounds[epoch_idx] = (
                run_start * n_samples,
                run_end * n_samples,
            )

    if not candidates or not spindles:
        return kc_spindle

    # Sort spindle onset indices.
    spindle_starts = np.sort(
        np.array(
            [start for start, end in spindles],
            dtype=np.int64,
        )
    )

    max_delay_samples = int(np.floor(max_delay * fs))

    for candidate in candidates:

        epoch_idx = candidate["epoch_idx"]
        kc_start = candidate["start"]
        kc_end = candidate["end"]

        if not 0 <= epoch_idx < n_epochs:
            raise ValueError("Invalid candidate epoch index.")

        run_start, run_end = run_bounds[epoch_idx]

        if not run_start <= kc_start < kc_end <= run_end:
            raise ValueError("Invalid K-complex boundaries.")

        # Find the first spindle starting after the K-complex.
        spindle_idx = np.searchsorted(
            spindle_starts,
            kc_end,
            side="left",
        )

        if spindle_idx >= len(spindle_starts):
            continue

        spindle_start = spindle_starts[spindle_idx]

        # Reject associations crossing a temporal gap.
        if spindle_start >= run_end:
            continue

        delay_samples = spindle_start - kc_end

        # Count each K-complex at most once.
        if delay_samples <= max_delay_samples:
            kc_spindle[epoch_idx] += 1

    return kc_spindle

def compute_k_complex_features(
    eeg_epochs: np.ndarray,
    filtered_eog_epochs: np.ndarray,
    fs: float,
    epoch_onsets: np.ndarray,
    spindles: list[tuple[int, int]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract epoch-level K-complex features for one EEG channel."""

    n_epochs, n_samples = eeg_epochs.shape

    # 1. Filter EEG in the slow-wave frequency band.
    filtered_eeg = compute_segmented_slow_wave_signal(
        eeg_epochs,
        fs,
        epoch_onsets,
    )

    # 2. Detect morphological K-complex candidates.
    candidates = detect_segmented_k_complexes(
        filtered_eeg,
        fs,
        epoch_onsets,
    )

    # 3. Characterize EEG context and EOG activity.
    characterized = characterize_k_complex_candidates(
        filtered_eeg,
        filtered_eog_epochs,
        fs,
        epoch_onsets,
        candidates,
    )

    # 4. Select candidates using the established thresholds.
    selected = select_k_complex_candidates(
        characterized,
    )

    # 5. Aggregate count and maximum amplitude.
    kc_count, kc_max_amp = aggregate_k_complex_features(
        selected,
        n_epochs,
    )

    # 6. Count K-complexes followed by a spindle.
    kc_spindle = compute_k_complex_spindle_features(
        selected,
        spindles,
        epoch_onsets,
        n_samples,
        fs,
    )

    return kc_count, kc_max_amp, kc_spindle


def make_synthetic_k_complex(
    fs: float = 100.0,
    neg_duration: float = 0.25,
    pos_duration: float = 0.35,
    neg_amp: float = 60e-6,
    pos_amp: float = 50e-6,
):
    """Generate an idealized K-complex for unit testing."""

    n_neg = int(round(neg_duration * fs))
    n_pos = int(round(pos_duration * fs))

    negative_wave = -neg_amp * np.sin(
        np.pi * np.arange(1, n_neg + 1) / (n_neg + 1)
    )

    positive_wave = pos_amp * np.sin(
        np.pi * np.arange(1, n_pos + 1) / (n_pos + 1)
    )

    x = np.concatenate([
        np.zeros(int(fs)),
        negative_wave,
        positive_wave,
        np.array([-1e-6]),
        np.zeros(int(fs)),
    ])

    return x

def test_aggregate_k_complex_features():
    """Test epoch-level K-complex feature aggregation."""

    n_epochs = 4

    candidates = [
        {
            "epoch_idx": 0,
            "kc_ptp_uv": 80.0,
        },
        {
            "epoch_idx": 0,
            "kc_ptp_uv": 120.0,
        },
        {
            "epoch_idx": 1,
            "kc_ptp_uv": 95.0,
        },
        {
            "epoch_idx": 3,
            "kc_ptp_uv": 150.0,
        },
        {
            "epoch_idx": 3,
            "kc_ptp_uv": 90.0,
        },
    ]

    kc_count, kc_max_amp = aggregate_k_complex_features(
        candidates,
        n_epochs,
    )

    expected_count = np.array([2, 1, 0, 2])

    expected_amp = np.log1p(
        np.array([120.0, 95.0, 0.0, 150.0])
    )

    assert kc_count.shape == (n_epochs,)
    assert kc_max_amp.shape == (n_epochs,)

    assert np.array_equal(kc_count, expected_count)
    assert np.allclose(kc_max_amp, expected_amp)

    # Test recording without K-complexes
    empty_count, empty_amp = aggregate_k_complex_features(
        [],
        n_epochs,
    )

    assert np.all(empty_count == 0)
    assert np.all(empty_amp == 0)

    print("KC count:", kc_count)
    print("KC max amplitude (log):", kc_max_amp)
    print("Empty candidate list: OK")

    print("test_aggregate_k_complex_features passed.")


def test_k_complex_detector():

    fs = 100.0

    x = make_synthetic_k_complex(fs=fs)

    events = detect_k_complex_candidates(x, fs)

    print("Detected K-complexes:", events)

    assert len(events) == 1, (
        "Expected exactly one K-complex."
    )

    start, end, ptp = events[0]

    duration = (end - start) / fs

    assert start == 100

    assert np.isclose(
        duration, 0.60, atol=1 / fs
    )

    assert np.isclose(
        ptp, 110e-6, atol=1e-6
    )

    print("Start:", start)
    print("End:", end)
    print("Duration:", duration, "s")
    print("PTP amplitude:", ptp * 1e6, "µV")

    print("test_k_complex_detector passed.")

def test_k_complex_rejection():
    """Check that invalid K-complex candidates are rejected."""

    fs = 100.0

    cases = [
        (
            "Negative amplitude too low",
            {"neg_amp": 20e-6, "pos_amp": 60e-6},
        ),
        (
            "Positive amplitude too low",
            {"neg_amp": 80e-6, "pos_amp": 10e-6},
        ),
        (
            "PTP amplitude too low",
            {"neg_amp": 35e-6, "pos_amp": 30e-6},
        ),
        (
            "Negative duration too short",
            {"neg_duration": 0.05, "pos_duration": 0.55},
        ),
        (
            "Negative duration too long",
            {"neg_duration": 0.60, "pos_duration": 0.30},
        ),
        (
            "Total duration too short",
            {"neg_duration": 0.20, "pos_duration": 0.20},
        ),
        (
            "Peak delay too long",
            {"neg_duration": 0.40, "pos_duration": 0.80},
        ),
    ]

    for name, params in cases:

        x = make_synthetic_k_complex(fs=fs, **params)

        events = detect_k_complex_candidates(x, fs)

        assert len(events) == 0, (
            f"{name}: expected no K-complex, got {events}"
        )

        print(f"{name}: passed.")

    print("test_k_complex_rejection passed.")

def test_k_complex_empty_signal():
    """Check that a flat EEG produces no K-complexes."""

    fs = 100.0

    x = np.zeros(3000)

    events = detect_k_complex_candidates(x, fs)

    assert len(events) == 0

    print("test_k_complex_empty_signal passed.")

def test_segmented_k_complex_detector():
    """Check detection across continuous epochs and gaps."""

    fs = 100.0
    n_samples = 3000

    # Create two epochs
    x = np.zeros(2 * n_samples)

    # Generate a synthetic K-complex
    synthetic = make_synthetic_k_complex(fs=fs)

    # Extract the event and its closing negative sample
    event = synthetic[100:161]

    # Insert the event across the epoch boundary
    start = 2975
    x[start:start + len(event)] = event

    filtered_epochs = x.reshape(2, n_samples)

    # Case 1: continuous epochs
    continuous_onsets = np.array([0, 3000])

    events = detect_segmented_k_complexes(
        filtered_epochs,
        fs,
        continuous_onsets,
    )

    print("Continuous epochs:", events)

    assert len(events) == 1
    assert events[0][0] == 2975
    assert events[0][1] == 3035

    assert np.isclose(
        events[0][2], 110e-6, atol=1e-6
    )

    # Case 2: epochs separated by a gap
    discontinuous_onsets = np.array([0, 6000])

    events = detect_segmented_k_complexes(
        filtered_epochs,
        fs,
        discontinuous_onsets,
    )

    print("Discontinuous epochs:", events)

    assert len(events) == 0

    print("test_segmented_k_complex_detector passed.")

def test_k_complex_spindle_features():

    fs = 100.0
    n_samples = 3000

    # Epochs 0 and 1 are continuous.
    # A temporal gap exists before epoch 2.
    epoch_onsets = np.array([0, 3000, 9000])

    candidates = [
        # Spindle 0.5 s after KC
        {"epoch_idx": 0, "start": 100, "end": 160},

        # Spindle exactly 1 s after KC
        {"epoch_idx": 0, "start": 500, "end": 560},

        # Spindle more than 1 s after KC
        {"epoch_idx": 0, "start": 1000, "end": 1060},

        # Association across continuous epochs
        {"epoch_idx": 0, "start": 2900, "end": 2960},

        # Association across a temporal gap
        {"epoch_idx": 1, "start": 5900, "end": 5960},

        # KC without a following spindle
        {"epoch_idx": 2, "start": 7000, "end": 7060},
    ]

    spindles = [
        (210, 270),
        (280, 340),
        (660, 720),
        (1161, 1221),
        (3020, 3080),
        (6020, 6080),
    ]

    kc_spindle = compute_k_complex_spindle_features(
        candidates,
        spindles,
        epoch_onsets,
        n_samples,
        fs,
    )

    expected = np.array([3, 0, 0])

    assert np.array_equal(kc_spindle, expected)

    # No spindles
    empty_result = compute_k_complex_spindle_features(
        candidates,
        [],
        epoch_onsets,
        n_samples,
        fs,
    )

    assert np.all(empty_result == 0)

    # No K-complexes
    empty_result = compute_k_complex_spindle_features(
        [],
        spindles,
        epoch_onsets,
        n_samples,
        fs,
    )

    assert np.all(empty_result == 0)

    print("KC-spindle count:", kc_spindle)
    print("Empty event lists: OK")
    print("test_k_complex_spindle_features passed.")


def test_segmented_k_complex_offset():
    """Check event indices after a discontinuity."""

    fs = 100.0
    n_samples = 3000

    filtered_epochs = np.zeros((2, n_samples))

    synthetic = make_synthetic_k_complex(fs=fs)

    # Insert the synthetic signal in the second epoch
    filtered_epochs[1, :len(synthetic)] = synthetic

    epoch_onsets = np.array([0, 6000])

    events = detect_segmented_k_complexes(
        filtered_epochs,
        fs,
        epoch_onsets,
    )

    print("Events after gap:", events)

    assert len(events) == 1
    assert events[0][0] == 3100
    assert events[0][1] == 3160

    assert np.isclose(
        events[0][2], 110e-6, atol=1e-6
    )

    print("test_segmented_k_complex_offset passed.")

def test_k_complex_characterization():
    """Check morphological and EOG measurements."""

    fs = 100.0
    n_samples = 3000

    eeg = np.zeros((1, n_samples))
    eog = np.zeros((1, n_samples))

    synthetic = make_synthetic_k_complex(fs=fs)

    eeg[0, :len(synthetic)] = synthetic

    # Simulate an EOG signal proportional to EEG
    eog[0] = 0.5 * eeg[0]

    epoch_onsets = np.array([0])

    candidates = detect_segmented_k_complexes(
        eeg,
        fs,
        epoch_onsets,
    )

    rows = characterize_k_complex_candidates(
        eeg,
        eog,
        fs,
        epoch_onsets,
        candidates,
    )

    assert len(rows) == 1

    result = rows[0]

    for key, value in result.items():
        print(f"{key}: {value}")

    assert result["epoch_idx"] == 0

    assert np.isclose(
        result["kc_ptp_uv"], 110, atol=1
    )

    assert np.isclose(
        result["negative_duration"], 0.25
    )

    assert np.isclose(
        result["positive_duration"], 0.35
    )

    assert np.isclose(
        result["total_duration"], 0.60
    )

    assert np.isclose(
        result["peak_delay"], 0.30, atol=1 / fs
    )

    assert np.isclose(
        result["negative_ratio"], 0.25 / 0.60
    )

    assert np.isclose(
        result["eog_ptp_uv"], 55, atol=1
    )

    assert np.isclose(
        result["eeg_eog_corr"], 1.0
    )

    assert result["negative_slope"] > 0

    assert result["context_ratio"] > 10

    print("test_k_complex_characterization passed.")

def test_k_complex_negative_eog_correlation():
    """Test characterization with negatively correlated EOG."""

    fs = 100.0
    n_samples = 3000

    eeg = np.zeros((1, n_samples))

    synthetic = make_synthetic_k_complex(fs=fs)

    eeg[0, :len(synthetic)] = synthetic

    eog = -0.5 * eeg

    epoch_onsets = np.array([0])

    candidates = detect_segmented_k_complexes(
        eeg,
        fs,
        epoch_onsets,
    )

    rows = characterize_k_complex_candidates(
        eeg,
        eog,
        fs,
        epoch_onsets,
        candidates,
    )

    assert len(rows) == 1

    row = rows[0]

    assert np.isclose(row["eeg_eog_corr"], -1.0)
    assert np.isclose(row["abs_eeg_eog_corr"], 1.0)
    assert np.isclose(row["eog_eeg_ratio"], 0.5)

    print("Signed correlation:", row["eeg_eog_corr"])
    print("Absolute correlation:", row["abs_eeg_eog_corr"])
    print("EOG/EEG ratio:", row["eog_eeg_ratio"])

    print("test_k_complex_negative_eog_correlation passed.")

def test_k_complex_eog_context():
    """Test detection of EOG activity outside candidate boundaries."""

    fs = 100.0
    n_samples = 3000

    eeg = np.zeros((1, n_samples))

    synthetic = make_synthetic_k_complex(fs=fs)

    eeg[0, :len(synthetic)] = synthetic

    eog = 0.5 * eeg

    epoch_onsets = np.array([0])

    candidates = detect_segmented_k_complexes(
        eeg,
        fs,
        epoch_onsets,
    )

    assert len(candidates) == 1

    start, end, ptp = candidates[0]

    # Add EOG activity 0.2 seconds before candidate onset
    artifact_idx = start - int(round(0.2 * fs))

    eog[0, artifact_idx] = 200e-6

    rows = characterize_k_complex_candidates(
        eeg,
        eog,
        fs,
        epoch_onsets,
        candidates,
        eog_context_duration=0.5,
    )

    assert len(rows) == 1

    row = rows[0]

    assert np.isclose(row["eog_ptp_uv"], 55.0)

    assert np.isclose(row["eog_context_ptp_uv"], 230.0)

    assert np.isclose(row["eog_eeg_ratio"], 0.5)

    assert (
        row["eog_context_ptp_uv"]
        >= row["eog_ptp_uv"]
    )

    print("Event EOG PTP:", row["eog_ptp_uv"])
    print("Context EOG PTP:", row["eog_context_ptp_uv"])
    print("EOG/EEG ratio:", row["eog_eeg_ratio"])

    print("test_k_complex_eog_context passed.")

def test_k_complex_eog_context_gap():
    """Ensure EOG context does not cross temporal gaps."""

    fs = 100.0
    n_samples = 3000

    eeg = np.zeros((2, n_samples))

    synthetic = make_synthetic_k_complex(fs=fs)

    # Place candidate close to the beginning of epoch 2
    eeg[1, :len(synthetic) - 100] = synthetic[100:]

    # Shift by 10 samples to preserve the onset crossing
    eeg[1] = np.roll(eeg[1], 10)

    eog = 0.5 * eeg

    # Large EOG artifact at the end of epoch 1
    eog[0, -10] = 500e-6

    # Epochs separated by a temporal gap
    epoch_onsets = np.array([0, 6000])

    candidates = detect_segmented_k_complexes(
        eeg,
        fs,
        epoch_onsets,
    )

    assert len(candidates) == 1

    rows = characterize_k_complex_candidates(
        eeg,
        eog,
        fs,
        epoch_onsets,
        candidates,
        eog_context_duration=0.5,
    )

    assert len(rows) == 1

    row = rows[0]

    assert row["epoch_idx"] == 1

    assert np.isclose(row["eog_context_ptp_uv"], 55.0)

    print("Candidate epoch:", row["epoch_idx"])
    print("Context EOG PTP:", row["eog_context_ptp_uv"])

    print("test_k_complex_eog_context_gap passed.")


# ---------------------------------------------------------
# Extended spectral, EOG and EMG features
# ---------------------------------------------------------
# Bands in Hz. The upper edge is exclusive, except beta, which closes 0.5-30 Hz.
EXTENDED_BANDS = {
    "sdelta": (0.5, 2.0),
    "fdelta": (2.0, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 11.0),
    "sigma": (11.0, 16.0),
    "beta": (16.0, 30.0),
}
EXTENDED_TOTAL_BAND = (0.5, 30.0)

POWER_FLOOR_UV2 = 1e-3      # power floor before logs and ratios
AMPLITUDE_FLOOR_UV = 1e-2   # amplitude floor before logs (EMG can be <= 0)
MIN_SHAPE_STD_UV = 0.1      # below this a channel is treated as near-flat

REM_LOWPASS_HZ = 5.0
REM_VELOCITY_FACTOR = 5.0
REM_MERGE_SEC = 0.1


def compute_extended_spectral_features(
    signal_uv: np.ndarray,
    fs: float,
    prefix: str,
) -> Dict[str, np.ndarray]:
    """
    Band powers, band ratios and spectral shape of one channel.

    Welch PSD with 2 s Hann windows (0.5 Hz bins).
    Log powers are natural logs of µV² and ratios are natural-log ratios.

    Parameters
    ----------
    signal_uv : array, shape (n_epochs, n_samples)
        Signal in µV.
    fs : float
        Sampling frequency in Hz.
    prefix : str
        Channel prefix of the feature names.
    """

    freqs, psd = welch(
        signal_uv,
        fs=fs,
        window="hann",
        nperseg=int(min(2 * fs, signal_uv.shape[-1])),
        axis=-1,
    )

    total_mask = (
        (freqs >= EXTENDED_TOTAL_BAND[0])
        & (freqs <= EXTENDED_TOTAL_BAND[1])
    )
    freqs, psd = freqs[total_mask], psd[:, total_mask]
    df = freqs[1] - freqs[0]

    total = psd.sum(axis=1) * df
    valid = total > POWER_FLOOR_UV2

    power = {}

    for band, (low, high) in EXTENDED_BANDS.items():
        upper = freqs <= high if band == "beta" else freqs < high
        power[band] = psd[:, (freqs >= low) & upper].sum(axis=1) * df

    floored = {
        band: np.maximum(values, POWER_FLOOR_UV2)
        for band, values in power.items()
    }

    feats = {}

    for band in EXTENDED_BANDS:
        feats[f"{prefix}_log_{band}"] = np.log(floored[band])
        feats[f"{prefix}_rel_{band}"] = (
            power[band] / np.maximum(total, POWER_FLOOR_UV2)
        )

    # ---- Stage-transition ratios ----
    delta = np.maximum(power["sdelta"] + power["fdelta"], POWER_FLOOR_UV2)
    alpha_beta = np.maximum(power["alpha"] + power["beta"], POWER_FLOOR_UV2)

    feats[f"{prefix}_theta_delta"] = np.log(floored["theta"] / delta)
    feats[f"{prefix}_alpha_theta"] = np.log(floored["alpha"] / floored["theta"])
    feats[f"{prefix}_sigma_ad"] = np.log(floored["sigma"] / alpha_beta)
    feats[f"{prefix}_slow_fast"] = np.log(delta / alpha_beta)

    # ---- Spectral shape ----
    cumulative = np.cumsum(psd, axis=1) * df

    for percent in (50, 95):
        edge = np.argmax(
            cumulative >= percent / 100 * total[:, None],
            axis=1,
        )
        feats[f"{prefix}_sef{percent}"] = np.where(valid, freqs[edge], 0.0)

    prob = psd / np.maximum(psd.sum(axis=1, keepdims=True), 1e-12)
    feats[f"{prefix}_spec_entropy"] = (
        -(prob * np.log(prob + 1e-12)).sum(axis=1) / np.log(len(freqs))
    )
    feats[f"{prefix}_peak_freq"] = np.where(
        valid, freqs[np.argmax(psd, axis=1)], 0.0
    )

    # Aperiodic slope: least-squares line of log PSD vs log f, 2-30 Hz.
    fit = freqs >= 2.0
    log_f = np.log(freqs[fit])
    log_f = log_f - log_f.mean()
    log_p = np.log(np.maximum(psd[:, fit], POWER_FLOOR_UV2 / 30))
    feats[f"{prefix}_slope"] = np.einsum(
        "ij,j->i",
        log_p - log_p.mean(axis=1, keepdims=True),
        log_f,
    ) / np.sum(log_f ** 2)

    return feats


def compute_extended_time_features(
    signal_uv: np.ndarray,
    prefix: str,
) -> Dict[str, np.ndarray]:
    """Log SD, Hjorth mobility/complexity and zero-crossing rate."""

    x = signal_uv - signal_uv.mean(axis=1, keepdims=True)
    std = x.std(axis=1)
    valid = std >= MIN_SHAPE_STD_UV

    var0 = x.var(axis=1)
    var1 = np.diff(x, axis=1).var(axis=1)
    var2 = np.diff(x, n=2, axis=1).var(axis=1)

    mobility = np.sqrt(
        np.divide(var1, var0, out=np.zeros_like(var0), where=valid)
    )
    mobility_d = np.sqrt(
        np.divide(
            var2, var1,
            out=np.zeros_like(var0),
            where=valid & (var1 > 0),
        )
    )

    # Carry the last nonzero sign through exact zeros, as for eeg_zcr.
    signs = np.sign(x)
    indices = np.maximum.accumulate(
        np.where(signs != 0, np.arange(x.shape[1]), 0), axis=1
    )
    signs = np.take_along_axis(signs, indices, axis=1)
    crossings = (signs[:, :-1] * signs[:, 1:]) < 0

    return {
        f"{prefix}_log_sd": np.log(np.maximum(std, AMPLITUDE_FLOOR_UV)),
        f"{prefix}_hjorth_mob": mobility,
        f"{prefix}_hjorth_comp": np.divide(
            mobility_d, mobility,
            out=np.zeros_like(mobility),
            where=mobility > 0,
        ),
        f"{prefix}_zcr": crossings.sum(axis=1) / (x.shape[1] - 1),
    }


def compute_eye_movement_features(
    eog_uv: np.ndarray,
    fs: float,
    epoch_onsets: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Eye-movement episodes per epoch and fraction of time in them.

    An episode is a run where the velocity of the 5 Hz low-passed EOG
    exceeds 5 times the recording median velocity. Runs closer than
    0.1 s are counted once. The fraction is not merged. No stage labels
    are used, and each continuous run of epochs is filtered separately.
    """

    n_epochs, n_samples = eog_uv.shape
    runs = find_continuous_epoch_runs(epoch_onsets, n_samples)

    sos = butter(
        4,
        REM_LOWPASS_HZ,
        btype="lowpass",
        fs=fs,
        output="sos",
    )

    velocity = np.empty((n_epochs, n_samples))

    for start, end in runs:
        filtered = sosfiltfilt(sos, eog_uv[start:end].ravel())
        velocity[start:end] = np.abs(
            np.gradient(filtered) * fs
        ).reshape(-1, n_samples)

    threshold = REM_VELOCITY_FACTOR * np.median(velocity)
    max_gap = int(round(REM_MERGE_SEC * fs))

    count = np.zeros(n_epochs)
    fraction = np.zeros(n_epochs)

    for start, end in runs:
        above = velocity[start:end].ravel() > threshold
        edges = np.diff(np.r_[0, above.astype(np.int8), 0])
        onsets = np.flatnonzero(edges == 1)
        offsets = np.flatnonzero(edges == -1)

        if len(onsets):
            keep = np.r_[True, onsets[1:] - offsets[:-1] > max_gap]
            np.add.at(count, start + onsets[keep] // n_samples, 1)

        fraction[start:end] = above.reshape(-1, n_samples).mean(axis=1)

    return count, fraction


def compute_eog_eeg_correlation(
    eog_uv: np.ndarray,
    eeg_uv: np.ndarray,
    fs: float,
) -> np.ndarray:
    """Epoch-wise Pearson correlation, with EOG band-matched to P1 EEG."""

    sos = butter(
        4,
        (0.5, 40.0),
        btype="bandpass",
        fs=fs,
        output="sos",
    )
    eog = sosfiltfilt(sos, eog_uv, axis=-1)
    eog = eog - eog.mean(axis=1, keepdims=True)
    eeg = eeg_uv - eeg_uv.mean(axis=1, keepdims=True)

    std_eog, std_eeg = eog.std(axis=1), eeg.std(axis=1)

    return np.divide(
        (eog * eeg).mean(axis=1),
        std_eog * std_eeg,
        out=np.zeros(len(eog)),
        where=(std_eog >= MIN_SHAPE_STD_UV) & (std_eeg >= MIN_SHAPE_STD_UV),
    )


def compute_emg_envelope_features(
    envelope_uv: np.ndarray,
) -> Dict[str, np.ndarray]:
    """Log statistics of the native-rate EMG envelope, in µV."""

    stats = {
        "mean": envelope_uv.mean(axis=1),
        "sd": envelope_uv.std(axis=1),
        "min": envelope_uv.min(axis=1),
        "max": envelope_uv.max(axis=1),
    }

    return {
        f"emg_log_{name}": np.log(np.maximum(values, AMPLITUDE_FLOOR_UV))
        for name, values in stats.items()
    }


def test_extended_spectral_features():
    """A sine must put its power in its own band."""

    fs = 100.0
    t = np.arange(3000) / fs

    for band, freq in {
        "sdelta": 1.0, "fdelta": 3.0, "theta": 6.0,
        "alpha": 9.5, "sigma": 13.0, "beta": 22.0,
    }.items():
        x = 10.0 * np.sin(2 * np.pi * freq * t)[None]
        feats = compute_extended_spectral_features(x, fs, "x")

        assert feats[f"x_rel_{band}"][0] > 0.9
        # A 10 µV sine has a power of 50 µV².
        assert np.isclose(np.exp(feats[f"x_log_{band}"][0]), 50.0, atol=3.0)
        assert abs(feats["x_peak_freq"][0] - freq) <= 0.5
        assert abs(feats["x_sef50"][0] - freq) <= 0.5

    rng = np.random.default_rng(0)
    white = compute_extended_spectral_features(
        rng.normal(0, 10, (50, 3000)), fs, "x"
    )
    brown = compute_extended_spectral_features(
        np.cumsum(rng.normal(size=(50, 3000)), axis=1), fs, "x"
    )

    assert np.allclose(
        sum(white[f"x_rel_{band}"] for band in EXTENDED_BANDS), 1.0
    )
    assert abs(white["x_slope"].mean()) < 0.1
    assert abs(brown["x_slope"].mean() + 2.0) < 0.3
    assert white["x_spec_entropy"].mean() > 0.95

    print("test_extended_spectral_features passed.")


def test_extended_time_features():
    t = np.arange(3000) / 100.0
    feats = compute_extended_time_features(
        20.0 * np.sin(2 * np.pi * 5 * t)[None], "x"
    )
    assert np.isclose(feats["x_zcr"][0], 0.1, atol=0.005)

    # Flat signals must stay finite.
    flat = np.zeros((2, 3000))
    feats = {
        **compute_extended_spectral_features(flat, 100.0, "x"),
        **compute_extended_time_features(flat, "x"),
        **compute_emg_envelope_features(flat[:, :30]),
    }
    assert all(np.isfinite(v).all() for v in feats.values())

    print("test_extended_time_features passed.")


def test_eye_movement_features():
    """Saccade-like steps in one quiet epoch must be detected there."""

    fs = 100.0
    x = np.random.default_rng(0).normal(0, 0.3, (6, 3000))

    for s in (500, 1500, 2500):
        x[2, s:] += 60 * (1 - np.exp(-np.arange(3000 - s) / 5))

    x[3:] += 180
    count, fraction = compute_eye_movement_features(
        x, fs, np.arange(6) * 3000
    )
    others = [0, 1, 4, 5]

    assert count[2] >= 3
    assert fraction[2] > 3 * fraction[others].mean()

    print("test_eye_movement_features passed.")


def test_eog_eeg_correlation():
    rng = np.random.default_rng(0)
    t = np.arange(3000) / 100.0
    x = 20 * np.sin(2 * np.pi * 5 * t)[None] + rng.normal(0, 0.01, (3, 3000))

    assert np.allclose(compute_eog_eeg_correlation(x, x, 100.0), 1, atol=0.01)
    assert np.allclose(compute_eog_eeg_correlation(x, -x, 100.0), -1, atol=0.01)

    print("test_eog_eeg_correlation passed.")


# ---------------------------------------------------------
# Feature extractor
# ---------------------------------------------------------
@dataclass
class AdvancedSleepFeatures:
    """Extracts additional features per 30 s epoch.

    Input: Preprocessed Recording whose .epochs["eeg"] and .epochs["emg"] are 2D arrays
    of shape (n_epochs, n_samples). Everything is vectorized over epochs.

    Features
    --------
    eeg_rel_delta      relative power 0.5-4 Hz  (within 0.5-30 Hz)
    eeg_rel_sigma      relative power 11-16 Hz  (within 0.5-30 Hz)
    eeg_sef_95         spectral edge frequency (95 % of power, 0.5-30 Hz)
    eeg_zcr            zero-crossing rate of the mean-removed EEG
    eeg_dwt_d2_energy  relative wavelet energy of detail level 2 (~12.5-25 Hz at 100 Hz)
    emg_wl             waveform length (sum of absolute sample-to-sample changes)
    emg_median_freq    median frequency of the EMG spectrum (10-45 Hz)
                       -> skipped automatically if the EMG is a low-rate envelope

    Extended features (see compute_extended_* functions)
    ----------------------------------------------------
    fpz_ / pz_ / eog_  log and relative band powers, band ratios, spectral shape,
                       log SD, and (pz, eog) Hjorth mobility/complexity and ZCR
    eog_rem_count, eog_fast_frac, eog_fpz_corr
    emg_log_mean / sd / min / max of the native-rate EMG envelope
    """

    epoch_sec: float = 30.0
    eeg_band: tuple = (0.5, 30.0)       # band used as "total power" for EEG
    delta_band: tuple = (0.5, 4.0)
    sigma_band: tuple = (11.0, 16.0)
    sef_threshold: float = 0.95
    emg_band: tuple = (10.0, 45.0)      # band used for EMG median frequency
    wavelet: str = "db4"
    wavelet_level: int = 2              # D2 level
    min_emg_fs_for_spectrum: float = 50.0
    # Set True if your Recording upsampled a 1 Hz EMG envelope to 100 Hz:
    emg_is_envelope: bool = False
    # Supply the ORIGINAL EDF rate; recording.fs may describe a resampled array.
    emg_native_fs: float | None = None
    # Skew and kurtosis
    min_stat_std: float = 1e-7  # 0.1 µV, provisional threshold

    # ---------- helpers ----------
    @staticmethod
    def _band_mask(freqs: np.ndarray, lo: float, hi: float, include_hi: bool = False):
        return (freqs >= lo) & ((freqs <= hi) if include_hi else (freqs < hi))

    @staticmethod
    def _psd(x: np.ndarray, fs: float):
        nperseg = int(min(2 * fs, x.shape[-1]))  # 2 s windows -> 0.5 Hz resolution
        return welch(x, fs=fs, window="hann", nperseg=nperseg, axis=-1)

    @staticmethod
    def _safe_moments(signal: np.ndarray, min_std: float):
        epoch_std = np.std(signal, axis=-1)
        valid = epoch_std >= min_std

        skew_values = np.full(signal.shape[0], np.nan)
        kurt_values = np.full(signal.shape[0], np.nan)

        if np.any(valid):
            skew_values[valid] = skew(signal[valid], axis=-1, bias=False)
            kurt_values[valid] = kurtosis(
                signal[valid],
                axis=-1,
                fisher=False,
                bias=False
            )

        return skew_values, kurt_values, valid

    # ---------- main ----------
    def extract(self, recording: Recording, raw_recording: Recording | None = None,) -> Dict[str, np.ndarray]:
        eeg = np.asarray(recording.epochs["eeg"], dtype=np.float64)
        emg = np.asarray(recording.epochs["emg"], dtype=np.float64)
        eeg_pz = np.asarray(recording.epochs["eeg_pz"], dtype=np.float64)
        eog = np.asarray(recording.epochs["eog"], dtype=np.float64)
        signals = {
            "eeg": eeg,
            "eeg_pz": eeg_pz,
            "eog": eog,
            "emg": emg,
        }

        for name, signal in signals.items():
            if signal.ndim != 2:
                raise ValueError(f"{name} must be a 2D array.")

            if signal.shape[0] != eeg.shape[0]:
                raise ValueError(f"{name} has a different number of epochs.")

            if signal.shape[1] < 2:
                raise ValueError(f"{name} must contain at least two samples per epoch.")

            if not np.isfinite(signal).all():
                raise ValueError(f"{name} contains non-finite values.")

        n_epochs, n_eeg = eeg.shape
        eeg_fs = float(getattr(recording, "fs", None) or n_eeg / self.epoch_sec)
        emg_fs = eeg_fs if emg.shape[1] == n_eeg else emg.shape[1] / self.epoch_sec
        native_emg_fs = emg_fs if self.emg_native_fs is None else self.emg_native_fs
        if not np.isfinite(eeg_fs) or eeg_fs <= 0 or not np.isfinite(native_emg_fs) or native_emg_fs <= 0:
            raise ValueError("Sampling rates must be finite and positive.")
        skip_emg_spectrum = self.emg_is_envelope or native_emg_fs < self.min_emg_fs_for_spectrum
        if skip_emg_spectrum:
            warnings.warn(
                f"EMG is a low-rate envelope (native/inferred fs={native_emg_fs:.1f} Hz, "
                f"emg_is_envelope={self.emg_is_envelope}); skipping emg_median_freq."
            )
        if n_epochs == 0:
            names = [
                name for name in FEATURE_NAMES
                if not (skip_emg_spectrum and name == "emg_median_freq")
            ]
            return {name: np.empty(0) for name in names}
        feats: Dict[str, np.ndarray] = {}

        # ---- 1. EEG spectral features (one Welch call) ----
        freqs, psd = self._psd(eeg, eeg_fs)
        band = self._band_mask(freqs, *self.eeg_band, include_hi=True)
        f_b, p_b = freqs[band], psd[:, band]
        total = p_b.sum(axis=-1)

        d = self._band_mask(f_b, *self.delta_band)
        s = self._band_mask(f_b, *self.sigma_band)
        feats["eeg_rel_delta"] = np.divide(p_b[:, d].sum(axis=-1), total,
                                           out=np.zeros(n_epochs), where=total > 0)
        feats["eeg_rel_sigma"] = np.divide(p_b[:, s].sum(axis=-1), total,
                                           out=np.zeros(n_epochs), where=total > 0)

        cum = np.cumsum(p_b, axis=-1)
        edge_idx = np.argmax(cum >= self.sef_threshold * total[:, None], axis=-1)
        feats["eeg_sef_95"] = np.where(total > 0, f_b[edge_idx], 0.0)

        # ---- 2. EEG zero-crossing rate ----
        x = eeg - eeg.mean(axis=-1, keepdims=True)
        # Carry the last nonzero sign through exact zeros, counting each true
        # sign change once even for quantised signals with zero-valued samples.
        signs = np.sign(x)
        indices = np.maximum.accumulate(np.where(signs != 0, np.arange(n_eeg), 0), axis=-1)
        signs = np.take_along_axis(signs, indices, axis=-1)
        crossings = (signs[:, :-1] * signs[:, 1:]) < 0
        feats["eeg_zcr"] = crossings.sum(axis=-1) / (n_eeg - 1)

        # ---- 3. EEG wavelet detail-2 relative energy ----
        coeffs = pywt.wavedec(eeg, self.wavelet, level=self.wavelet_level, axis=-1)
        # coeffs = [cA2, cD2, cD1]
        cD2 = coeffs[-2]
        wav_total = sum(np.sum(c ** 2, axis=-1) for c in coeffs)
        feats["eeg_dwt_d2_energy"] = np.divide(np.sum(cD2 ** 2, axis=-1), wav_total,
                                               out=np.zeros(n_epochs), where=wav_total > 0)

        # ---- 4. EMG waveform length ----
        feats["emg_wl"] = np.sum(np.abs(np.diff(emg, axis=-1)), axis=-1)

        # ---- 5. EMG median frequency (only if EMG is a real wide-band signal) ----
        if not skip_emg_spectrum:
            e_freqs, e_psd = self._psd(emg, emg_fs)
            hi = min(self.emg_band[1], 0.9 * emg_fs / 2)
            eb = self._band_mask(e_freqs, self.emg_band[0], hi, include_hi=True)
            ef_b, ep_b = e_freqs[eb], e_psd[:, eb]
            e_total = ep_b.sum(axis=-1)
            e_cum = np.cumsum(ep_b, axis=-1)
            med_idx = np.argmax(e_cum >= 0.5 * e_total[:, None], axis=-1)
            feats["emg_median_freq"] = np.where(e_total > 0, ef_b[med_idx], 0.0)

        # ---- 6 & 7. Time-domain skewness and kurtosis ----
        for prefix, signal in {
            "fpz": eeg,
            "pz": eeg_pz,
            "eog": eog,
        }.items():
            skew_values, kurt_values, valid = self._safe_moments(
                signal, self.min_stat_std
            )

            feats[f"{prefix}_skew"] = skew_values
            feats[f"{prefix}_kurt"] = kurt_values

            if not np.all(valid):
                warnings.warn(
                    f"{prefix}: {np.sum(~valid)} epochs have insufficient "
                    "variability for skewness/kurtosis."
                )
        # ---- 8. Sigma Hilbert envelope features ----
        for prefix, signal in {
            "fpz": eeg,
            "pz": eeg_pz,
        }.items():

            envelope = compute_sigma_envelope(
                signal,
                eeg_fs,
                sigma_band=self.sigma_band,
            )

            env_mean, env_p95 = compute_sigma_envelope_features(
                envelope
            )

            feats[f"{prefix}_sigma_hilbert_env_mean"] = env_mean
            feats[f"{prefix}_sigma_hilbert_env_p95"] = env_p95

        # ---- 9. Continuous spindle and K-complex features ----
        if raw_recording is None:
            raise ValueError(
                "raw_recording is required for continuous event features."
            )

        epoch_onsets = np.asarray(
            raw_recording.meta["epoch_onsets"]
        )

        raw_fs = float(raw_recording.fs)

        processed_onsets = np.asarray(
            recording.meta["epoch_onsets"]
        )

        assert np.array_equal(
            epoch_onsets,
            processed_onsets,
        ), "Raw and processed epochs are not aligned."

        assert np.isclose(
            raw_fs,
            eeg_fs,
        ), "Raw and processed sampling rates differ."

        # Filter EOG once for both EEG channels.
        raw_eog = np.asarray(
            raw_recording.epochs["eog"],
            dtype=np.float64,
        )

        if raw_eog.shape != (n_epochs, n_eeg):
            raise ValueError(
                "Raw EEG and EOG shapes differ."
            )

        filtered_eog = compute_segmented_slow_wave_signal(
            raw_eog,
            raw_fs,
            epoch_onsets,
        )

        for prefix, channel in {
            "fpz": "eeg",
            "pz": "eeg_pz",
        }.items():

            raw_eeg = np.asarray(
                raw_recording.epochs[channel],
                dtype=np.float64,
            )

            if raw_eeg.shape != (n_epochs, n_eeg):
                raise ValueError(
                    f"{channel}: raw and processed EEG shapes differ."
                )

            # ---- Spindle features ----
            envelope = compute_segmented_sigma_envelope(
                raw_eeg,
                raw_fs,
                epoch_onsets,
                sigma_band=self.sigma_band,
            )

            spindle_count, spindle_frac, spindles = (
                compute_spindle_features_from_envelope(
                    envelope,
                    epoch_onsets,
                    raw_fs,
                    return_events=True,
                )
            )

            feats[f"{prefix}_spindle_hilbert_count"] = spindle_count
            feats[f"{prefix}_spindle_hilbert_frac"] = spindle_frac

            # ---- K-complex features ----
            kc_count, kc_max_amp, kc_spindle = (
                compute_k_complex_features(
                    raw_eeg,
                    filtered_eog,
                    raw_fs,
                    epoch_onsets,
                    spindles,
                )
            )

            feats[f"{prefix}_kc_count"] = kc_count
            feats[f"{prefix}_kc_max_amp"] = kc_max_amp
            feats[f"{prefix}_kc_spindle"] = kc_spindle

        # ---- 10. Slow-wave features ----
        slow_wave_features = compute_slow_wave_features(
            raw_recording
        )

        feats.update(slow_wave_features)

        # ---- 11. Extended spectral, EOG and EMG features ----
        # EEG: preprocessed (P1). EOG and EMG: raw, in µV.
        eeg_uv = eeg * 1e6
        eog_uv = raw_eog * 1e6

        for prefix, signal_uv in {
            "fpz": eeg_uv,
            "pz": eeg_pz * 1e6,
            "eog": eog_uv,
        }.items():
            extended = {
                **compute_extended_spectral_features(
                    signal_uv, eeg_fs, prefix
                ),
                **compute_extended_time_features(signal_uv, prefix),
            }

            # Fpz relative sigma, SEF95, entropy, Hjorth and ZCR already
            # exist in other columns, so only listed names are kept.
            feats.update({
                name: values for name, values in extended.items()
                if name in FEATURE_NAMES
            })

        feats["eog_rem_count"], feats["eog_fast_frac"] = (
            compute_eye_movement_features(eog_uv, eeg_fs, epoch_onsets)
        )
        feats["eog_fpz_corr"] = compute_eog_eeg_correlation(
            eog_uv, eeg_uv, eeg_fs
        )

        # Undo the upsampling: every step-th sample is a native EMG sample.
        emg_step = max(1, int(round(emg_fs / native_emg_fs)))
        feats.update(
            compute_emg_envelope_features(emg[:, ::emg_step] * 1e6)
        )

        expected = set(FEATURE_NAMES)

        if skip_emg_spectrum:
            expected.remove("emg_median_freq")

        assert set(feats) == expected, (
            f"Missing: {expected - set(feats)}; "
            f"Unexpected: {set(feats) - expected}"
        )

        return feats

    @staticmethod
    def to_matrix(feats: Dict[str, np.ndarray], order: List[str] = None) -> np.ndarray:
        """Stack features into (n_epochs, n_features) in a fixed, explicit order."""
        names = order or list(feats.keys())
        return np.column_stack([feats[n] for n in names])


# ---------------------------------------------------------
# Verification helper
# ---------------------------------------------------------
def check_features(
    rec: Recording,
    feats: Dict[str, np.ndarray],
    epoch_idx: int = 100,
):
    """Sanity checks for extracted features."""

    eeg = np.asarray(
        rec.epochs["eeg"],
        dtype=np.float64,
    )

    n_epochs, n_samples = eeg.shape
    fs = n_samples / 30.0

    # ---- General checks ----
    assert all(
        v.shape == (n_epochs,)
        for v in feats.values()
    ), "Wrong feature shape"

    assert all(
        np.isfinite(v).all()
        for v in feats.values()
    ), "NaN/Inf in features"

    # ---- Manual delta power recomputation ----
    f, p = welch(
        eeg[epoch_idx],
        fs=fs,
        window="hann",
        nperseg=int(2 * fs),
    )

    m = (f >= 0.5) & (f <= 30.0)

    manual = (
        p[m][(f[m] >= 0.5) & (f[m] < 4.0)].sum()
        / p[m].sum()
    )

    assert np.isclose(
        manual,
        feats["eeg_rel_delta"][epoch_idx],
        rtol=1e-3,
        atol=1e-4,
    ), (
        f"Mismatch: manual={manual:.6f}, "
        f"extracted={feats['eeg_rel_delta'][epoch_idx]:.6f}"
    )

    for prefix in ("fpz", "pz"):

        # ---- Spindle checks ----
        spindle_count = feats[
            f"{prefix}_spindle_hilbert_count"
        ]

        spindle_frac = feats[
            f"{prefix}_spindle_hilbert_frac"
        ]

        assert np.all(spindle_count >= 0)

        assert np.all(
            spindle_count == np.floor(spindle_count)
        )

        assert np.all(
            (spindle_frac >= 0) & (spindle_frac <= 1)
        )

        # ---- Slow-wave checks ----
        for suffix in ("frac75", "frac_rel"):

            coverage = feats[f"{prefix}_sw_{suffix}"]

            assert np.all(
                (coverage >= 0) & (coverage <= 1)
            )

        assert np.all(
            feats[f"{prefix}_sw_log_ptp"] >= 0
        )

        # ---- K-complex checks ----
        kc_count = feats[f"{prefix}_kc_count"]
        kc_max_amp = feats[f"{prefix}_kc_max_amp"]
        kc_spindle = feats[f"{prefix}_kc_spindle"]

        assert np.all(kc_count >= 0)

        assert np.all(
            kc_count == np.floor(kc_count)
        )

        assert np.all(kc_max_amp >= 0)

        assert np.all(kc_spindle >= 0)

        assert np.all(
            kc_spindle == np.floor(kc_spindle)
        )

        # Associated K-complexes cannot exceed total K-complexes.
        assert np.all(kc_spindle <= kc_count)

        # Epochs without K-complexes must have zero amplitude.
        assert np.all(kc_max_amp[kc_count == 0] == 0)

        # Epochs with K-complexes must have positive amplitude.
        assert np.all(kc_max_amp[kc_count > 0] > 0)

        print(
            f"{prefix}: {spindle_count.sum()} spindle events, "
            f"{np.sum(spindle_count > 0)} epochs with spindle onsets"
        )

        print(
            f"{prefix}: {kc_count.sum()} K-complexes, "
            f"{np.sum(kc_count > 0)} epochs with K-complexes, "
            f"{kc_spindle.sum()} KC-spindle associations"
        )

    print(
        f"Checks passed (n_epochs={n_epochs}, "
        f"eeg_fs={fs:.1f} Hz, "
        f"manual rel_delta={manual:.4f})."
    )

# ---------------------------------------------------------
# Per-recording pipeline
# ---------------------------------------------------------
def process_recording(track, extractor: AdvancedSleepFeatures, psg_path: Path, subject: str) -> pd.DataFrame:
    """Load, preprocess, extract features and return one DataFrame row per epoch."""
    print(f"\n{'=' * 60}\nLoading {psg_path.name}\n{'=' * 60}")

    recordings = track.load(str(DATA_DIR), psg_paths=[psg_path])
    print(f"Loaded {len(recordings)} recording(s).")

    if not recordings:
        raise RuntimeError(
            f"No recording returned for {psg_path.name}"
        )

    # 1. Load raw recording
    raw_rec = recordings[0]

    # 2. Preprocess signals
    rec_processed = track.preprocess(
        raw_rec,
        cfg=PREPROCESSING_CFG,
    )

    # 3. Extract features
    # Existing features use preprocessed EEG.
    # Spindle features use raw EEG.
    feats = extractor.extract(
        rec_processed,
        raw_recording=raw_rec,
    )

    # 4. Validate extracted features
    check_features(rec_processed, feats)

    # 5. Quality control
    n_epochs = len(rec_processed.labels)

    broken_mask = np.asarray(
        rec_processed.meta.get(
            "broken_epoch_mask",
            np.zeros(n_epochs, dtype=bool),
        )
    )

    clipping_mask = np.asarray(
        rec_processed.meta.get(
            "suspected_clipping_mask",
            np.zeros(n_epochs, dtype=bool),
        )
    )

    print(
        f"Recording summary: {n_epochs} epochs | "
        f"{len(feats)} features | "
        f"broken={broken_mask.sum()} | "
        f"clipping={clipping_mask.sum()}"
    )
    df = pd.DataFrame(feats)
    df["stage"] = np.asarray(rec_processed.labels)
    df["flag_broken"] = broken_mask
    df["flag_clipping"] = clipping_mask
    df["recording"] = subject
    df["subject"] = subject[:5]
    df["epoch"] = np.arange(len(df))

    return df


# ---------------------------------------------------------
# Execution / test block
# ---------------------------------------------------------
if __name__ == "__main__":
    if not DATA_DIR.exists():
        raise FileNotFoundError(f"Data directory not found at: {DATA_DIR}")

    pd.set_option("display.float_format", lambda v: f"{v:.4g}")
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 50)

    track = SleepEDFTrack()
    track.declare_cfg_keys("filter_channels")
    #extractor = AdvancedSleepFeatures()
    extractor = AdvancedSleepFeatures(
        emg_is_envelope=True,
        emg_native_fs=1.0
    )

    # Collect the PSG files to process
    if SUBJECTS is None:
        psg_files = sorted(DATA_DIR.glob("*PSG.edf"))
    else:
        psg_files = []
        for prefix in SUBJECTS:
            matches = sorted(DATA_DIR.glob(f"{prefix}*PSG.edf"))
            if not matches:
                print(f"\n[WARNING] No PSG file found for {prefix} in {DATA_DIR}, skipping.")
            psg_files.extend(matches)
    psg_files = [
        p for p in psg_files
        if p.name[:5] not in HOLDOUT_SUBJECTS
    ]
    all_psg_files = sorted(DATA_DIR.glob("*PSG.edf"))
    available_subjects = sorted({
        p.name[:5] for p in all_psg_files
    })

    print("Available subject IDs:", available_subjects)
    print(
        "Holdout IDs present:",
        sorted(set(available_subjects) & HOLDOUT_SUBJECTS)
    )
    excluded_files = [
        p for p in all_psg_files
        if p.name[:5] in HOLDOUT_SUBJECTS
    ]

    print(f"Total PSG files: {len(all_psg_files)}")
    print(f"Holdout PSG files excluded: {len(excluded_files)}")
    print(f"Development PSG files: {len(psg_files)}")
    print(f"Development subjects: {len({p.name[:5] for p in psg_files})}")

    if SUBJECTS is None:
        assert len(psg_files) + len(excluded_files) == len(all_psg_files)
    assert not any(p.name[:5] in HOLDOUT_SUBJECTS for p in psg_files)

    if not psg_files:
        raise FileNotFoundError(f"No *PSG.edf files found in {DATA_DIR}")
    print(f"Found {len(psg_files)} PSG file(s): {[p.name for p in psg_files]}")

    # Beware of hold-out subjects
    print("Selected recordings:", len(psg_files))

    assert all(
        p.name[:5] not in HOLDOUT_SUBJECTS
        for p in psg_files
    ), "ERROR: Holdout subject detected!"

    frames = []
    for psg_path in psg_files:
        subject = psg_path.name[:6]  # e.g. "SC4001" from "SC4001E0-PSG.edf"
        try:
            frames.append(process_recording(track, extractor, psg_path, subject))
        except Exception as exc:  # keep going if one recording fails
            print(f"\n[ERROR] {psg_path.name} failed: {type(exc).__name__}: {exc}")

    if not frames:
        raise RuntimeError("No recordings could be processed.")

    # Save extracted features to CSV
    if frames:
        combined_df = pd.concat(frames, ignore_index=True)

        output_dir = Path("results")
        output_dir.mkdir(parents=True, exist_ok=True)

        run_id = datetime.now().strftime("%Y%m%d_%H%M%S")

        csv_path = output_dir / f"sleepedf_features_{run_id}.csv"
        json_path = output_dir / f"sleepedf_features_{run_id}.json"

        # Save features
        combined_df.to_csv(csv_path, index=False)

        # Define feature columns
        non_feature_columns = {
            "stage",
            "subject",
            "recording",
            "epoch",
            "flag_broken",
            "flag_clipping",
        }

        feature_columns = [
            col for col in combined_df.columns
            if col not in non_feature_columns
        ]

        # Run metadata
        metadata = {
            "run_id": run_id,
            "dataset": "Sleep-EDF",
            "split": "development",
            "split_unit": "subject",
            "preprocessing": PREPROCESSING_CFG,
            "n_recordings": int(combined_df["recording"].nunique()),
            "n_subjects": int(combined_df["subject"].nunique()),
            "n_epochs": int(len(combined_df)),
            "n_features": len(feature_columns),
            "features": feature_columns,
            "stage_distribution": {
                str(stage): int(count)
                for stage, count in combined_df["stage"].value_counts().items()
            },
            "quality_control": {
                "broken_epochs_flagged": int(combined_df["flag_broken"].sum()),
                "clipping_epochs_flagged": int(combined_df["flag_clipping"].sum()),
            },
            "output_csv": csv_path.name,
        }

        # Save metadata
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=4)

        print(f"\nFeatures saved to: {csv_path}")
        print(f"Metadata saved to: {json_path}")
        print(f"Total epochs: {len(combined_df)}")
        print(f"Total recordings: {metadata['n_recordings']}")
        print(f"Total subjects: {metadata['n_subjects']}")
        print(f"Columns: {combined_df.columns.tolist()}")
        print("\n" + "=" * 50)
        print("FEATURE EXTRACTION COMPLETED")
        print("=" * 50)

        print(f"Recordings: {combined_df['recording'].nunique()}")
        print(f"Subjects: {combined_df['subject'].nunique()}")
        print(f"Epochs: {len(combined_df)}")
        print(f"Features: {len(feature_columns)}")

        print("\nSleep stage distribution:")
        print(combined_df["stage"].value_counts().to_string())

        print(f"\nCSV: {csv_path}")
        print(f"Metadata: {json_path}")