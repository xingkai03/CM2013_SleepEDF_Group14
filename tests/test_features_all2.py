import sys
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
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
    "eeg_rel_delta", "eeg_rel_sigma", "eeg_sef_95", "eeg_zcr",
    "eeg_dwt_d2_energy", "emg_wl", "emg_median_freq", "fpz_skew", "pz_skew", "eog_skew",
    "fpz_kurt", "pz_kurt", "eog_kurt", "fpz_sigma_hilbert_env_mean", "fpz_sigma_hilbert_env_p95",
    "pz_sigma_hilbert_env_mean", "pz_sigma_hilbert_env_p95", "fpz_spindle_hilbert_count", "fpz_spindle_hilbert_frac",
    "pz_spindle_hilbert_count", "pz_spindle_hilbert_frac"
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

def compute_continuous_sigma_envelope(
    eeg_epochs: np.ndarray,
    fs: float,
    sigma_band=(11.0, 16.0),
) -> np.ndarray:
    """
    Compute sigma Hilbert envelope on consecutive EEG epochs.

    IMPORTANT:
    eeg_epochs must contain truly consecutive epochs
    without missing intervals.
    """

    if eeg_epochs.ndim != 2:
        raise ValueError("Expected a 2D array.")

    n_epochs, n_samples = eeg_epochs.shape

    if n_epochs == 0:
        return np.empty_like(eeg_epochs, dtype=float)

    continuous_eeg = eeg_epochs.reshape(-1)

    sos = butter(
        4,
        sigma_band,
        btype="bandpass",
        fs=fs,
        output="sos",
    )

    sigma_filtered = sosfiltfilt(
        sos,
        continuous_eeg,
    )

    envelope = np.abs(
        hilbert(sigma_filtered)
    )

    return envelope.reshape(n_epochs, n_samples)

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
) -> tuple[np.ndarray, np.ndarray]:

    n_epochs, n_samples = envelope.shape

    runs = find_continuous_epoch_runs(
        epoch_onsets,
        n_samples,
    )

    spindle_count = np.zeros(n_epochs, dtype=int)
    spindle_frac = np.zeros(n_epochs, dtype=float)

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
        # ---- 9. Continuous Hilbert spindle features ----
        if raw_recording is None:
            raise ValueError(
                "raw_recording is required for continuous spindle features."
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
            processed_onsets
        ), "Raw and processed epochs are not aligned."

        assert np.isclose(
            raw_fs,
            eeg_fs
        ), "Raw and processed sampling rates differ."
        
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

            envelope = compute_segmented_sigma_envelope(
                raw_eeg,
                raw_fs,
                epoch_onsets,
                sigma_band=self.sigma_band,
            )

            spindle_count, spindle_frac = (
                compute_spindle_features_from_envelope(
                    envelope,
                    epoch_onsets,
                    raw_fs,
                )
            )

            feats[f"{prefix}_spindle_hilbert_count"] = spindle_count
            feats[f"{prefix}_spindle_hilbert_frac"] = spindle_frac
        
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
def check_features(rec: Recording, feats: Dict[str, np.ndarray], epoch_idx: int = 100):
    """Sanity checks: shapes, finite values, and a manual recomputation."""
    eeg = np.asarray(rec.epochs["eeg"], dtype=np.float64)
    n_epochs, n_samples = eeg.shape
    fs = n_samples / 30.0

    assert all(v.shape == (n_epochs,) for v in feats.values()), "Wrong feature shape"
    assert all(np.isfinite(v).all() for v in feats.values()), "NaN/Inf in features"

    # Manual recomputation of eeg_rel_delta for one epoch
    f, p = welch(eeg[epoch_idx], fs=fs, window="hann", nperseg=int(2 * fs))
    m = (f >= 0.5) & (f <= 30.0)
    manual = p[m][(f[m] >= 0.5) & (f[m] < 4.0)].sum() / p[m].sum()
    assert np.isclose(manual, feats["eeg_rel_delta"][epoch_idx], rtol=1e-3, atol=1e-4), (
        f"Mismatch: manual={manual:.6f}, extracted={feats['eeg_rel_delta'][epoch_idx]:.6f}"
    )
    for prefix in ("fpz", "pz"):
        counts = feats[f"{prefix}_spindle_hilbert_count"]
        fractions = feats[f"{prefix}_spindle_hilbert_frac"]

        assert np.all(counts >= 0)
        assert np.all(counts == np.floor(counts))

        assert np.all((fractions >= 0) & (fractions <= 1))

        print(
            f"{prefix}: {counts.sum()} spindle events, "
            f"{np.sum(counts > 0)} epochs with spindle onsets"
        )
    print(f"Checks passed (n_epochs={n_epochs}, eeg_fs={fs:.1f} Hz, "
          f"manual rel_delta={manual:.4f}).")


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