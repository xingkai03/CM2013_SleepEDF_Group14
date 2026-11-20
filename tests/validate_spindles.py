import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import butter, sosfiltfilt

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "tests"))

from test_features_all2 import (
    SleepEDFTrack,
    DATA_DIR,
    compute_segmented_sigma_envelope,
    detect_spindles_from_envelope,
    find_continuous_epoch_runs,
)

def load_spindle_events():
    track = SleepEDFTrack()

    psg_path = DATA_DIR / "SC4001E0-PSG.edf"
    recordings = track.load(str(DATA_DIR), psg_paths=[psg_path])

    rec = recordings[0]
    onsets = np.asarray(rec.meta["epoch_onsets"])
    labels = np.asarray(rec.labels)
    fs = float(rec.fs)

    results = {}

    for channel in ("eeg", "eeg_pz"):
        eeg = np.asarray(rec.epochs[channel], dtype=float)
        n_samples = eeg.shape[1]

        envelope = compute_segmented_sigma_envelope(
            eeg, fs, onsets
        )

        runs = find_continuous_epoch_runs(onsets, n_samples)
        events = []

        for run_start, run_end in runs:
            run_envelope = envelope[run_start:run_end].reshape(-1)

            detected = detect_spindles_from_envelope(
                run_envelope, fs
            )

            for start, end in detected:
                epoch_idx = run_start + start // n_samples
                # Absolute sample positions in the concatenated epoch array
                global_start = run_start * n_samples + start
                global_end = run_start * n_samples + end

                events.append({
                    "start": global_start,
                    "end": global_end,
                    "stage": labels[epoch_idx],
                })

        results[channel] = {
            "eeg": eeg.reshape(-1),
            "envelope": envelope.reshape(-1),
            "events": events,
        }

    return results, fs

def plot_spindle(signal, envelope, event, fs, channel):
    start, end = event["start"], event["end"]

    # Display a 6-second window around the event midpoint
    center = (start + end) // 2
    half_window = int(3 * fs)

    left = max(0, center - half_window)
    right = min(len(signal), center + half_window)

    segment = signal[left:right]
    segment_envelope = envelope[left:right]

    sos = butter(
        4, [11, 16],
        btype="bandpass",
        fs=fs,
        output="sos",
    )

    filtered = sosfiltfilt(sos, segment)

    t = np.arange(left, right) / fs

    fig, axes = plt.subplots(
        3, 1, figsize=(12, 7), sharex=True
    )

    axes[0].plot(t, segment)
    axes[0].set_ylabel("Raw EEG (V)")

    axes[1].plot(t, filtered)
    axes[1].set_ylabel("Sigma EEG (V)")

    axes[2].plot(t, segment_envelope)
    axes[2].set_ylabel("Hilbert envelope (V)")
    axes[2].set_xlabel("Time (s)")

    for ax in axes:
        ax.axvspan(start / fs, end / fs, alpha=0.2, color="orange")

    fig.suptitle(
        f"{channel} | Stage: {event['stage']} | "
        f"Duration: {(end-start)/fs:.2f} s"
    )

    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    results, fs = load_spindle_events()

    rng = np.random.default_rng(42)

    for channel in ("eeg", "eeg_pz"):
        for stage in ("N2", "W"):
            data = results[channel]

            candidates = [
                event for event in data["events"]
                if event["stage"] == stage
            ]

            n = min(10, len(candidates))

            indices = rng.choice(
                len(candidates), size=n, replace=False
            )

            print(f"\n{channel} — {stage}: {n} events")

            for idx in indices:
                plot_spindle(
                    data["eeg"],
                    data["envelope"],
                    candidates[idx],
                    fs,
                    channel,
                )

