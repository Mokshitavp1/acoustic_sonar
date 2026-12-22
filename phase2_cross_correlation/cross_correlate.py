"""
cross_correlate.py

Phase 2 core algorithm: finds the earliest qualified echo in a recorded
signal by cross-correlating it against the known emitted chirp and
self-aligning to the direct speaker-to-mic path.
"""

import os

import numpy as np
from scipy.signal import butter, correlate, correlation_lags, find_peaks, hilbert, sosfiltfilt
import matplotlib.pyplot as plt


def find_echo_delay(
    emitted: np.ndarray,
    recorded: np.ndarray,
    sample_rate: int,
    max_range_m: float = 5.0,
    debug_plot: bool = True,
    f_start: float = None,
    f_end: float = None,
) -> float:
    """
    Finds the delay of the earliest qualified echo by locating the direct
    speaker-to-mic leak (t0), then searching the plausible range window.
    """
    emitted = np.asarray(emitted, dtype=np.float64)
    recorded = np.asarray(recorded, dtype=np.float64)

    if f_start is not None and f_end is not None and recorded.size > 32:
        nyquist = 0.5 * sample_rate
        low = max(50.0, min(f_start, f_end) - 500.0) / nyquist
        high = min(nyquist * 0.96, max(f_start, f_end) + 500.0) / nyquist
        if 0.0 < low < high < 1.0:
            sos = butter(4, [low, high], btype="bandpass", output="sos")
            recorded = sosfiltfilt(sos, recorded)

    correlation = correlate(recorded, emitted, mode="full")
    lags = correlation_lags(recorded.shape[0], emitted.shape[0], mode="full")
    mag = np.abs(hilbert(correlation))

    positive_mag = mag[mag > 0]
    if positive_mag.size == 0:
        raise ValueError("No correlation signal found (mic might be muted or blocked).")
    floor = np.median(positive_mag) + 1e-12
    strong = np.flatnonzero((mag > 8 * floor) & (lags >= 0))
    if strong.size == 0:
        raise ValueError("No strong non-negative-lag correlation peak found.")

    # The threshold crossing precedes the matched-filter peak by roughly
    # one chirp duration; choose the dominant peak in that initial burst.
    burst_start = strong[0]
    burst_end = min(burst_start + 2 * emitted.size, mag.size)
    burst = mag[burst_start:burst_end]
    ref = burst_start + int(np.argmax(burst))

    min_gap = int(0.0015 * sample_rate)  # ignore < ~26 cm from laptop
    max_idx = ref + int((2 * max_range_m / 343.0) * sample_rate)
    
    seg = mag[ref + min_gap : max_idx]
    if seg.size == 0:
        raise ValueError("No valid echo found within max range.")

    echo_peaks, _ = find_peaks(
        seg,
        height=max(6 * floor, 0.08 * mag[ref]),
        distance=max(1, int(0.0005 * sample_rate)),
    )
    if echo_peaks.size == 0:
        raise ValueError("No valid echo found within max range.")

    echo_idx = ref + min_gap + int(echo_peaks[0])
    delay_s = (lags[echo_idx] - lags[ref]) / sample_rate

    if debug_plot:
        plt.figure(figsize=(10, 4))
        lag_times_ms = lags / sample_rate * 1000
        plt.plot(lag_times_ms, mag, label="Cross-correlation magnitude")
        
        t0_ms = lags[ref] / sample_rate * 1000
        echo_ms = lags[echo_idx] / sample_rate * 1000
        
        plt.axvline(t0_ms, color="gray", linestyle=":", label=f"t0 (leak): {t0_ms:.2f}ms")
        plt.axvline(echo_ms, color="red", linestyle="--", label=f"Echo peak: {echo_ms:.2f}ms")
        
        plt.xlim(t0_ms - 5, echo_ms + 10)
        plt.title("Cross-correlation (Self-aligned)")
        plt.xlabel("Lag (ms)")
        plt.ylabel("Correlation magnitude")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.show()

    return delay_s


if __name__ == "__main__":
    # Quick self-test with synthetic data: build a fake "recording" that's
    # silence, direct bleed, then a delayed+attenuated copy of the chirp
    # (simulating a real echo), and confirm find_echo_delay recovers the
    # correct delay while ignoring the bleed.
    import sys

    sys.path.append(os.path.join(os.path.dirname(__file__), "..", "phase1_chirp_hardware"))
    from chirp_generator import generate_chirp  # noqa: E402

    SAMPLE_RATE = 48000
    # Use the same audible band as the rest of the system (4-8 kHz, 75 ms)
    chirp_signal = generate_chirp(4000, 8000, 0.075, SAMPLE_RATE)

    bleed_delay_samples = int(0.001 * SAMPLE_RATE)   # 1ms direct bleed
    echo_delay_samples = int(0.006 * SAMPLE_RATE)     # 6ms absolute lag
    total_len = echo_delay_samples + chirp_signal.shape[0] + 500

    fake_recording = np.zeros(total_len)
    fake_recording[bleed_delay_samples: bleed_delay_samples + chirp_signal.shape[0]] += 0.6 * chirp_signal
    fake_recording[echo_delay_samples: echo_delay_samples + chirp_signal.shape[0]] += 0.3 * chirp_signal

    try:
        detected_delay = find_echo_delay(
            chirp_signal, fake_recording, SAMPLE_RATE, max_range_m=5.0, debug_plot=False
        )
        print(f"Expected relative echo delay: 5.00ms, Detected: {detected_delay*1000:.2f}ms")
    except ValueError as e:
        print(f"Self-test failed: {e}")
