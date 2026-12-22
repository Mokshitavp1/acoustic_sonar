"""
continuous_loop.py

Phase 3: runs a continuous chirp-emit-and-record cycle (default every
300ms), keeping a rolling buffer of cross-correlation profiles and
comparing each new cycle against the buffer's smoothed average to flag
motion. When no motion is detected, prints the current estimated
distance instead.

Run with Ctrl+C to stop.
"""

import sys
import os
import time

import numpy as np
from scipy.signal import butter, correlate, correlation_lags, find_peaks, hilbert, sosfiltfilt

# Allow importing from utils/, phase1_chirp_hardware/, phase2_cross_correlation/,
# and this phase's own modules.
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "utils"))
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "phase1_chirp_hardware"))
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "phase2_cross_correlation"))
sys.path.append(os.path.dirname(__file__))

import audio_io  # noqa: E402
from chirp_generator import generate_chirp, generate_varied_chirp  # noqa: E402
from config_loader import load_sonar_config  # noqa: E402
from distance_calc import delay_to_distance  # noqa: E402
from rolling_buffer import RollingBuffer  # noqa: E402
from motion_detector import compare_profiles  # noqa: E402


def bandpass_filter(
    signal: np.ndarray,
    sample_rate: int,
    f_start: float,
    f_end: float,
    margin_hz: float = 500.0,
) -> np.ndarray:
    """
    Zero-phase Butterworth band-pass filter that keeps only the active sonar
    band (plus a small margin), rejecting voices, fans, and desk noise.
    """
    nyquist = 0.5 * sample_rate
    low = max(50.0, min(f_start, f_end) - margin_hz) / nyquist
    high = min(nyquist * 0.96, max(f_start, f_end) + margin_hz) / nyquist
    if not (0.0 < low < high < 1.0):
        return signal
    sos = butter(4, [low, high], btype="bandpass", output="sos")
    return sosfiltfilt(sos, signal)


def compute_correlation_profile(
    emitted: np.ndarray,
    recorded: np.ndarray,
    sample_rate: int,
    max_range_m: float = 5.0,
    f_start: float = None,
    f_end: float = None,
    min_gap_sec: float = 0.0028,
    return_raw_corr: bool = False,
):
    """
    Computes the cross-correlation analytic envelope profile, self-aligning
    to the direct speaker-to-mic leak (t0) to cancel out OS buffer latency.

    When ``f_start`` and ``f_end`` are provided, the recording is band-pass
    filtered first to strip out ambient room noise.

    ``min_gap_sec`` defaults to 2.8 ms (~48 cm) to reject chassis/speaker
    direct-path ringing on laptop hardware.
    """
    emitted = np.asarray(emitted, dtype=np.float64)
    recorded = np.asarray(recorded, dtype=np.float64)

    if f_start is not None and f_end is not None and recorded.size > 32:
        recorded = bandpass_filter(recorded, sample_rate, f_start, f_end)

    correlation = correlate(recorded, emitted, mode="full")
    lags = correlation_lags(recorded.shape[0], emitted.shape[0], mode="full")
    # Analytic envelope removes carrier ripple for clean, stable peak picking.
    mag = np.abs(hilbert(correlation))

    positive_mag = mag[mag > 0]
    if positive_mag.size == 0:
        if return_raw_corr:
            return None, None, None, None, None, None, None
        return None, None, None, None, None

    floor = np.median(positive_mag) + 1e-12
    strong = np.flatnonzero((mag > 8 * floor) & (lags >= 0))
    if strong.size == 0:
        if return_raw_corr:
            return None, None, None, None, None, None, None
        return None, None, None, None, None

    # The threshold crossing precedes the matched-filter peak by roughly
    # one chirp duration; choose the dominant peak in that initial burst.
    burst_start = strong[0]
    burst_end = min(burst_start + 2 * emitted.size, mag.size)
    burst = mag[burst_start:burst_end]
    ref = burst_start + int(np.argmax(burst))

    min_gap = int(min_gap_sec * sample_rate)
    max_idx = ref + int((2 * max_range_m / 343.0) * sample_rate)

    seg = mag[ref + min_gap : max_idx]
    if seg.size == 0:
        if return_raw_corr:
            return None, None, None, None, None, None, None
        return None, None, None, None, None

    lag_times_sec = (lags[ref + min_gap : max_idx] - lags[ref]) / sample_rate
    t0_sec = lags[ref] / sample_rate

    if return_raw_corr:
        return lag_times_sec, seg, t0_sec, floor, mag[ref], correlation, ref + min_gap
    return lag_times_sec, seg, t0_sec, floor, mag[ref]


def select_echo_peaks(
    profile: np.ndarray,
    floor: float,
    direct_peak: float,
    sample_rate: int,
    max_peaks: int = 12,
    floor_mult: float = 5.0,
    direct_frac: float = 0.05,
) -> list[tuple[int, float]]:
    """
    Return all qualified secondary echo peaks as ``(index, rel_strength)``
    sorted from nearest to farthest, up to ``max_peaks``.

    ``rel_strength`` is normalized against ``direct_peak`` (clipped to [0, 1]).
    Uses both the global noise floor and the local segment median so random
    sidelobes from broadband pulses (e.g. ``noise_woosh``) are rejected.
    """
    if profile.size == 0 or direct_peak <= 0:
        return []

    local_floor = float(np.median(profile)) + 1e-12
    threshold = max(floor_mult * floor, 3.5 * local_floor, direct_frac * direct_peak)
    min_dist = max(1, int(0.0007 * sample_rate))  # ~12 cm separation
    peaks, props = find_peaks(profile, height=threshold, distance=min_dist)
    if peaks.size == 0:
        return []

    heights = props["peak_heights"]
    results = [
        (int(idx), float(min(1.0, h / direct_peak)))
        for idx, h in zip(peaks, heights)
    ]
    return results[:max_peaks]


def select_echo_peak(
    profile: np.ndarray,
    floor: float,
    direct_peak: float,
    sample_rate: int,
):
    """Return the earliest qualified secondary peak, or None if it is too weak."""
    peaks = select_echo_peaks(
        profile,
        floor,
        direct_peak,
        sample_rate,
        max_peaks=1,
        floor_mult=6.0,
        direct_frac=0.08,
    )
    if not peaks:
        return None
    return peaks[0][0]


if __name__ == "__main__":
    # --- Load calibrated band (falls back to 4-8 kHz if not yet calibrated) ---
    _cfg = load_sonar_config()
    F_START             = _cfg["f_start"]   # Hz
    F_END               = _cfg["f_end"]     # Hz
    SAMPLE_RATE         = _cfg["sample_rate"]
    SIGNAL_MODE         = _cfg.get("signal_mode", "log_chirp")
    SIGNAL_GAIN         = _cfg.get("gain", 0.35)
    LATENCY_S           = _cfg.get("latency_s", 0.0)

    # 60 ms softly windowed pulse: clean matched-filter peak with gentle "woosh".
    CHIRP_DURATION_SEC  = 0.060   # 60 ms

    # 300 ms leaves comfortable headroom for shared-mode OS loopback latency
    # plus room echoes out to 5 m (~30 ms round-trip).
    RECORD_DURATION_SEC = 0.30    # 300 ms
    CYCLE_INTERVAL_SEC  = 0.35    # 350 ms (~2.8 Hz)
    BUFFER_SIZE         = 5
    MOTION_THRESHOLD    = 0.15

    print(f"Signal     : {SIGNAL_MODE} | {F_START/1000:.1f}-{F_END/1000:.1f} kHz  "
          f"| duration: {CHIRP_DURATION_SEC*1000:.0f} ms  "
          f"| gain: {SIGNAL_GAIN:.2f}  "
          f"| record: {RECORD_DURATION_SEC*1000:.0f} ms")

    buffer = RollingBuffer(max_size=BUFFER_SIZE)
    ping_index = 0
    motion_history = []
    debug_pings_remaining = 5

    print("Starting continuous sensing loop. Press Ctrl+C to stop.\n")

    try:
        while True:
            cycle_start = time.time()

            # Regenerate pulse each ping — small variation defeats OS AEC.
            emitted = generate_varied_chirp(
                F_START,
                F_END,
                CHIRP_DURATION_SEC,
                SAMPLE_RATE,
                ping_index,
                mode=SIGNAL_MODE,
                gain=SIGNAL_GAIN,
            )
            ping_index += 1

            recorded = audio_io.play_and_record(emitted, SAMPLE_RATE, RECORD_DURATION_SEC)
            
            distance_m = None
            result = None
            # 1. Recording gate — refuse to process silence
            rms = np.sqrt(np.mean(recorded**2))
            if rms < 1e-4:
                print(f"[sonar] no mic signal (rms={rms:.2e}) — check input device/mic permission")
            else:
                result = compute_correlation_profile(
                    emitted,
                    recorded,
                    SAMPLE_RATE,
                    max_range_m=5.0,
                    f_start=F_START,
                    f_end=F_END,
                )
                
                if result[0] is not None:
                    lag_times_sec, profile, t0_sec, floor, direct_peak = result
                    peak_index = select_echo_peak(
                        profile, floor, direct_peak, SAMPLE_RATE
                    )

                    if peak_index is not None:
                        distance_m = delay_to_distance(lag_times_sec[peak_index])
                        if debug_pings_remaining > 0:
                            print(
                                f"t0={t0_sec*1000:.1f} ms  "
                                f"echo_lag={lag_times_sec[peak_index]*1000:.2f} ms  "
                                f"-> {distance_m*100:.0f} cm"
                            )
                    elif debug_pings_remaining > 0:
                        print(f"t0={t0_sec*1000:.1f} ms  no echo above peak/floor gate")
                elif debug_pings_remaining > 0:
                    print("No direct-path reference found.")

            if debug_pings_remaining > 0:
                debug_pings_remaining -= 1

            raw_motion = False
            if result is not None and result[0] is not None:
                _, profile, _, _, _ = result
                difference_score = 0.0
                if len(buffer) > 0:
                    reference_profile = buffer.average()
                    raw_motion, difference_score = compare_profiles(reference_profile, profile, MOTION_THRESHOLD)
                buffer.add(profile)
            else:
                difference_score = 0.0

            motion_history.append(raw_motion)
            if len(motion_history) > 5:
                motion_history.pop(0)

            # Require 3 of 5 valid motion triggers
            motion_detected = sum(motion_history) >= 3

            if distance_m is None:
                print("No target detected (weak echo or out of range).")
            elif motion_detected:
                print(f"Motion detected! (difference_score={difference_score:.3f})")
            else:
                print(f"No motion. Distance: {distance_m*100:.1f} cm (difference_score={difference_score:.3f})")

            # Sleep for whatever's left of the cycle interval, accounting
            # for however long the sensing + comparison work just took.
            elapsed = time.time() - cycle_start
            sleep_time = max(0.0, CYCLE_INTERVAL_SEC - elapsed)
            time.sleep(sleep_time)

    except KeyboardInterrupt:
        print("\nStopped.")
