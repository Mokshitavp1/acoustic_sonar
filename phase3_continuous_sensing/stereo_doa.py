"""
stereo_doa.py

Estimates the horizontal bearing (azimuth angle) of each detected sonar echo
using the Interaural Time Difference (ITD) between a laptop's built-in left
and right microphones.

Coordinate convention:
    theta =  0 deg  -> straight ahead (in front of laptop screen)
    theta = -90 deg -> directly to the left
    theta = +90 deg -> directly to the right

If a laptop only exposes a single mono microphone, callers simply skip DOA
and render concentric range rings instead.
"""

import numpy as np
from scipy.signal import correlate, correlation_lags

SPEED_OF_SOUND = 343.0       # m/s (~20 C)
DEFAULT_MIC_SPACING_M = 0.065  # typical dual-mic laptop array spacing (6.5 cm)


def _parabolic_peak(arr: np.ndarray, idx: int) -> float:
    """Sub-sample peak offset around `idx` using 3-point parabolic fit."""
    if idx <= 0 or idx >= arr.size - 1:
        return float(idx)
    y0, y1, y2 = float(arr[idx - 1]), float(arr[idx]), float(arr[idx + 1])
    denom = y0 - 2.0 * y1 + y2
    if abs(denom) < 1e-12:
        return float(idx)
    delta = 0.5 * (y0 - y2) / denom
    delta = max(-0.5, min(0.5, delta))
    return float(idx) + delta


def estimate_azimuth_deg(
    corr_left: np.ndarray,
    corr_right: np.ndarray,
    peak_idx: int,
    sample_rate: int,
    *,
    mic_spacing_m: float = DEFAULT_MIC_SPACING_M,
    window_ms: float = 1.6,
    upsample: int = 4,
) -> tuple[float, float]:
    """
    Estimate the azimuth angle (in degrees, [-85, +85]) of an echo centered at
    `peak_idx` in the aligned left and right cross-correlation arrays.

    Returns
    -------
    (angle_deg, confidence)
        angle_deg  : estimated horizontal angle (negative=left, positive=right)
        confidence : normalized correlation peak between L and R in [0, 1]
    """
    half_win = max(8, int((window_ms * 1e-3) * sample_rate))
    start = max(0, peak_idx - half_win)
    end = min(corr_left.size, corr_right.size, peak_idx + half_win)
    if end - start < 8:
        return 0.0, 0.0

    seg_l = np.asarray(corr_left[start:end], dtype=np.float64)
    seg_r = np.asarray(corr_right[start:end], dtype=np.float64)

    # Zero-mean normalize for robust ITD cross-correlation.
    seg_l = seg_l - np.mean(seg_l)
    seg_r = seg_r - np.mean(seg_r)
    norm_l = float(np.linalg.norm(seg_l))
    norm_r = float(np.linalg.norm(seg_r))
    if norm_l < 1e-12 or norm_r < 1e-12:
        return 0.0, 0.0

    if upsample > 1:
        # FFT zero-padded upsampling gives smooth sub-sample ITD resolution.
        n_orig = seg_l.size
        n_up = n_orig * upsample
        fl = np.fft.rfft(seg_l)
        fr = np.fft.rfft(seg_r)
        seg_l = np.fft.irfft(fl, n=n_up)
        seg_r = np.fft.irfft(fr, n=n_up)
        eff_rate = sample_rate * upsample
    else:
        eff_rate = sample_rate

    xcorr = correlate(seg_r, seg_l, mode="full")
    lags = correlation_lags(seg_r.size, seg_l.size, mode="full")

    # Restrict search strictly to physically possible ITD for `mic_spacing_m`.
    max_itd_sec = mic_spacing_m / SPEED_OF_SOUND
    max_lag = max(1, int(np.ceil(max_itd_sec * eff_rate)))
    valid_mask = np.abs(lags) <= max_lag
    if not np.any(valid_mask):
        return 0.0, 0.0

    valid_indices = np.flatnonzero(valid_mask)
    local_best = int(np.argmax(xcorr[valid_indices]))
    best_idx = int(valid_indices[local_best])
    peak_lag = _parabolic_peak(xcorr, best_idx) - float(lags.size // 2)

    itd_sec = peak_lag / float(eff_rate)
    # Positive angle = right side -> right mic receives echo earlier (negative lag
    # in correlate(seg_r, seg_l)), so negate to match left (-)/right (+) convention.
    sin_theta = np.clip((-itd_sec * SPEED_OF_SOUND) / mic_spacing_m, -0.996, 0.996)
    angle_deg = float(np.degrees(np.arcsin(sin_theta)))

    # Clamp extreme grazing angles for clean blueprint plotting.
    angle_deg = float(np.clip(angle_deg, -82.0, 82.0))

    denom = float(np.linalg.norm(seg_l) * np.linalg.norm(seg_r))
    confidence = float(np.clip(xcorr[best_idx] / denom, 0.0, 1.0)) if denom > 0 else 0.0
    return angle_deg, confidence
