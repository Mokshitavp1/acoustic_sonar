"""
chirp_generator.py

Generates softly windowed transmit waveforms for the acoustic sonar system.
Supports:
  - "log_chirp"    : exponential (logarithmic) frequency-swept chirp (default)
  - "linear_chirp" : linear frequency-swept chirp
  - "noise_woosh"  : band-limited noise burst (most air-like "woosh")

All waveforms apply a smooth Tukey/Hann amplitude envelope and reduced gain
so they sound like a soft, gentle woosh rather than a harsh clicking beep.
"""

import sys
import os

import numpy as np
from scipy.signal import butter, chirp, filtfilt
from scipy.signal.windows import tukey
import matplotlib.pyplot as plt

# Allow importing utils/audio_io.py when this script is run directly
# from within phase1_chirp_hardware/.
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "utils"))
import audio_io  # noqa: E402

DEFAULT_SIGNAL_MODE = "log_chirp"
DEFAULT_GAIN = 0.35          # gentle volume; matched filter recovers ~25 dB SNR
DEFAULT_TUKEY_ALPHA = 0.5    # smooth fade-in/out removes audible clicks


def _apply_envelope_and_gain(
    waveform: np.ndarray,
    gain: float = DEFAULT_GAIN,
    tukey_alpha: float = DEFAULT_TUKEY_ALPHA,
) -> np.ndarray:
    """Apply a smooth Tukey taper and normalize peak amplitude to `gain`."""
    n = waveform.shape[0]
    if n == 0:
        return waveform.astype(np.float32)

    window = tukey(n, alpha=tukey_alpha) if tukey_alpha > 0 else np.ones(n)
    tapered = waveform * window

    peak = float(np.max(np.abs(tapered)))
    if peak > 0:
        tapered = tapered / peak

    return (tapered * float(gain)).astype(np.float32)


def _generate_noise_woosh(
    f_start: float,
    f_end: float,
    duration_sec: float,
    sample_rate: int,
    seed: int = 0,
) -> np.ndarray:
    """Generate a band-limited Gaussian noise burst ("woosh")."""
    num_samples = int(duration_sec * sample_rate)
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal(num_samples)

    nyquist = 0.5 * sample_rate
    low = max(100.0, min(f_start, f_end)) / nyquist
    high = min(nyquist * 0.96, max(f_start, f_end)) / nyquist
    if 0 < low < high < 1.0:
        b, a = butter(4, [low, high], btype="bandpass")
        noise = filtfilt(b, a, noise)
    return noise


def generate_chirp(
    f_start: float,
    f_end: float,
    duration_sec: float,
    sample_rate: int,
    *,
    mode: str = DEFAULT_SIGNAL_MODE,
    gain: float = DEFAULT_GAIN,
    tukey_alpha: float = DEFAULT_TUKEY_ALPHA,
    phi_deg: float = 0.0,
    seed: int = 0,
) -> np.ndarray:
    """
    Generate a softly windowed transmit waveform.

    Args:
        f_start: Starting frequency of the sweep / band, in Hz.
        f_end: Ending frequency of the sweep / band, in Hz.
        duration_sec: Duration of the pulse, in seconds.
        sample_rate: Sample rate in Hz.
        mode: "log_chirp" (default), "linear_chirp", or "noise_woosh".
        gain: Peak output amplitude (0.0 to 1.0). Default 0.35 for a soft sound.
        tukey_alpha: Tukey window taper fraction (0 = rectangular, 1 = Hann).
        phi_deg: Initial phase in degrees (chirp modes only).
        seed: Random seed (noise_woosh mode only).

    Returns:
        1D numpy array (float32) containing the windowed transmit waveform.
    """
    num_samples = int(duration_sec * sample_rate)
    t = np.linspace(0, duration_sec, num_samples, endpoint=False)

    if mode == "noise_woosh":
        raw = _generate_noise_woosh(f_start, f_end, duration_sec, sample_rate, seed=seed)
    elif mode == "linear_chirp":
        raw = chirp(t, f0=f_start, f1=f_end, t1=duration_sec, method="linear", phi=phi_deg)
    elif mode == "log_chirp":
        f0 = max(1.0, float(f_start))
        f1 = max(1.0, float(f_end))
        raw = chirp(t, f0=f0, f1=f1, t1=duration_sec, method="logarithmic", phi=phi_deg)
    else:
        raise ValueError(
            f"Unknown signal mode {mode!r}. Use 'log_chirp', 'linear_chirp', or 'noise_woosh'."
        )

    return _apply_envelope_and_gain(raw, gain=gain, tukey_alpha=tukey_alpha)


# Pre-computed variation table used by generate_varied_chirp.
# Each entry is (freq_offset_hz, initial_phase_rad).
# Small shifts defeat statistical OS echo cancellers while staying inside
# the calibrated band and preserving range accuracy.
_VARIATION_TABLE: list[tuple[float, float]] = [
    (   0.0,  0.000),   # ping 0  — baseline
    ( +55.0,  0.785),   # ping 1  — +55 Hz, π/4 phase
    ( -55.0,  1.571),   # ping 2  — -55 Hz, π/2 phase
    ( +30.0,  3.142),   # ping 3  — +30 Hz, π   phase
    ( -30.0,  2.356),   # ping 4  — -30 Hz, 3π/4 phase
    ( +60.0,  4.712),   # ping 5  — +60 Hz, 3π/2 phase
    ( -60.0,  0.524),   # ping 6  — -60 Hz, π/6 phase
    ( +15.0,  5.497),   # ping 7  — +15 Hz, 7π/4 phase
]


def generate_varied_chirp(
    f_start: float,
    f_end: float,
    duration_sec: float,
    sample_rate: int,
    ping_index: int,
    *,
    mode: str = DEFAULT_SIGNAL_MODE,
    gain: float = DEFAULT_GAIN,
    tukey_alpha: float = DEFAULT_TUKEY_ALPHA,
) -> np.ndarray:
    """
    Generate a slightly varied softly-windowed pulse for each ping to defeat
    OS acoustic echo cancellation (AEC).

    The caller MUST use the returned array as both the emitted signal and
    the matched-filter reference template.
    """
    freq_offset, phase_offset = _VARIATION_TABLE[ping_index % len(_VARIATION_TABLE)]
    nyquist = 0.5 * sample_rate

    shifted_start = max(100.0, f_start + freq_offset)
    shifted_end = min(nyquist * 0.96, f_end + freq_offset)

    return generate_chirp(
        shifted_start,
        shifted_end,
        duration_sec,
        sample_rate,
        mode=mode,
        gain=gain,
        tukey_alpha=tukey_alpha,
        phi_deg=np.degrees(phase_offset),
        seed=1000 + ping_index,
    )


if __name__ == "__main__":
    # --- Preview parameters ---
    F_START = 12000       # Hz  (near upper edge of hearing; gentle on ears)
    F_END = 16000         # Hz
    DURATION_SEC = 0.060  # 60 ms soft windowed sweep
    SAMPLE_RATE = 48000   # Hz
    MODE = DEFAULT_SIGNAL_MODE

    chirp_signal = generate_chirp(
        F_START, F_END, DURATION_SEC, SAMPLE_RATE, mode=MODE, gain=DEFAULT_GAIN
    )

    output_path = os.path.join(os.path.dirname(__file__), "data", "chirp.wav")
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    audio_io.save_wav(output_path, chirp_signal, SAMPLE_RATE)
    print(f"Saved {MODE} to {output_path}")

    # --- Plot the waveform ---
    t = np.linspace(0, DURATION_SEC, chirp_signal.shape[0], endpoint=False)
    plt.figure(figsize=(10, 4))
    plt.plot(t * 1000, chirp_signal)
    plt.title(
        f"Soft {MODE}: {F_START/1000:.1f}kHz \u2192 {F_END/1000:.1f}kHz "
        f"over {DURATION_SEC*1000:.0f}ms (gain={DEFAULT_GAIN})"
    )
    plt.xlabel("Time (ms)")
    plt.ylabel("Amplitude")
    plt.grid(True)
    plt.tight_layout()
    plt.show()
