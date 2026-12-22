"""
scan_once.py

Single-Shot Acoustic Blueprint Scanner (One Soft Swoosh -> 2D Mesh Blueprint).

Unlike main.py (which pings continuously for live motion), this emits ONE
softly tapered pulse (default: 180 ms log chirp at 12-16 kHz), captures a
single stereo echo window, computes a dense 2D delay-and-sum acoustic
beamforming energy surface E(x, y), and renders a blueprint-style:

  Left  : 2D Acoustic Contour Blueprint (top-down walls & clusters)
  Right : 2.5D Wireframe Mesh Blueprint (elevation = echo reflection strength)

Run with:
    python scan_once.py
    python scan_once.py --mode noise_woosh   # air-like woosh instead of chirp
    python scan_once.py --duration 0.22      # slightly longer single swoosh
    python scan_once.py --range 5.0          # extend scan range to 5 m
"""

import argparse
import os
import sys

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from scipy.signal import correlate, correlation_lags, hilbert

sys.path.append(os.path.join(os.path.dirname(__file__), "utils"))
sys.path.append(os.path.join(os.path.dirname(__file__), "phase1_chirp_hardware"))
sys.path.append(os.path.join(os.path.dirname(__file__), "phase3_continuous_sensing"))

import audio_io  # noqa: E402
from chirp_generator import generate_chirp  # noqa: E402
from config_loader import load_sonar_config, config_summary  # noqa: E402
from continuous_loop import bandpass_filter  # noqa: E402
from stereo_doa import DEFAULT_MIC_SPACING_M, SPEED_OF_SOUND  # noqa: E402


BG_COLOR = "#05101b"
PANEL_COLOR = "#071625"
GRID_COLOR = "#143a5a"
ACCENT_CYAN = "#00e5ff"
ACCENT_SOFT = "#5cb8d6"
TEXT_COLOR = "#d8eef8"

BLUEPRINT_CMAP = LinearSegmentedColormap.from_list(
    "sonar_mesh",
    ["#05101b", "#0a2a47", "#0d5f85", "#00c8e8", "#7cf4ff", "#f2feff"],
)


def compute_beamforming_grid(
    emitted: np.ndarray,
    rec_left: np.ndarray,
    rec_right: np.ndarray,
    sample_rate: int,
    f_start: float,
    f_end: float,
    *,
    max_range_m: float = 4.5,
    min_range_m: float = 0.48,
    num_ranges: int = 120,
    num_angles: int = 91,
    angle_limit_deg: float = 80.0,
    mic_spacing_m: float = DEFAULT_MIC_SPACING_M,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """
    Compute a dense polar delay-and-sum beamforming energy map E(range, angle)
    from a single stereo recording.

    Returns (ranges_m, angles_deg, energy_map, t0_sec).
    energy_map has shape (num_ranges, num_angles), normalized to [0, 1].
    """
    em_f = np.asarray(emitted, dtype=np.float64)
    fl = bandpass_filter(np.asarray(rec_left, dtype=np.float64), sample_rate, f_start, f_end)
    fr = bandpass_filter(np.asarray(rec_right, dtype=np.float64), sample_rate, f_start, f_end)

    corr_l = correlate(fl, em_f, mode="full")
    corr_r = correlate(fr, em_f, mode="full")
    lags = correlation_lags(fl.shape[0], em_f.shape[0], mode="full")

    # Align to direct speaker-to-mic peak (cancels OS buffer latency).
    mono_env = np.abs(hilbert(0.5 * (corr_l + corr_r)))
    pos_mag = mono_env[mono_env > 0]
    if pos_mag.size == 0:
        raise RuntimeError("No signal captured — check mic permission and volume.")

    floor = float(np.median(pos_mag)) + 1e-12
    strong = np.flatnonzero((mono_env > 8.0 * floor) & (lags >= 0))
    if strong.size == 0:
        raise RuntimeError("No direct-path swoosh reference found in recording.")

    burst_start = int(strong[0])
    burst_end = min(burst_start + 2 * em_f.size, mono_env.size)
    ref = burst_start + int(np.argmax(mono_env[burst_start:burst_end]))
    t0_sec = float(lags[ref] / sample_rate)

    # Smooth analytic envelopes for coherent + envelope delay-and-sum.
    env_l = np.abs(hilbert(corr_l))
    env_r = np.abs(hilbert(corr_r))
    # Suppress carrier phase cancellation by steering the analytic signals.
    ana_l = hilbert(corr_l)
    ana_r = hilbert(corr_r)

    ranges_m = np.linspace(min_range_m, max_range_m, num_ranges)
    angles_deg = np.linspace(-angle_limit_deg, angle_limit_deg, num_angles)
    angles_rad = np.radians(angles_deg)

    # Center sample offset for each range r
    base_delays = (2.0 * ranges_m / SPEED_OF_SOUND) * sample_rate
    # Differential sample offset across the two mics for each angle theta
    # Positive angle = right side -> sound arrives at RIGHT mic slightly earlier.
    itd_samples = (mic_spacing_m * np.sin(angles_rad) / SPEED_OF_SOUND) * sample_rate

    idx_l = ref + base_delays[:, None] + 0.5 * itd_samples[None, :]
    idx_r = ref + base_delays[:, None] - 0.5 * itd_samples[None, :]

    sample_axis = np.arange(corr_l.size, dtype=np.float64)

    # Interpolate complex analytic correlation at steered fractional indices
    re_l = np.interp(idx_l, sample_axis, ana_l.real, left=0.0, right=0.0)
    im_l = np.interp(idx_l, sample_axis, ana_l.imag, left=0.0, right=0.0)
    re_r = np.interp(idx_r, sample_axis, ana_r.real, left=0.0, right=0.0)
    im_r = np.interp(idx_r, sample_axis, ana_r.imag, left=0.0, right=0.0)

    # Combine coherent beamformer magnitude with geometric envelope mean for
    # smooth, crisp contour lines without excessive grating ripples.
    coherent = np.sqrt((re_l + re_r) ** 2 + (im_l + im_r) ** 2) * 0.5
    env_mean = np.sqrt(
        np.interp(idx_l, sample_axis, env_l, left=0.0, right=0.0)
        * np.interp(idx_r, sample_axis, env_r, left=0.0, right=0.0)
    )
    energy = 0.7 * coherent + 0.3 * env_mean

    # Mild range compensation (acoustic echoes fall off with distance).
    range_gain = np.power(ranges_m / min_range_m, 0.55)[:, None]
    energy = energy * range_gain

    # Subtract noise floor median and log-compress for crisp blueprint contrast.
    noise_base = float(np.percentile(energy, 35))
    energy = np.maximum(0.0, energy - noise_base)
    peak = float(np.max(energy))
    if peak > 0:
        energy = energy / peak
    energy = np.log1p(energy * 10.0) / np.log1p(10.0)

    return ranges_m, angles_deg, energy, t0_sec


def compute_mono_ring_grid(
    emitted: np.ndarray,
    rec_mono: np.ndarray,
    sample_rate: int,
    f_start: float,
    f_end: float,
    *,
    max_range_m: float = 4.5,
    min_range_m: float = 0.48,
    num_ranges: int = 120,
    num_angles: int = 91,
    angle_limit_deg: float = 80.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Mono fallback: replicate radial range energy across angle for ring mesh."""
    em_f = np.asarray(emitted, dtype=np.float64)
    fm = bandpass_filter(np.asarray(rec_mono, dtype=np.float64), sample_rate, f_start, f_end)
    corr = correlate(fm, em_f, mode="full")
    lags = correlation_lags(fm.shape[0], em_f.shape[0], mode="full")
    env = np.abs(hilbert(corr))

    floor = float(np.median(env[env > 0])) + 1e-12
    strong = np.flatnonzero((env > 8.0 * floor) & (lags >= 0))
    if strong.size == 0:
        raise RuntimeError("No direct-path swoosh reference found in recording.")
    burst_start = int(strong[0])
    burst_end = min(burst_start + 2 * em_f.size, env.size)
    ref = burst_start + int(np.argmax(env[burst_start:burst_end]))
    t0_sec = float(lags[ref] / sample_rate)

    ranges_m = np.linspace(min_range_m, max_range_m, num_ranges)
    angles_deg = np.linspace(-angle_limit_deg, angle_limit_deg, num_angles)
    sample_idx = ref + (2.0 * ranges_m / SPEED_OF_SOUND) * sample_rate
    radial = np.interp(sample_idx, np.arange(env.size), env, left=0.0, right=0.0)
    radial = radial * np.power(ranges_m / min_range_m, 0.55)
    radial = np.maximum(0.0, radial - float(np.percentile(radial, 35)))
    peak = float(np.max(radial))
    if peak > 0:
        radial = radial / peak
    radial = np.log1p(radial * 10.0) / np.log1p(10.0)
    energy = np.repeat(radial[:, None], num_angles, axis=1)
    return ranges_m, angles_deg, energy, t0_sec


def plot_blueprint_mesh(
    ranges_m: np.ndarray,
    angles_deg: np.ndarray,
    energy: np.ndarray,
    *,
    is_stereo: bool,
    f_start: float,
    f_end: float,
    mode: str,
    max_range_m: float,
    t0_sec: float,
    save_path: str = None,
) -> None:
    """Render side-by-side 2D contour blueprint + 2.5D wireframe mesh."""
    ang_rad = np.radians(angles_deg)[None, :]
    rr = ranges_m[:, None]
    X = rr * np.sin(ang_rad)
    Y = rr * np.cos(ang_rad)

    fig = plt.figure(figsize=(14, 6.2))
    fig.patch.set_facecolor(BG_COLOR)

    # --- Left: Top-Down 2D Contour Blueprint ---
    ax2d = fig.add_subplot(1, 2, 1)
    ax2d.set_facecolor(PANEL_COLOR)
    ax2d.pcolormesh(X, Y, energy, cmap=BLUEPRINT_CMAP, shading="gouraud", vmin=0.0, vmax=1.0, zorder=1)
    ax2d.contour(X, Y, energy, levels=[0.30, 0.45, 0.60, 0.75, 0.90], colors="#7cf4ff", linewidths=0.7, alpha=0.65, zorder=2)

    theta = np.linspace(0, np.pi, 180)
    for r in np.arange(1.0, max_range_m + 0.01, 1.0):
        ax2d.plot(r * np.cos(theta), r * np.sin(theta), color=ACCENT_SOFT, lw=0.6, ls="--", alpha=0.4, zorder=3)
        ax2d.text(0.08, r + 0.06, f"{r:.0f}m", color=ACCENT_SOFT, fontsize=8, alpha=0.85, zorder=4)

    ax2d.plot(0, 0, marker="^", markersize=10, color=ACCENT_CYAN, zorder=5)
    ax2d.text(0, 0.16, "LAPTOP", color=ACCENT_SOFT, fontsize=8, ha="center", va="bottom", zorder=5)
    ax2d.set_xlim(-max_range_m, max_range_m)
    ax2d.set_ylim(-0.15, max_range_m)
    ax2d.set_aspect("equal")
    ax2d.grid(True, color=GRID_COLOR, lw=0.6, alpha=0.6)
    ax2d.set_xlabel("Left  ←  Distance (m)  →  Right", color=ACCENT_SOFT, fontsize=9)
    ax2d.set_ylabel("Forward distance (m)", color=ACCENT_SOFT, fontsize=9)
    ax2d.tick_params(colors=ACCENT_SOFT, labelsize=8)
    for sp in ax2d.spines.values():
        sp.set_edgecolor(GRID_COLOR)
    tag = "STEREO 2D BEAMFORM" if is_stereo else "MONO RANGE RINGS"
    ax2d.set_title(f"Top-Down Blueprint  [{tag}]", color=TEXT_COLOR, fontsize=11, pad=10)

    # --- Right: 2.5D Wireframe Mesh Blueprint ---
    ax3d = fig.add_subplot(1, 2, 2, projection="3d")
    ax3d.set_facecolor(PANEL_COLOR)
    ax3d.xaxis.pane.fill = False
    ax3d.yaxis.pane.fill = False
    ax3d.zaxis.pane.fill = False
    ax3d.xaxis.pane.set_edgecolor(GRID_COLOR)
    ax3d.yaxis.pane.set_edgecolor(GRID_COLOR)
    ax3d.zaxis.pane.set_edgecolor(GRID_COLOR)

    ax3d.plot_wireframe(
        X, Y, energy, rstride=3, cstride=3, color=ACCENT_CYAN, linewidth=0.55, alpha=0.85
    )
    ax3d.plot([0], [0], [0], marker="^", markersize=8, color="#ffffff")
    ax3d.set_xlim(-max_range_m, max_range_m)
    ax3d.set_ylim(0.0, max_range_m)
    ax3d.set_zlim(0.0, 1.1)
    ax3d.view_init(elev=38, azim=-90)
    ax3d.set_xlabel("X (m)", color=ACCENT_SOFT, fontsize=8)
    ax3d.set_ylabel("Forward (m)", color=ACCENT_SOFT, fontsize=8)
    ax3d.set_zlabel("Echo", color=ACCENT_SOFT, fontsize=8)
    ax3d.tick_params(colors=ACCENT_SOFT, labelsize=7)
    ax3d.set_title("Acoustic Mesh Blueprint (single swoosh)", color=TEXT_COLOR, fontsize=11, pad=8)

    fig.suptitle(
        f"One-Shot Room Blueprint  |  {f_start/1000:.1f}–{f_end/1000:.1f} kHz · {mode}  |  t0={t0_sec*1000:.1f} ms",
        color=TEXT_COLOR,
        fontsize=12.5,
        fontweight="bold",
    )
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, facecolor=BG_COLOR)
        print(f"[scan_once] Saved blueprint image -> {os.path.abspath(save_path)}")
    plt.show()


def main():
    cfg = load_sonar_config()
    parser = argparse.ArgumentParser(description="One-shot acoustic room mesh scanner.")
    parser.add_argument("--mode", default=cfg.get("signal_mode", "log_chirp"),
                        choices=["log_chirp", "linear_chirp", "noise_woosh"])
    parser.add_argument("--duration", type=float, default=0.18,
                        help="Single swoosh duration in seconds (default: 0.18)")
    parser.add_argument("--record", type=float, default=0.70,
                        help="Recording length in seconds (default: 0.70)")
    parser.add_argument("--range", type=float, default=4.5,
                        help="Maximum blueprint range in meters (default: 4.5)")
    parser.add_argument("--gain", type=float, default=float(cfg.get("gain", 0.35)),
                        help="Peak swoosh gain 0.0-1.0")
    parser.add_argument("--mic-spacing", type=float, default=float(cfg.get("mic_spacing_m", DEFAULT_MIC_SPACING_M)),
                        help="Stereo mic spacing in meters (default: 0.065)")
    parser.add_argument("--save", type=str, default=None,
                        help="Optional PNG output path")
    args = parser.parse_args()

    f_start = float(cfg["f_start"])
    f_end = float(cfg["f_end"])
    sr = int(cfg["sample_rate"])

    print(f"[scan_once] {config_summary(cfg)} | mode={args.mode} | {args.duration*1000:.0f} ms swoosh | gain={args.gain:.2f}")
    print("[scan_once] Emitting ONE soft swoosh and capturing room echoes...")

    emitted = generate_chirp(
        f_start, f_end, args.duration, sr, mode=args.mode, gain=args.gain, tukey_alpha=0.5
    )
    recorded, is_stereo = audio_io.play_and_record_stereo(emitted, sr, args.record)
    print(f"[scan_once] Captured {'STEREO (2ch)' if is_stereo else 'MONO (1ch)'}. Building blueprint mesh...")

    if is_stereo:
        ranges_m, angles_deg, energy, t0_sec = compute_beamforming_grid(
            emitted,
            recorded[:, 0],
            recorded[:, 1],
            sr,
            f_start,
            f_end,
            max_range_m=args.range,
            mic_spacing_m=args.mic_spacing,
        )
    else:
        mono = recorded if recorded.ndim == 1 else recorded[:, 0]
        ranges_m, angles_deg, energy, t0_sec = compute_mono_ring_grid(
            emitted, mono, sr, f_start, f_end, max_range_m=args.range
        )

    print(f"[scan_once] Done (t0={t0_sec*1000:.1f} ms). Opening blueprint window...")
    plot_blueprint_mesh(
        ranges_m,
        angles_deg,
        energy,
        is_stereo=is_stereo,
        f_start=f_start,
        f_end=f_end,
        mode=args.mode,
        max_range_m=args.range,
        t0_sec=t0_sec,
        save_path=args.save,
    )


if __name__ == "__main__":
    main()
