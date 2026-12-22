"""
scan_once.py

Single-Shot "Bat Vision" 2D Acoustic Room Scanner.

Emits ONE pulse (default: 180 ms log chirp), captures a single stereo echo
window, localizes every room echo in BOTH distance (range) and horizontal
direction (stereo ITD bearing), and renders a clean top-down 2D acoustic
image + glowing triangulated mesh of the surrounding room.

Run with:
    python scan_once.py
    python scan_once.py --range 4.5
    python scan_once.py --save bat_map.png
"""

import argparse
import os
import sys

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from scipy.signal import correlate, correlation_lags, find_peaks, hilbert
from scipy.spatial import Delaunay

sys.path.append(os.path.join(os.path.dirname(__file__), "utils"))
sys.path.append(os.path.join(os.path.dirname(__file__), "phase1_chirp_hardware"))
sys.path.append(os.path.join(os.path.dirname(__file__), "phase3_continuous_sensing"))

import audio_io  # noqa: E402
from chirp_generator import generate_chirp  # noqa: E402
from config_loader import load_sonar_config, config_summary  # noqa: E402
from continuous_loop import bandpass_filter  # noqa: E402
from stereo_doa import DEFAULT_MIC_SPACING_M, SPEED_OF_SOUND, estimate_azimuth_deg  # noqa: E402


BG_COLOR = "#040b12"
PANEL_COLOR = "#06111c"
GRID_COLOR = "#10324a"
ACCENT_CYAN = "#00f0ff"
ACCENT_MINT = "#28ffa8"
ACCENT_SOFT = "#5ca8c4"
TEXT_COLOR = "#d8f4ff"

BAT_CMAP = LinearSegmentedColormap.from_list(
    "bat_vision",
    ["#040b12", "#072136", "#0b4f6c", "#00b8d4", "#00f0ff", "#e8ffff"],
)


def extract_spatial_echoes(
    emitted: np.ndarray,
    rec_left: np.ndarray,
    rec_right: np.ndarray,
    sample_rate: int,
    f_start: float,
    f_end: float,
    *,
    min_range_m: float = 0.50,
    max_range_m: float = 4.5,
    max_echoes: int = 40,
    mic_spacing_m: float = DEFAULT_MIC_SPACING_M,
) -> tuple[list[dict], np.ndarray, np.ndarray, float]:
    """
    Detect all significant echo returns from a single stereo recording and
    localize each one to (x, y, range_m, angle_deg, strength, confidence)
    using sub-sample Interaural Time Difference (ITD).

    Returns (echoes, ranges_m, radial_env_norm, t0_sec).
    """
    em_f = np.asarray(emitted, dtype=np.float64)
    fl = bandpass_filter(np.asarray(rec_left, dtype=np.float64), sample_rate, f_start, f_end)
    fr = bandpass_filter(np.asarray(rec_right, dtype=np.float64), sample_rate, f_start, f_end)

    corr_l = correlate(fl, em_f, mode="full")
    corr_r = correlate(fr, em_f, mode="full")
    lags = correlation_lags(fl.shape[0], em_f.shape[0], mode="full")

    env_l = np.abs(hilbert(corr_l))
    env_r = np.abs(hilbert(corr_r))
    env_geo = np.sqrt(env_l * env_r)

    pos = env_geo[env_geo > 0]
    if pos.size == 0:
        raise RuntimeError("No signal captured — check mic permission and volume.")

    global_floor = float(np.median(pos)) + 1e-12
    strong = np.flatnonzero((env_geo > 8.0 * global_floor) & (lags >= 0))
    if strong.size == 0:
        raise RuntimeError("No direct-path swoosh reference found in recording.")

    burst_start = int(strong[0])
    burst_end = min(burst_start + 2 * em_f.size, env_geo.size)
    ref = burst_start + int(np.argmax(env_geo[burst_start:burst_end]))
    t0_sec = float(lags[ref] / sample_rate)

    min_idx = ref + int((2.0 * min_range_m / SPEED_OF_SOUND) * sample_rate)
    max_idx = min(env_geo.size, ref + int((2.0 * max_range_m / SPEED_OF_SOUND) * sample_rate))
    if max_idx <= min_idx + 8:
        raise RuntimeError("Recording window too short to scan the requested range.")

    seg = env_geo[min_idx:max_idx]
    seg_ranges = (np.arange(min_idx, max_idx) - ref) / sample_rate * (SPEED_OF_SOUND / 2.0)

    # Distance compensation so distant walls remain visible next to close furniture.
    gain_curve = np.power(seg_ranges / min_range_m, 0.75)
    seg_comp = seg * gain_curve

    # Smooth floor baseline & find crisp echo peaks separated by at least ~8 cm.
    local_floor = float(np.median(seg_comp)) + 1e-12
    peak_thresh = max(local_floor * 1.45, float(np.max(seg_comp)) * 0.14)
    min_dist = max(4, int((2.0 * 0.08 / SPEED_OF_SOUND) * sample_rate))
    peaks, props = find_peaks(seg_comp, height=peak_thresh, distance=min_dist)

    # Sort strongest first and cap at max_echoes.
    order = np.argsort(props["peak_heights"])[::-1][:max_echoes]
    peaks = peaks[order]
    heights = props["peak_heights"][order]

    max_h = float(np.max(heights)) if heights.size > 0 else 1.0
    echoes: list[dict] = []

    for pk, h in zip(peaks, heights):
        abs_idx = int(min_idx + pk)
        dist_m = float(seg_ranges[pk])
        angle_deg, conf = estimate_azimuth_deg(
            corr_l,
            corr_r,
            abs_idx,
            sample_rate,
            mic_spacing_m=mic_spacing_m,
            window_ms=0.55,
            upsample=6,
        )
        # Skip pure noise with zero L/R correlation.
        if conf < 0.25:
            continue

        strength = float(np.clip(h / max_h, 0.0, 1.0))
        rad = np.radians(angle_deg)
        echoes.append(
            {
                "x": float(dist_m * np.sin(rad)),
                "y": float(dist_m * np.cos(rad)),
                "range_m": dist_m,
                "angle_deg": float(angle_deg),
                "strength": strength,
                "confidence": float(conf),
            }
        )

    # Sort nearest-to-farthest for clean display & labeling.
    echoes.sort(key=lambda e: e["range_m"])

    norm_radial = seg_comp / (float(np.max(seg_comp)) + 1e-12)
    return echoes, seg_ranges, norm_radial, t0_sec


def build_bat_heatmap(
    echoes: list[dict],
    max_range_m: float,
    nx: int = 240,
    ny: int = 140,
    sigma_m: float = 0.22,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build a crisp 2D acoustic energy image with tight directional blobs."""
    gx = np.linspace(-max_range_m, max_range_m, nx)
    gy = np.linspace(0.0, max_range_m, ny)
    XX, YY = np.meshgrid(gx, gy)
    img = np.zeros((ny, nx), dtype=np.float64)

    if not echoes:
        return gx, gy, img

    inv_2s2 = 1.0 / (2.0 * sigma_m * sigma_m)
    for e in echoes:
        amp = e["strength"] * (0.4 + 0.6 * e["confidence"])
        # Slightly wider blob for farther echoes (realistic acoustic beam width).
        s_scale = 1.0 + 0.12 * e["range_m"]
        img += amp * np.exp(
            -((XX - e["x"]) ** 2 + (YY - e["y"]) ** 2) * (inv_2s2 / (s_scale * s_scale))
        )

    peak = float(np.max(img))
    if peak > 0:
        img = img / peak
    # Soft gamma curve makes faint background walls readable without blooming.
    img = np.power(img, 0.72)
    return gx, gy, img


def plot_bat_vision(
    echoes: list[dict],
    seg_ranges: np.ndarray,
    norm_radial: np.ndarray,
    *,
    max_range_m: float,
    f_start: float,
    f_end: float,
    t0_sec: float,
    is_stereo: bool,
    save_path: str = None,
) -> None:
    """Render the single-panel top-down 2D bat-vision image + mesh overlay."""
    fig, ax = plt.subplots(figsize=(11.5, 7.2))
    fig.patch.set_facecolor(BG_COLOR)
    ax.set_facecolor(PANEL_COLOR)

    # 1. Soft directional echo heatmap (NO concentric ring smearing!)
    _gx, _gy, heat = build_bat_heatmap(echoes, max_range_m)
    ax.imshow(
        heat,
        origin="lower",
        extent=[-max_range_m, max_range_m, 0.0, max_range_m],
        cmap=BAT_CMAP,
        vmin=0.0,
        vmax=1.0,
        interpolation="bilinear",
        zorder=1,
    )

    # 2. Polar sonar grid & angle spokes
    theta = np.linspace(0, np.pi, 180)
    for r in np.arange(0.5, max_range_m + 0.01, 0.5):
        is_major = abs(r - round(r)) < 1e-6
        ax.plot(
            r * np.cos(theta),
            r * np.sin(theta),
            color=GRID_COLOR if not is_major else "#1d4e70",
            lw=0.6 if not is_major else 0.9,
            ls="--" if not is_major else "-",
            alpha=0.55 if not is_major else 0.75,
            zorder=2,
        )
        if is_major:
            ax.text(0.08, r + 0.06, f"{r:.0f}m", color=ACCENT_SOFT, fontsize=8, alpha=0.85, zorder=3)

    for deg in (-60, -30, 0, 30, 60):
        rad = np.radians(deg)
        ax.plot(
            [0.0, max_range_m * np.sin(rad)],
            [0.0, max_range_m * np.cos(rad)],
            color=GRID_COLOR,
            lw=0.65,
            ls=":",
            alpha=0.75,
            zorder=2,
        )
        lx = (max_range_m * 0.96) * np.sin(rad)
        ly = (max_range_m * 0.96) * np.cos(rad)
        ax.text(lx, ly, f"{deg:+d}°", color=ACCENT_SOFT, fontsize=7.5, ha="center", va="center", alpha=0.75)

    # 3. Triangulated acoustic mesh connecting detected surfaces (Delaunay)
    if is_stereo and len(echoes) >= 3:
        pts = np.array([[e["x"], e["y"]] for e in echoes], dtype=np.float64)
        try:
            tri = Delaunay(pts)
            for s in tri.simplices:
                tri_pts = pts[s]
                # Only draw short edges (< 2.2 m) so walls connect without messy cross-room lines.
                edges = [(0, 1), (1, 2), (2, 0)]
                for a, b in edges:
                    d = float(np.linalg.norm(tri_pts[a] - tri_pts[b]))
                    if d <= 2.2:
                        ax.plot(
                            [tri_pts[a, 0], tri_pts[b, 0]],
                            [tri_pts[a, 1], tri_pts[b, 1]],
                            color=ACCENT_MINT,
                            lw=0.85,
                            alpha=0.42,
                            zorder=3,
                        )
        except Exception:
            pass

    # 4. Crisp front-surface contour line (connecting echoes sorted by angle)
    if is_stereo and len(echoes) >= 2:
        by_ang = sorted(echoes, key=lambda e: e["angle_deg"])
        ax.plot(
            [e["x"] for e in by_ang],
            [e["y"] for e in by_ang],
            color=ACCENT_CYAN,
            lw=1.35,
            alpha=0.65,
            zorder=4,
        )

    # 5. Individual echo nodes + faint sightlines from laptop + distance labels
    if echoes:
        xs = [e["x"] for e in echoes]
        ys = [e["y"] for e in echoes]
        sizes = [35 + 150 * e["strength"] for e in echoes]
        ax.scatter(xs, ys, s=sizes, c=ACCENT_CYAN, edgecolors="white", linewidths=0.7, alpha=0.92, zorder=5)

        # Draw subtle rays and labels for the top 8 strongest surfaces
        top_echoes = sorted(echoes, key=lambda e: e["strength"], reverse=True)[:8]
        for e in top_echoes:
            ax.plot([0.0, e["x"]], [0.0, e["y"]], color=ACCENT_CYAN, lw=0.5, alpha=0.22, zorder=2)
            ax.text(
                e["x"],
                e["y"] + 0.13,
                f"{e['range_m']:.1f}m",
                color=TEXT_COLOR,
                fontsize=7.5,
                ha="center",
                va="bottom",
                alpha=0.9,
                zorder=6,
            )

    # 6. Laptop origin marker
    ax.plot(0, 0, marker="^", markersize=12, color="#ffffff", markeredgecolor=ACCENT_CYAN, markeredgewidth=1.5, zorder=7)
    ax.text(0, -0.18, "LAPTOP", color=TEXT_COLOR, fontsize=8.5, ha="center", va="top", weight="bold")

    ax.set_xlim(-max_range_m, max_range_m)
    ax.set_ylim(-0.32, max_range_m * 1.03)
    ax.set_aspect("equal")
    ax.set_xlabel("Left  ←  Distance (m)  →  Right", color=ACCENT_SOFT, fontsize=9.5)
    ax.set_ylabel("Forward distance (m)", color=ACCENT_SOFT, fontsize=9.5)
    ax.tick_params(colors=ACCENT_SOFT, labelsize=8)
    for sp in ax.spines.values():
        sp.set_edgecolor(GRID_COLOR)

    mode_label = "STEREO 2D ITD" if is_stereo else "MONO FALLBACK"
    ax.set_title(
        f"2D Acoustic Surroundings  [{mode_label}]  |  "
        f"{len(echoes)} echoes mapped  |  {f_start/1000:.1f}–{f_end/1000:.1f} kHz  |  t0={t0_sec*1000:.1f} ms",
        color=TEXT_COLOR,
        fontsize=11.5,
        pad=12,
        weight="bold",
    )

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=160, facecolor=BG_COLOR)
        print(f"[scan_once] Saved image -> {os.path.abspath(save_path)}")
    plt.show()


def main():
    cfg = load_sonar_config()
    parser = argparse.ArgumentParser(description="Single-shot 2D bat-vision acoustic room scanner.")
    parser.add_argument("--mode", default=cfg.get("signal_mode", "log_chirp"),
                        choices=["log_chirp", "linear_chirp", "noise_woosh"])
    parser.add_argument("--duration", type=float, default=0.18,
                        help="Single pulse duration in seconds (default: 0.18)")
    parser.add_argument("--record", type=float, default=0.70,
                        help="Recording length in seconds (default: 0.70)")
    parser.add_argument("--range", type=float, default=4.5,
                        help="Maximum scan range in meters (default: 4.5)")
    parser.add_argument("--gain", type=float, default=float(cfg.get("gain", 0.35)),
                        help="Peak transmit gain (0.0 to 1.0)")
    parser.add_argument("--mic-spacing", type=float, default=float(cfg.get("mic_spacing_m", DEFAULT_MIC_SPACING_M)),
                        help="Stereo mic spacing in meters (default: 0.065)")
    parser.add_argument("--save", type=str, default=None,
                        help="Optional PNG output path")
    args = parser.parse_args()

    f_start = float(cfg["f_start"])
    f_end = float(cfg["f_end"])
    sr = int(cfg["sample_rate"])

    print(f"[scan_once] {config_summary(cfg)} | mode={args.mode} | {args.duration*1000:.0f} ms pulse")
    print("[scan_once] Emitting ONE pulse and capturing room echoes...")

    emitted = generate_chirp(
        f_start, f_end, args.duration, sr, mode=args.mode, gain=args.gain, tukey_alpha=0.5
    )
    recorded, is_stereo = audio_io.play_and_record_stereo(emitted, sr, args.record)
    print(f"[scan_once] Captured {'STEREO (2ch)' if is_stereo else 'MONO (1ch)'}.")

    if not is_stereo:
        rec_l = rec_r = recorded if recorded.ndim == 1 else recorded[:, 0]
    else:
        rec_l = recorded[:, 0]
        rec_r = recorded[:, 1]

    echoes, seg_ranges, norm_radial, t0_sec = extract_spatial_echoes(
        emitted,
        rec_l,
        rec_r,
        sr,
        f_start,
        f_end,
        max_range_m=args.range,
        mic_spacing_m=args.mic_spacing,
    )

    print(f"[scan_once] Mapped {len(echoes)} spatial echoes (t0={t0_sec*1000:.1f} ms).")
    for e in echoes[:8]:
        print(f"   {e['range_m']:.2f} m  @  {e['angle_deg']:+5.1f}°   (strength={e['strength']:.2f}, conf={e['confidence']:.2f})")

    plot_bat_vision(
        echoes,
        seg_ranges,
        norm_radial,
        max_range_m=args.range,
        f_start=f_start,
        f_end=f_end,
        t0_sec=t0_sec,
        is_stereo=is_stereo,
        save_path=args.save,
    )


if __name__ == "__main__":
    main()
