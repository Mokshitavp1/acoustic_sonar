"""
main.py

Live 2D Acoustic Blueprint — Laptop Echolocation System.

Uses softly windowed near-edge-of-hearing pulses (default: 12-16 kHz log chirp)
and automatically enables stereo bearing estimation (ITD / DOA) when the laptop
exposes 2 distinct microphone channels, falling back cleanly to mono range
rings on single-mic laptops.

  Left  : Live 2D Acoustic Blueprint (persistent spatial heatmap + echo blips)
  Right : Live Echogram / Waterfall (distance vs. time history, past direct ring)

Run with:  python main.py
Press Ctrl+C (or close the plot window) to stop.
"""

import os
import sys
import threading
import time

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.colors import LinearSegmentedColormap
from scipy.signal import correlate

sys.path.append(os.path.join(os.path.dirname(__file__), "utils"))
sys.path.append(os.path.join(os.path.dirname(__file__), "phase1_chirp_hardware"))
sys.path.append(os.path.join(os.path.dirname(__file__), "phase2_cross_correlation"))
sys.path.append(os.path.join(os.path.dirname(__file__), "phase3_continuous_sensing"))

import audio_io  # noqa: E402
from chirp_generator import generate_varied_chirp  # noqa: E402
from config_loader import load_sonar_config, config_summary  # noqa: E402
from distance_calc import delay_to_distance  # noqa: E402
from rolling_buffer import RollingBuffer  # noqa: E402
from motion_detector import compare_profiles  # noqa: E402
from continuous_loop import (  # noqa: E402
    bandpass_filter,
    compute_correlation_profile,
    select_echo_peaks,
)
from stereo_doa import DEFAULT_MIC_SPACING_M, estimate_azimuth_deg  # noqa: E402


# --- Sensing parameters — band & signal settings loaded from config.json ---
_cfg = load_sonar_config()
F_START = float(_cfg["f_start"])
F_END = float(_cfg["f_end"])
SAMPLE_RATE = int(_cfg["sample_rate"])
SIGNAL_MODE = _cfg.get("signal_mode", "log_chirp")
SIGNAL_GAIN = float(_cfg.get("gain", 0.35))
MIC_SPACING_M = float(_cfg.get("mic_spacing_m", DEFAULT_MIC_SPACING_M))
print(
    f"[main] Loaded sonar config: {config_summary(_cfg)} | "
    f"mode={SIGNAL_MODE} | gain={SIGNAL_GAIN:.2f} | mic_spacing={MIC_SPACING_M*100:.1f} cm"
)

CHIRP_DURATION_SEC = 0.060      # 60 ms softly windowed pulse
RECORD_DURATION_SEC = 0.30      # 300 ms: headroom for OS latency + room echoes
CYCLE_INTERVAL_SEC = 0.35       # ~2.8 Hz live update rate
MIN_GAP_SEC = 0.0028            # ~48 cm guard rejects speaker/chassis ringing
BUFFER_SIZE = 5
MOTION_THRESHOLD = 0.25         # tuned for post-guard correlation envelope

MAX_RANGE_M = 4.0               # displayed room blueprint range (radius)
MAX_ECHO_PEAKS = 16             # simultaneous room echoes extracted per ping
MOTION_DISPLAY_HOLD_SEC = 0.8

# 2D Blueprint spatial grid (x in [-MAX_RANGE_M, +MAX_RANGE_M], y in [0, MAX_RANGE_M])
MAP_NX = 120
MAP_NY = 70
MAP_DECAY = 0.88                # persistence factor per ping (walls stay glowing)
MAP_BLOB_SIGMA_M = 0.22         # spatial blur radius of each echo blob

# Waterfall settings
WATERFALL_BINS = 160
WATERFALL_HISTORY = 60

# Precomputed 2D grid coordinates for fast Gaussian blob splatting
_GRID_X = np.linspace(-MAX_RANGE_M, MAX_RANGE_M, MAP_NX, dtype=np.float32)
_GRID_Y = np.linspace(0.0, MAX_RANGE_M, MAP_NY, dtype=np.float32)
_XX, _YY = np.meshgrid(_GRID_X, _GRID_Y)

# Blueprint theme colors
BG_COLOR = "#06111d"
PANEL_COLOR = "#081726"
GRID_COLOR = "#133654"
ACCENT_CYAN = "#00e5ff"
ACCENT_SOFT = "#5cb8d6"
ACCENT_ALERT = "#ffae42"
TEXT_COLOR = "#d8eef8"

BLUEPRINT_CMAP = LinearSegmentedColormap.from_list(
    "sonar_blueprint",
    ["#06111d", "#0b2e4c", "#0d668f", "#00e5ff", "#f0fdff"],
)


def _resample_profile_to_bins(
    lag_times_sec: np.ndarray,
    profile: np.ndarray,
    direct_peak: float,
    max_range_m: float = MAX_RANGE_M,
    num_bins: int = WATERFALL_BINS,
) -> np.ndarray:
    """Map an echo envelope onto fixed range bins and log-compress."""
    if lag_times_sec is None or profile is None or profile.size == 0 or direct_peak <= 0:
        return np.zeros(num_bins, dtype=np.float32)

    distances_m = delay_to_distance(lag_times_sec)
    bin_edges = np.linspace(0.0, max_range_m, num_bins + 1)
    binned = np.zeros(num_bins, dtype=np.float32)

    indices = np.searchsorted(bin_edges, distances_m, side="right") - 1
    valid = (indices >= 0) & (indices < num_bins)
    norm_profile = np.clip(profile / direct_peak, 0.0, 1.0)
    np.maximum.at(binned, indices[valid], norm_profile[valid])

    return (np.log1p(binned * 30.0) / np.log1p(30.0)).astype(np.float32)


def _splat_echoes_to_grid(
    grid: np.ndarray,
    echoes: list[tuple[float, float, float]],
    is_stereo: bool,
) -> np.ndarray:
    """Decay the persistent 2D blueprint grid and deposit new echo blobs."""
    grid *= MAP_DECAY
    inv_2s2 = 1.0 / (2.0 * MAP_BLOB_SIGMA_M * MAP_BLOB_SIGMA_M)

    if is_stereo:
        for dist_m, angle_deg, strength in echoes:
            rad = np.radians(angle_deg)
            ex = dist_m * np.sin(rad)
            ey = dist_m * np.cos(rad)
            amp = float(np.clip(np.sqrt(strength) * 1.4, 0.15, 0.85))
            blob = amp * np.exp(-((_XX - ex) ** 2 + (_YY - ey) ** 2) * inv_2s2)
            grid += blob
    else:
        # Mono fallback: deposit soft concentric semicircle energy.
        rr = np.sqrt(_XX ** 2 + _YY ** 2)
        for dist_m, _angle_deg, strength in echoes:
            amp = float(np.clip(np.sqrt(strength) * 0.9, 0.12, 0.65))
            ring = amp * np.exp(-((rr - dist_m) ** 2) * inv_2s2)
            grid += ring

    np.clip(grid, 0.0, 1.5, out=grid)
    return grid


class SharedSensorState:
    """Thread-safe container sharing live 2D blueprint data with Matplotlib."""

    def __init__(self):
        self._lock = threading.Lock()
        self.echoes: list[tuple[float, float, float]] = []  # (dist_m, angle_deg, strength)
        self.is_stereo = False
        self.motion_detected = False
        self.last_motion_time = 0.0
        self.difference_score = 0.0
        self.blueprint = np.zeros((MAP_NY, MAP_NX), dtype=np.float32)
        self.waterfall = np.zeros((WATERFALL_BINS, WATERFALL_HISTORY), dtype=np.float32)
        self.ping_count = 0

    def update(
        self,
        echoes: list[tuple[float, float, float]],
        is_stereo: bool,
        motion_detected: bool,
        difference_score: float,
        waterfall_col: np.ndarray,
    ):
        with self._lock:
            self.echoes = list(echoes)
            self.is_stereo = is_stereo
            self.motion_detected = motion_detected
            self.difference_score = float(difference_score)
            if motion_detected:
                self.last_motion_time = time.time()
            self.blueprint = _splat_echoes_to_grid(self.blueprint, echoes, is_stereo)
            self.waterfall = np.roll(self.waterfall, -1, axis=1)
            self.waterfall[:, -1] = waterfall_col
            self.ping_count += 1

    def snapshot(self):
        with self._lock:
            motion_recent = (time.time() - self.last_motion_time) < MOTION_DISPLAY_HOLD_SEC
            return (
                list(self.echoes),
                self.is_stereo,
                motion_recent,
                self.difference_score,
                self.blueprint.copy(),
                self.waterfall.copy(),
                self.ping_count,
            )


def sensing_loop(state: SharedSensorState, stop_event: threading.Event):
    """Continuous stereo-capable sensing loop updating the live 2D blueprint."""
    buffer = RollingBuffer(max_size=BUFFER_SIZE)
    ping_index = 0
    motion_history = []
    debug_pings_remaining = 6
    announced_mode = False

    while not stop_event.is_set():
        cycle_start = time.time()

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

        recorded, is_stereo = audio_io.play_and_record_stereo(
            emitted, SAMPLE_RATE, RECORD_DURATION_SEC
        )

        if not announced_mode:
            mode_label = (
                "STEREO 2D (L/R bearing active)"
                if is_stereo
                else "MONO (concentric range fallback)"
            )
            print(f"[sonar] Capture mode: {mode_label}")
            announced_mode = True

        echoes: list[tuple[float, float, float]] = []
        profile = None
        waterfall_col = np.zeros(WATERFALL_BINS, dtype=np.float32)
        difference_score = 0.0

        if is_stereo:
            rec_l = recorded[:, 0]
            rec_r = recorded[:, 1]
            rec_mono = 0.5 * (rec_l + rec_r)
        else:
            rec_mono = recorded if recorded.ndim == 1 else recorded[:, 0]
            rec_l = rec_r = None

        rms = float(np.sqrt(np.mean(rec_mono ** 2)))
        if rms < 1e-4:
            if debug_pings_remaining > 0:
                print(f"[sonar] no mic signal (rms={rms:.2e}) — check input device/mic permission")
        else:
            res = compute_correlation_profile(
                emitted,
                rec_mono,
                SAMPLE_RATE,
                max_range_m=MAX_RANGE_M,
                f_start=F_START,
                f_end=F_END,
                min_gap_sec=MIN_GAP_SEC,
                return_raw_corr=is_stereo,
            )

            if res[0] is not None:
                if is_stereo:
                    lag_times_sec, profile, t0_sec, floor, direct_peak, _corr_m, seg_offset = res
                    # Band-pass and correlate L and R for true ITD bearing estimation.
                    fl = bandpass_filter(rec_l.astype(np.float64), SAMPLE_RATE, F_START, F_END)
                    fr = bandpass_filter(rec_r.astype(np.float64), SAMPLE_RATE, F_START, F_END)
                    em_f = np.asarray(emitted, dtype=np.float64)
                    corr_l = correlate(fl, em_f, mode="full")
                    corr_r = correlate(fr, em_f, mode="full")
                else:
                    lag_times_sec, profile, t0_sec, floor, direct_peak = res
                    corr_l = corr_r = None
                    seg_offset = 0

                peaks = select_echo_peaks(
                    profile,
                    floor,
                    direct_peak,
                    SAMPLE_RATE,
                    max_peaks=MAX_ECHO_PEAKS,
                    floor_mult=3.5,
                    direct_frac=0.035,
                )

                for idx, strength in peaks:
                    dist_m = float(delay_to_distance(lag_times_sec[idx]))
                    if not (0.0 < dist_m <= MAX_RANGE_M):
                        continue
                    if is_stereo:
                        angle_deg, conf = estimate_azimuth_deg(
                            corr_l,
                            corr_r,
                            seg_offset + idx,
                            SAMPLE_RATE,
                            mic_spacing_m=MIC_SPACING_M,
                        )
                        # Ignore very low-confidence bearings by defaulting slightly centered.
                        if conf < 0.15:
                            angle_deg = 0.0
                    else:
                        angle_deg = 0.0
                    echoes.append((dist_m, angle_deg, strength))

                waterfall_col = _resample_profile_to_bins(
                    lag_times_sec, profile, direct_peak, MAX_RANGE_M, WATERFALL_BINS
                )

                if debug_pings_remaining > 0:
                    if echoes:
                        summary = ", ".join(
                            f"{d*100:.0f}cm@{a:+.0f}°" if is_stereo else f"{d*100:.0f}cm"
                            for d, a, _ in echoes[:4]
                        )
                        print(f"t0={t0_sec*1000:.1f}ms  echoes={len(echoes)}  [{summary}]")
                    else:
                        print(f"t0={t0_sec*1000:.1f}ms  no echo above gate")
            elif debug_pings_remaining > 0:
                print("[sonar] no direct-path reference found.")

        if debug_pings_remaining > 0:
            debug_pings_remaining -= 1

        raw_motion = False
        if profile is not None:
            if len(buffer) > 0:
                ref_profile = buffer.average()
                if ref_profile.shape == profile.shape:
                    raw_motion, difference_score = compare_profiles(
                        ref_profile, profile, MOTION_THRESHOLD
                    )
                else:
                    buffer = RollingBuffer(max_size=BUFFER_SIZE)
            buffer.add(profile)

        motion_history.append(raw_motion)
        if len(motion_history) > 5:
            motion_history.pop(0)
        motion_detected = sum(motion_history) >= 3

        state.update(echoes, is_stereo, motion_detected, difference_score, waterfall_col)

        elapsed = time.time() - cycle_start
        stop_event.wait(max(0.0, CYCLE_INTERVAL_SEC - elapsed))


def build_visualization(state: SharedSensorState):
    """Build the dark 2D acoustic blueprint + clean echogram waterfall."""
    fig, (bp_ax, wf_ax) = plt.subplots(
        1, 2, figsize=(13.5, 5.8), gridspec_kw={"width_ratios": [1.45, 1.0]}
    )
    fig.patch.set_facecolor(BG_COLOR)

    # --- Left panel: Persistent 2D Acoustic Blueprint ---
    bp_ax.set_facecolor(PANEL_COLOR)
    bp_img = bp_ax.imshow(
        np.zeros((MAP_NY, MAP_NX), dtype=np.float32),
        origin="lower",
        extent=[-MAX_RANGE_M, MAX_RANGE_M, 0.0, MAX_RANGE_M],
        cmap=BLUEPRINT_CMAP,
        vmin=0.0,
        vmax=1.0,
        interpolation="bilinear",
        zorder=1,
    )

    # Cartesian blueprint grid lines
    bp_ax.set_xticks(np.arange(-MAX_RANGE_M, MAX_RANGE_M + 0.1, 1.0))
    bp_ax.set_yticks(np.arange(0.0, MAX_RANGE_M + 0.1, 1.0))
    bp_ax.grid(True, color=GRID_COLOR, linewidth=0.7, alpha=0.7, zorder=2)

    # Polar range arcs & angle spokes overlaid lightly for instant distance reading
    theta = np.linspace(0, np.pi, 180)
    for r in np.arange(1.0, MAX_RANGE_M + 0.01, 1.0):
        bp_ax.plot(
            r * np.cos(theta),
            r * np.sin(theta),
            color=ACCENT_SOFT,
            linewidth=0.6,
            linestyle="--",
            alpha=0.35,
            zorder=2,
        )
        bp_ax.text(0.1, r + 0.07, f"{r:.0f}m", color=ACCENT_SOFT, fontsize=7.5, alpha=0.8)

    # Laptop marker at origin (0, 0)
    bp_ax.plot(0, 0, marker="^", markersize=10, color=ACCENT_CYAN, zorder=6)
    bp_ax.text(0, 0.18, "LAPTOP", color=ACCENT_SOFT, fontsize=7.5, ha="center", va="bottom")

    # Live echo dot scatter overlay
    echo_scatter = bp_ax.scatter(
        [], [], s=[], c=ACCENT_CYAN, edgecolors="white", linewidths=0.6, alpha=0.9, zorder=5
    )

    bp_ax.set_xlim(-MAX_RANGE_M, MAX_RANGE_M)
    bp_ax.set_ylim(-0.15, MAX_RANGE_M)
    bp_ax.set_aspect("equal")
    bp_ax.set_xlabel("Left  ←  Distance (m)  →  Right", color=ACCENT_SOFT, fontsize=9)
    bp_ax.set_ylabel("Forward distance (m)", color=ACCENT_SOFT, fontsize=9)
    bp_ax.tick_params(colors=ACCENT_SOFT, labelsize=8)
    for spine in bp_ax.spines.values():
        spine.set_edgecolor(GRID_COLOR)

    bp_title = bp_ax.set_title("2D Acoustic Blueprint  [initializing...]", color=TEXT_COLOR, fontsize=11, pad=10)
    status_text = bp_ax.text(
        0.02,
        0.96,
        "Listening...",
        transform=bp_ax.transAxes,
        color=TEXT_COLOR,
        fontsize=9,
        va="top",
        ha="left",
        zorder=7,
    )
    motion_text = bp_ax.text(
        0.98,
        0.96,
        "",
        transform=bp_ax.transAxes,
        color=ACCENT_ALERT,
        fontsize=10,
        weight="bold",
        va="top",
        ha="right",
        zorder=7,
    )

    # --- Right panel: Live Echogram / Waterfall ---
    wf_ax.set_facecolor(PANEL_COLOR)
    history_sec = WATERFALL_HISTORY * CYCLE_INTERVAL_SEC
    wf_img = wf_ax.imshow(
        np.zeros((WATERFALL_BINS, WATERFALL_HISTORY), dtype=np.float32),
        origin="lower",
        aspect="auto",
        cmap=BLUEPRINT_CMAP,
        vmin=0.0,
        vmax=0.85,
        extent=[-history_sec, 0.0, 0.0, MAX_RANGE_M],
        interpolation="bilinear",
    )
    wf_ax.set_title(
        f"Live Echogram  ({F_START/1000:.1f}–{F_END/1000:.1f} kHz · {SIGNAL_MODE})",
        color=TEXT_COLOR,
        fontsize=11,
        pad=10,
    )
    wf_ax.set_xlabel("Time (seconds ago)", color=ACCENT_SOFT, fontsize=9)
    wf_ax.set_ylabel("Distance (m)", color=ACCENT_SOFT, fontsize=9)
    wf_ax.tick_params(colors=ACCENT_SOFT, labelsize=8)
    for spine in wf_ax.spines.values():
        spine.set_edgecolor(GRID_COLOR)
    wf_ax.grid(axis="y", color=GRID_COLOR, linewidth=0.5, alpha=0.5)

    def update(_frame):
        echoes, is_stereo, motion_recent, diff_score, blueprint, waterfall, ping_count = (
            state.snapshot()
        )

        bp_img.set_data(blueprint)
        wf_img.set_data(waterfall)

        if echoes and is_stereo:
            xs = [d * np.sin(np.radians(a)) for d, a, _ in echoes]
            ys = [d * np.cos(np.radians(a)) for d, a, _ in echoes]
            sizes = [float(np.clip(45 + 220 * np.sqrt(s), 35, 220)) for _, _, s in echoes]
            echo_scatter.set_offsets(np.column_stack([xs, ys]))
            echo_scatter.set_sizes(sizes)
        else:
            echo_scatter.set_offsets(np.empty((0, 2)))

        mode_tag = "STEREO 2D DOA" if is_stereo else "MONO RANGE"
        bp_title.set_text(f"2D Acoustic Blueprint  [{mode_tag}]")

        if echoes:
            nearest_cm = echoes[0][0] * 100.0
            status_text.set_text(
                f"Nearest: {nearest_cm:.0f} cm  |  Echoes: {len(echoes)}  |  Δ={diff_score:.2f}"
            )
        else:
            status_text.set_text(f"No echo above gate  |  pings={ping_count}")

        motion_text.set_text("MOTION DETECTED" if motion_recent else "")
        return bp_img, wf_img, echo_scatter, bp_title, status_text, motion_text

    anim = animation.FuncAnimation(
        fig,
        update,
        interval=max(120, int(CYCLE_INTERVAL_SEC * 1000)),
        blit=False,
        cache_frame_data=False,
    )
    return fig, anim


if __name__ == "__main__":
    state = SharedSensorState()
    stop_event = threading.Event()

    sensing_thread = threading.Thread(target=sensing_loop, args=(state, stop_event), daemon=True)
    sensing_thread.start()

    fig, anim = build_visualization(state)

    try:
        plt.tight_layout()
        plt.show()
    except KeyboardInterrupt:
        pass
    finally:
        print("Stopping sensing loop...")
        stop_event.set()
        sensing_thread.join(timeout=2.0)
