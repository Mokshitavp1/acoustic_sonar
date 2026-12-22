import os
import sys
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(__file__))
sys.path.insert(0, os.path.join(ROOT, "phase1_chirp_hardware"))
sys.path.insert(0, os.path.dirname(__file__))

from chirp_generator import generate_chirp  # noqa: E402
from continuous_loop import (  # noqa: E402
    compute_correlation_profile,
    select_echo_peak,
    select_echo_peaks,
)


class CorrelationAlignmentTests(unittest.TestCase):
    sample_rate = 48000
    f_start = 12000.0
    f_end = 16000.0
    chirp = generate_chirp(f_start, f_end, 0.060, sample_rate, mode="log_chirp", gain=0.35)

    def _recording(
        self,
        direct_start,
        echo_distance_m=None,
        far_echo_m=None,
        pulse=None,
        low_freq_hum=False,
    ):
        sig = pulse if pulse is not None else self.chirp
        rng = np.random.default_rng(42)
        recording = rng.normal(0, 0.001, int(0.3 * self.sample_rate))
        if low_freq_hum:
            t = np.arange(recording.size) / self.sample_rate
            recording += 0.25 * np.sin(2 * np.pi * 400.0 * t)

        end = direct_start + sig.size
        recording[direct_start:end] += 0.3 * sig

        if echo_distance_m is not None:
            echo_delay = int(2 * echo_distance_m / 343 * self.sample_rate)
            echo_start = direct_start + echo_delay
            recording[echo_start : echo_start + sig.size] += 0.08 * sig

        if far_echo_m is not None:
            echo_delay = int(2 * far_echo_m / 343 * self.sample_rate)
            echo_start = direct_start + echo_delay
            recording[echo_start : echo_start + sig.size] += 0.18 * sig

        return recording

    def _estimate(self, recording, pulse=None):
        sig = pulse if pulse is not None else self.chirp
        lag_times, profile, t0, floor, direct_peak = compute_correlation_profile(
            sig,
            recording,
            self.sample_rate,
            f_start=self.f_start,
            f_end=self.f_end,
        )
        peak_index = select_echo_peak(profile, floor, direct_peak, self.sample_rate)
        return lag_times, profile, t0, floor, direct_peak, peak_index

    def test_reference_tracks_direct_peak_instead_of_chirp_onset(self):
        for direct_start in (int(0.10 * self.sample_rate), int(0.16 * self.sample_rate)):
            with self.subTest(direct_start=direct_start):
                _, _, t0, _, _, _ = self._estimate(self._recording(direct_start))
                self.assertAlmostEqual(
                    t0, direct_start / self.sample_rate, delta=0.0004
                )

    def test_no_echo_is_not_reported_as_a_target(self):
        _, _, _, _, _, peak_index = self._estimate(self._recording(int(0.12 * self.sample_rate)))
        self.assertIsNone(peak_index)

    def test_echo_delay_is_relative_to_direct_path(self):
        lag_times, _, _, _, _, peak_index = self._estimate(
            self._recording(int(0.12 * self.sample_rate), echo_distance_m=0.6)
        )
        self.assertIsNotNone(peak_index)
        distance_m = lag_times[peak_index] * 343 / 2
        self.assertAlmostEqual(distance_m, 0.6, delta=0.03)

    def test_near_plate_wins_over_stronger_far_reflection(self):
        lag_times, _, _, _, _, peak_index = self._estimate(
            self._recording(
                int(0.12 * self.sample_rate),
                echo_distance_m=0.6,
                far_echo_m=1.8,
            )
        )
        self.assertIsNotNone(peak_index)
        distance_m = lag_times[peak_index] * 343 / 2
        self.assertAlmostEqual(distance_m, 0.6, delta=0.03)

    def test_select_echo_peaks_detects_multiple_surfaces(self):
        lag_times, profile, _, floor, direct_peak, _ = self._estimate(
            self._recording(
                int(0.12 * self.sample_rate),
                echo_distance_m=0.6,
                far_echo_m=1.8,
            )
        )
        peaks = select_echo_peaks(profile, floor, direct_peak, self.sample_rate)
        distances = [lag_times[idx] * 343 / 2 for idx, _ in peaks]
        self.assertGreaterEqual(len(distances), 2)
        self.assertAlmostEqual(distances[0], 0.6, delta=0.04)
        self.assertAlmostEqual(distances[1], 1.8, delta=0.04)

    def test_bandpass_rejects_low_frequency_room_hum(self):
        lag_times, _, _, _, _, peak_index = self._estimate(
            self._recording(
                int(0.12 * self.sample_rate),
                echo_distance_m=0.9,
                low_freq_hum=True,
            )
        )
        self.assertIsNotNone(peak_index)
        distance_m = lag_times[peak_index] * 343 / 2
        self.assertAlmostEqual(distance_m, 0.9, delta=0.03)

    def test_noise_woosh_mode_detects_echo(self):
        woosh = generate_chirp(
            self.f_start, self.f_end, 0.060, self.sample_rate, mode="noise_woosh", gain=0.35
        )
        lag_times, _, _, _, _, peak_index = self._estimate(
            self._recording(int(0.12 * self.sample_rate), echo_distance_m=1.1, pulse=woosh),
            pulse=woosh,
        )
        self.assertIsNotNone(peak_index)
        distance_m = lag_times[peak_index] * 343 / 2
        self.assertAlmostEqual(distance_m, 1.1, delta=0.03)


if __name__ == "__main__":
    unittest.main()
