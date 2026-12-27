"""Scalar trace regressions for the existing DFT stopping contract."""

import unittest
from types import SimpleNamespace
from unittest import mock

import meep as mp
import numpy as np


class TraceSimulation:
    def __init__(self, norms):
        norms = iter(norms)
        self.fields = SimpleNamespace(
            t=0,
            dt=1,
            dft_maxfreq=lambda: 1,
            max_decimation=lambda: 1,
            dft_norm=lambda: next(norms),
        )

    def round_time(self):
        return self.fields.t

    def meep_time(self):
        return self.fields.t


class TestDftDecay(unittest.TestCase):
    def decisions(self, norms, **kwargs):
        sim = TraceSimulation(norms)
        stop = mp.stop_when_dft_decayed(**kwargs)
        self.assertFalse(stop(sim))
        result = []
        for _ in norms:
            sim.fields.t += 2
            result.append(bool(stop(sim)))
        return result

    def test_rounding_like_floor_does_not_raise_tolerance(self):
        norms = [1.0] + [1.0 + 1e-9 * (-1) ** k for k in range(512)]
        self.assertFalse(any(self.decisions(norms)))

    def test_one_crossing_is_sufficient(self):
        norms = [1.0, 1.0 + 1e-9, 1.0 + 1e-9, 1.0 - 1e-9]
        self.assertEqual(self.decisions(norms), [False, False, True, False])

    def test_oscillating_decay(self):
        norms = [1.0] + [
            1.0 + 1e-4 * np.exp(-k / 20) * (-1) ** k for k in range(400)
        ]
        decisions = self.decisions(norms)
        expected = [False] + [
            abs(norms[k] - norms[k - 1]) <= 1e-11
            for k in range(1, len(norms))
        ]
        self.assertEqual(decisions, expected)
        self.assertTrue(any(decisions))

    def test_slow_decay_near_single_precision_epsilon(self):
        # The oscillation has a strictly decreasing envelope, but appears
        # stationary in short windows. No rounding noise is added.
        norms = [1.0] + [
            1.0 + 1e-6 * np.exp(-k / 1e6) * (1 + 0.01 * (-1) ** k)
            for k in range(512)
        ]
        self.assertFalse(any(self.decisions(norms)))

    def test_precision_does_not_change_decisions(self):
        norms = [1.0, 1.0 + 1e-8, 1.0 - 1e-9, 1.0 - 1e-9]
        with mock.patch.object(mp, "is_single_precision", return_value=False):
            double = self.decisions(norms)
        with mock.patch.object(mp, "is_single_precision", return_value=True):
            single = self.decisions(norms)
        self.assertEqual(single, double)
        self.assertEqual(double, [False, False, False, True])

    def test_minimum_and_maximum_run_times(self):
        self.assertEqual(
            self.decisions([1.0] * 4, minimum_run_time=6),
            [False, False, True, True],
        )
        self.assertEqual(
            self.decisions([1.0, 2.0, 3.0], maximum_run_time=4),
            [False, False, True],
        )


if __name__ == "__main__":
    unittest.main()
