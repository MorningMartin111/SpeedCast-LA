"""Verify fixture congestion boundaries, scenario masks, and figure inputs."""

import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np

from traffic.data.dataset import load_bundle
from traffic.data.fixture import generate_fixture
from traffic.viz.figures import TRAFFIC_STYLES, curve_rows, map_rows
from traffic.viz.report import fixture_forecasts, fixture_scores
from traffic.viz.scenarios import Case, TrafficState, classify, select_case, transition_masks


class CongestionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        directory = tempfile.TemporaryDirectory()
        cls.addClassCleanup(directory.cleanup)
        cls.root = Path(directory.name)
        generate_fixture(cls.root / "data")
        cls.bundle = load_bundle(cls.root / "data")

    def test_boundaries_and_unknown(self):
        speed = np.array([40, 39.99, 25, 24.99, 50, 20, 50])
        references = np.array([50, 50, 50, 50, 50, np.nan, 0])
        observed = np.array([True, True, True, True, False, True, True])
        np.testing.assert_array_equal(classify(speed, references, observed), [
            TrafficState.FREE_FLOW, TrafficState.SLOWING, TrafficState.SLOWING, TrafficState.CONGESTED,
            TrafficState.UNKNOWN, TrafficState.UNKNOWN, TrafficState.UNKNOWN,
        ])

    def test_fixture_hand_check_and_map_alignment(self):
        bundle = self.bundle
        origins = bundle.origins["test"]
        index = int(np.flatnonzero(origins == 96)[0])
        forecasts = fixture_forecasts(bundle, self.root, "test", 42)
        masks = transition_masks(bundle, origins, 3)
        np.testing.assert_array_equal(masks["free_to_congested"][index], [False, False, True])
        truth = bundle.speed_mph[99:100]
        for forecast, expected in zip(forecasts, (30, 0)):
            score = fixture_scores(truth, forecast.mph[index:index + 1, 2], masks["free_to_congested"][index:index + 1])
            self.assertEqual(score, dict(n=1, mae_mph=expected, rmse_mph=expected, bias_mph=expected))
        empty = fixture_scores(truth, truth, np.zeros_like(truth, dtype=bool))
        self.assertEqual(empty, dict(n=0, mae_mph=None, rmse_mph=None, bias_mph=None))

        case = Case(sensor=1, sample=index, horizon=3, validation_transitions=0, has_transition=False,
                    skipped_station_ids=())
        predictions = {forecast.model: forecast.mph for forecast in forecasts}
        curve = curve_rows(bundle, origins, case, predictions)
        row = next(row for row in curve if row["origin_idx"] == 96)
        self.assertEqual((row["origin_time"][-8:], row["target_time"][-8:]), ("08:00:00", "08:15:00"))
        self.assertIsNone(row["observed_mph"])
        coordinates = bundle.coordinates.copy()
        coordinates[0] = np.nan
        points = map_rows(replace(bundle, coordinates=coordinates), origins, case, predictions)
        for i in range(0, len(points), 3):
            panel = points[i:i + 3]
            self.assertEqual([point["sensor_id"] for point in panel], bundle.sensor_ids)
            self.assertIsNone(panel[0]["latitude"])
            self.assertEqual(panel[1]["traffic_state"], "unknown")
            self.assertEqual((panel[1]["latitude"], panel[1]["longitude"]), tuple(bundle.coordinates[1]))
        self.assertEqual(TRAFFIC_STYLES[TrafficState.UNKNOWN][1], "#a0a7af")

    def test_validation_ranking_and_case_fallbacks(self):
        bundle = self.bundle
        origins = bundle.origins["test"]
        case = select_case(bundle, "test")
        self.assertEqual((bundle.sensor_ids[case.sensor], origins[case.sample], case.horizon), ("S03", 95, 6))
        self.assertEqual(case.validation_transitions, 1)
        self.assertTrue(case.has_transition)

        speed = bundle.speed_mph.copy()
        speed[origins + 6, case.sensor] = 50
        fallback = select_case(replace(bundle, speed_mph=speed), "test")
        self.assertEqual((fallback.sensor, origins[fallback.sample]), (case.sensor, 95))
        self.assertFalse(fallback.has_transition)

        observed = bundle.observed.copy()
        observed[origins, case.sensor] = False
        alternative = select_case(replace(bundle, observed=observed), "test")
        self.assertEqual(bundle.sensor_ids[alternative.sensor], "S01")
        self.assertEqual(alternative.skipped_station_ids, ("S03",))
