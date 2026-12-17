"""Hand checks for the retrospective interval analysis."""

import unittest
from types import SimpleNamespace

import numpy as np

from reports.final.no_jam import check_scores, interval_masks, score_intervals
from traffic.viz.scenarios import transition_masks


def example():
    speed = np.full((15, 8), 80.0, dtype=np.float32)
    observed = np.ones_like(speed, dtype=bool)
    speed[2, 1] = 49.0  # A brief jam between two free endpoints.
    speed[2, 2] = 50.0  # Slowing is allowed only by the broader definition.
    observed[2, 3] = False
    speed[1, 4] = 40.0  # The origin is part of the interval.
    speed[5, 5] = 49.0  # A later jam must not affect earlier leads.
    observed[4, 6] = False
    refs = np.full(8, 100.0)
    refs[7] = np.nan
    return SimpleNamespace(speed_mph=speed, observed=observed, ref_speed_mph=refs,
                           origins={"test": np.array([1, 2])})


class NoJamTests(unittest.TestCase):
    def test_boundaries_midpoint_and_missing_data(self):
        bundle = example()
        masks = interval_masks(bundle)
        old = transition_masks(bundle, bundle.origins["test"], 3)["free_to_free"]
        np.testing.assert_array_equal(old[0], [1, 1, 1, 1, 0, 1, 0, 0])
        np.testing.assert_array_equal(masks["sustained_free_flow"][0, 2], [1, 0, 0, 0, 0, 1, 0, 0])
        np.testing.assert_array_equal(masks["no_congestion"][0, 2], [1, 0, 1, 0, 0, 1, 0, 0])
        self.assertFalse(masks["no_congestion"][0, 3, 5])
        self.assertTrue(masks["sustained_free_flow"][1, 2, 4])

    def test_prefixes_match_explicit_intervals(self):
        bundle = example()
        masks = interval_masks(bundle)
        for i, o in enumerate(bundle.origins["test"]):
            for h in range(1, 13):
                for name, threshold in (("sustained_free_flow", .8), ("no_congestion", .5)):
                    window = slice(o, o + h + 1)
                    ratio = bundle.speed_mph[window] / bundle.ref_speed_mph
                    expected = (bundle.observed[window] & (ratio >= threshold)).all(axis=0)
                    np.testing.assert_array_equal(masks[name][i, h - 1], expected)

    def test_empty_horizon_and_pooled_signed_errors(self):
        truth = np.full((1, 12, 2), 80.0)
        pred = truth.copy()
        pred[0, 0] = [83.0, 76.0]
        pred[0, 1, 0] = 92.0
        mask = np.zeros_like(truth, dtype=bool)
        mask[0, 0] = True
        mask[0, 1, 0] = True
        rows = list(score_intervals(truth, pred, np.ones_like(mask), {"no_congestion": mask}))
        self.assertEqual([r["horizon_step"] for r in rows], [3, 6, 12, "all12"])
        self.assertEqual(rows[0]["n"], 0)
        self.assertIsNone(rows[0]["mae_mph"])
        pooled = rows[-1]
        self.assertEqual((pooled["n"], pooled["n_all_valid"]), (3, 24))
        self.assertAlmostEqual(pooled["mae_mph"], 19 / 3)
        self.assertAlmostEqual(pooled["bias_mph"], 11 / 3)
        self.assertAlmostEqual(pooled["rmse_mph"], np.sqrt(169 / 3))

    def test_frozen_score_mismatch(self):
        row = dict(n=10, mae_mph=1.0, rmse_mph=2.0, bias_mph=-0.3)
        check_scores(row, row)
        for field in row:
            with self.assertRaises(ValueError):
                check_scores(row, {**row, field: row[field] + 1})


if __name__ == "__main__":
    unittest.main()
