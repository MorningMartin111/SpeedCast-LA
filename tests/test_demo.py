"""CPU demo checks for missing labels, forecast times and saved case alignment."""

import csv
from datetime import datetime, timedelta
import json
from pathlib import Path
import tempfile
import unittest

from traffic.demo import load_archive_demo, run_fixture_demo


REPORT = Path(__file__).resolve().parents[1] / "reports" / "final"
CASE_KEYS = ("sensor_id", "origin_idx", "target_idx", "horizon_step")


def archive_rows():
    case = json.loads((REPORT / "case.json").read_text(encoding="utf-8"))
    with (REPORT / "curve.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    return case, rows


def case_matches(row, case):
    return all(row[key] == str(case[key]) for key in CASE_KEYS)


def write_archive(directory, case, rows):
    (directory / "case.json").write_text(json.dumps(case), encoding="utf-8")
    with (directory / "curve.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


class DemoTests(unittest.TestCase):
    def test_fixture_uses_observed_mask_and_future_target_time(self):
        result = run_fixture_demo()
        self.assertEqual(result["sensor_ids"], ["S02", "S01", "S03"])
        self.assertEqual(result["origin_counts"], {"train": 61, "val": 1, "test": 13})
        self.assertEqual((result["origin_idx"], result["target_idx"], result["horizon_step"]), (96, 99, 3))
        origin, target = (datetime.fromisoformat(result[key]) for key in ("origin_time", "target_time"))
        self.assertEqual(origin, datetime(2012, 3, 5, 8, 0))
        self.assertEqual(target - origin, timedelta(minutes=15))
        self.assertEqual(result["input_mph"], [64, 60, 50])
        self.assertEqual(result["prediction_mph"], [64, 60, 50])
        self.assertEqual(result["observed_mph"], [64.75, None, 20])
        self.assertEqual(result["observed_mask"], [True, False, True])
        self.assertEqual(result["n"], 2)
        self.assertEqual(result["mae_mph"], 15.375)
        self.assertEqual(result["all12"]["n"], 463)
        self.assertAlmostEqual(result["all12"]["mae_mph"], 7.156587, places=6)

    def test_archive_history_uses_observations_available_at_origin(self):
        case, rows = archive_rows()
        matches = [row for row in rows if case_matches(row, case)]
        self.assertEqual(len(matches), 1)
        saved_case = matches[0]
        result = load_archive_demo()
        for key in CASE_KEYS:
            self.assertEqual(str(result[key]), str(case[key]))
        self.assertEqual(result["model"], "staeformer")
        origin, target = (datetime.fromisoformat(case[key]) for key in ("origin_time", "target_time"))
        self.assertEqual(origin, datetime(2012, 6, 4, 7, 0))
        self.assertEqual(target - origin, timedelta(minutes=30))
        expected_times = [origin - timedelta(minutes=5 * step) for step in range(11, -1, -1)]
        self.assertEqual([datetime.fromisoformat(value) for value in result["history_times"]], expected_times)
        observed_by_time = {datetime.fromisoformat(row["target_time"]): float(row["observed_mph"])
                            for row in rows if row["observed_mph"]}
        self.assertEqual(result["history_mph"], [observed_by_time[time] for time in expected_times])
        self.assertEqual(result["origin_observed_mph"], 66.0)
        self.assertEqual(result["target_observed_mph"], float(saved_case["observed_mph"]))
        self.assertEqual(result["target_observed_mph"], 24.625)
        self.assertEqual(result["archived_prediction_mph"], float(saved_case["staeformer_mph"]))
        self.assertAlmostEqual(result["archived_prediction_mph"], 64.547, places=3)

        # Change future observations in a disposable copy; the 12 inputs must stay identical.
        changed_rows = [{**row, "observed_mph": "1.0"} if datetime.fromisoformat(row["target_time"]) > origin
                        else dict(row) for row in rows]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            write_archive(path, case, changed_rows)
            changed = load_archive_demo(path)
        self.assertEqual(changed["history_times"], result["history_times"])
        self.assertEqual(changed["history_mph"], result["history_mph"])
        self.assertEqual(changed["target_observed_mph"], 1.0)
        self.assertEqual(changed["archived_prediction_mph"], result["archived_prediction_mph"])

    def test_archive_requires_one_row_matching_the_complete_case_key(self):
        case, rows = archive_rows()
        for change in ("wrong_origin", "duplicate_case"):
            with self.subTest(change=change), tempfile.TemporaryDirectory() as directory:
                changed = [dict(row) for row in rows]
                matches = [row for row in changed if case_matches(row, case)]
                self.assertEqual(len(matches), 1)
                if change == "wrong_origin":
                    matches[0]["origin_idx"] = str(int(case["origin_idx"]) + 1)
                else:
                    changed.append(dict(matches[0]))
                path = Path(directory)
                write_archive(path, case, changed)
                with self.assertRaises(ValueError):
                    load_archive_demo(path)


if __name__ == "__main__":
    unittest.main()
