"""Published score validation and optional figure checks without formal inputs."""

import csv
from decimal import Decimal
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from reports.final.condition_data import CONDITIONS, MODELS, STEPS, load_condition_data


REPORT = Path(__file__).resolve().parents[1] / "reports" / "final"


def read(name):
    with (REPORT / name).open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def write(path, rows):
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


class ConditionDataTests(unittest.TestCase):
    def test_plot_selection_and_unrounded_ablation_direction(self):
        data = load_condition_data()
        source = read("no_jam_metrics.csv") + read("scenario_results.csv")
        for condition in CONDITIONS:
            differences = []
            for step in STEPS:
                values = {row["model"]: row for row in source
                          if row["scenario"] == condition and row["horizon_step"] == step}
                self.assertEqual(set(values), set(MODELS))
                self.assertEqual(len({int(row["n"]) for row in values.values()}), 1)
                for model, row in values.items():
                    score = data.score(condition, model, step)
                    self.assertEqual((score.n, score.mae, score.rmse),
                                     (int(row["n"]), float(row["mae_mph"]), float(row["rmse_mph"])))
                differences.append(float(Decimal(values["stgcn_temporal"]["mae_mph"])
                                         - Decimal(values["stgcn"]["mae_mph"])))
            for actual, expected in zip(data.ablation(condition), differences):
                self.assertAlmostEqual(actual, expected, places=13)
        self.assertLess(data.ablation("sustained_free_flow")[0], 0)
        self.assertTrue(all(value > 0 for value in data.ablation("free_to_congested")))

    def test_missing_duplicate_and_inconsistent_counts_rejected(self):
        for corruption in ("missing", "duplicate", "count", "seed", "invalid_metric"):
            with self.subTest(corruption=corruption), TemporaryDirectory() as directory:
                path = Path(directory)
                intervals = read("no_jam_metrics.csv")
                if corruption == "missing":
                    intervals.pop()
                elif corruption == "duplicate":
                    intervals[-1] = dict(intervals[0])
                elif corruption == "count":
                    intervals[0]["n"] = str(int(intervals[0]["n"]) - 1)
                elif corruption == "seed":
                    intervals[0]["seed"] = "42"
                else:
                    intervals[0]["mae_mph"] = "nan"
                write(path / "no_jam_metrics.csv", intervals)
                write(path / "scenario_results.csv", read("scenario_results.csv"))
                with self.assertRaises(ValueError):
                    load_condition_data(path)

    @unittest.skipUnless(find_spec("matplotlib"), "Matplotlib is optional in the data-only CI environment")
    def test_figure_axes_values_and_exports(self):
        from reports.final.render_figures import (
            build_spatial_ablation_by_condition, build_traffic_condition_comparison,
            render_condition_figures,
        )
        data = load_condition_data()
        comparison = build_traffic_condition_comparison(data)
        self.assertEqual(len(comparison.axes), 6)
        for index, axis in enumerate(comparison.axes):
            condition = CONDITIONS[index % 3]
            metric = "mae" if index < 3 else "rmse"
            self.assertEqual(axis.get_xlim()[0], 0)
            self.assertEqual([bar.get_width() for bar in axis.patches],
                             [getattr(data.score(condition, model), metric) for model in MODELS])
        self.assertIn("Time-only STGCN", [label.get_text() for label in comparison.axes[0].get_yticklabels()])
        ablation = build_spatial_ablation_by_condition(data)
        for axis, conditions in zip(ablation.axes, (CONDITIONS[:2], CONDITIONS[2:])):
            lines = [line for line in axis.lines if line.get_label() != "_zero"]
            self.assertEqual(len(lines), len(conditions))
            for line, condition in zip(lines, conditions):
                self.assertEqual(list(line.get_xdata()), [15, 30, 60])
                self.assertEqual(list(line.get_ydata()), data.ablation(condition))
        with TemporaryDirectory() as directory:
            files = render_condition_figures(directory, dpi=72, formats=("png", "pdf"), data=data)
            self.assertEqual(len(files), 4)
            for path in files:
                prefix = path.read_bytes()[:8]
                self.assertTrue(prefix.startswith(b"\x89PNG") if path.suffix == ".png" else prefix.startswith(b"%PDF"))


if __name__ == "__main__":
    unittest.main()
