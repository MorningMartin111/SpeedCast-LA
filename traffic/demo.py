"""Run a temporary CPU fixture and inspect one archived METR-LA forecast."""

from __future__ import annotations

import argparse
import csv
import json
import math
from datetime import datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from traffic.data.bundle import HISTORY
from traffic.data.check import check_fixture
from traffic.data.dataset import load_bundle
from traffic.data.fixture import generate_fixture
from traffic.eval.io import read_predictions
from traffic.eval.run import score_run
from traffic.models.persistence import export_persistence


def run_fixture_demo() -> dict:
    """Export and score the synthetic fixture, then remove all generated files."""
    with TemporaryDirectory(prefix="speedcast-demo-") as temporary:
        root = Path(temporary)
        data = root / "fixture"
        run = root / "persistence"
        generate_fixture(data)
        bundle = load_bundle(data)
        reference = check_fixture(bundle)
        prediction_path = export_persistence(data, run, "test")
        metrics_path = score_run(data, run, "test")
        predictions = read_predictions(run, "test", bundle)
        with np.load(prediction_path, allow_pickle=False) as archive:
            origins = archive["origin_idx"]
        matches = np.flatnonzero(origins == reference["origin_idx"])
        if matches.size != 1:
            raise ValueError("The fixture forecast must contain origin 96 exactly once")
        sample = int(matches[0])
        origin = int(origins[sample])
        horizon = 3
        target = origin + horizon
        prediction = predictions[sample, horizon - 1]
        observed = bundle.observed[target]
        truth = bundle.speed_mph[target]
        errors = np.subtract(prediction[observed], truth[observed], dtype=np.float64)
        mae = float(np.abs(errors).mean())
        if errors.size != reference["n"] or not math.isclose(mae, reference["mae_mph"], abs_tol=1e-12):
            raise ValueError("The exported fixture forecast differs from the shared hand check")
        with metrics_path.open(encoding="utf-8", newline="") as handle:
            pooled = [row for row in csv.DictReader(handle) if row["horizon_step"] == "all12"]
        if len(pooled) != 1:
            raise ValueError("The fixture metrics must contain one all12 row")
        return {
            "sensor_ids": list(bundle.sensor_ids),
            "origin_counts": {split: len(values) for split, values in bundle.origins.items()},
            "origin_idx": origin,
            "origin_time": bundle.timestamps[origin],
            "target_idx": target,
            "target_time": bundle.timestamps[target],
            "horizon_step": horizon,
            "input_mph": bundle.filled_mph[origin].tolist(),
            "prediction_mph": prediction.tolist(),
            "observed_mph": [float(value) if valid else None for value, valid in zip(truth, observed)],
            "observed_mask": observed.tolist(),
            "n": int(errors.size),
            "mae_mph": mae,
            "all12": {"n": int(pooled[0]["n"]), "mae_mph": float(pooled[0]["mae_mph"])},
        }


def _unique(rows: list[dict], description: str) -> dict:
    if len(rows) != 1:
        raise ValueError(f"Expected exactly one {description}; found {len(rows)}")
    return rows[0]


def _observed(row: dict) -> float | None:
    value = row["observed_mph"]
    if value == "":
        return None
    speed = float(value)
    if not math.isfinite(speed):
        raise ValueError("Archived observations must be finite or empty")
    return speed


def load_archive_demo(report_dir: str | Path | None = None) -> dict:
    """Read the fixed case and its observed history; never run a neural model."""
    directory = Path(report_dir) if report_dir is not None else Path(__file__).resolve().parents[1] / "reports" / "final"
    case = json.loads((directory / "case.json").read_text(encoding="utf-8"))
    with (directory / "curve.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    sensor = str(case["sensor_id"])
    origin = int(case["origin_idx"])
    target = int(case["target_idx"])
    horizon = int(case["horizon_step"])
    origin_time = datetime.fromisoformat(case["origin_time"])
    target_time = datetime.fromisoformat(case["target_time"])
    interval = timedelta(minutes=5)
    if horizon <= 0 or target - origin != horizon or target_time - origin_time != horizon * interval:
        raise ValueError("Archived case indices and forecast times disagree")
    station_rows = [row for row in rows if row["sensor_id"] == sensor and int(row["horizon_step"]) == horizon]
    forecast = _unique([
        row for row in station_rows
        if int(row["origin_idx"]) == origin and int(row["target_idx"]) == target
    ], "archived case forecast")
    if forecast["origin_time"] != case["origin_time"] or forecast["target_time"] != case["target_time"]:
        raise ValueError("Archived forecast timestamps disagree with case.json")
    history_times = []
    history_mph = []
    for offset in range(1 - HISTORY, 1):
        timestamp = (origin_time + offset * interval).isoformat(sep=" ")
        # observed_mph is an observation at target_time, not at the row's origin_time.
        observation = _unique([
            row for row in station_rows if row["target_time"] == timestamp
        ], f"archived observation at {timestamp}")
        if int(observation["target_idx"]) != origin + offset:
            raise ValueError("Archived observation index disagrees with its time")
        observation_origin = datetime.fromisoformat(observation["origin_time"])
        if (int(observation["target_idx"]) - int(observation["origin_idx"]) != horizon
                or datetime.fromisoformat(timestamp) - observation_origin != horizon * interval):
            raise ValueError("Archived history row has inconsistent forecast axes")
        history_times.append(timestamp)
        history_mph.append(_observed(observation))
    prediction = float(forecast["staeformer_mph"])
    if not math.isfinite(prediction):
        raise ValueError("The archived STAEformer prediction must be finite")
    return {
        "sensor_id": sensor,
        "origin_idx": origin,
        "origin_time": case["origin_time"],
        "target_idx": target,
        "target_time": case["target_time"],
        "horizon_step": horizon,
        "history_times": history_times,
        "history_mph": history_mph,
        "origin_observed_mph": history_mph[-1],
        "target_observed_mph": _observed(forecast),
        "archived_prediction_mph": prediction,
        "model": "staeformer",
    }


def _speed(value: float | None) -> str:
    return "missing" if value is None else f"{value:.3f}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    try:
        fixture = run_fixture_demo()
        archived = load_archive_demo()
    except (KeyError, OSError, ValueError) as exc:
        parser.exit(2, f"Demo failed: {exc}\n")

    print("Synthetic CPU fixture generated, exported and scored in a temporary directory.")
    counts = fixture["origin_counts"]
    print(f"Origins (train/val/test) {counts['train']}/{counts['val']}/{counts['test']}")
    print(f"Origin {fixture['origin_idx']} at {fixture['origin_time']} to target {fixture['target_time']} (step {fixture['horizon_step']})")
    print("Sensor  Filled input at origin  Persistence forecast  Observed target (mph)")
    for sensor, current, prediction, truth in zip(
            fixture["sensor_ids"], fixture["input_mph"], fixture["prediction_mph"], fixture["observed_mph"]):
        print(f"{sensor:6}  {_speed(current):>22}  {_speed(prediction):>20}  {_speed(truth):>21}")
    print(f"Single forecast has {fixture['n']} observed targets and MAE {fixture['mae_mph']:.6f} mph (missing targets excluded).")
    print(f"Full fixture all12 has {fixture['all12']['n']} observed targets and MAE {fixture['all12']['mae_mph']:.6f} mph.")
    print("Temporary fixture files have been removed.")
    print()
    print("Archived METR-LA case for one station from the 207-sensor experiment.")
    print(f"Observed input history for station {archived['sensor_id']} (local time, mph)")
    for timestamp, speed in zip(archived["history_times"], archived["history_mph"]):
        print(f"  {timestamp}  {_speed(speed)}")
    print(f"Forecast issued at {archived['origin_time']} to target {archived['target_time']} ({archived['horizon_step'] * 5}-minute lead).")
    print(f"Observed at origin {_speed(archived['origin_observed_mph'])} mph, observed at target {_speed(archived['target_observed_mph'])} mph.")
    print(f"Archived STAEformer forecast {_speed(archived['archived_prediction_mph'])} mph.")


if __name__ == "__main__":
    main()
