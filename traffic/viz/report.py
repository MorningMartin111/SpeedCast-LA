"""Generate congestion metrics, a target-time curve, and a shared-time map."""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass, field
from importlib.util import find_spec
from pathlib import Path
from shutil import copyfile
from tempfile import NamedTemporaryFile, TemporaryDirectory

import numpy as np

from traffic.data.bundle import HORIZON
from traffic.data.dataset import Bundle, load_bundle
from traffic.models.staeformer.checkpoint import sha256_file

from .figures import curve_rows, map_rows, plot_curve, plot_map
from .scenarios import select_case, transition_masks

MODEL_ORDER = ("persistence", "stgcn", "dcrnn", "staeformer", "stgcn_temporal")
SCORE_HORIZONS = (3, 6, 12)


@dataclass
class Forecast:
    model: str
    seed: int | None
    mph: np.ndarray
    source: str
    directory: Path | None = None
    metadata: dict = field(default_factory=dict)


def fixture_forecasts(bundle: Bundle, runs: Path, split: str, seed: int) -> list[Forecast]:
    origins = bundle.origins[split]
    targets = origins[:, None] + np.arange(1, HORIZON + 1)
    truth = bundle.speed_mph[targets]
    persistence = np.broadcast_to(bundle.filled_mph[origins, None, :], truth.shape)
    oracle = np.where(bundle.observed[targets], truth, persistence)
    forecasts = [
        Forecast("persistence", None, persistence, "fixture: repeat filled origin speed"),
        Forecast("oracle", None, oracle, "fixture: observed targets copied for plot verification"),
    ]
    directory = runs / "staeformer" / f"seed{seed}"
    if (directory / "best.pt").is_file():
        from traffic.models.staeformer.predict import forecast_run

        _, mph = forecast_run(bundle, directory, split)
        metadata = json.loads((directory / "run.json").read_text(encoding="utf-8"))
        if metadata["seed"] != seed:
            raise ValueError("STAEformer fixture run seed disagrees with its selected directory")
        forecasts.append(Forecast("staeformer", seed, mph, "fixture: reloaded checkpoint", directory, metadata))
    return forecasts


def saved_forecasts(bundle: Bundle, runs: Path, split: str, seed: int) -> list[Forecast]:
    from traffic.eval.io import read_predictions, read_run_metadata

    directories = {
        model: runs / model / ("fixed" if model == "persistence" else f"seed{seed}") for model in MODEL_ORDER
    }
    missing = [model for model, directory in directories.items() if not (directory / f"{split}.npz").is_file()]
    if split == "test" and missing:
        raise ValueError(f"Test report requires every model and the spatial ablation. Missing: {', '.join(missing)}")
    forecasts = []
    for model, directory in directories.items():
        if model in missing:
            continue
        metadata = read_run_metadata(directory, bundle)
        expected_seed = None if model == "persistence" else seed
        if metadata["model"] != model or metadata["seed"] != expected_seed:
            raise ValueError(f"Model or seed metadata disagrees with the run path {directory}")
        if split == "test" and metadata.get("smoke_only", False):
            raise ValueError(f"Test report requires a formal run: {directory}")
        checksum = metadata.get("prediction_sha256", {}).get(split)
        mph = read_predictions(directory, split, bundle, checksum)
        forecasts.append(Forecast(model, expected_seed, mph, "shared prediction package", directory, metadata))
    if not forecasts:
        raise ValueError(f"No {split} prediction packages found under {runs}")
    return forecasts


def fixture_scores(truth: np.ndarray, prediction: np.ndarray, mask: np.ndarray) -> dict:
    """Protocol-equivalent metrics for the synthetic preview before B merges."""
    errors = np.subtract(prediction[mask], truth[mask], dtype=np.float64)
    if not errors.size:
        return dict(n=0, mae_mph=None, rmse_mph=None, bias_mph=None)
    return dict(n=errors.size, mae_mph=np.abs(errors).mean(),
                rmse_mph=np.sqrt(np.square(errors).mean()), bias_mph=errors.mean())


def scenario_rows(bundle: Bundle, split: str, forecasts: list[Forecast], score) -> list[dict]:
    origins = bundle.origins[split]
    rows = []
    for horizon in SCORE_HORIZONS:
        truth = bundle.speed_mph[origins + horizon]
        for group, mask in transition_masks(bundle, origins, horizon).items():
            for forecast in forecasts:
                scores = score(truth, forecast.mph[:, horizon - 1], mask)
                rows.append(dict(model=forecast.model, seed=forecast.seed, split=split,
                                 horizon_step=horizon, scenario=group, **scores))
    return rows


def index_rows(bundle: Bundle, split: str, forecasts: list[Forecast]) -> list[dict]:
    rows = []
    for forecast in forecasts:
        directory = forecast.directory
        prediction = None
        if directory is not None and forecast.source == "shared prediction package":
            prediction = directory / f"{split}.npz"
        rows.append({
            "model": forecast.model, "seed": forecast.seed, "split": split, "data_id": bundle.data_id,
            "protocol_version": bundle.manifest["protocol_version"], "code_commit": forecast.metadata.get("code_commit"),
            "source": forecast.source, "run": directory.as_posix() if directory is not None else None,
            "config": (directory / "config.json").as_posix() if directory and (directory / "config.json").is_file() else None,
            "checkpoint": forecast.metadata.get("checkpoint"),
            "checkpoint_sha256": forecast.metadata.get("checkpoint_sha256"),
            "prediction": prediction.as_posix() if prediction is not None else None,
            "prediction_sha256": sha256_file(prediction) if prediction is not None else None,
            "metrics": (directory / f"metrics_{split}.csv").as_posix()
            if directory and (directory / f"metrics_{split}.csv").is_file() else None,
        })
    return rows


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def generate_report(data: Path, runs: Path, split: str, output: Path, seed: int, fixture: bool) -> dict:
    bundle = load_bundle(data)
    is_fixture = bundle.manifest.get("source", {}).get("kind") == "protocol-v1-fixture"
    has_evaluator = find_spec("traffic.eval") is not None
    if fixture and not is_fixture:
        raise ValueError("--fixture requires the synthetic protocol bundle")
    if not fixture and not has_evaluator:
        raise ValueError("Use --fixture with the synthetic bundle until B's traffic.eval is available")
    score = fixture_scores
    if has_evaluator:
        from traffic.eval.metrics import masked_scores

        score = masked_scores
    forecasts = fixture_forecasts(bundle, runs, split, seed) if fixture else saved_forecasts(bundle, runs, split, seed)
    display = {
        forecast.model: forecast.mph for forecast in forecasts
        if split == "val" or forecast.model != "stgcn_temporal"
    }
    map_display = {name: mph for name, mph in display.items() if is_fixture or name != "persistence"} or display
    case = select_case(bundle, split)
    origins = bundle.origins[split]
    curve = curve_rows(bundle, origins, case, display)
    map_points = map_rows(bundle, origins, case, map_display)
    origin = int(origins[case.sample])
    target = origin + case.horizon
    missing_coordinates = int((~np.isfinite(bundle.coordinates).all(axis=1)).sum())
    details = {
        "data_id": bundle.data_id, "split": split, "fixture": is_fixture, "seed": seed,
        "sensor_id": bundle.sensor_ids[case.sensor], "date": bundle.timestamps[target][:10],
        "origin_idx": origin, "origin_time": bundle.timestamps[origin], "target_idx": target,
        "target_time": bundle.timestamps[target], "horizon_step": case.horizon,
        "validation_transitions": case.validation_transitions, "skipped_station_ids": case.skipped_station_ids,
        "selection_reason": "first observed free-to-congested case" if case.has_transition else
        "first observed endpoints on a day without the selected transition",
        "curve_origins": len(curve), "missing_coordinate_stations": missing_coordinates,
        "run_index": "run_index.csv",
    }
    train_end = bundle.manifest["split_boundaries"]["train_end"]
    training_max = float(bundle.speed_mph[:train_end][bundle.observed[:train_end]].max())
    ranges = [
        dict(model=forecast.model, seed=forecast.seed, split=split, n=forecast.mph.size,
             nonpositive_n=int((forecast.mph <= 0).sum()), training_max_mph=training_max,
             above_training_max_n=int((forecast.mph > training_max).sum()))
        for forecast in forecasts
    ]
    split_label = f"Synthetic fixture · {split}" if is_fixture else split.capitalize()
    lead = 5 * case.horizon
    seed_label = f" · seed {seed}" if any(forecast.seed is not None for forecast in forecasts) else ""
    curve_title = f"{split_label} · {details['sensor_id']} · {details['date']} · {lead}-minute lead{seed_label}"
    map_title = f"{split_label} · {lead}-minute lead{seed_label} · target {details['target_time']}"
    map_note = f"Origin {details['origin_time']} · {missing_coordinates} stations without coordinates"
    if not case.has_transition:
        curve_title += "\nExample without an observed transition"
        map_note += "\nExample without an observed transition"

    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".congestion-", dir=output) as staging:
        stage = Path(staging)
        write_csv(stage / "scenario_results.csv", scenario_rows(bundle, split, forecasts, score))
        write_csv(stage / "prediction_ranges.csv", ranges)
        write_csv(stage / "curve.csv", curve)
        write_csv(stage / "map_points.csv", map_points)
        write_csv(stage / "run_index.csv", index_rows(bundle, split, forecasts))
        (stage / "case.json").write_text(json.dumps(details, indent=2) + "\n", encoding="utf-8")
        plot_curve(stage / "speed_curve.png", curve, list(display), curve_title)
        plot_map(stage / "congestion_map.png", map_points, map_title, map_note)
        for path in stage.iterdir():
            # Publish with the output directory's permissions, including on Windows.
            with NamedTemporaryFile(dir=output, prefix=".publish-", delete=False) as handle:
                ready = Path(handle.name)
            try:
                copyfile(path, ready)
                ready.replace(output / path.name)
            finally:
                ready.unlink(missing_ok=True)
    return details


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--runs", required=True, type=Path)
    parser.add_argument("--split", required=True, choices=("val", "test"))
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fixture", action="store_true", help="Add synthetic Persistence and oracle predictions")
    args = parser.parse_args()
    try:
        details = generate_report(args.data, args.runs, args.split, args.out, args.seed, args.fixture)
    except (KeyError, ModuleNotFoundError, OSError, RuntimeError, ValueError) as exc:
        parser.exit(2, f"Report failed: {exc}\n")
    print(json.dumps(details, indent=2))


if __name__ == "__main__":
    main()
