"""Score frozen METR-LA forecasts conditional on observed traffic over each interval."""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import numpy as np

from traffic.data.bundle import HORIZON
from traffic.eval.metrics import masked_scores
from traffic.viz.scenarios import TrafficState, classify, transition_masks

HERE = Path(__file__).resolve().parent
MODELS = ("staeformer", "dcrnn", "stgcn", "stgcn_temporal", "persistence")
STEPS = (3, 6, 12)
METRICS = ("mae_mph", "rmse_mph", "bias_mph")


def interval_masks(bundle) -> dict[str, np.ndarray]:
    """At step h, require eligible readings from origin through origin+h inclusive."""
    origins = bundle.origins["test"]
    states = classify(bundle.speed_mph, bundle.ref_speed_mph, bundle.observed)
    offsets = np.arange(HORIZON + 1)
    windows = states[origins[:, None] + offsets].astype(np.int8)
    # Unknown < congested < slowing < free. A later recovery cannot erase a dip.
    worst = np.minimum.accumulate(windows, axis=1)[:, 1:, :]
    return {
        "sustained_free_flow": worst == TrafficState.FREE_FLOW,
        "no_congestion": worst >= TrafficState.SLOWING,
    }


def score_intervals(truth, predictions, observed, masks):
    """Pool individual valid pairs across all 12 steps, each with its own prefix."""
    for scenario, mask in masks.items():
        for step in (*STEPS, "all12"):
            k = slice(None) if step == "all12" else step - 1
            scores = masked_scores(truth[:, k], predictions[:, k], mask[:, k])
            yield dict(scenario=scenario, horizon_step=step,
                       n_all_valid=int(observed[:, k].sum()), **scores)


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def check_scores(expected, actual):
    if int(expected["n"]) != actual["n"] or any(
        not math.isclose(float(expected[field]), actual[field], rel_tol=0, abs_tol=1e-8)
        for field in METRICS
    ):
        raise ValueError(f"Frozen score mismatch for {expected}")


def frozen_forecasts(bundle, runs, index):
    from traffic.eval.io import read_predictions, read_run_metadata

    if len(index) != len(MODELS) or {item["model"] for item in index} != set(MODELS):
        raise ValueError("Expected exactly one indexed prediction for each of the five models")
    for item in index:
        model = item["model"]
        seed = None if model == "persistence" else 42
        subdir = "fixed" if seed is None else f"seed{seed}"
        directory = runs / model / subdir
        if (item["split"] != "test" or item["data_id"] != bundle.data_id
                or item["seed"] != ("" if seed is None else str(seed))
                or item["prediction"] != f"runs/{model}/{subdir}/test.npz"):
            raise ValueError(f"Unexpected run index entry for {model}")
        meta = read_run_metadata(directory, bundle)
        if meta["model"] != model or meta["seed"] != seed or meta.get("smoke_only"):
            raise ValueError(f"Unexpected run metadata for {model}")
        checksum = item["prediction_sha256"]
        hashes = meta.get("prediction_sha256", {})
        if not isinstance(hashes, dict) or hashes.get("test", checksum) != checksum:
            raise ValueError(f"Conflicting test checksums for {model}")
        yield model, seed, read_predictions(directory, "test", bundle, checksum)


def evaluate(bundle, runs, tables=HERE):
    origins = bundle.origins["test"]
    idx = origins[:, None] + np.arange(1, HORIZON + 1)
    truth, observed = bundle.speed_mph[idx], bundle.observed[idx]
    masks = interval_masks(bundle)
    endpoints = {h: transition_masks(bundle, origins, h) for h in STEPS}
    for h in STEPS:
        if np.any(masks["sustained_free_flow"][:, h - 1] & ~endpoints[h]["free_to_free"]):
            raise ValueError("Sustained free flow must also be free at both endpoints")

    overall = {(r["model"], r["horizon_step"]): r for r in read_csv(tables / "test_metrics.csv")}
    scenarios = {(r["model"], int(r["horizon_step"]), r["scenario"]): r
                 for r in read_csv(tables / "scenario_results.csv")}
    rows = []
    for model, seed, pred in frozen_forecasts(bundle, runs, read_csv(tables / "run_index.csv")):
        # Replay the published 20 all-target rows and 30 endpoint rows before export.
        check_scores(overall[model, "all12"], masked_scores(truth, pred, observed))
        for h, groups in endpoints.items():
            y, p = truth[:, h - 1], pred[:, h - 1]
            check_scores(overall[model, str(h)], masked_scores(y, p, observed[:, h - 1]))
            for label, mask in groups.items():
                check_scores(scenarios[model, h, label], masked_scores(y, p, mask))
        for row in score_intervals(truth, pred, observed, masks):
            rows.append(dict(model=model, seed=seed, split="test", **row))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Verified METR-LA bundle")
    parser.add_argument("--runs", type=Path, required=True, help="Directory containing the five model folders")
    parser.add_argument("--out", type=Path, required=True, help="New output CSV path")
    args = parser.parse_args()
    if args.out.suffix.lower() != ".csv" or args.out.exists():
        parser.error("--out must name a new CSV file")

    from traffic.data.dataset import load_bundle
    from traffic.eval.io import atomic_output

    rows = evaluate(load_bundle(args.data), args.runs)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with atomic_output(args.out, overwrite=False) as tmp, tmp.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Reproduced 50 reference scores. Wrote {len(rows)} interval scores to {args.out}")


if __name__ == "__main__":
    main()
