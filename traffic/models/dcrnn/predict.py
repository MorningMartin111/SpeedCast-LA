"""Reload trained DCRNN weights and export a complete prediction split in mph."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from traffic.data.dataset import load_bundle
from traffic.eval.io import SCORED_SPLITS, read_run_metadata, write_predictions
from traffic.models.stgcn.train import sha256_file

from .train import build_model, forecast_split


def predict(args: argparse.Namespace) -> dict:
    bundle = load_bundle(args.data)
    run_dir = Path(args.run_dir)
    metadata = read_run_metadata(run_dir, bundle)
    if metadata["model"] != "dcrnn" or metadata.get("status") != "complete":
        raise ValueError("Prediction requires a complete DCRNN training run")

    checkpoint_path = run_dir / "best.pt"
    if sha256_file(checkpoint_path) != metadata.get("checkpoint_sha256"):
        raise ValueError("Checkpoint SHA-256 differs from run.json")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if checkpoint["data_id"] != bundle.data_id or checkpoint["sensor_ids"] != list(bundle.sensor_ids):
        raise ValueError("Checkpoint data_id or sensor order differs from the loaded bundle")
    config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    if config != checkpoint["config"] or config != metadata.get("configuration"):
        raise ValueError("Run and checkpoint configurations disagree")
    if config["seed"] != metadata["seed"]:
        raise ValueError("Checkpoint seed differs from run.json")

    torch.set_num_threads(config["num_threads"])
    device = torch.device(args.device)
    model = build_model(bundle, config, device)
    model.load_state_dict(checkpoint["state_dict"])
    origins, predictions = forecast_split(model, bundle, args.split, config, device)
    path = write_predictions(run_dir, args.split, bundle, origins, predictions)
    return {"prediction_path": str(path), "split": args.split, "units": "mph", "shape": list(predictions.shape)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--split", required=True, choices=SCORED_SPLITS)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    try:
        summary = predict(args)
    except (ValueError, RuntimeError, OSError) as exc:
        parser.exit(2, f"Prediction failed: {exc}\n")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
