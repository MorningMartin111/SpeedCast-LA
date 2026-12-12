"""Reload STAEformer and export bundle-ordered mph predictions through B's writer."""

from __future__ import annotations

import argparse
import json
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from traffic.data.bundle import HORIZON
from traffic.data.dataset import Bundle, load_bundle

from .checkpoint import restore_model, sha256_file


@torch.inference_mode()
def forecast_run(bundle: Bundle, run_dir: Path, split: str, device: str = "cpu") -> tuple[np.ndarray, np.ndarray]:
    metadata = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    expected = {
        "model": "staeformer", "status": "complete", "units": "mph", "data_id": bundle.data_id,
        "protocol_version": bundle.manifest["protocol_version"],
    }
    for field, value in expected.items():
        if metadata.get(field) != value:
            raise ValueError(f"STAEformer run {field} must be {value!r}")
    config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    if config != metadata["configuration"]:
        raise ValueError("config.json and run.json disagree")
    checkpoint = run_dir / "best.pt"
    if sha256_file(checkpoint) != metadata["checkpoint_sha256"]:
        raise ValueError("Checkpoint SHA-256 differs from run.json")

    torch.set_num_threads(config["num_threads"])
    target_device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else torch.device(device)
    model = restore_model(checkpoint, bundle, config, target_device)
    dataset = bundle.dataset(split)
    batches = DataLoader(dataset, batch_size=config["batch_size"], shuffle=False)
    origins = np.empty(len(dataset), dtype=np.int64)
    predictions = np.empty((len(dataset), HORIZON, len(bundle.sensor_ids)), dtype=np.float32)
    offset = 0
    for batch in batches:
        history = batch["x"].to(target_device)
        forecast_mph = model(history) * bundle.std_mph + bundle.mean_mph
        end = offset + len(history)
        predictions[offset:end] = forecast_mph.cpu().numpy()
        origins[offset:end] = batch["origin_idx"].numpy()
        offset = end
    if not np.array_equal(origins, bundle.origins[split]) or not np.isfinite(predictions).all():
        raise ValueError("Predictions must be finite and follow bundle origin order")
    return origins, predictions


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--split", required=True, choices=("val", "test"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--check-only", action="store_true", help="Reload and verify predictions in memory")
    args = parser.parse_args()

    try:
        if not args.check_only and find_spec("traffic.eval") is None:
            raise ValueError("B's traffic.eval is unavailable; use --check-only for fixture inference")
        bundle = load_bundle(args.data)
        origins, predictions = forecast_run(bundle, args.run_dir, args.split, args.device)
        summary = {
            "data_id": bundle.data_id, "split": args.split, "shape": list(predictions.shape), "units": "mph",
            "first_origin": int(origins[0]) if origins.size else None,
            "last_origin": int(origins[-1]) if origins.size else None,
            "finite": True, "origin_order_verified": True, "sensor_order_verified": True,
        }
        if not args.check_only:
            from traffic.eval.io import write_predictions

            path = write_predictions(args.run_dir, args.split, bundle, origins, predictions)
            summary.update(prediction=str(path), prediction_sha256=sha256_file(path))
    except (KeyError, OSError, RuntimeError, ValueError) as exc:
        parser.exit(2, f"Prediction failed: {exc}\n")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
