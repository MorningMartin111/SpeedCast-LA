"""Train DCRNN with masked MAE in mph and select the checkpoint on validation."""

from __future__ import annotations

import argparse
import csv
import json
import math
import platform
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from traffic.data.bundle import HORIZON
from traffic.data.dataset import Bundle, load_bundle
from traffic.eval.io import atomic_output
from traffic.eval.metrics import masked_scores
from traffic.models.stgcn.train import git_metadata, seed_everything, sha256_file, write_json

from .model import DCRNN


MODEL_SETTINGS = ("hidden_channels", "num_layers", "diffusion_steps")


def read_config(path: Path, max_epochs: int | None = None) -> dict:
    config = json.loads(path.read_text(encoding="utf-8"))
    positive_integers = (*MODEL_SETTINGS, "batch_size", "max_epochs", "patience", "num_threads")
    required = {*positive_integers, "num_workers", "model", "learning_rate", "weight_decay"}
    if not isinstance(config, dict):
        raise ValueError("Config must contain a JSON object")
    missing = sorted(required - config.keys())
    unknown = sorted(config.keys() - required - {"seed", "device"})
    if missing or unknown:
        raise ValueError(f"Config fields differ: missing={missing}, unknown={unknown}")
    if config["model"] != "dcrnn":
        raise ValueError("Config model must be dcrnn")
    if max_epochs is not None:
        config["max_epochs"] = max_epochs
    for key in positive_integers:
        if type(config[key]) is not int or config[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    if type(config["num_workers"]) is not int or config["num_workers"] < 0:
        raise ValueError("num_workers must be a nonnegative integer")
    for key in ("learning_rate", "weight_decay"):
        if type(config[key]) not in (int, float) or not math.isfinite(config[key]) or config[key] < 0:
            raise ValueError(f"{key} must be finite and nonnegative")
    if config["learning_rate"] == 0:
        raise ValueError("learning_rate must be positive")
    return config


def build_model(bundle: Bundle, config: dict, device: torch.device) -> DCRNN:
    return DCRNN(bundle.adj_dir, **{key: config[key] for key in MODEL_SETTINGS}).to(device)


@torch.inference_mode()
def forecast_split(model: DCRNN, bundle: Bundle, split: str, config: dict,
                   device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    """Return origin indices and float32 mph predictions in bundle order."""
    model.eval()
    dataset = bundle.dataset(split)
    loader = DataLoader(dataset, batch_size=config["batch_size"], num_workers=config["num_workers"])
    predictions = np.empty((len(dataset), HORIZON, len(bundle.sensor_ids)), dtype=np.float32)
    origins = np.empty(len(dataset), dtype=np.int64)
    offset = 0
    for batch in loader:
        mph = model(batch["x"].to(device)) * bundle.std_mph + bundle.mean_mph
        end = offset + len(mph)
        predictions[offset:end] = mph.cpu().numpy()
        origins[offset:end] = batch["origin_idx"].numpy()
        offset = end
    if offset != len(dataset) or not np.array_equal(origins, bundle.origins[split]):
        raise ValueError(f"Prediction origins differ from the {split} bundle order")
    if not np.isfinite(predictions).all():
        raise ValueError(f"Nonfinite {split} predictions")
    return origins, predictions


def validation_mae(model: DCRNN, bundle: Bundle, config: dict, device: torch.device) -> tuple[float, int]:
    origins, predictions = forecast_split(model, bundle, "val", config, device)
    targets = origins[:, None] + np.arange(1, HORIZON + 1)
    scores = masked_scores(bundle.speed_mph[targets], predictions, bundle.observed[targets])
    mae = scores["mae_mph"]
    if mae is None:
        raise ValueError("Validation split has no observed targets")
    return float(mae), int(scores["n"])


def train_epoch(model: DCRNN, bundle: Bundle, loader: DataLoader, optimizer: torch.optim.Optimizer,
                device: torch.device) -> tuple[float, int, int]:
    model.train()
    total_error, count, skipped = 0.0, 0, 0
    for batch in loader:
        mask = batch["y_mask"].to(device)
        if not mask.any():
            skipped += 1
            continue
        optimizer.zero_grad(set_to_none=True)
        prediction = model(batch["x"].to(device)) * bundle.std_mph + bundle.mean_mph
        errors = (prediction[mask] - batch["y_mph"].to(device)[mask]).abs()
        loss = errors.mean()
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite training MAE")
        loss.backward()
        optimizer.step()
        total_error += errors.detach().sum(dtype=torch.float64).item()
        count += errors.numel()
    if count == 0:
        raise ValueError("Training split has no observed targets")
    return total_error / count, count, skipped


def train(args: argparse.Namespace) -> dict:
    config = read_config(Path(args.config), args.max_epochs)
    seed_everything(args.seed, config["num_threads"])
    device_name = args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(device_name)
    config.update(seed=args.seed, device=str(device))

    bundle = load_bundle(args.data)
    train_data = bundle.dataset("train")
    if not len(train_data) or not bundle.origins["val"].size:
        raise ValueError("Training and validation splits must both contain legal windows")
    model = build_model(bundle, config, device)
    loader = DataLoader(train_data, batch_size=config["batch_size"], shuffle=True,
                        generator=torch.Generator().manual_seed(args.seed), num_workers=config["num_workers"])
    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"])

    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    if any(run_dir.iterdir()):
        raise ValueError(f"Run directory is nonempty; choose a new --run-dir: {run_dir}")
    with atomic_output(run_dir / "config.json", overwrite=False) as temporary:
        write_json(temporary, config)

    metadata = {
        "model": "dcrnn",
        "seed": args.seed,
        "protocol_version": bundle.manifest["protocol_version"],
        "data_id": bundle.data_id,
        "units": "mph",
        **git_metadata(),
        "configuration": config,
        "implementation_source": {"paper": "https://arxiv.org/abs/1707.01926", "decoder": "autoregressive"},
        "environment": {"python": platform.python_version(), "numpy": np.__version__, "torch": torch.__version__,
                        "torch_cuda": torch.version.cuda, "device": str(device)},
        "selection_metric": "val all12 MAE in mph; traffic.eval.metrics.masked_scores",
        "train_windows": len(train_data),
        "val_windows": int(bundle.origins["val"].size),
        "parameter_count": sum(p.numel() for p in model.parameters()),
        "smoke_only": bundle.manifest.get("source", {}).get("kind") == "protocol-v1-fixture",
        "checkpoint": "best.pt",
        "status": "running",
    }
    metadata_path = run_dir / "run.json"
    with atomic_output(metadata_path) as temporary:
        write_json(temporary, metadata)

    checkpoint_path = run_dir / "best.pt"
    history_path = run_dir / "history.csv"
    fields = ("epoch", "train_n", "train_mae_mph", "val_n", "val_mae_mph",
              "skipped_all_missing_batches", "elapsed_seconds")
    start = time.perf_counter()
    best_mae, best_epoch = float("inf"), 0
    with history_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for epoch in range(1, config["max_epochs"] + 1):
            train_mae, train_count, skipped = train_epoch(model, bundle, loader, optimizer, device)
            val_mae, val_count = validation_mae(model, bundle, config, device)
            row = {"epoch": epoch, "train_n": train_count, "train_mae_mph": train_mae, "val_n": val_count,
                   "val_mae_mph": val_mae, "skipped_all_missing_batches": skipped,
                   "elapsed_seconds": time.perf_counter() - start}
            writer.writerow(row)
            handle.flush()
            print(json.dumps(row), flush=True)
            if val_mae < best_mae:
                best_mae, best_epoch = val_mae, epoch
                checkpoint = {"state_dict": model.state_dict(), "config": config, "data_id": bundle.data_id,
                              "sensor_ids": list(bundle.sensor_ids), "epoch": epoch, "val_mae_mph": val_mae}
                with atomic_output(checkpoint_path) as temporary, temporary.open("wb") as weights:
                    torch.save(checkpoint, weights)
            if epoch - best_epoch >= config["patience"]:
                break

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["state_dict"])
    restored_mae, _ = validation_mae(model, bundle, config, device)
    if not math.isclose(restored_mae, best_mae, rel_tol=1e-7, abs_tol=1e-7):
        raise RuntimeError("Restored checkpoint does not reproduce its validation MAE")
    metadata.update(status="complete", best_epoch=best_epoch, val_mae_mph=best_mae, epochs_completed=epoch,
                    training_seconds=time.perf_counter() - start, checkpoint_sha256=sha256_file(checkpoint_path),
                    history_sha256=sha256_file(history_path))
    with atomic_output(metadata_path) as temporary:
        write_json(temporary, metadata)
    print(json.dumps({"run_dir": str(run_dir), "best_epoch": best_epoch, "val_mae_mph": best_mae}), flush=True)
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--max-epochs", type=int)
    args = parser.parse_args()
    try:
        train(args)
    except (ValueError, RuntimeError, OSError) as exc:
        parser.exit(2, f"Training failed: {exc}\n")


if __name__ == "__main__":
    main()
