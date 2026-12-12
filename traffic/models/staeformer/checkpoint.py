"""Persistence and bundle checks shared by the training notebook and inference."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch

from traffic.data.dataset import Bundle

from .model import STAEformer


def sha256_file(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def write_json(path: Path, payload: dict) -> None:
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as handle:
        temporary = Path(handle.name)
    try:
        temporary.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def restore_model(path: Path, bundle: Bundle, config: dict, device: torch.device) -> STAEformer:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint["data_id"] != bundle.data_id or checkpoint["sensor_ids"] != bundle.sensor_ids:
        raise ValueError("The checkpoint data_id or ordered sensor IDs differ from the bundle")
    if checkpoint["config"] != config:
        raise ValueError("The checkpoint and run configurations differ")
    model = STAEformer(len(bundle.sensor_ids), config)
    model.load_state_dict(checkpoint["state_dict"])
    return model.to(device).eval()
