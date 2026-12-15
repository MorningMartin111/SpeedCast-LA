"""Classify traffic and select a reproducible case from observed speeds."""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from traffic.data.dataset import Bundle


class TrafficState(IntEnum):
    UNKNOWN = -1
    CONGESTED = 0
    SLOWING = 1
    FREE_FLOW = 2


def classify(speed: np.ndarray, reference: np.ndarray, observed: np.ndarray) -> np.ndarray:
    """Return traffic states, using the training P85 reference of each sensor."""
    valid = observed & np.isfinite(speed) & np.isfinite(reference) & (reference > 0)
    ratio = np.full(speed.shape, np.nan)
    np.divide(speed, reference, out=ratio, where=valid, dtype=np.float64)
    return np.select(
        [ratio >= 0.80, ratio >= 0.50, ratio < 0.50],
        [TrafficState.FREE_FLOW, TrafficState.SLOWING, TrafficState.CONGESTED],
        default=TrafficState.UNKNOWN,
    )


def transition_masks(bundle: Bundle, origins: np.ndarray, horizon: int) -> dict[str, np.ndarray]:
    targets = origins + horizon
    references = bundle.ref_speed_mph
    start = classify(bundle.speed_mph[origins], references, bundle.observed[origins])
    end = classify(bundle.speed_mph[targets], references, bundle.observed[targets])
    free_at_start = start == TrafficState.FREE_FLOW
    return {
        "free_to_congested": free_at_start & (end == TrafficState.CONGESTED),
        "free_to_free": free_at_start & (end == TrafficState.FREE_FLOW),
    }


@dataclass(frozen=True)
class Case:
    sensor: int
    sample: int
    horizon: int
    validation_transitions: int
    has_transition: bool
    skipped_station_ids: tuple[str, ...]


def select_case(bundle: Bundle, split: str, horizon: int = 6) -> Case:
    """Rank geocoded sensors on validation, then choose a time using observed labels."""
    origins = bundle.origins[split]
    validation = transition_masks(bundle, bundle.origins["val"], horizon)["free_to_congested"]
    counts = validation.sum(axis=0)
    coordinates_available = np.isfinite(bundle.coordinates).all(axis=1)
    ranked = sorted(np.flatnonzero(coordinates_available), key=lambda sensor: (-counts[sensor], bundle.sensor_ids[sensor]))
    transitions = transition_masks(bundle, origins, horizon)["free_to_congested"]
    valid_endpoints = bundle.observed[origins] & bundle.observed[origins + horizon]
    skipped = []
    for sensor in ranked:
        events = np.flatnonzero(transitions[:, sensor])
        has_transition = events.size > 0
        candidates = events if has_transition else np.flatnonzero(valid_endpoints[:, sensor])
        if candidates.size:
            return Case(int(sensor), int(candidates[0]), horizon, int(counts[sensor]), has_transition, tuple(skipped))
        skipped.append(bundle.sensor_ids[sensor])
    raise ValueError(f"No geocoded station in {split} has an observed origin and target for the case")
