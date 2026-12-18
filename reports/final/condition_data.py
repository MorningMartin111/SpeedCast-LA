"""Validate published traffic-condition scores without plotting dependencies."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from itertools import product
import math
from pathlib import Path


MODELS = ("staeformer", "dcrnn", "stgcn", "stgcn_temporal", "persistence")
STEPS = ("3", "6", "12")
CONDITIONS = ("sustained_free_flow", "no_congestion", "free_to_congested")
CONDITION_LABELS = {
    "sustained_free_flow": "Sustained Free Flow",
    "no_congestion": "No Congestion",
    "free_to_congested": "Free-to-Congested",
}


@dataclass(frozen=True)
class Score:
    n: int
    mae: float
    rmse: float
    bias: float


@dataclass(frozen=True)
class ConditionData:
    scores: dict[tuple[str, str, str], Score]

    def score(self, condition: str, model: str, step: str = "6") -> Score:
        return self.scores[condition, model, step]

    def support(self, condition: str, step: str = "6") -> int:
        return self.score(condition, MODELS[0], step).n

    def ablation(self, condition: str) -> list[float]:
        """Positive means lower MAE for full STGCN, using unrounded CSV values."""
        return [self.score(condition, "stgcn_temporal", step).mae
                - self.score(condition, "stgcn", step).mae for step in STEPS]


def _read(path: Path, groups: tuple[str, ...], steps: tuple[str, ...], interval: bool) -> dict:
    with path.open(encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source)
        fields = {"model", "seed", "split", "scenario", "horizon_step", "n", "mae_mph", "rmse_mph", "bias_mph"}
        if interval:
            fields.add("n_all_valid")
        if not fields.issubset(reader.fieldnames or ()):
            raise ValueError(f"{path.name}: missing required score columns")
        rows = list(reader)
    expected = set(product(groups, MODELS, steps))
    if len(rows) != len(expected):
        raise ValueError(f"{path.name}: expected {len(expected)} rows, found {len(rows)}")
    result = {}
    for row in rows:
        key = row["scenario"], row["model"], row["horizon_step"]
        if key not in expected or key in result:
            raise ValueError(f"{path.name}: unexpected or duplicate condition/model/horizon key {key}")
        if row["split"] != "test" or row["seed"] != ("" if row["model"] == "persistence" else "42"):
            raise ValueError(f"{path.name}: wrong split or seed for {key}")
        try:
            n = int(row["n"])
            mae, rmse, bias = (float(row[field]) for field in ("mae_mph", "rmse_mph", "bias_mph"))
            valid = int(row["n_all_valid"]) if interval else None
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{path.name}: invalid numeric score for {key}") from exc
        if (n <= 0 or not all(math.isfinite(v) for v in (mae, rmse, bias))
                or mae < 0 or rmse + 1e-12 < mae or abs(bias) > mae + 1e-12):
            raise ValueError(f"{path.name}: invalid count or error metrics for {key}")
        if interval and not n <= valid:
            raise ValueError(f"{path.name}: scenario count exceeds valid targets for {key}")
        result[key] = Score(n, mae, rmse, bias), valid
    for group, step in product(groups, steps):
        values = [result[group, model, step] for model in MODELS]
        if len({score.n for score, _ in values}) != 1 or len({valid for _, valid in values}) != 1:
            raise ValueError(f"{path.name}: model sample counts disagree for {group}, step {step}")
    return result


def load_condition_data(report: str | Path | None = None) -> ConditionData:
    """Require complete, uniquely keyed tables and common observed target groups."""
    directory = Path(report) if report is not None else Path(__file__).resolve().parent
    intervals = _read(directory / "no_jam_metrics.csv", CONDITIONS[:2], (*STEPS, "all12"), True)
    endpoints = _read(directory / "scenario_results.csv", ("free_to_congested", "free_to_free"), STEPS, False)
    for step in (*STEPS, "all12"):
        strict, valid = intervals["sustained_free_flow", MODELS[0], step]
        broad, other_valid = intervals["no_congestion", MODELS[0], step]
        if valid != other_valid or strict.n > broad.n:
            raise ValueError(f"no_jam_metrics.csv: inconsistent nested groups at step {step}")
        if step in STEPS:
            free, _ = endpoints["free_to_free", MODELS[0], step]
            transition, _ = endpoints["free_to_congested", MODELS[0], step]
            if strict.n > free.n or free.n > valid or transition.n > valid:
                raise ValueError(f"Scenario counts disagree at step {step}")
    scores = {key: value[0] for key, value in intervals.items()}
    scores.update({key: value[0] for key, value in endpoints.items() if key[0] == "free_to_congested"})
    return ConditionData(scores)
