"""Render the final test figures from the published metric and case extracts."""

import argparse
import csv
import json
from datetime import datetime, timedelta
from pathlib import Path

from matplotlib.dates import DateFormatter, MinuteLocator
from matplotlib.figure import Figure

from traffic.viz.figures import LINE_COLORS, MODEL_LABELS, plot_curve, plot_map


REPORT = Path(__file__).resolve().parent
MODELS = ("staeformer", "dcrnn", "stgcn", "stgcn_temporal", "persistence")
HORIZONS = {"3": 15, "6": 30, "12": 60}
CURVE_MODELS = ["stgcn", "dcrnn", "staeformer", "persistence"]


def read_rows(filename: str) -> list[dict]:
    with (REPORT / filename).open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def plot_forecast_errors(path: Path, rows: list[dict]) -> None:
    mae = {(row["model"], row["horizon_step"]): float(row["mae_mph"]) for row in rows}
    figure = Figure(figsize=(9.7, 4.1), layout="constrained")
    leads, pooled = figure.subplots(ncols=2, width_ratios=(1.3, 1))

    for model, marker in zip(MODELS, ("o", "s", "^", "D", "x")):
        leads.plot(
            list(HORIZONS.values()), [mae[model, step] for step in HORIZONS],
            marker=marker, color=LINE_COLORS[model], linewidth=1.9, label=MODEL_LABELS[model],
        )
    leads.set(xticks=list(HORIZONS.values()), xlabel="Forecast lead (minutes)",
              ylabel="MAE (mph)", title="MAE by forecast lead")
    leads.grid(axis="y", color="#e5e9ef")
    leads.set_axisbelow(True)
    leads.legend(loc="upper left", fontsize=8, frameon=False)

    bars = pooled.barh(
        [MODEL_LABELS[model] for model in MODELS], [mae[model, "all12"] for model in MODELS],
        color=[LINE_COLORS[model] for model in MODELS],
    )
    pooled.invert_yaxis()
    pooled.bar_label(bars, fmt="%.3f", padding=4, fontsize=9)
    pooled.margins(x=0.16)
    pooled.set(xlabel="MAE (mph)", title="Pooled MAE across all 12 steps")
    pooled.grid(axis="x", color="#e5e9ef")
    pooled.set_axisbelow(True)
    figure.suptitle("METR-LA test errors on the same valid targets", fontsize=13)
    figure.savefig(path, dpi=150)


def plot_transition(
    path: Path, share: dict, curve: list[dict], case: dict, reference_mph: float,
) -> None:
    target_time = datetime.fromisoformat(case["target_time"])
    lead = int(case["horizon_step"]) * 5
    figure = Figure(figsize=(9.7, 4.1), layout="constrained")
    contributions, example = figure.subplots(ncols=2, width_ratios=(0.85, 1.15))

    bars = contributions.bar(
        ("Valid targets", "Absolute error", "Squared error"),
        [float(share[key]) for key in ("share_valid_pct", "share_abs_error_pct", "share_squared_error_pct")],
        color=["#667688", "#7079bf", "#4b54bb"], width=0.66,
    )
    contributions.bar_label(bars, fmt="%.2f%%", padding=4, fontsize=9)
    contributions.margins(y=0.18)
    contributions.set(ylabel="Share at the same lead (%)", title="Transition share for STAEformer")
    contributions.tick_params(axis="x", labelsize=8)
    contributions.grid(axis="y", color="#e5e9ef")
    contributions.set_axisbelow(True)

    start = target_time - timedelta(minutes=45)
    end = target_time + timedelta(minutes=45)
    window = []
    for row in curve:
        time = datetime.fromisoformat(row["target_time"])
        if start <= time <= end:
            window.append((time, row))
    for name in ("observed", "staeformer"):
        example.plot(
            [time for time, _ in window],
            [row[f"{name}_mph"] for _, row in window],
            color=LINE_COLORS[name], linewidth=2, marker="o", markersize=2.5, label=MODEL_LABELS[name],
        )
    example.axvline(target_time, color="#535b66", linewidth=1, linestyle=":")
    example.axhline(
        reference_mph * 0.50, color="#b7384a", linestyle="--", linewidth=1,
        label="Congestion threshold",
    )
    example.xaxis.set_major_locator(MinuteLocator(byminute=(0, 30)))
    example.xaxis.set_major_formatter(DateFormatter("%H:%M"))
    example.set(xlim=(start, end), ylim=(0, 78), xlabel="Target time (local)", ylabel="Speed (mph)",
                title=f"Sensor {case['sensor_id']} on {case['date']}")
    example.legend(loc="upper right", fontsize=8, frameon=False)
    example.grid(axis="y", color="#e5e9ef")
    example.set_axisbelow(True)
    figure.suptitle(f"Observed free flow to congestion at a {lead}-minute lead", fontsize=13)
    figure.savefig(path, dpi=150)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="Directory for the four PNGs")
    destination = parser.parse_args().out
    destination.mkdir(parents=True, exist_ok=True)

    case = json.loads((REPORT / "case.json").read_text(encoding="utf-8"))
    sensor = case["sensor_id"]
    lead = int(case["horizon_step"]) * 5
    curve = read_rows("curve.csv")
    for row in curve:
        for model in ("observed", *CURVE_MODELS):
            field = f"{model}_mph"
            row[field] = float(row[field]) if row[field] else float("nan")
    points = read_rows("map_points.csv")
    for point in points:
        for field in ("latitude", "longitude"):
            point[field] = float(point[field]) if point[field] else None
    case_point = next(point for point in points if point["panel"] == "observed" and point["sensor_id"] == sensor)

    plot_curve(
        destination / "speed_curve.png", curve, CURVE_MODELS,
        f"METR-LA test · Sensor {sensor} · {case['date']} · {lead}-minute lead · Seed {case['seed']}",
        case_target=case["target_time"],
    )
    origin = datetime.fromisoformat(case["origin_time"]).strftime("%H:%M")
    target = datetime.fromisoformat(case["target_time"]).strftime("%H:%M")
    plot_map(
        destination / "congestion_map.png", points, "METR-LA test · Observed and forecast congestion",
        f"{case['date']} · {origin} to {target} local · {lead}-minute lead · Seed {case['seed']}",
        case_sensor_id=sensor,
    )
    plot_forecast_errors(destination / "forecast_errors.png", read_rows("test_metrics.csv"))
    share = next(row for row in read_rows("transition_shares.csv")
                 if row["model"] == "staeformer" and int(row["lead_min"]) == lead)
    plot_transition(destination / "congestion_transition.png", share, curve, case, float(case_point["reference_mph"]))


if __name__ == "__main__":
    main()
