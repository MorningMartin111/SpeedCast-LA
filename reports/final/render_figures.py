"""Render the final test figures from the published metric and case extracts."""

import argparse
import csv
import json
from datetime import datetime, timedelta
from pathlib import Path

from matplotlib.dates import DateFormatter, MinuteLocator
from matplotlib.figure import Figure

from traffic.viz.figures import LINE_COLORS, MODEL_LABELS, plot_curve, plot_map

from .condition_data import CONDITION_LABELS, CONDITIONS, ConditionData, load_condition_data


REPORT = Path(__file__).resolve().parent
MODELS = ("staeformer", "dcrnn", "stgcn", "stgcn_temporal", "persistence")
HORIZONS = {"3": 15, "6": 30, "12": 60}
CURVE_MODELS = ["stgcn", "dcrnn", "staeformer", "persistence"]
CONDITION_MODEL_LABELS = {**MODEL_LABELS, "stgcn_temporal": "Time-only STGCN"}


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


def build_traffic_condition_comparison(data: ConditionData) -> Figure:
    """Return six axes in metric-row/condition-column order, with five bars each."""
    figure = Figure(figsize=(12.4, 7.2), facecolor="white")
    axes = figure.subplots(nrows=2, ncols=3, sharey=True)
    figure.subplots_adjust(left=0.16, right=0.985, bottom=0.19, top=0.82, wspace=0.25, hspace=0.29)
    for row, (metric, label) in enumerate((("mae", "MAE"), ("rmse", "RMSE"))):
        for column, condition in enumerate(CONDITIONS):
            axis = axes[row, column]
            values = [getattr(data.score(condition, model), metric) for model in MODELS]
            best = min(values)
            bars = axis.barh(
                range(len(MODELS)), values, height=0.60,
                color=[LINE_COLORS[model] for model in MODELS],
                edgecolor=["#222c38" if value == best else "none" for value in values],
                linewidth=1.3,
            )
            for bar, value in zip(bars, values):
                axis.annotate(
                    f"{value:.4f}", (value, bar.get_y() + bar.get_height() / 2),
                    xytext=(5, 0), textcoords="offset points", va="center", fontsize=10,
                    fontweight="bold" if value == best else "normal", color="#202733",
                )
            axis.set_yticks(range(len(MODELS)), [CONDITION_MODEL_LABELS[model] for model in MODELS])
            axis.set_ylim(len(MODELS) - 0.4, -0.6)
            axis.set_xlim(0, max(values) * 1.34)
            axis.set_xlabel(f"{label} (mph)", fontsize=11)
            axis.tick_params(axis="both", labelsize=10, length=3)
            axis.tick_params(axis="y", length=0, pad=8)
            axis.grid(axis="x", color="#e5e9ef", linewidth=0.8)
            axis.set_axisbelow(True)
            axis.spines[["top", "right", "left"]].set_visible(False)
            axis.spines["bottom"].set_color("#b5bdc8")
            if row == 0:
                axis.set_title(f"{CONDITION_LABELS[condition]}\nn = {data.support(condition):,}",
                               fontsize=12, fontweight="bold", pad=13)
    figure.suptitle("Model performance under different traffic conditions", fontsize=16, y=0.975)
    figure.text(0.57, 0.915, "30-minute forecasts · lower is better · bold values mark the minimum",
                ha="center", fontsize=11, color="#505b6c")
    figure.text(0.16, 0.022,
                "Axes start at zero. Ranges differ by panel.\n"
                "Sustained Free Flow is a subset of No Congestion. Free-to-Congested uses observed endpoints.\n"
                "These conditions are not a mutually exclusive, exhaustive partition.",
                fontsize=9.5, color="#505b6c", va="bottom", linespacing=1.6)
    return figure


def build_spatial_ablation_by_condition(data: ConditionData) -> Figure:
    """Return quiet-condition and transition axes; positive favors full STGCN."""
    figure = Figure(figsize=(11.6, 6.0), facecolor="white")
    quiet, transition = figure.subplots(ncols=2, gridspec_kw={"width_ratios": (1.18, 1)})
    figure.subplots_adjust(left=0.085, right=0.98, bottom=0.27, top=0.74, wspace=0.29)
    styles = {
        "sustained_free_flow": ("#00847e", "o"),
        "no_congestion": ("#4b54bb", "s"),
        "free_to_congested": ("#c06729", "D"),
    }
    leads = list(HORIZONS.values())
    for condition in CONDITIONS:
        axis = transition if condition == "free_to_congested" else quiet
        values = data.ablation(condition)
        color, marker = styles[condition]
        axis.plot(leads, values, marker=marker, markersize=6, color=color, linewidth=2,
                  label=CONDITION_LABELS[condition])
        for lead, value in zip(leads, values):
            # The two quiet-condition series are close at short leads.
            offset = -18 if condition == "sustained_free_flow" else 10
            axis.annotate(f"{value:+.4f}" if condition != "free_to_congested" else f"{value:.3f}",
                          (lead, value), xytext=(0, offset), textcoords="offset points",
                          ha="center", fontsize=10, color=color)
    for axis in (quiet, transition):
        axis.axhline(0, color="#515c6b", linewidth=1.1, linestyle="--", label="_zero")
        axis.set(xticks=leads, xlim=(10, 65), xlabel="Forecast lead (minutes)", ylabel="MAE reduction (mph)")
        axis.xaxis.label.set_size(11)
        axis.yaxis.label.set_size(11)
        axis.tick_params(labelsize=10)
        axis.grid(axis="y", color="#e5e9ef", linewidth=0.8)
        axis.set_axisbelow(True)
        axis.spines[["top", "right"]].set_visible(False)
        axis.spines[["left", "bottom"]].set_color("#b5bdc8")
    quiet_values = [value for condition in CONDITIONS[:2] for value in data.ablation(condition)]
    low, high = min(0, min(quiet_values)), max(quiet_values)
    quiet.set_ylim(low - (high - low) * 0.30, high + (high - low) * 0.34)
    transition.set_ylim(-0.4, max(data.ablation("free_to_congested")) * 1.19)
    quiet.set_title("A  Sustained free flow and no congestion", loc="left", fontsize=12, pad=13, fontweight="bold")
    transition.set_title("B  Free-to-congested", loc="left", fontsize=12, pad=13, fontweight="bold")
    quiet.legend(loc="upper left", frameon=False, fontsize=10)
    figure.suptitle("Impact of spatial information across traffic conditions", fontsize=16, y=0.97)
    figure.text(0.53, 0.90, "MAE reduction = Time-only STGCN − Full STGCN",
                ha="center", fontsize=11, color="#505b6c")
    figure.text(0.53, 0.855, "Positive values favor full STGCN. Negative values favor time-only STGCN.",
                ha="center", fontsize=11, color="#505b6c")
    figure.text(0.085, 0.030,
                "Independent y-axis scales show the different magnitudes. Points use unrounded CSV differences.\n"
                "The models have different parameter counts. This comparison uses one road network and one training seed.\n"
                "Small differences are descriptive. This comparison does not establish causality or statistical significance.",
                fontsize=9.5, color="#505b6c", linespacing=1.7, va="bottom")
    return figure


def render_condition_figures(
    destination: str | Path, *, dpi: int = 240, formats: tuple[str, ...] = ("png",), data: ConditionData | None = None,
) -> list[Path]:
    """Export the two new figures; PDF output is available for private report copies."""
    if dpi <= 0 or not formats or any(format not in ("png", "pdf") for format in formats):
        raise ValueError("Use positive DPI and PNG/PDF output formats")
    data = load_condition_data(REPORT) if data is None else data
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    outputs = []
    for name, build in (("traffic_condition_comparison", build_traffic_condition_comparison),
                        ("spatial_ablation_by_condition", build_spatial_ablation_by_condition)):
        figure = build(data)
        for format in formats:
            path = destination / f"{name}.{format}"
            figure.savefig(path, dpi=dpi, facecolor="white")
            outputs.append(path)
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="Directory for the six PNGs")
    destination = parser.parse_args().out
    try:
        conditions = load_condition_data(REPORT)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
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
    render_condition_figures(destination, data=conditions)


if __name__ == "__main__":
    main()
