"""Build traceable curve/map rows and render offline PNG figures."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import numpy as np

from traffic.data.dataset import Bundle

from .scenarios import Case, TrafficState, classify

MODEL_LABELS = {
    "observed": "Observed", "persistence": "Persistence", "stgcn": "STGCN",
    "dcrnn": "DCRNN", "staeformer": "STAEformer", "oracle": "Fixture oracle",
    "stgcn_temporal": "STGCN temporal",
}
LINE_COLORS = {
    "observed": "#212733", "persistence": "#667688", "stgcn": "#c06729",
    "dcrnn": "#00847e", "staeformer": "#4b54bb", "oracle": "#a06c14",
    "stgcn_temporal": "#9c4564",
}
TRAFFIC_STYLES = {
    TrafficState.FREE_FLOW: ("Free-flow", "#008376"),
    TrafficState.SLOWING: ("Slowing", "#d99819"),
    TrafficState.CONGESTED: ("Congested", "#b7384a"),
    TrafficState.UNKNOWN: ("Unknown", "#a0a7af"),
}


def curve_rows(bundle: Bundle, origins: np.ndarray, case: Case, forecasts: dict[str, np.ndarray]) -> list[dict]:
    chosen_target = int(origins[case.sample]) + case.horizon
    day = bundle.timestamps[chosen_target][:10]
    sensor = case.sensor
    rows = []
    for index, origin in enumerate(origins):
        target = origin + case.horizon
        if bundle.timestamps[target][:10] == day:
            row = {
                "sensor_id": bundle.sensor_ids[sensor], "horizon_step": case.horizon,
                "origin_idx": int(origin), "origin_time": bundle.timestamps[origin],
                "target_idx": int(target), "target_time": bundle.timestamps[target],
                "observed_mph": float(bundle.speed_mph[target, sensor]) if bundle.observed[target, sensor] else None,
            }
            row.update({f"{name}_mph": float(values[index, case.horizon - 1, sensor]) for name, values in forecasts.items()})
            rows.append(row)
    return rows


def map_rows(bundle: Bundle, origins: np.ndarray, case: Case, forecasts: dict[str, np.ndarray]) -> list[dict]:
    origin = int(origins[case.sample])
    target = origin + case.horizon
    levels = {"observed": bundle.speed_mph[target]}
    levels.update({name: values[case.sample, case.horizon - 1] for name, values in forecasts.items()})
    rows = []
    for panel, speeds in levels.items():
        states = classify(speeds, bundle.ref_speed_mph, bundle.observed[target])
        for node, (latitude, longitude) in enumerate(bundle.coordinates):
            located = bool(np.isfinite([latitude, longitude]).all())
            observed = bool(bundle.observed[target, node])
            rows.append({
                "panel": panel, "sensor_id": bundle.sensor_ids[node],
                "origin_idx": origin, "origin_time": bundle.timestamps[origin],
                "target_idx": target, "target_time": bundle.timestamps[target], "horizon_step": case.horizon,
                "latitude": float(latitude) if located else None, "longitude": float(longitude) if located else None,
                "speed_mph": float(speeds[node]) if observed or panel != "observed" else None,
                "reference_mph": float(bundle.ref_speed_mph[node]) if np.isfinite(bundle.ref_speed_mph[node]) else None,
                "target_observed": observed, "traffic_state": TrafficState(states[node]).name.lower(),
            })
    return rows


def plot_curve(path: Path, rows: list[dict], models: list[str], title: str) -> None:
    from matplotlib.dates import date2num
    from matplotlib.figure import Figure

    dates = [datetime.fromisoformat(row["target_time"]) for row in rows]
    times = date2num(dates)
    gaps = np.flatnonzero(np.diff(times) > 5.01 / 1440) + 1
    figure = Figure(figsize=(9.5, 4.5), layout="constrained")
    axis = figure.subplots()
    for name in ("observed", *models):
        speeds = np.asarray([row[f"{name}_mph"] for row in rows], dtype=float)
        axis.plot(
            np.insert(times, gaps, times[gaps]), np.insert(speeds, gaps, np.nan),
            label=MODEL_LABELS[name], color=LINE_COLORS[name],
            linestyle="--" if name in {"persistence", "oracle"} else "-",
            linewidth=2.2 if name == "observed" else 1.6,
            marker="o" if len(times) == 1 else None,
        )
    ticks = np.linspace(0, len(times) - 1, min(len(times), 7), dtype=int)
    clock_format = "%H:%M %z" if len({date.utcoffset() for date in dates}) > 1 else "%H:%M"
    axis.set_xticks(times[ticks], [dates[index].strftime(clock_format) for index in ticks])
    axis.set_xlim(times[0] - 2.5 / 1440, times[-1] + 2.5 / 1440)
    axis.set(xlabel="Target time (local)", ylabel="Speed (mph)")
    axis.grid(axis="y", color="#e5e9ef")
    axis.legend(ncol=min(4, len(models) + 1), loc="lower center", bbox_to_anchor=(0.5, 1.01), frameon=False)
    figure.suptitle(title, fontsize=13)
    figure.savefig(path, dpi=150)


def plot_map(path: Path, rows: list[dict], title: str, note: str) -> None:
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator

    panels: dict[str, list[dict]] = {}
    for row in rows:
        panel = panels.setdefault(row["panel"], [])
        if row["latitude"] is not None:
            panel.append(row)
    columns = 2 if len(panels) == 4 else min(3, len(panels))
    height = (len(panels) + columns - 1) // columns
    figure = Figure(figsize=(3.5 * columns, 3.15 * height + 1.1), layout="constrained")
    layout = figure.add_gridspec(height + 1, columns, height_ratios=[0.15] + [1] * height)
    legend_axis = figure.add_subplot(layout[0, :])
    legend_axis.set_axis_off()
    shared_axis = None
    for index, (name, points) in enumerate(panels.items()):
        row, column = divmod(index, columns)
        axis = figure.add_subplot(layout[row + 1, column], sharex=shared_axis, sharey=shared_axis)
        if shared_axis is None:
            shared_axis = axis
            axis.xaxis.set_major_locator(MaxNLocator(nbins=4))
            axis.yaxis.set_major_locator(MaxNLocator(nbins=4))
        colors = [TRAFFIC_STYLES[TrafficState[point["traffic_state"].upper()]][1] for point in points]
        axis.scatter([point["longitude"] for point in points], [point["latitude"] for point in points],
                     c=colors, s=35, linewidths=0.35, edgecolors="white")
        axis.set_title(MODEL_LABELS[name], fontsize=11)
        axis.set_aspect("equal", adjustable="box")
        axis.ticklabel_format(style="plain", useOffset=False)
        axis.tick_params(labelsize=8, labelbottom=index + columns >= len(panels), labelleft=column == 0)
        axis.grid(color="#e5e9ef", zorder=0)
        axis.set_axisbelow(True)
    legend = [Line2D([], [], color=color, marker="o", linestyle="none", label=label)
              for label, color in TRAFFIC_STYLES.values()]
    legend_axis.legend(handles=legend, loc="center", ncol=4, frameon=False)
    figure.supxlabel("Longitude (°)")
    figure.supylabel("Latitude (°)")
    figure.suptitle(f"{title}\n{note}", fontsize=12)
    figure.savefig(path, dpi=150)
