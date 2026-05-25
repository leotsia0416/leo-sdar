#!/usr/bin/env python3
"""Plot representative metrics for the rollback-depth remask warmup run.

This intentionally uses only the Python standard library so it can run in the
current environment without matplotlib.
"""

from __future__ import annotations

import ast
import csv
import html
import math
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parent
TRAIN_LOG = ROOT / "logs" / "train_rollback_depth_210039.out"
OUT_DIR = ROOT / "logs" / "figures"
CSV_OUT = OUT_DIR / "remask_warmup_210039_metrics.csv"
SVG_OUT = OUT_DIR / "remask_warmup_210039_overview.svg"

EVAL_POINTS = [
    {"step": 50, "name": "baseline", "accuracy": 55.80},
    {"step": 50, "name": "gap remask", "accuracy": 59.44},
]


PALETTE = [
    "#2f6f9f",
    "#c94f44",
    "#4f8f55",
    "#7a5aa6",
    "#d08a28",
    "#5a6b73",
]


def parse_train_log(path: Path) -> list[dict[str, float]]:
    rows: list[dict[str, float]] = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if not (line.startswith("{'") and line.endswith("}")):
            continue
        row = ast.literal_eval(line)
        if "loss" not in row:
            continue
        row["step"] = len(rows) * 5 + 5
        rows.append(row)
    return rows


def schedule_value(step: float, schedule: list[tuple[int, float]]) -> float:
    value = schedule[0][1]
    for boundary, candidate in schedule:
        if step >= boundary:
            value = candidate
    return value


def add_schedules(rows: list[dict[str, float]]) -> None:
    threshold = [(0, 0.30), (38, 0.45), (88, 0.55)]
    remask_loss_weight = [(0, 0.07), (38, 0.04), (63, 0.01), (88, 0.0)]
    grpo_loss_weight = [(0, 0.0), (38, 0.10), (63, 0.20), (88, 0.30)]
    for row in rows:
        step = row["step"]
        row["scheduled_remask_threshold"] = schedule_value(step, threshold)
        row["scheduled_remask_loss_weight"] = schedule_value(step, remask_loss_weight)
        row["scheduled_grpo_loss_weight"] = schedule_value(step, grpo_loss_weight)


def write_csv(rows: list[dict[str, float]], path: Path) -> None:
    keys: list[str] = []
    for key in ["step"]:
        if key not in keys:
            keys.append(key)
    for row in rows:
        for key in row:
            if key not in keys:
                keys.append(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def nice_ticks(lo: float, hi: float, count: int = 5) -> list[float]:
    if math.isclose(lo, hi):
        return [lo]
    span = hi - lo
    raw = span / max(count - 1, 1)
    magnitude = 10 ** math.floor(math.log10(abs(raw)))
    residual = raw / magnitude
    if residual <= 1:
        step = magnitude
    elif residual <= 2:
        step = 2 * magnitude
    elif residual <= 5:
        step = 5 * magnitude
    else:
        step = 10 * magnitude
    start = math.floor(lo / step) * step
    ticks = []
    value = start
    while value <= hi + step * 0.5:
        if value >= lo - step * 0.25:
            ticks.append(round(value, 10))
        value += step
    return ticks


def fmt_tick(value: float) -> str:
    if abs(value) >= 100 or float(value).is_integer():
        return f"{value:.0f}"
    if abs(value) >= 1:
        return f"{value:.1f}"
    return f"{value:.2f}".rstrip("0").rstrip(".")


class Svg:
    def __init__(self, width: int, height: int) -> None:
        self.width = width
        self.height = height
        self.parts: list[str] = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
            "<style>"
            "text{font-family:Arial,Helvetica,sans-serif;fill:#1f2933}"
            ".title{font-size:22px;font-weight:700}"
            ".subtitle{font-size:12px;fill:#52616b}"
            ".panel-title{font-size:14px;font-weight:700}"
            ".axis{stroke:#334e68;stroke-width:1}"
            ".grid{stroke:#d9e2ec;stroke-width:1}"
            ".schedule{stroke:#8a9299;stroke-width:1;stroke-dasharray:5 4}"
            ".legend{font-size:11px}"
            ".tick{font-size:10px;fill:#52616b}"
            ".note{font-size:11px;fill:#334e68}"
            "</style>",
            '<rect width="100%" height="100%" fill="#ffffff"/>',
        ]

    def add(self, text: str) -> None:
        self.parts.append(text)

    def text(self, x: float, y: float, value: str, cls: str = "", anchor: str = "start") -> None:
        class_attr = f' class="{cls}"' if cls else ""
        self.add(
            f'<text x="{x:.2f}" y="{y:.2f}" text-anchor="{anchor}"{class_attr}>{html.escape(value)}</text>'
        )

    def finish(self) -> str:
        return "\n".join(self.parts + ["</svg>\n"])


def scale(values: list[float], lo: float | None = None, hi: float | None = None, pad: float = 0.08) -> tuple[float, float]:
    finite = [v for v in values if v is not None and math.isfinite(v)]
    if lo is None:
        lo = min(finite)
    if hi is None:
        hi = max(finite)
    if math.isclose(lo, hi):
        return lo - 1, hi + 1
    span = hi - lo
    return lo - span * pad, hi + span * pad


def path_for(points: list[tuple[float, float]]) -> str:
    return " ".join(("M" if i == 0 else "L") + f"{x:.2f},{y:.2f}" for i, (x, y) in enumerate(points))


def draw_panel(
    svg: Svg,
    rows: list[dict[str, float]],
    x: int,
    y: int,
    w: int,
    h: int,
    title: str,
    series: list[tuple[str, str]],
    y_label: str,
    y_min: float | None = None,
    y_max: float | None = None,
    schedule_lines: bool = True,
) -> None:
    plot_x, plot_y = x + 54, y + 34
    plot_w, plot_h = w - 72, h - 74
    steps = [float(r["step"]) for r in rows]
    x_min, x_max = min(steps), max(steps)
    y_values = [float(r[key]) for key, _ in series for r in rows if key in r]
    y_lo, y_hi = scale(y_values, y_min, y_max)

    def sx(value: float) -> float:
        return plot_x + (value - x_min) / (x_max - x_min) * plot_w

    def sy(value: float) -> float:
        return plot_y + plot_h - (value - y_lo) / (y_hi - y_lo) * plot_h

    svg.add(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="#fbfcfd" stroke="#d9e2ec"/>')
    svg.text(x + 12, y + 22, title, "panel-title")
    svg.text(x + 14, y + h - 16, "training step", "tick")
    svg.text(x + 12, y + 45, y_label, "tick")

    for tick in nice_ticks(x_min, x_max, 6):
        tx = sx(tick)
        svg.add(f'<line x1="{tx:.2f}" y1="{plot_y}" x2="{tx:.2f}" y2="{plot_y + plot_h}" class="grid"/>')
        svg.add(f'<line x1="{tx:.2f}" y1="{plot_y + plot_h}" x2="{tx:.2f}" y2="{plot_y + plot_h + 4}" class="axis"/>')
        svg.text(tx, plot_y + plot_h + 18, fmt_tick(tick), "tick", "middle")
    for tick in nice_ticks(y_lo, y_hi, 5):
        ty = sy(tick)
        svg.add(f'<line x1="{plot_x}" y1="{ty:.2f}" x2="{plot_x + plot_w}" y2="{ty:.2f}" class="grid"/>')
        svg.add(f'<line x1="{plot_x - 4}" y1="{ty:.2f}" x2="{plot_x}" y2="{ty:.2f}" class="axis"/>')
        svg.text(plot_x - 8, ty + 3, fmt_tick(tick), "tick", "end")

    svg.add(f'<line x1="{plot_x}" y1="{plot_y}" x2="{plot_x}" y2="{plot_y + plot_h}" class="axis"/>')
    svg.add(f'<line x1="{plot_x}" y1="{plot_y + plot_h}" x2="{plot_x + plot_w}" y2="{plot_y + plot_h}" class="axis"/>')

    if schedule_lines:
        for boundary, label in [(38, "GRPO on"), (63, "GRPO 0.20")]:
            if x_min <= boundary <= x_max:
                bx = sx(boundary)
                svg.add(f'<line x1="{bx:.2f}" y1="{plot_y}" x2="{bx:.2f}" y2="{plot_y + plot_h}" class="schedule"/>')
                svg.text(bx + 4, plot_y + 12, label, "tick")

    legend_x = x + w - 150
    legend_y = y + 18
    for idx, (key, label) in enumerate(series):
        color = PALETTE[idx % len(PALETTE)]
        points = [(sx(float(r["step"])), sy(float(r[key]))) for r in rows if key in r]
        if len(points) == 1:
            px, py = points[0]
            svg.add(f'<circle cx="{px:.2f}" cy="{py:.2f}" r="3.5" fill="{color}"/>')
        elif points:
            svg.add(
                f'<path d="{path_for(points)}" fill="none" stroke="{color}" stroke-width="2.2" stroke-linejoin="round"/>'
            )
            for px, py in points:
                svg.add(f'<circle cx="{px:.2f}" cy="{py:.2f}" r="2.4" fill="{color}"/>')
        ly = legend_y + idx * 15
        svg.add(f'<line x1="{legend_x}" y1="{ly:.2f}" x2="{legend_x + 18}" y2="{ly:.2f}" stroke="{color}" stroke-width="2.2"/>')
        svg.text(legend_x + 24, ly + 4, label, "legend")


def draw_eval_panel(svg: Svg, x: int, y: int, w: int, h: int) -> None:
    plot_x, plot_y = x + 60, y + 34
    plot_w, plot_h = w - 78, h - 74
    y_lo, y_hi = 50.0, 62.0

    def sy(value: float) -> float:
        return plot_y + plot_h - (value - y_lo) / (y_hi - y_lo) * plot_h

    svg.add(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="#fbfcfd" stroke="#d9e2ec"/>')
    svg.text(x + 12, y + 22, "Eval at checkpoint-50", "panel-title")
    svg.text(x + 14, y + h - 16, "training step = 50", "tick")
    svg.text(x + 12, y + 45, "GSM8K accuracy (%)", "tick")

    for tick in nice_ticks(y_lo, y_hi, 5):
        ty = sy(tick)
        svg.add(f'<line x1="{plot_x}" y1="{ty:.2f}" x2="{plot_x + plot_w}" y2="{ty:.2f}" class="grid"/>')
        svg.text(plot_x - 8, ty + 3, fmt_tick(tick), "tick", "end")
    svg.add(f'<line x1="{plot_x}" y1="{plot_y}" x2="{plot_x}" y2="{plot_y + plot_h}" class="axis"/>')
    svg.add(f'<line x1="{plot_x}" y1="{plot_y + plot_h}" x2="{plot_x + plot_w}" y2="{plot_y + plot_h}" class="axis"/>')

    center = plot_x + plot_w * 0.55
    bar_w = 46
    offsets = [-32, 32]
    for idx, point in enumerate(EVAL_POINTS):
        bx = center + offsets[idx] - bar_w / 2
        by = sy(point["accuracy"])
        bh = plot_y + plot_h - by
        color = PALETTE[idx]
        svg.add(f'<rect x="{bx:.2f}" y="{by:.2f}" width="{bar_w}" height="{bh:.2f}" fill="{color}" opacity="0.88"/>')
        svg.text(bx + bar_w / 2, by - 7, f'{point["accuracy"]:.2f}', "note", "middle")
        svg.text(bx + bar_w / 2, plot_y + plot_h + 18, point["name"], "tick", "middle")

    delta = EVAL_POINTS[1]["accuracy"] - EVAL_POINTS[0]["accuracy"]
    svg.text(plot_x + plot_w - 4, plot_y + 18, f"+{delta:.2f} pts", "note", "end")


def draw_svg(rows: list[dict[str, float]], path: Path) -> None:
    svg = Svg(1200, 860)
    svg.text(42, 38, "Rollback Depth Pipeline 210039: Stage1 Remask Warmup", "title")
    svg.text(
        42,
        58,
        "Representative metrics from train_rollback_depth_210039.out; x-axis is training step. Eval uses active rerun job 210857.",
        "subtitle",
    )

    draw_panel(
        svg,
        rows,
        40,
        86,
        540,
        250,
        "Training losses",
        [
            ("loss", "total loss"),
            ("weighted_diffusion_loss", "diffusion loss"),
            ("remask_loss", "remask loss"),
        ],
        "loss",
    )
    draw_panel(
        svg,
        rows,
        620,
        86,
        540,
        250,
        "Remask head behavior",
        [
            ("remask_target_rate", "target rate"),
            ("remask_pred_rate", "pred rate"),
            ("remask_f1", "F1"),
            ("remask_precision", "precision"),
        ],
        "rate",
        y_min=0,
        y_max=0.55,
    )
    draw_panel(
        svg,
        rows,
        40,
        374,
        540,
        250,
        "GRPO reward signal",
        [
            ("grpo_baseline_reward", "baseline reward"),
            ("grpo_remask_reward", "remask reward"),
            ("grpo_reward_gain", "reward gain"),
        ],
        "reward",
        y_min=0,
        y_max=1.12,
    )
    draw_panel(
        svg,
        rows,
        620,
        374,
        540,
        250,
        "Search / rollout behavior",
        [
            ("grpo_better_branch_rate", "better branch rate"),
            ("grpo_worse_branch_rate", "worse branch rate"),
            ("grpo_remask_rate", "remask rate"),
            ("grpo_branch_entropy_scaled", "branch entropy / 10"),
        ],
        "rate",
        y_min=0,
        y_max=0.65,
    )
    draw_eval_panel(svg, 40, 662, 540, 160)
    draw_panel(
        svg,
        rows,
        620,
        662,
        540,
        160,
        "Schedules",
        [
            ("scheduled_remask_threshold", "threshold"),
            ("scheduled_remask_loss_weight", "remask loss weight"),
            ("scheduled_grpo_loss_weight", "GRPO loss weight"),
        ],
        "value",
        y_min=0,
        y_max=0.6,
    )

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(svg.finish())


def main() -> None:
    rows = parse_train_log(TRAIN_LOG)
    if not rows:
        raise SystemExit(f"No metric rows parsed from {TRAIN_LOG}")
    for row in rows:
        if "grpo_branch_entropy" in row:
            row["grpo_branch_entropy_scaled"] = row["grpo_branch_entropy"] / 10.0
    add_schedules(rows)
    write_csv(rows, CSV_OUT)
    draw_svg(rows, SVG_OUT)
    print(f"wrote {CSV_OUT}")
    print(f"wrote {SVG_OUT}")


if __name__ == "__main__":
    main()
