#!/usr/bin/env python3
"""Plot separate charts for the latest remask warmup run."""

from __future__ import annotations

import ast
import csv
import html
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parent
RUN_ID = "212795"
TRAIN_LOG = ROOT / "logs" / f"train_joint_sft_warmup_{RUN_ID}.out"
OUT_DIR = ROOT / "logs" / "figures"
CSV_OUT = OUT_DIR / f"remask_run_{RUN_ID}_metrics.csv"
SVG_OUT = {
    "loss": OUT_DIR / f"remask_run_{RUN_ID}_loss.svg",
    "precision": OUT_DIR / f"remask_run_{RUN_ID}_precision.svg",
    "gap": OUT_DIR / f"remask_run_{RUN_ID}_score_gap.svg",
}

PALETTE = ["#2f6f9f", "#c94f44", "#4f8f55", "#7a5aa6"]


def parse_out(path: Path) -> list[dict[str, float]]:
    rows: list[dict[str, float]] = []
    for line in path.read_text().splitlines():
        text = line.strip()
        if not (text.startswith("{'") and text.endswith("}")):
            continue
        row = ast.literal_eval(text)
        if "loss" not in row:
            continue
        row["step"] = len(rows) * 5 + 5
        rows.append(row)
    return rows


def write_csv(rows: list[dict[str, float]]) -> None:
    keys = ["step"]
    for row in rows:
        for key in row:
            if key not in keys:
                keys.append(key)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with CSV_OUT.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def ticks(lo: float, hi: float, count: int = 5) -> list[float]:
    if math.isclose(lo, hi):
        return [lo]
    raw = (hi - lo) / max(count - 1, 1)
    mag = 10 ** math.floor(math.log10(abs(raw)))
    unit = raw / mag
    step = mag if unit <= 1 else 2 * mag if unit <= 2 else 5 * mag if unit <= 5 else 10 * mag
    start = math.floor(lo / step) * step
    vals = []
    value = start
    while value <= hi + step * 0.5:
        if value >= lo - step * 0.25 and value <= hi + 1e-9:
            vals.append(round(value, 10))
        value += step
    if vals and vals[-1] < hi and not math.isclose(vals[-1], hi):
        vals.append(round(hi, 10))
    return vals


def fmt(value: float) -> str:
    if abs(value) >= 100 or float(value).is_integer():
        return f"{value:.0f}"
    if abs(value) >= 1:
        return f"{value:.1f}"
    return f"{value:.2f}".rstrip("0").rstrip(".")


def extent(values: list[float], pad: float = 0.08) -> tuple[float, float]:
    lo, hi = min(values), max(values)
    if math.isclose(lo, hi):
        return lo - 1.0, hi + 1.0
    delta = (hi - lo) * pad
    return lo - delta, hi + delta


class Svg:
    def __init__(self, width: int, height: int) -> None:
        self.parts = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
            "<style>"
            "text{font-family:Arial,Helvetica,sans-serif;fill:#1f2933}"
            ".title{font-size:22px;font-weight:700}.sub{font-size:12px;fill:#52616b}"
            ".axis{stroke:#334e68;stroke-width:1}.grid{stroke:#d9e2ec;stroke-width:1}"
            ".tick{font-size:10px;fill:#52616b}.legend{font-size:11px}"
            "</style>",
            '<rect width="100%" height="100%" fill="#ffffff"/>',
        ]

    def add(self, part: str) -> None:
        self.parts.append(part)

    def text(self, x: float, y: float, value: str, cls: str = "", anchor: str = "start") -> None:
        class_attr = f' class="{cls}"' if cls else ""
        self.add(f'<text x="{x:.2f}" y="{y:.2f}" text-anchor="{anchor}"{class_attr}>{html.escape(value)}</text>')

    def finish(self) -> str:
        return "\n".join(self.parts + ["</svg>\n"])


def draw_chart(
    rows: list[dict[str, float]],
    path: Path,
    title: str,
    series: list[tuple[str, str]],
    y_label: str,
    y_min: float | None = None,
    y_max: float | None = None,
    legend_pos: str = "right",
) -> None:
    svg = Svg(1040, 520)
    svg.text(42, 36, title, "title")
    svg.text(42, 56, f"Run {RUN_ID}; x-axis is training step from train_joint_sft_warmup_{RUN_ID}.out.", "sub")

    x, y, w, h = 54, 98, 930, 342
    px, py = x + 62, y + 18
    pw, ph = w - 84, h - 58
    x_min, x_max = float(rows[0]["step"]), float(rows[-1]["step"])
    values = [float(r[key]) for key, _ in series for r in rows if key in r]
    if y_min is None or y_max is None:
        auto_lo, auto_hi = extent(values)
        y_min = auto_lo if y_min is None else y_min
        y_max = auto_hi if y_max is None else y_max

    def sx(v: float) -> float:
        return px + (v - x_min) / (x_max - x_min) * pw

    def sy(v: float) -> float:
        return py + ph - (v - y_min) / (y_max - y_min) * ph

    svg.add(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="#fbfcfd" stroke="#d9e2ec"/>')
    svg.text(x + 12, y + 42, y_label, "tick")
    svg.text(x + 14, y + h - 14, "training step", "tick")

    x_ticks = ticks(x_min, x_max, 7)
    for idx, t in enumerate(x_ticks):
        tx = sx(t)
        svg.add(f'<line x1="{tx:.2f}" y1="{py}" x2="{tx:.2f}" y2="{py + ph}" class="grid"/>')
        if idx == 0:
            anchor = "start"
        elif idx == len(x_ticks) - 1:
            anchor = "end"
        else:
            anchor = "middle"
        svg.text(tx, py + ph + 18, fmt(t), "tick", anchor)
    for t in ticks(y_min, y_max, 6):
        ty = sy(t)
        svg.add(f'<line x1="{px}" y1="{ty:.2f}" x2="{px + pw}" y2="{ty:.2f}" class="grid"/>')
        svg.text(px - 8, ty + 3, fmt(t), "tick", "end")

    svg.add(f'<line x1="{px}" y1="{py}" x2="{px}" y2="{py + ph}" class="axis"/>')
    svg.add(f'<line x1="{px}" y1="{py + ph}" x2="{px + pw}" y2="{py + ph}" class="axis"/>')

    for idx, (key, label) in enumerate(series):
        color = PALETTE[idx % len(PALETTE)]
        pts = [(sx(float(r["step"])), sy(float(r[key]))) for r in rows if key in r]
        path_data = " ".join(("M" if i == 0 else "L") + f"{a:.2f},{b:.2f}" for i, (a, b) in enumerate(pts))
        svg.add(f'<path d="{path_data}" fill="none" stroke="{color}" stroke-width="2.2" stroke-linejoin="round"/>')
        stride = max(len(pts) // 28, 1)
        for a, b in pts[::stride]:
            svg.add(f'<circle cx="{a:.2f}" cy="{b:.2f}" r="2.3" fill="{color}"/>')
        if legend_pos == "left":
            lx = px + 14
        else:
            lx = x + w - 190
        ly = y + 24 + idx * 17
        svg.add(f'<line x1="{lx}" y1="{ly}" x2="{lx + 22}" y2="{ly}" stroke="{color}" stroke-width="2.2"/>')
        svg.text(lx + 28, ly + 4, label, "legend")

    path.write_text(svg.finish())


def main() -> None:
    rows = parse_out(TRAIN_LOG)
    if not rows:
        raise SystemExit(f"No metric rows found in {TRAIN_LOG}")
    write_csv(rows)
    draw_chart(
        rows,
        SVG_OUT["loss"],
        title="Remask Warmup Loss",
        series=[("remask_loss", "remask loss")],
        y_label="loss",
    )
    draw_chart(
        rows,
        SVG_OUT["precision"],
        title="Remask Warmup Precision/Recall",
        series=[("remask_precision", "precision"), ("remask_recall", "recall"), ("remask_f1", "f1")],
        y_label="rate",
        y_min=0.0,
        y_max=0.4,
        legend_pos="left",
    )
    draw_chart(
        rows,
        SVG_OUT["gap"],
        title="Remask Warmup Score Gap",
        series=[("remask_score_gap", "score gap"), ("remask_pos_score_mean", "pos mean"), ("remask_neg_score_mean", "neg mean")],
        y_label="score",
        legend_pos="left",
    )
    print(CSV_OUT)
    for item in SVG_OUT.values():
        print(item)


if __name__ == "__main__":
    main()
