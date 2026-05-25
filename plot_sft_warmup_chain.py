#!/usr/bin/env python3
"""Plot the continued SFT remask-head warmup chain: training_202152 -> training_207210."""

from __future__ import annotations

import ast
import csv
import html
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "logs" / "figures"
CSV_OUT = OUT_DIR / "sft_warmup_chain_202152_207210_metrics.csv"
SVG_OUT = OUT_DIR / "sft_warmup_chain_202152_207210_overview.svg"
SPLIT_SVGS = {
    "loss": OUT_DIR / "sft_warmup_chain_loss.svg",
    "classification": OUT_DIR / "sft_warmup_chain_classification.svg",
    "rates": OUT_DIR / "sft_warmup_chain_rates.svg",
    "score": OUT_DIR / "sft_warmup_chain_score_gap_lr.svg",
}

RUNS = [
    ("training_202152", ROOT / "logs" / "train_202152.out", 0),
    ("training_207210", ROOT / "logs" / "train_joint_sft_warmup_207210.out", 500),
]

PALETTE = ["#2f6f9f", "#c94f44", "#4f8f55", "#7a5aa6", "#d08a28"]


def parse_out(path: Path, run_name: str, offset: int) -> list[dict[str, float | str]]:
    rows: list[dict[str, float | str]] = []
    for line in path.read_text().splitlines():
        text = line.strip()
        if not (text.startswith("{'") and text.endswith("}")):
            continue
        row = ast.literal_eval(text)
        if "loss" not in row:
            continue
        local_step = len(rows) * 5 + 5
        row["run"] = run_name
        row["local_step"] = local_step
        row["step"] = offset + local_step
        rows.append(row)
    return rows


def write_csv(rows: list[dict[str, float | str]]) -> None:
    keys = ["run", "local_step", "step"]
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
        if value >= lo - step * 0.25:
            vals.append(round(value, 10))
        value += step
    return vals


def fmt(value: float) -> str:
    if abs(value) >= 100 or float(value).is_integer():
        return f"{value:.0f}"
    if abs(value) >= 1:
        return f"{value:.1f}"
    return f"{value:.2f}".rstrip("0").rstrip(".")


class Svg:
    def __init__(self, width: int, height: int) -> None:
        self.parts = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
            "<style>"
            "text{font-family:Arial,Helvetica,sans-serif;fill:#1f2933}"
            ".title{font-size:22px;font-weight:700}.sub{font-size:12px;fill:#52616b}"
            ".pt{font-size:14px;font-weight:700}.tick{font-size:10px;fill:#52616b}"
            ".legend{font-size:11px}.axis{stroke:#334e68;stroke-width:1}.grid{stroke:#d9e2ec;stroke-width:1}"
            ".sep{stroke:#111827;stroke-width:1.3;stroke-dasharray:6 5}.note{font-size:11px;fill:#334e68}"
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


def extent(values: list[float], lo: float | None = None, hi: float | None = None) -> tuple[float, float]:
    if lo is None:
        lo = min(values)
    if hi is None:
        hi = max(values)
    if math.isclose(lo, hi):
        return lo - 1, hi + 1
    pad = (hi - lo) * 0.08
    return lo - pad, hi + pad


def draw_panel(
    svg: Svg,
    rows: list[dict[str, float | str]],
    x: int,
    y: int,
    w: int,
    h: int,
    title: str,
    series: list[tuple[str, str]],
    y_label: str,
    y_min: float | None = None,
    y_max: float | None = None,
) -> None:
    px, py = x + 58, y + 34
    pw, ph = w - 76, h - 74
    x_min, x_max = 5.0, 750.0
    values = [float(r[key]) for key, _ in series for r in rows if key in r]
    y_lo, y_hi = extent(values, y_min, y_max)

    def sx(v: float) -> float:
        return px + (v - x_min) / (x_max - x_min) * pw

    def sy(v: float) -> float:
        return py + ph - (v - y_lo) / (y_hi - y_lo) * ph

    svg.add(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="#fbfcfd" stroke="#d9e2ec"/>')
    svg.text(x + 12, y + 22, title, "pt")
    svg.text(x + 12, y + 45, y_label, "tick")
    svg.text(x + 14, y + h - 16, "cumulative training step", "tick")

    for t in ticks(x_min, x_max, 6):
        tx = sx(t)
        svg.add(f'<line x1="{tx:.2f}" y1="{py}" x2="{tx:.2f}" y2="{py + ph}" class="grid"/>')
        svg.text(tx, py + ph + 18, fmt(t), "tick", "middle")
    for t in ticks(y_lo, y_hi, 5):
        ty = sy(t)
        svg.add(f'<line x1="{px}" y1="{ty:.2f}" x2="{px + pw}" y2="{ty:.2f}" class="grid"/>')
        svg.text(px - 8, ty + 3, fmt(t), "tick", "end")

    svg.add(f'<line x1="{px}" y1="{py}" x2="{px}" y2="{py + ph}" class="axis"/>')
    svg.add(f'<line x1="{px}" y1="{py + ph}" x2="{px + pw}" y2="{py + ph}" class="axis"/>')
    sep_x = sx(500)
    svg.add(f'<line x1="{sep_x:.2f}" y1="{py}" x2="{sep_x:.2f}" y2="{py + ph}" class="sep"/>')
    svg.text(sep_x + 5, py + 12, "start training_207210", "tick")

    for idx, (key, label) in enumerate(series):
        color = PALETTE[idx % len(PALETTE)]
        pts = [(sx(float(r["step"])), sy(float(r[key]))) for r in rows if key in r]
        path = " ".join(("M" if i == 0 else "L") + f"{a:.2f},{b:.2f}" for i, (a, b) in enumerate(pts))
        svg.add(f'<path d="{path}" fill="none" stroke="{color}" stroke-width="2.1" stroke-linejoin="round"/>')
        for a, b in pts[:: max(len(pts) // 35, 1)]:
            svg.add(f'<circle cx="{a:.2f}" cy="{b:.2f}" r="2.2" fill="{color}"/>')
        lx, ly = x + w - 155, y + 18 + idx * 15
        svg.add(f'<line x1="{lx}" y1="{ly}" x2="{lx + 18}" y2="{ly}" stroke="{color}" stroke-width="2.1"/>')
        svg.text(lx + 24, ly + 4, label, "legend")


def draw_svg(rows: list[dict[str, float | str]]) -> None:
    svg = Svg(1200, 760)
    svg.text(42, 38, "SFT Remask-Head Warmup Chain: training_202152 -> training_207210", "title")
    svg.text(42, 58, "training_207210 starts from checkpoint/training_202152; cumulative step keeps the two logs connected.", "sub")
    draw_panel(svg, rows, 40, 86, 540, 250, "Losses", [("loss", "total loss"), ("weighted_diffusion_loss", "diffusion loss"), ("remask_loss", "remask loss")], "loss")
    draw_panel(svg, rows, 620, 86, 540, 250, "Remask Classification", [("remask_f1", "F1"), ("remask_precision", "precision"), ("remask_recall", "recall")], "rate", 0.45, 0.75)
    draw_panel(svg, rows, 40, 374, 540, 250, "Remask Rates", [("remask_target_rate", "target rate"), ("remask_pred_rate", "pred rate")], "rate", 0.35, 0.55)
    draw_panel(svg, rows, 620, 374, 540, 250, "Score Separation / LR", [("remask_score_gap", "score gap"), ("learning_rate_scaled", "learning rate x1e5")], "value", 0, 0.25)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    SVG_OUT.write_text(svg.finish())


def draw_split_chart(
    rows: list[dict[str, float | str]],
    path: Path,
    title: str,
    series: list[tuple[str, str]],
    y_label: str,
    y_min: float,
    y_max: float,
    note: str = "",
) -> None:
    svg = Svg(1040, 520)
    svg.text(42, 36, title, "title")
    svg.text(
        42,
        56,
        "Fixed y-scale; lines are intentionally broken at the training_202152 -> training_207210 boundary.",
        "sub",
    )
    if note:
        svg.text(42, 74, note, "sub")

    x, y, w, h = 54, 98, 930, 342
    px, py = x + 62, y + 18
    pw, ph = w - 84, h - 58
    x_min, x_max = 5.0, 750.0

    def sx(v: float) -> float:
        return px + (v - x_min) / (x_max - x_min) * pw

    def sy(v: float) -> float:
        return py + ph - (v - y_min) / (y_max - y_min) * ph

    svg.add(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="#fbfcfd" stroke="#d9e2ec"/>')
    svg.add(f'<rect x="{px}" y="{py}" width="{sx(500) - px:.2f}" height="{ph}" fill="#e8f4fb" opacity="0.26"/>')
    svg.add(f'<rect x="{sx(500):.2f}" y="{py}" width="{px + pw - sx(500):.2f}" height="{ph}" fill="#fff4e5" opacity="0.34"/>')
    svg.text(px + 8, py + 15, "training_202152", "note")
    svg.text(sx(500) + 8, py + 15, "training_207210", "note")
    svg.text(x + 12, y + 42, y_label, "tick")
    svg.text(x + 14, y + h - 14, "cumulative training step", "tick")

    for t in ticks(x_min, x_max, 7):
        tx = sx(t)
        svg.add(f'<line x1="{tx:.2f}" y1="{py}" x2="{tx:.2f}" y2="{py + ph}" class="grid"/>')
        svg.text(tx, py + ph + 18, fmt(t), "tick", "middle")
    for t in ticks(y_min, y_max, 6):
        ty = sy(t)
        svg.add(f'<line x1="{px}" y1="{ty:.2f}" x2="{px + pw}" y2="{ty:.2f}" class="grid"/>')
        svg.text(px - 8, ty + 3, fmt(t), "tick", "end")

    sep_x = sx(500)
    svg.add(f'<line x1="{px}" y1="{py}" x2="{px}" y2="{py + ph}" class="axis"/>')
    svg.add(f'<line x1="{px}" y1="{py + ph}" x2="{px + pw}" y2="{py + ph}" class="axis"/>')
    svg.add(f'<line x1="{sep_x:.2f}" y1="{py}" x2="{sep_x:.2f}" y2="{py + ph}" class="sep"/>')

    for idx, (key, label) in enumerate(series):
        color = PALETTE[idx % len(PALETTE)]
        for run in ("training_202152", "training_207210"):
            run_rows = [r for r in rows if r["run"] == run and key in r and r[key] != ""]
            pts = [(sx(float(r["step"])), sy(float(r[key]))) for r in run_rows]
            if not pts:
                continue
            path_data = " ".join(("M" if i == 0 else "L") + f"{a:.2f},{b:.2f}" for i, (a, b) in enumerate(pts))
            svg.add(f'<path d="{path_data}" fill="none" stroke="{color}" stroke-width="2.2" stroke-linejoin="round"/>')
            stride = max(len(pts) // 28, 1)
            for a, b in pts[::stride]:
                svg.add(f'<circle cx="{a:.2f}" cy="{b:.2f}" r="2.3" fill="{color}"/>')
        lx, ly = x + w - 190, y + 24 + idx * 17
        svg.add(f'<line x1="{lx}" y1="{ly}" x2="{lx + 22}" y2="{ly}" stroke="{color}" stroke-width="2.2"/>')
        svg.text(lx + 28, ly + 4, label, "legend")

    path.write_text(svg.finish())


def draw_split_svgs(rows: list[dict[str, float | str]]) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    draw_split_chart(
        rows,
        SPLIT_SVGS["loss"],
        "SFT Warmup Chain: Loss Metrics",
        [("loss", "total loss"), ("weighted_diffusion_loss", "diffusion loss"), ("remask_loss", "remask loss")],
        "loss",
        0.0,
        0.5,
        "The large level shift at step 500 is present in the logs and coincides with a changed remask supervision setup.",
    )
    draw_split_chart(
        rows,
        SPLIT_SVGS["classification"],
        "SFT Warmup Chain: Remask Classification",
        [("remask_f1", "F1"), ("remask_precision", "precision"), ("remask_recall", "recall")],
        "rate",
        0.0,
        1.0,
    )
    draw_split_chart(
        rows,
        SPLIT_SVGS["rates"],
        "SFT Warmup Chain: Target vs Predicted Remask Rate",
        [("remask_target_rate", "target rate"), ("remask_pred_rate", "pred rate")],
        "rate",
        0.0,
        1.0,
    )
    draw_split_chart(
        rows,
        SPLIT_SVGS["score"],
        "SFT Warmup Chain: Score Separation and LR",
        [("remask_score_gap", "score gap"), ("learning_rate_scaled", "learning rate x1e5")],
        "value",
        0.0,
        0.25,
    )


def main() -> None:
    rows: list[dict[str, float | str]] = []
    for name, path, offset in RUNS:
        rows.extend(parse_out(path, name, offset))
    for row in rows:
        row["learning_rate_scaled"] = float(row["learning_rate"]) * 1e5
    write_csv(rows)
    draw_svg(rows)
    draw_split_svgs(rows)
    print(f"wrote {CSV_OUT}")
    print(f"wrote {SVG_OUT}")
    for path in SPLIT_SVGS.values():
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
