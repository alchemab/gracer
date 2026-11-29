"""
Graphical abstract for the Bioinformatics Application Note.

    Sequences ─▶ GRACER (number · call genes · CDR/FR, any germline DB, pinned)
                 ─▶ AIRR table
    [43,500 seq/s]        [~1 GB RAM on 10 cores, any input size]        [0.3% deep J frameshifts accepted]

OUP's specification: 5:2 landscape, at least 5 x 2 in, sans-serif 12-16 pt,
editable PDF, no caption. Drawn at 10 x 4 in with every font at 24 pt or
more, so text stays at 12 pt or more when the figure is shown at the minimum
size. Text is kept as text (pdf.fonttype 42), so the PDF stays editable.
Figures are the paper's Table 2 values.

Usage (from benchmarks/):
    python qualitative/plot_graphical_abstract.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

PLOTS_DIR = Path(__file__).parent / "results" / "plots"

# Same palette as Figure 1 (plot_gracer_nw_schematic.py).
STAGE_COLOR = "#E8F1FB"
STAGE_EDGE = "#1E4A82"
CORE_COLOR = "#FFF4E1"
CORE_EDGE = "#B85F00"
DB_EDGE = "#2E7D32"
ARROW_COLOR = "#37474F"
INK = "#212121"

W, H = 10.0, 4.0  # inches; 5:2


def box(ax, x, y, w, h, face, edge, lw=2.5):
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0,rounding_size=0.12",
            lw=lw,
            facecolor=face,
            edgecolor=edge,
        )
    )


def arrow(ax, x0, x1, y):
    ax.add_patch(
        FancyArrowPatch(
            (x0, y), (x1, y), arrowstyle="-|>", mutation_scale=30, lw=3, color=ARROW_COLOR
        )
    )


def main() -> None:
    plt.rcParams.update(
        {"font.family": "Arial", "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none"}
    )
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")

    # ── top row: the pipeline ────────────────────────────────────────────────
    y0, h = 2.0, 1.85
    yc = y0 + h / 2
    box(ax, 0.2, y0 + 0.35, 1.85, h - 0.7, STAGE_COLOR, STAGE_EDGE)
    ax.text(1.125, yc, "Sequences", ha="center", va="center", fontsize=24, color=INK)
    arrow(ax, 2.1, 2.6, yc)
    box(ax, 2.65, y0, 4.7, h, CORE_COLOR, CORE_EDGE, lw=3)
    cx = 2.65 + 4.7 / 2
    ax.text(
        cx,
        y0 + h - 0.33,
        "GRACER",
        ha="center",
        va="center",
        fontsize=32,
        weight="bold",
        color=CORE_EDGE,
    )
    for dy, line in ((1.13, "number · call V(D)J genes"), (0.72, "annotate CDRs and FRs")):
        ax.text(cx, y0 + dy, line, ha="center", va="center", fontsize=24, color=INK)
    ax.text(
        cx,
        y0 + 0.3,
        "any germline DB, pinned",
        ha="center",
        va="center",
        fontsize=24,
        color=DB_EDGE,
        weight="bold",
    )
    arrow(ax, 7.4, 7.9, yc)
    box(ax, 7.95, y0 + 0.35, 1.85, h - 0.7, STAGE_COLOR, STAGE_EDGE)
    ax.text(8.875, yc, "AIRR table", ha="center", va="center", fontsize=24, color=INK)

    # ── bottom row: three headline numbers (Table 2) ─────────────────────────
    tiles = (
        ("up to 43,500", ("sequences/s", "on a laptop CPU")),
        ("~1 GB", ("RAM on 10 cores,", "any input size")),
        ("0.3%", ("deep J frameshifts", "accepted")),
    )
    tw, gap, ty, th = 3.05, 0.175, 0.15, 1.7
    for i, (big, lines) in enumerate(tiles):
        tx = 0.25 + i * (tw + gap)
        box(ax, tx, ty, tw, th, "white", STAGE_EDGE, lw=2)
        cx = tx + tw / 2
        ax.text(
            cx,
            ty + th - 0.4,
            big,
            ha="center",
            va="center",
            fontsize=30 if len(big) > 8 else 34,
            weight="bold",
            color=STAGE_EDGE,
        )
        for j, line in enumerate(lines):
            ax.text(
                cx,
                ty + 0.74 - j * 0.4,
                line,
                ha="center",
                va="center",
                fontsize=24,
                color=INK,
            )

    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    for ext, kw in (
        ("pdf", {}),
        ("png", {"dpi": 600}),
        ("tif", {"dpi": 600, "pil_kwargs": {"compression": "tiff_lzw"}}),
    ):
        fig.savefig(PLOTS_DIR / f"graphical_abstract.{ext}", facecolor="white", **kw)
    print(f"wrote {PLOTS_DIR}/graphical_abstract.pdf/.png/.tif")


if __name__ == "__main__":
    main()
