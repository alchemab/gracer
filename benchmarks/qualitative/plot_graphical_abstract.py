"""
Graphical abstract for the Bioinformatics Application Note.

    Sequences ─▶ GRACER (number · call genes, pinned germlines) ─▶ AIRR-style table
    [42,400 seq/s]        [<1 GB at any input size]        [0.3% frameshifted accepted]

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
    y0, h = 2.2, 1.6
    yc = y0 + h / 2
    box(ax, 0.25, y0 + 0.3, 2.1, h - 0.6, STAGE_COLOR, STAGE_EDGE)
    ax.text(1.3, yc, "Sequences", ha="center", va="center", fontsize=26, color=INK)
    arrow(ax, 2.4, 2.95, yc)
    box(ax, 3.0, y0, 4.0, h, CORE_COLOR, CORE_EDGE, lw=3)
    ax.text(
        5.0,
        y0 + h - 0.38,
        "GRACER",
        ha="center",
        va="center",
        fontsize=32,
        weight="bold",
        color=CORE_EDGE,
    )
    ax.text(5.0, yc - 0.08, "number · call genes", ha="center", va="center", fontsize=24, color=INK)
    ax.text(
        5.0,
        y0 + 0.3,
        "pinned germlines",
        ha="center",
        va="center",
        fontsize=24,
        color=DB_EDGE,
        weight="bold",
    )
    arrow(ax, 7.05, 7.6, yc)
    box(ax, 7.65, y0 + 0.3, 2.1, h - 0.6, STAGE_COLOR, STAGE_EDGE)
    ax.text(8.7, yc, "AIRR-style\ntable", ha="center", va="center", fontsize=26, color=INK)

    # ── bottom row: three headline numbers (Table 2) ─────────────────────────
    tiles = (
        ("up to 42,400", ("sequences/s", "on a laptop CPU")),
        ("<1 GB", ("memory at any", "input size")),
        ("0.3%", ("frameshifted", "accepted")),
    )
    tw, gap, ty, th = 3.05, 0.175, 0.15, 1.85
    for i, (big, lines) in enumerate(tiles):
        tx = 0.25 + i * (tw + gap)
        box(ax, tx, ty, tw, th, "white", STAGE_EDGE, lw=2)
        cx = tx + tw / 2
        ax.text(
            cx,
            ty + th - 0.42,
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
                ty + 0.78 - j * 0.42,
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
