"""
Figure 1 — GRACER pipeline overview.

    Sequences ─┬─▶ HMMER      ─┬─▶ Annotate ─▶ AIRR-style table
               ├─▶ Profile NW ─┘                   ▲
               └─▶ IgBLAST ┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┘ (bypasses numbering)

The pinned germline database feeds all three backends. HMMER and profile NW
share the numbering + germline phase; IgBLAST returns its own calls and skips
it. Drawn at print width (7 in) so font sizes are what the reader sees.

Usage (from benchmarks/):
    python qualitative/plot_gracer_nw_schematic.py
"""

from __future__ import annotations

import io
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402
from PIL import Image  # noqa: E402

PLOTS_DIR = Path(__file__).parent / "results" / "plots"

# Publication palette.
STAGE_COLOR = "#E8F1FB"  # pale blue for shared pipeline stages
STAGE_EDGE = "#1E4A82"  # deep blue border
BACKEND_COLOR = "#FFF4E1"  # pale amber for the alignment backends
BACKEND_EDGE = "#B85F00"  # deep amber border
DB_COLOR = "#E8F5E9"  # pale green for the germline database
DB_EDGE = "#2E7D32"
ARROW_COLOR = "#37474F"
INK = "#212121"
MUTED = "#546E7A"


def save_tiff(fig, out: Path, dpi: int = 1200, **kw) -> None:
    """Write an RGB, LZW-compressed TIFF (matplotlib's own TIFF keeps alpha)."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, **kw)
    Image.open(buf).convert("RGB").save(out, compression="tiff_lzw", dpi=(dpi, dpi))


def draw_box(
    ax,
    x,
    y,
    w,
    h,
    title,
    body=None,
    facecolor=STAGE_COLOR,
    edgecolor=STAGE_EDGE,
    title_size=10,
    body_size=8.5,
):
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0,rounding_size=0.08",
            lw=1.3,
            ec=edgecolor,
            fc=facecolor,
        )
    )
    if body:
        ax.text(
            x + w / 2,
            y + h * 0.66,
            title,
            ha="center",
            va="center",
            fontsize=title_size,
            fontweight="bold",
            color=edgecolor,
        )
        ax.text(
            x + w / 2,
            y + h * 0.30,
            body,
            ha="center",
            va="center",
            fontsize=body_size,
            color=INK,
            linespacing=1.25,
        )
    else:
        ax.text(
            x + w / 2,
            y + h / 2,
            title,
            ha="center",
            va="center",
            fontsize=title_size,
            fontweight="bold",
            color=edgecolor,
        )


def draw_arrow(ax, x1, y1, x2, y2, color=ARROW_COLOR, ls="-"):
    """Straight arrow with the arrowhead exactly at (x2, y2)."""
    ax.annotate(
        "",
        xy=(x2, y2),
        xytext=(x1, y1),
        arrowprops=dict(
            arrowstyle="-|>", lw=1.4, color=color, ls=ls, shrinkA=0, shrinkB=0, mutation_scale=10
        ),
    )


def main() -> None:
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    # Axes span the whole figure in inches, so fontsize is true print size.
    width, height, bottom = 7.0, 2.8, 0.35  # nothing is drawn below y = bottom
    fig = plt.figure(figsize=(width, height - bottom))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, width)
    ax.set_ylim(bottom, height)
    ax.axis("off")

    yc = 1.15  # centre line of the main row
    in_h, stage_h = 0.8, 0.68

    draw_box(ax, 0.05, yc - in_h / 2, 1.15, in_h, "Sequences", "FASTA · CSV\nTSV · Parquet")
    ax.text(
        0.05 + 1.15 / 2,
        yc - in_h / 2 - 0.05,
        "amino acid or nucleotide",
        ha="center",
        va="top",
        fontsize=6.5,
        color=MUTED,
    )

    # Backends, stacked; the database sits above and feeds all of them.
    bx, bw, bh = 1.75, 2.15, 0.4
    backends = [
        ("HMMER", "default · as in ANARCI", yc + 0.5),
        ("Profile NW", "fastest", yc),
        ("IgBLAST", "nucleotide-level calls", yc - 0.5),
    ]
    draw_box(
        ax,
        bx,
        2.1,
        bw,
        0.6,
        "Pinned germline database",
        "reproducible with a lock file",
        facecolor=DB_COLOR,
        edgecolor=DB_EDGE,
        title_size=9,
        body_size=7.5,
    )
    draw_arrow(ax, bx + bw / 2, 2.1, bx + bw / 2, yc + 0.5 + bh / 2 + 0.02, color=DB_EDGE)
    for name, note, y in backends:
        draw_box(ax, bx, y - bh / 2, bw, bh, "", facecolor=BACKEND_COLOR, edgecolor=BACKEND_EDGE)
        ax.text(bx + 0.1, y, name, va="center", fontsize=9, fontweight="bold", color=BACKEND_EDGE)
        ax.text(bx + bw - 0.08, y, note, va="center", ha="right", fontsize=6.5, color=MUTED)
        draw_arrow(ax, 1.22, yc, bx - 0.02, y)

    # HMMER and profile NW share the numbering + germline phase.
    ann_x, ann_w = 4.4, 1.25
    draw_arrow(ax, bx + bw + 0.02, yc + 0.5, ann_x - 0.02, yc + 0.15)
    draw_arrow(ax, bx + bw + 0.02, yc, ann_x - 0.02, yc)
    draw_box(ax, ann_x, yc - stage_h / 2, ann_w, stage_h, "Annotate", "numbering*\nV(D)J · CDR/FR")
    ax.text(
        ann_x + ann_w / 2,
        yc - stage_h / 2 - 0.05,
        "*IMGT, Chothia, Kabat, Martin, AHo",
        ha="center",
        va="top",
        fontsize=6.5,
        color=MUTED,
    )

    out_x, out_w = 5.85, 1.1
    draw_arrow(ax, ann_x + ann_w + 0.02, yc, out_x - 0.02, yc)
    draw_box(
        ax, out_x, yc - stage_h / 2, out_w, stage_h, "AIRR-style", "table, one row\nper domain"
    )

    # IgBLAST returns its own calls and skips the numbering phase.
    yi = yc - 0.58
    ax.plot([bx + bw, out_x + out_w / 2], [yi, yi], color=BACKEND_EDGE, lw=1.3, ls=(0, (4, 2)))
    draw_arrow(
        ax,
        out_x + out_w / 2,
        yi,
        out_x + out_w / 2,
        yc - stage_h / 2 - 0.02,
        color=BACKEND_EDGE,
        ls="--",
    )
    ax.text(
        (bx + bw + out_x) / 2 + 0.2,
        yi - 0.05,
        "bypasses numbering",
        ha="center",
        va="top",
        fontsize=7,
        color=BACKEND_EDGE,
        style="italic",
    )

    out = PLOTS_DIR / "gracer_nw_schematic.png"
    kw = {"bbox_inches": "tight", "pad_inches": 0.05, "facecolor": "white"}
    plt.savefig(out, dpi=220, **kw)
    # Submission copy: OUP asks for TIFF at 1200 dpi for line art (350 for colour).
    save_tiff(fig, out.with_suffix(".tif"), **kw)
    plt.close(fig)
    print(f"  Schematic → {out}")


if __name__ == "__main__":
    main()
