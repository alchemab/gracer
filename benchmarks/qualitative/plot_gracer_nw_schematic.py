"""
Figure 1 — GRACER numbering pipeline overview.

Compact single-line pipeline with the two-backend choice shown as an inset
callout below the "Alignment" box:

    Input → HMMs → Alignment → State vector → Numbering + Output
                       ┆
                       └── callout: HMMER (default) │ NW (fast path)

Both backends share the same HMM library, the same state-vector representation,
and the same downstream numbering + AIRR-output phase; only the alignment
kernel differs.

Usage (from benchmarks/):
    python qualitative/plot_gracer_nw_schematic.py
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

PLOTS_DIR = Path(__file__).parent / "results" / "plots"

# Publication palette.
STAGE_COLOR   = "#E8F1FB"   # pale blue for shared pipeline stages
STAGE_EDGE    = "#1E4A82"   # deep blue border
BACKEND_COLOR = "#FFF4E1"   # pale amber for the alignment / backend elements
BACKEND_EDGE  = "#B85F00"   # deep amber border
ARROW_COLOR   = "#37474F"
DETAIL_COLOR  = "#455A64"
TITLE_COLOR   = "#0D47A1"


def draw_stage(ax, x, y, w, h, title, body, detail,
               facecolor=STAGE_COLOR, edgecolor=STAGE_EDGE,
               title_size=13, body_size=10.5, detail_size=9.5,
               title_offset=0.20, body_offset=0.70, detail_offset=0.22):
    box = FancyBboxPatch((x, y), w, h,
                         boxstyle="round,pad=0.02,rounding_size=0.08",
                         linewidth=1.5, edgecolor=edgecolor,
                         facecolor=facecolor, alpha=0.95)
    ax.add_patch(box)
    ax.text(x + w / 2, y + h - title_offset, title,
            ha="center", va="top", fontsize=title_size, fontweight="bold",
            color=edgecolor)
    if body:
        ax.text(x + w / 2, y + h - body_offset, body,
                ha="center", va="top", fontsize=body_size, color="#212121")
    if detail:
        ax.text(x + w / 2, y + detail_offset, detail,
                ha="center", va="bottom", fontsize=detail_size, style="italic",
                color=DETAIL_COLOR, family="monospace")


def draw_arrow(ax, x1, y1, x2, y2, lw=1.8):
    """Straight arrow with the arrowhead exactly at (x2, y2). Callers set the
    endpoints just outside the source/target boxes."""
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="->", lw=lw, color=ARROW_COLOR,
                                shrinkA=0, shrinkB=0))


def main() -> None:
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(15.0, 7.0))
    ax.set_xlim(0, 15.0)
    ax.set_ylim(0, 7.0)
    ax.set_aspect("equal")
    ax.axis("off")

    # ── Main pipeline row (top) ──────────────────────────
    stage_h = 2.2
    y_main  = 5.0                        # y-centre of main row
    y_bot   = y_main - stage_h / 2

    box_specs = [
        ("Input",
         "AA sequence\n(FASTA / CSV /\nAPI / stdin)",
         "EVQLV…VTVSS",
         STAGE_COLOR, STAGE_EDGE),
        ("Germline HMMs",
         "Shared, pyhmmer-loaded\nspecies × chain library\n(lock-file pinned)",
         "IMGT/GENE-DB (default)\nOGRDB (opt-in)",
         STAGE_COLOR, STAGE_EDGE),
        ("Alignment",
         "One of two backends\n(see below)",
         "shared HMMs",
         BACKEND_COLOR, BACKEND_EDGE),
        ("State vector",
         "((pos, kind),\nseq_index)\ntuples",
         "backend-agnostic",
         STAGE_COLOR, STAGE_EDGE),
        ("Numbering\n+ Output",
         "Scheme mapping\nV/J/D · FWR/CDR\n→ AIRR TSV",
         "IMGT · Chothia\nKabat · Martin · AHo",
         STAGE_COLOR, STAGE_EDGE),
    ]
    widths = [2.4, 2.7, 2.4, 2.2, 2.2]
    gap    = 0.55

    x = 0.35
    box_positions: list[tuple[float, float]] = []
    for (title, body, detail, fc, ec), w in zip(box_specs, widths):
        draw_stage(ax, x, y_bot, w, stage_h, title, body, detail,
                   facecolor=fc, edgecolor=ec,
                   title_size=12 if "\n" in title else 13)
        box_positions.append((x, w))
        x += w + gap

    # Straight horizontal arrows between adjacent boxes.
    arrow_gap = 0.08
    for (x1, w1), (x2, _) in zip(box_positions, box_positions[1:]):
        draw_arrow(ax, x1 + w1 + arrow_gap, y_main, x2 - arrow_gap, y_main)

    # ── Backend callout (below Alignment) ────────────────
    algn_x, algn_w = box_positions[2]
    algn_cx = algn_x + algn_w / 2

    callout_w, callout_h = 6.4, 2.4
    callout_x = algn_cx - callout_w / 2
    callout_y = 0.5

    outer = FancyBboxPatch((callout_x, callout_y), callout_w, callout_h,
                           boxstyle="round,pad=0.03,rounding_size=0.10",
                           linewidth=1.5, edgecolor=BACKEND_EDGE,
                           facecolor=BACKEND_COLOR, alpha=0.95)
    ax.add_patch(outer)
    ax.text(callout_x + callout_w / 2, callout_y + callout_h - 0.20,
            "Alignment backends", ha="center", va="top",
            fontsize=12.5, fontweight="bold", color=BACKEND_EDGE)

    # Two columns inside the callout (centre-aligned within each column).
    col_w       = (callout_w - 0.6) / 2
    col_left_cx  = callout_x + 0.2 + col_w / 2
    col_right_cx = callout_x + 0.4 + col_w + col_w / 2
    col_top_y   = callout_y + callout_h - 0.70

    # HMMER column
    ax.text(col_left_cx, col_top_y, "HMMER  ·  default",
            ha="center", va="top", fontsize=11.5, fontweight="bold",
            color=BACKEND_EDGE)
    ax.text(col_left_cx, col_top_y - 0.42,
            "HMMER3 alignment via pyhmmer\n(in-process, multithreaded)",
            ha="center", va="top", fontsize=10, color="#212121")
    ax.text(col_left_cx, col_top_y - 1.35,
            "~19,000 seq/s   ·   multi-domain",
            ha="center", va="top", fontsize=9.5, style="italic",
            color=DETAIL_COLOR, family="monospace")

    # Divider between the two columns.
    ax.plot([callout_x + callout_w / 2, callout_x + callout_w / 2],
            [callout_y + 0.20, callout_y + callout_h - 0.55],
            color=BACKEND_EDGE, linewidth=1.0, linestyle=(0, (4, 3)))

    # NW column
    ax.text(col_right_cx, col_top_y, "NW  ·  fast path",
            ha="center", va="top", fontsize=11.5, fontweight="bold",
            color=BACKEND_EDGE)
    ax.text(col_right_cx, col_top_y - 0.42,
            "PSSM + gap costs derived from HMMs\n→ semi-global DP (numba JIT)",
            ha="center", va="top", fontsize=10, color="#212121")
    ax.text(col_right_cx, col_top_y - 1.35,
            "~25,000 seq/s   ·   single-domain",
            ha="center", va="top", fontsize=9.5, style="italic",
            color=DETAIL_COLOR, family="monospace")

    # Connector: Alignment box → callout box (dashed vertical line).
    ax.plot([algn_cx, algn_cx],
            [y_bot - 0.05, callout_y + callout_h + 0.05],
            color=BACKEND_EDGE, linewidth=1.2, linestyle=(0, (5, 3)))

    # ── Title ───────────────────────────────────────────
    ax.text(7.5, 6.75, "GRACER numbering pipeline",
            ha="center", va="center", fontsize=15, fontweight="bold",
            color=TITLE_COLOR)

    plt.tight_layout()
    out = PLOTS_DIR / "gracer_nw_schematic.png"
    plt.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  Schematic → {out}")


if __name__ == "__main__":
    main()
