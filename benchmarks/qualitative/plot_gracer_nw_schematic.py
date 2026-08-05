"""
Schematic figure — GRACER backend pipeline overview.

Shared HMM library feeds two alignment backends that emit the same
state-vector representation before the numbering + AIRR-output phase:

    Input ─→ Germline HMMs ─┬─→ NW backend      ─┐
                            │   (PSSM + gap        │
                            │    costs, numba DP)  ├─→ State vector ─→ Numbering + Output
                            └─→ HMMER backend    ─┘
                                (HMMER3 via pyhmmer,
                                 in-process, multithreaded)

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

STAGE_COLOR   = "#E3F2FD"
STAGE_EDGE    = "#1565C0"
BACKEND_COLOR = "#FFF3E0"
BACKEND_EDGE  = "#E65100"


def draw_stage(ax, x, y, w, h, title, body, detail,
               facecolor=STAGE_COLOR, edgecolor=STAGE_EDGE):
    box = FancyBboxPatch((x, y), w, h,
                          boxstyle="round,pad=0.02,rounding_size=0.06",
                          linewidth=1.4, edgecolor=edgecolor,
                          facecolor=facecolor, alpha=0.95)
    ax.add_patch(box)
    ax.text(x + w / 2, y + h - 0.10, title,
            ha="center", va="top", fontsize=11.5, fontweight="bold",
            color=edgecolor)
    if body:
        ax.text(x + w / 2, y + h - 0.42, body,
                ha="center", va="top", fontsize=9)
    if detail:
        ax.text(x + w / 2, y + 0.09, detail,
                ha="center", va="bottom", fontsize=8.5, style="italic",
                color="#455A64",
                family="monospace")


def draw_arrow(ax, x_from, y_from, x_to, y_to, curve=0.0):
    if curve == 0.0:
        conn = "arc3"
    else:
        conn = f"arc3,rad={curve}"
    ax.annotate("", xy=(x_to, y_to), xytext=(x_from, y_from),
                arrowprops=dict(arrowstyle="->", lw=1.6, color="#37474F",
                                shrinkA=2, shrinkB=2,
                                connectionstyle=conn))


def main() -> None:
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(15.5, 5.2))
    ax.set_xlim(0, 15.5)
    ax.set_ylim(0, 5.2)
    ax.set_aspect("equal")
    ax.axis("off")

    # Column x-positions and widths
    # 5 stages horizontally: Input, HMMs, Backend fork (2 rows), State vector, Output
    stage_h_main = 1.6            # single-row main stages
    stage_h_backend = 1.5         # each backend box
    y_center = 2.0                # vertical centre of main flow

    # Main stages: Input, HMMs
    input_x, input_w = 0.4, 2.4
    hmms_x, hmms_w = 3.1, 2.5

    # Backend fork column
    back_x, back_w = 6.1, 3.8
    back_y_top = y_center + 1.0
    back_y_bot = y_center - 2.0

    # State vector (merge point)
    sv_x, sv_w = 10.3, 2.0
    sv_h = 1.2

    # Output
    out_x, out_w = 12.6, 2.6

    # ── Input ──────────────────────────────────────────────
    draw_stage(ax, input_x, y_center - 0.5, input_w, stage_h_main,
               "Input",
               "AA sequence\n(FASTA / CSV / API)",
               "EVQLV…VTVSS")

    # ── Germline HMMs (shared) ────────────────────────────
    draw_stage(ax, hmms_x, y_center - 0.5, hmms_w, stage_h_main,
               "Germline HMMs",
               "Shared, pyhmmer-loaded\nspecies × chain library",
               "IMGT/GENE-DB (default)\nOGRDB (opt-in)")

    # ── Backend fork ──────────────────────────────────────
    # Top: NW backend
    draw_stage(ax, back_x, back_y_top, back_w, stage_h_backend,
               "NW backend (default)",
               "PSSM + gap costs\nderived from HMM →\nsemi-global DP",
               "numba JIT inner loop",
               facecolor=BACKEND_COLOR, edgecolor=BACKEND_EDGE)

    # Bottom: HMMER backend
    draw_stage(ax, back_x, back_y_bot, back_w, stage_h_backend,
               "HMMER backend",
               "HMMER3 alignment\nrun directly via\npyhmmer",
               "in-process, multithreaded",
               facecolor=BACKEND_COLOR, edgecolor=BACKEND_EDGE)

    # ── State vector (merge) ──────────────────────────────
    draw_stage(ax, sv_x, y_center - 0.3, sv_w, sv_h,
               "State vector",
               "shared\nnumbering input",
               "")

    # ── Numbering + Output ────────────────────────────────
    draw_stage(ax, out_x, y_center - 0.5, out_w, stage_h_main,
               "Numbering + Output",
               "Scheme mapping →\nAIRR-schema TSV",
               "IMGT/Chothia/Kabat/\nMartin/AHo\n+ FWR/CDR + V/J")

    # ── Arrows ────────────────────────────────────────────
    # Input → HMMs (straight)
    draw_arrow(ax,
               input_x + input_w + 0.02, y_center + stage_h_main / 2 - 0.5,
               hmms_x - 0.02,            y_center + stage_h_main / 2 - 0.5)

    # HMMs → NW (up-right)
    draw_arrow(ax,
               hmms_x + hmms_w + 0.02, y_center + 0.3,
               back_x - 0.02,          back_y_top + stage_h_backend / 2,
               curve=-0.15)
    # HMMs → HMMER (down-right)
    draw_arrow(ax,
               hmms_x + hmms_w + 0.02, y_center - 0.3,
               back_x - 0.02,          back_y_bot + stage_h_backend / 2,
               curve=0.15)

    # NW → State vector (down-right)
    draw_arrow(ax,
               back_x + back_w + 0.02, back_y_top + stage_h_backend / 2,
               sv_x - 0.02,            y_center + 0.3,
               curve=0.15)
    # HMMER → State vector (up-right)
    draw_arrow(ax,
               back_x + back_w + 0.02, back_y_bot + stage_h_backend / 2,
               sv_x - 0.02,            y_center - 0.3,
               curve=-0.15)

    # State vector → Output
    draw_arrow(ax,
               sv_x + sv_w + 0.02, y_center + sv_h / 2 - 0.3,
               out_x - 0.02,       y_center + stage_h_main / 2 - 0.5)

    # ── Header ────────────────────────────────────────────
    ax.text(7.75, 4.85, "GRACER numbering pipeline overview",
            ha="center", va="center", fontsize=14, fontweight="bold",
            color="#0D47A1")

    plt.tight_layout()
    out = PLOTS_DIR / "gracer_nw_schematic.png"
    plt.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"  Schematic → {out}")


if __name__ == "__main__":
    main()
