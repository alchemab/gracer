"""
Schematic figure — GRACER-NW backend pipeline overview.

Five horizontal stages: input AA sequence → germline HMM library →
PSSM + position-specific gap costs → profile Needleman-Wunsch (numba JIT)
→ scheme-specific numbering → AIRR-schema output. Feature callouts below
the flow highlight the design choices that distinguish this backend from
ANARCI's external-hmmscan pipeline.

Usage (from benchmarks/):
    conda run -n better_anarci python qualitative/plot_gracer_nw_schematic.py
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
FEATURE_COLOR = "#FFF8E1"
FEATURE_EDGE  = "#F9A825"

STAGES = [
    ("Input",
     "AA sequence\n(FASTA / CSV / API)",
     "EVQLV…VTVSS"),
    ("Germline HMMs",
     "Species × chain\nHMM library",
     "OGRDB (default)\nor GENE-DB\n(--build)"),
    ("PSSM + gap costs",
     "Position-specific\nscoring matrix and\ngap costs from HMM",
     "128 columns\n(108 V + 20 J)"),
    ("Profile NW",
     "Semi-global alignment\nvia numba JIT loop",
     "one domain per\ninput sequence"),
    ("Numbering + Output",
     "Scheme mapping →\nAIRR-schema TSV",
     "IMGT/Chothia/Kabat/\nMartin/AHo\n+ FWR/CDR regions\n+ V/J call"),
]

FEATURES = [
    ("Speed",
     "~17K seq/s, 21× ANARCI\n(Tables 1–3)"),
    ("Reproducible germline DB",
     "declarative `--build`;\nOGRDB / GENE-DB / user FASTA;\nSHA-256 lock"),
    ("IG + TCR + VHH + VNAR",
     "up to 5 schemes\n(IMGT / Chothia /\nKabat / Martin / AHo)"),
    ("AIRR-schema output",
     "CDR/FWR regions +\nV/D/J/C germline calls"),
    ("Accurate on hard inputs",
     "12–15% long-CDR3 rescue\n(bnAbs, VHH); 2.4% adapter\nFPR vs 97%+"),
]


def draw_stage(ax, x, y, w, h, title, body, detail):
    box = FancyBboxPatch((x, y), w, h,
                          boxstyle="round,pad=0.02,rounding_size=0.06",
                          linewidth=1.4, edgecolor=STAGE_EDGE,
                          facecolor=STAGE_COLOR, alpha=0.95)
    ax.add_patch(box)
    ax.text(x + w / 2, y + h - 0.10, title,
            ha="center", va="top", fontsize=11.5, fontweight="bold",
            color=STAGE_EDGE)
    ax.text(x + w / 2, y + h - 0.32, body,
            ha="center", va="top", fontsize=9)
    ax.text(x + w / 2, y + 0.09, detail,
            ha="center", va="bottom", fontsize=8.5, style="italic",
            color="#455A64",
            family="monospace")


def draw_arrow(ax, x_from, x_to, y):
    ax.annotate("", xy=(x_to, y), xytext=(x_from, y),
                arrowprops=dict(arrowstyle="->", lw=1.6, color="#37474F",
                                shrinkA=2, shrinkB=2))


def draw_feature(ax, x, y, w, h, title, subtitle):
    box = FancyBboxPatch((x, y), w, h,
                          boxstyle="round,pad=0.02,rounding_size=0.05",
                          linewidth=1.0, edgecolor=FEATURE_EDGE,
                          facecolor=FEATURE_COLOR, alpha=0.9)
    ax.add_patch(box)
    ax.text(x + w / 2, y + h * 0.72, title,
            ha="center", va="center", fontsize=9.5, fontweight="bold",
            color="#5D4037")
    ax.text(x + w / 2, y + h * 0.30, subtitle,
            ha="center", va="center", fontsize=8, color="#6D4C41",
            style="italic")


def main() -> None:
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(15, 5.5))
    ax.set_xlim(0, 15.5)
    ax.set_ylim(0, 5.5)
    ax.set_aspect("equal")
    ax.axis("off")

    # Stage layout
    n = len(STAGES)
    stage_w, stage_h = 2.6, 1.9
    gap = (15.5 - n * stage_w) / (n + 1)
    stage_y = 3.2
    positions = []
    for i, (title, body, detail) in enumerate(STAGES):
        x = gap + i * (stage_w + gap)
        draw_stage(ax, x, stage_y, stage_w, stage_h, title, body, detail)
        positions.append(x)

    # Arrows between stages
    arrow_y = stage_y + stage_h / 2
    for i in range(n - 1):
        x_from = positions[i] + stage_w + 0.02
        x_to = positions[i + 1] - 0.02
        draw_arrow(ax, x_from, x_to, arrow_y)

    # Feature callouts underneath
    n_feat = len(FEATURES)
    feat_w, feat_h = 2.6, 1.0
    feat_gap = (15.5 - n_feat * feat_w) / (n_feat + 1)
    feat_y = 1.35
    for i, (title, subtitle) in enumerate(FEATURES):
        x = feat_gap + i * (feat_w + feat_gap)
        draw_feature(ax, x, feat_y, feat_w, feat_h, title, subtitle)

    # Header + footer labels
    ax.text(7.75, 5.30, "GRACER-NW backend — pipeline overview",
            ha="center", va="center", fontsize=14, fontweight="bold",
            color="#0D47A1")
    ax.text(7.75, 0.55, "Key design choices",
            ha="center", va="center", fontsize=10, fontweight="bold",
            color="#5D4037")

    plt.tight_layout()
    out = PLOTS_DIR / "gracer_nw_schematic.png"
    plt.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"  Schematic → {out}")


if __name__ == "__main__":
    main()
