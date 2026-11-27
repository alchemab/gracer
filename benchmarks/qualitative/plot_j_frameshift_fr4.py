"""
Supplementary Figure S1 — FR4 sequences on J-frameshifted OAS heavy-chain reads (Supplementary Section S11).
Top FR4 sequences emitted by immunum and ANARCII on J-frameshifted reads,
shown alongside the canonical J-element tails on in-frame reads, coloured by
the Lesk scheme as a per-residue identity cue. Per-tool pass rates are in
Table 2, so they are not repeated here.

Reads the per-read labels written by partial_seq_analysis.py.

Usage (from benchmarks/):
    python qualitative/plot_adapter_fr4_lengths.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

RESULTS_DIR = Path(__file__).parent / "results"
DATA_DIR = RESULTS_DIR / "data"
PLOTS_DIR = RESULTS_DIR / "plots"

CSV_PATH = RESULTS_DIR / "j_frameshift_analysis_oas_heavy.csv"
DATASET = "oas_heavy"

MOTIF_TOOLS = [
    ("anarcii", "ANARCII", "#7B1FA2"),
    ("immunum", "immunum", "#2E7D32"),
]

MOTIF_TOP_N = 5

# Lesk colour scheme (5 physicochemical groups). Used here purely as a
# per-residue identity cue so the eye can spot letter differences between
# out-of-frame J translations and canonical J-element tails.
AA_COLOR = {
    **{aa: "#FFA500" for aa in "GAST"},  # small non-polar
    **{aa: "#00CC00" for aa in "CVILPFYMW"},  # hydrophobic
    **{aa: "#FF33CC" for aa in "NQH"},  # polar
    **{aa: "#E60000" for aa in "DE"},  # negatively charged
    **{aa: "#3399FF" for aa in "KR"},  # positively charged
}
AA_LEGEND = [
    ("small non-polar", "#FFA500"),
    ("hydrophobic", "#00CC00"),
    ("polar", "#FF33CC"),
    ("negatively charged", "#E60000"),
    ("positively charged", "#3399FF"),
]

CHAR_W = 0.028
CHAR_H = 0.050


def load_fwr4_sequences() -> dict[str, pd.Series]:
    out: dict[str, pd.Series] = {}
    for tool, _, _ in MOTIF_TOOLS:
        path = DATA_DIR / f"{tool}_{DATASET}.csv"
        if not path.exists():
            raise FileNotFoundError(f"Missing per-tool CSV for panel (b): {path}")
        out[tool] = pd.read_csv(path, usecols=["fwr4_aa"])["fwr4_aa"].fillna("").str.upper()
    return out


def _top_motifs(series: pd.Series, min_len: int, top_n: int) -> list[tuple[str, int]]:
    filtered = series[series.str.len() >= min_len]
    return list(filtered.value_counts().head(top_n).items())


def _draw_seq(ax, x, y, seq, fontsize=9):
    for i, aa in enumerate(seq):
        col = AA_COLOR.get(aa, "#EEEEEE")
        rect = Rectangle(
            (x + i * CHAR_W, y - CHAR_H / 2),
            CHAR_W,
            CHAR_H,
            facecolor=col,
            edgecolor="none",
            transform=ax.transAxes,
        )
        ax.add_patch(rect)
        ax.text(
            x + (i + 0.5) * CHAR_W,
            y,
            aa,
            ha="center",
            va="center",
            fontsize=fontsize,
            family="monospace",
            transform=ax.transAxes,
        )


def draw_sequence_panel(ax, fwr4_seqs: dict[str, pd.Series], flagged_mask: pd.Series) -> None:
    ax.axis("off")

    x_flag = 0.03
    x_clean = 0.53
    y_top = 0.90
    row_h = 0.072

    ax.text(
        0.5,
        1.00,
        "Most frequent FR4 strings in out-of-frame and in-frame J sequences",
        ha="center",
        va="top",
        fontsize=12,
        fontweight="bold",
        transform=ax.transAxes,
    )

    ax.text(
        x_flag,
        y_top,
        "J-frameshifted (out-of-frame J)",
        fontsize=10.5,
        fontweight="bold",
        transform=ax.transAxes,
    )
    ax.text(
        x_clean,
        y_top,
        "In-frame (canonical J-element tail)",
        fontsize=10.5,
        fontweight="bold",
        transform=ax.transAxes,
    )

    y = y_top - row_h
    for tool, label, color in MOTIF_TOOLS:
        seqs = fwr4_seqs[tool]
        flag_motifs = _top_motifs(seqs[flagged_mask.values], min_len=8, top_n=MOTIF_TOP_N)
        clean_motifs = _top_motifs(seqs[~flagged_mask.values], min_len=8, top_n=MOTIF_TOP_N)

        ax.text(0.01, y, label, fontsize=11, fontweight="bold", color=color, transform=ax.transAxes)
        y -= row_h * 0.85

        for i in range(max(len(flag_motifs), len(clean_motifs))):
            if i < len(flag_motifs):
                seq, cnt = flag_motifs[i]
                _draw_seq(ax, x_flag, y, seq)
                ax.text(
                    x_flag + len(seq) * CHAR_W + 0.01,
                    y,
                    f"n={cnt:,}",
                    ha="left",
                    va="center",
                    fontsize=9,
                    color="0.35",
                    transform=ax.transAxes,
                )
            if i < len(clean_motifs):
                seq, cnt = clean_motifs[i]
                _draw_seq(ax, x_clean, y, seq)
                ax.text(
                    x_clean + len(seq) * CHAR_W + 0.01,
                    y,
                    f"n={cnt:,}",
                    ha="left",
                    va="center",
                    fontsize=9,
                    color="0.35",
                    transform=ax.transAxes,
                )
            y -= row_h * 0.85
        y -= row_h * 0.4

    # Lesk legend
    ax.text(
        0.04,
        0.045,
        "Lesk colour scheme",
        ha="left",
        va="center",
        fontsize=9,
        fontweight="bold",
        transform=ax.transAxes,
    )
    x = 0.04
    legend_y = 0.01
    for name, col in AA_LEGEND:
        rect = Rectangle(
            (x, legend_y - 0.015),
            0.02,
            0.03,
            facecolor=col,
            edgecolor="0.4",
            transform=ax.transAxes,
        )
        ax.add_patch(rect)
        label = ax.text(
            x + 0.025, legend_y, name, ha="left", va="center", fontsize=9, transform=ax.transAxes
        )
        # Step past the label's drawn width, so spacing follows the font size.
        extent = label.get_window_extent(renderer=ax.figure.canvas.get_renderer())
        x = ax.transAxes.inverted().transform((extent.x1, 0))[0] + 0.03


def main() -> None:
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(CSV_PATH)
    flagged_mask = df["j_frameshift"].astype(bool)
    print(f"  frameshifted={int(flagged_mask.sum()):,}  other={int((~flagged_mask).sum()):,}")

    fwr4_seqs = load_fwr4_sequences()
    for tool, series in fwr4_seqs.items():
        if len(series) != len(df):
            raise RuntimeError(
                f"Row-count mismatch: {tool} has {len(series):,} rows "
                f"but frameshift-analysis CSV has {len(df):,}"
            )

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    # Drawn near its printed width (a full text width), so the font sizes are
    # close to the printed ones; the layout is in axes fractions, so only the
    # text grows relative to the residue boxes.
    fig, ax = plt.subplots(figsize=(8.0, 4.33))
    draw_sequence_panel(ax, fwr4_seqs, flagged_mask)

    out = PLOTS_DIR / "j_frameshift_fr4.png"
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  Supplementary Figure S4 → {out}")


if __name__ == "__main__":
    main()
