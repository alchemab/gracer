"""
§3.4 figure — Behaviour on adapter-contaminated OAS heavy-chain reads.
Two panels stacked vertically:
  (a) % of adapter-flagged reads whose FR4 passes the QC ≥ 8 aa filter, per
      tool. Bars split into red (passes QC — silent failure) vs green
      (flagged by QC — contamination caught).
  (b) Top FR4 sequences emitted by immunum and ANARCII on flagged reads,
      shown alongside the canonical J-element tails observed on clean reads,
      coloured by the Lesk scheme as a per-residue identity cue.

Usage (from benchmarks/):
    python qualitative/plot_adapter_fr4_lengths.py
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.gridspec import GridSpec  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
import pandas as pd  # noqa: E402

RESULTS_DIR = Path(__file__).parent / "results"
DATA_DIR    = RESULTS_DIR / "data"
PLOTS_DIR   = RESULTS_DIR / "plots"

CSV_PATH = RESULTS_DIR / "adapter_analysis_oas_heavy.csv"
DATASET  = "oas_heavy"

TOOLS = [
    ("anarcii",      "ANARCII",       "#7B1FA2"),
    ("immunum",      "immunum",       "#2E7D32"),
    ("anarci",       "ANARCI",        "#E65100"),
    ("gracer_hmmer", "GRACER-HMMER",  "#1565C0"),
    ("gracer_nw",    "GRACER-NW",     "#42A5F5"),
]
MOTIF_TOOLS = [
    ("anarcii", "ANARCII", "#7B1FA2"),
    ("immunum", "immunum", "#2E7D32"),
]

QC_THRESHOLD = 8
MOTIF_TOP_N  = 5

# Lesk colour scheme (5 physicochemical groups). Used here purely as a
# per-residue identity cue so the eye can spot letter differences between
# translated-primer motifs and canonical J-element tails.
AA_COLOR = {
    **{aa: "#FFA500" for aa in "GAST"},            # small non-polar
    **{aa: "#00CC00" for aa in "CVILPFYMW"},       # hydrophobic
    **{aa: "#FF33CC" for aa in "NQH"},             # polar
    **{aa: "#E60000" for aa in "DE"},              # negatively charged
    **{aa: "#3399FF" for aa in "KR"},              # positively charged
}
AA_LEGEND = [
    ("small non-polar",     "#FFA500"),
    ("hydrophobic",         "#00CC00"),
    ("polar",               "#FF33CC"),
    ("negatively charged",  "#E60000"),
    ("positively charged",  "#3399FF"),
]

CHAR_W = 0.028
CHAR_H = 0.050


def load_fwr4_sequences() -> dict[str, pd.Series]:
    out: dict[str, pd.Series] = {}
    for tool, _, _ in MOTIF_TOOLS:
        path = DATA_DIR / f"{tool}_{DATASET}.csv"
        if not path.exists():
            raise FileNotFoundError(f"Missing per-tool CSV for panel (b): {path}")
        out[tool] = (
            pd.read_csv(path, usecols=["fwr4_aa"])["fwr4_aa"]
              .fillna("").str.upper()
        )
    return out


def _qc_outcome_pct(flagged: pd.DataFrame) -> list[tuple[str, str, str, float, float]]:
    rows: list[tuple[str, str, str, float, float]] = []
    n = len(flagged)
    for tool, label, color in TOOLS:
        lens = flagged[f"{tool}_fwr4_len"].fillna(0).astype(int)
        pass_qc = int((lens >= QC_THRESHOLD).sum())
        rows.append((tool, label, color, pass_qc / n * 100, (n - pass_qc) / n * 100))
    return rows


def _top_motifs(series: pd.Series, min_len: int, top_n: int) -> list[tuple[str, int]]:
    filtered = series[series.str.len() >= min_len]
    return list(filtered.value_counts().head(top_n).items())


def draw_qc_pass_panel(ax, flagged: pd.DataFrame) -> None:
    rows = _qc_outcome_pct(flagged)
    labels = [r[1] for r in rows]
    pass_pct = [r[3] for r in rows]
    fail_pct = [r[4] for r in rows]
    y = list(range(len(rows)))[::-1]

    ax.barh(y, pass_pct, color="#C62828", edgecolor="white",
            label=f"FR4 ≥ {QC_THRESHOLD} aa — passes QC (silent failure)")
    ax.barh(y, fail_pct, left=pass_pct, color="#2E7D32", edgecolor="white",
            label=f"FR4 < {QC_THRESHOLD} aa — flagged by QC")

    for yi, r in zip(y, rows):
        if r[3] >= 12:
            ax.text(r[3] / 2, yi, f"{r[3]:.1f}%",
                    ha="center", va="center", color="white",
                    fontsize=10.5, fontweight="bold")
        else:
            ax.text(r[3] + 1.2, yi, f"{r[3]:.1f}%",
                    ha="left", va="center", color="white",
                    fontsize=10.5, fontweight="bold")

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=11)
    ax.set_xlim(0, 100)
    ax.set_xlabel("% of adapter-flagged reads")
    ax.set_title(f"(a) Fate of adapter-contaminated reads (n={len(flagged):,})",
                 loc="left", fontweight="bold")
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, -0.42),
              ncol=2, frameon=False, fontsize=10)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", alpha=0.3, linestyle="--")
    ax.set_axisbelow(True)


def _draw_seq(ax, x, y, seq, fontsize=9):
    for i, aa in enumerate(seq):
        col = AA_COLOR.get(aa, "#EEEEEE")
        rect = Rectangle((x + i * CHAR_W, y - CHAR_H / 2), CHAR_W, CHAR_H,
                         facecolor=col, edgecolor="none", transform=ax.transAxes)
        ax.add_patch(rect)
        ax.text(x + (i + 0.5) * CHAR_W, y, aa,
                ha="center", va="center", fontsize=fontsize,
                family="monospace", transform=ax.transAxes)


def draw_sequence_panel(ax, fwr4_seqs: dict[str, pd.Series],
                        flagged_mask: pd.Series) -> None:
    ax.axis("off")

    x_flag  = 0.03
    x_clean = 0.53
    y_top   = 0.90
    row_h   = 0.072

    ax.text(0.5, 1.00,
            "(b) Top FR4 sequences on adapter-flagged vs clean reads",
            ha="center", va="top", fontsize=12, fontweight="bold",
            transform=ax.transAxes)

    ax.text(x_flag, y_top, "Flagged reads (translated primer)",
            fontsize=10.5, fontweight="bold", transform=ax.transAxes)
    ax.text(x_clean, y_top, "Clean reads (canonical J-element tail)",
            fontsize=10.5, fontweight="bold", transform=ax.transAxes)

    y = y_top - row_h
    for tool, label, color in MOTIF_TOOLS:
        seqs = fwr4_seqs[tool]
        flag_motifs  = _top_motifs(seqs[flagged_mask.values],  min_len=8, top_n=MOTIF_TOP_N)
        clean_motifs = _top_motifs(seqs[~flagged_mask.values], min_len=8, top_n=MOTIF_TOP_N)

        ax.text(0.01, y, label, fontsize=11, fontweight="bold",
                color=color, transform=ax.transAxes)
        y -= row_h * 0.85

        for i in range(max(len(flag_motifs), len(clean_motifs))):
            if i < len(flag_motifs):
                seq, cnt = flag_motifs[i]
                _draw_seq(ax, x_flag, y, seq)
                ax.text(x_flag + len(seq) * CHAR_W + 0.01, y, f"n={cnt:,}",
                        ha="left", va="center", fontsize=9, color="0.35",
                        transform=ax.transAxes)
            if i < len(clean_motifs):
                seq, cnt = clean_motifs[i]
                _draw_seq(ax, x_clean, y, seq)
                ax.text(x_clean + len(seq) * CHAR_W + 0.01, y, f"n={cnt:,}",
                        ha="left", va="center", fontsize=9, color="0.35",
                        transform=ax.transAxes)
            y -= row_h * 0.85
        y -= row_h * 0.4

    # Lesk legend
    ax.text(0.04, 0.045, "Lesk colour scheme",
            ha="left", va="center", fontsize=9, fontweight="bold",
            transform=ax.transAxes)
    x = 0.04
    legend_y = 0.01
    for name, col in AA_LEGEND:
        rect = Rectangle((x, legend_y - 0.015), 0.02, 0.03,
                         facecolor=col, edgecolor="0.4", transform=ax.transAxes)
        ax.add_patch(rect)
        ax.text(x + 0.025, legend_y, name, ha="left", va="center",
                fontsize=9, transform=ax.transAxes)
        x += 0.16


def main() -> None:
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(CSV_PATH)
    flagged_mask = df["adapter_contaminated"].astype(bool)
    flagged = df[flagged_mask]
    print(f"  flagged={len(flagged):,}  clean={len(df) - len(flagged):,}")

    fwr4_seqs = load_fwr4_sequences()
    for tool, series in fwr4_seqs.items():
        if len(series) != len(df):
            raise RuntimeError(
                f"Row-count mismatch: {tool} has {len(series):,} rows "
                f"but adapter-analysis CSV has {len(df):,}"
            )

    plt.rcParams.update({
        "font.family":       "sans-serif",
        "font.size":         10,
        "axes.spines.top":   False,
        "axes.spines.right": False,
    })

    fig = plt.figure(figsize=(12.0, 10.5))
    gs = GridSpec(2, 1, height_ratios=[1.0, 1.55], hspace=0.55, figure=fig)
    ax_a = fig.add_subplot(gs[0])
    ax_b = fig.add_subplot(gs[1])

    draw_qc_pass_panel(ax_a, flagged)
    draw_sequence_panel(ax_b, fwr4_seqs, flagged_mask)

    out = PLOTS_DIR / "adapter_fr4_length_distribution.png"
    plt.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"  §3.4 figure → {out}")


if __name__ == "__main__":
    main()
