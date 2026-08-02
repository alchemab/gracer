"""
§3.4 figure — Behaviour on adapter-contaminated OAS heavy-chain reads.
Two panels:
  (a) FR4 length distribution per tool on flagged reads.
  (b) Top FR4 sequences emitted by immunum and ANARCI-II on flagged reads,
      shown alongside the canonical J-element tails observed on clean reads.
      Length-only view in (a) hides the mismatch — panel (b) makes the
      translated-primer footprint visible.

Usage (from benchmarks/):
    python qualitative/plot_adapter_fr4_lengths.py
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

RESULTS_DIR = Path(__file__).parent / "results"
DATA_DIR    = RESULTS_DIR / "data"
PLOTS_DIR   = RESULTS_DIR / "plots"

CSV_PATH = RESULTS_DIR / "adapter_analysis_oas_heavy.csv"
DATASET  = "oas_heavy"

# Tool order matches Table 5 (most-aggressive first, most-conservative last)
TOOLS = [
    ("anarcii",      "ANARCI-II",    "#7B1FA2"),
    ("immunum",      "immunum",      "#2E7D32"),
    ("anarci",       "ANARCI",       "#E65100"),
    ("gracer_hmmer", "GRACER-HMMER", "#1565C0"),
    ("gracer_nw",    "GRACER-NW",    "#42A5F5"),
]

# Panel (b): tools whose top motifs we show side-by-side (aggressive vs J-tail).
MOTIF_TOOLS = [
    ("anarcii", "ANARCI-II", "#7B1FA2"),
    ("immunum", "immunum",   "#2E7D32"),
]

QC_THRESHOLD = 8
MOTIF_TOP_N  = 6   # top motifs shown per tool per group


def load_fwr4_sequences() -> dict[str, pd.Series]:
    """Load the per-tool FR4 amino-acid column, aligned row-by-row with the
    adapter-analysis CSV."""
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


def top_motifs(series: pd.Series, min_len: int, top_n: int) -> list[tuple[str, int]]:
    filtered = series[series.str.len() >= min_len]
    counts = filtered.value_counts().head(top_n)
    return list(counts.items())


def draw_length_panel(ax, flagged: pd.DataFrame) -> None:
    all_lens = []
    for tool, _, _ in TOOLS:
        all_lens.extend(flagged[f"{tool}_fwr4_len"].fillna(0).astype(int).tolist())
    max_len = min(max(all_lens) if all_lens else 0, 15)
    centers = np.arange(0, max_len + 1)

    n_tools = len(TOOLS)
    width = 0.8 / n_tools
    for i, (tool, label, color) in enumerate(TOOLS):
        vals = flagged[f"{tool}_fwr4_len"].fillna(0).astype(int)
        counts = np.array([(vals == c).sum() for c in centers])
        pct = counts / counts.sum() * 100 if counts.sum() else counts
        offset = (i - (n_tools - 1) / 2) * width
        ax.bar(centers + offset, pct, width=width * 0.9,
               color=color, alpha=0.85, label=label)

    ax.axvline(QC_THRESHOLD - 0.5, color="black", linestyle="--",
               linewidth=1, alpha=0.6,
               label=f"QC threshold (FR4 ≥ {QC_THRESHOLD} aa)")
    ax.set_xlabel("FR4 length (aa)")
    ax.set_ylabel("% of flagged reads")
    ax.set_title(f"(a) FR4 length distribution on flagged reads (n={len(flagged):,})",
                 fontweight="bold", loc="left")
    ax.set_xticks(centers[::2])
    ax.set_xlim(-0.5, max_len + 0.5)
    ax.legend(loc="upper left", frameon=False, fontsize=9)


def draw_motif_panel(
    ax,
    fwr4_seqs: dict[str, pd.Series],
    flagged_mask: pd.Series,
) -> None:
    """Text table: for each aggressive tool, top-N FR4 sequences on flagged
    reads (translated-primer motifs) vs top-N on unflagged reads (canonical
    J-element tails), shown side-by-side."""
    ax.axis("off")

    # Layout: two column groups per tool, tools stacked vertically.
    row_h  = 0.09
    y0     = 0.94
    x_flag = 0.02
    x_clean = 0.52
    header_font = 10
    body_font   = 9.5

    ax.text(0.5, 1.02,
            "(b) Top FR4 sequences emitted on flagged vs clean reads",
            ha="center", va="bottom", fontweight="bold",
            fontsize=11, transform=ax.transAxes)

    ax.text(x_flag, y0, "Flagged reads (translated primer)",
            fontsize=header_font, fontweight="bold",
            transform=ax.transAxes)
    ax.text(x_clean, y0, "Clean reads (canonical J tail)",
            fontsize=header_font, fontweight="bold",
            transform=ax.transAxes)

    y = y0 - row_h
    for tool, label, color in MOTIF_TOOLS:
        seqs = fwr4_seqs[tool]
        flagged_seqs   = seqs[flagged_mask.values]
        unflagged_seqs = seqs[~flagged_mask.values]

        flag_motifs = top_motifs(flagged_seqs,   min_len=8, top_n=MOTIF_TOP_N)
        clean_motifs = top_motifs(unflagged_seqs, min_len=8, top_n=MOTIF_TOP_N)

        # Tool label row
        ax.text(x_flag - 0.01, y, label,
                fontsize=header_font, fontweight="bold",
                color=color, transform=ax.transAxes)
        y -= row_h * 0.7

        # Two-column body: sequences in monospace, counts alongside
        for i in range(max(len(flag_motifs), len(clean_motifs))):
            if i < len(flag_motifs):
                seq, cnt = flag_motifs[i]
                ax.text(x_flag, y, f"{seq}",
                        fontsize=body_font, family="monospace",
                        transform=ax.transAxes)
                ax.text(x_flag + 0.30, y, f"n={cnt:,}",
                        fontsize=body_font - 1, color="0.35",
                        transform=ax.transAxes)
            if i < len(clean_motifs):
                seq, cnt = clean_motifs[i]
                ax.text(x_clean, y, f"{seq}",
                        fontsize=body_font, family="monospace",
                        transform=ax.transAxes)
                ax.text(x_clean + 0.30, y, f"n={cnt:,}",
                        fontsize=body_font - 1, color="0.35",
                        transform=ax.transAxes)
            y -= row_h * 0.7
        y -= row_h * 0.4


def main() -> None:
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(CSV_PATH)
    flagged_mask = df["adapter_contaminated"].astype(bool)
    flagged   = df[flagged_mask]
    unflagged = df[~flagged_mask]
    print(f"  flagged={len(flagged):,}  unflagged={len(unflagged):,}")

    fwr4_seqs = load_fwr4_sequences()
    # Row-count sanity check — the analysis CSV must be aligned with per-tool CSVs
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
        "axes.grid":         True,
        "axes.grid.axis":    "y",
        "grid.alpha":        0.35,
        "grid.linestyle":    "--",
    })

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.0),
                             gridspec_kw={"width_ratios": [1.1, 1.0]})

    draw_length_panel(axes[0], flagged)
    draw_motif_panel(axes[1], fwr4_seqs, flagged_mask)

    plt.tight_layout()

    out = PLOTS_DIR / "adapter_fr4_length_distribution.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  §3.4 figure → {out}")


if __name__ == "__main__":
    main()
