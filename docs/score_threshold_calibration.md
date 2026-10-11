# `--score-threshold` scale investigation

## Problem

The `--score-threshold` CLI flag (Python kwarg `score_threshold`) filters
domain hits below a bit-score cutoff, but the underlying scoring scale
differs by backend:

- **`--backend hmmer`**: pyhmmer per-domain bit-score (log2 likelihood ratio vs
  the null model).
- **`--backend nw`**: profile Needleman-Wunsch log2-odds against the winning
  germline PSSM. No null model.

Historically the same default (80) was applied to both. This document
quantifies the actual offset between the two scales, which motivated the
split defaults now in
[gracer/runner/core.py](../gracer/runner/core.py) (`_DEFAULT_SCORE_THRESHOLD_HMMER = 80.0`,
`_DEFAULT_SCORE_THRESHOLD_NW = 98.0`).

## Method

Script: [benchmarks/qualitative/nw_hmmer_score_calibration.py](../benchmarks/qualitative/nw_hmmer_score_calibration.py)

1. Load N sequences per corpus (default N=2000) from the OAS/OTS/PLAbDab-nano
   datasets already used elsewhere in `benchmarks/`.
2. Run both backends with `score_threshold=20` so nothing is filtered;
   extract `d.bitscore` from `domains[0]` for each sequence.
3. Join on sequence. Keep rows where both backends returned a domain and
   agreed on chain type + species (so both scores come from the same profile
   family — off-target hits are dropped as noise).
4. Report per-chain and per-profile stats on `delta = hmmer_bitscore − nw_bitscore`
   plus its correlation with sequence length.

The DB used for measurement was rebuilt from scratch with all four presets
(`gracer db build --preset antibody --preset tcr --preset vhh --preset vnar
--force`) to make mouse, alpaca, TCR, and VNAR profiles available to the
scan.

## Result

**The "small offset" is ~18.5 bits — roughly 23% of the default threshold of
80.** The NW backend's log2-odds scores are consistently *higher* than the
HMMER bit-scores for the same sequence and the same winning profile.

### On-target hits (dataset chain matches the classified chain)

n = 7,958. `delta = hmmer − nw` in bits, positive means HMMER is higher.

| chain | corpus | n | median | mean | std | IQR |
| --- | --- | --- | --- | --- | --- | --- |
| H | OAS heavy + PLAbDab-nano VHH | 3,959 | −17.83 | −17.95 | 2.04 | [−19.0, −16.7] |
| K | OAS kappa | 2,000 | **−19.45** | −19.46 | 1.13 | [−20.1, −18.7] |
| L | OAS lambda | 2,000 | **−18.56** | −18.62 | 1.77 | [−20.0, −17.4] |
| **overall** | | **7,958** | **−18.52** | −18.50 | 1.85 | [−19.7, −17.3] |

Length dependence: Pearson r ≈ −0.3 on IG (excluding TCR/off-target), slope
≈ −0.07 bits/residue. HMMER's null-model normalization penalizes longer
sequences by ~7 bits per 100 residues in a way NW doesn't.

### Off-target hits (TCR sequences misclassified to IGK/IGL)

n = 3,500 (see "Related pain point surfaced" below).

| bucket | n | median | std |
| --- | --- | --- | --- |
| K profile (2000 real kappa + 653 TCR-α) | 2,653 | −18.93 | **5.05** |
| L profile (2000 real lambda + 2840 TCR-β) | 4,840 | −15.18 | **5.49** |

The std jumps from ~1.5 → ~5.5 bits once off-target profile hits are
included. Not a calibration problem — a symptom of scoring semantics
diverging more when the profile doesn't fit the sequence well. Calibration
should be measured against on-target hits only.

### Scope limits

- **Only human IG profiles were measurable.** Both backends' classifiers
  never pick mouse, alpaca (VHH), TCR, or VNAR profiles for any of the
  test sequences we tried, even when the source organism matches. Alpaca
  VHH from PLAbDab-nano scores highest against the human IGH profile; TCR
  sequences from OTS score highest against IGK/IGL profiles.
- To measure per-profile calibration for mouse / TCR / VHH / VNAR HMMs we'd
  need to bypass the classifier and score sequences directly against a
  specific HMM. Not done yet.

## Resolution: per-backend defaults, no score-time calibration

Rather than paper over the ~18 bit gap by mutating emitted scores, the two
backends now have independent defaults so that `--score-threshold` denotes
equivalent stringency on typical human IG:

- `--backend hmmer` → 80 (unchanged)
- `--backend nw` → 98 (~80 + 18)

Rationale for this over baking a `+18` constant into NW emit-time scores:

- **Honest surface.** Emitted `d.bitscore` remains the raw NW log2-odds; any
  code that already consumes this field or persists it downstream does not
  silently shift.
- **No hidden calibration liability.** The 18 bit constant was measured on
  human IG only. Applying it uniformly would bake a human-IG assumption into
  mouse / TCR / VHH / VNAR scores that we haven't validated against.
- **Zero residual for typical usage.** Users pick a backend and get the
  default appropriate for that backend; there is nothing to calibrate.
- **Escape hatch preserved.** Users who genuinely want cross-backend
  comparability pass explicit `--score-threshold` values.

Alternatives considered and rejected:

1. **Single global +18 bits at NW emit time.** ±2 bits chain-dependent
   residual, up to 7 bits length-dependent residual; would surprise anyone
   reading `d.bitscore` for a numerical purpose.
2. **Per-chain constant + length correction.** ~1-bit residual but more code
   and still hides the offset inside the score field.
3. **Per-profile empirical offset stored in the DB.** Most accurate; most
   machinery. Overkill given the split-default approach has zero residual by
   construction.

## Output artefacts

- Script: [benchmarks/qualitative/nw_hmmer_score_calibration.py](../benchmarks/qualitative/nw_hmmer_score_calibration.py)
- Per-sequence TSV: `benchmarks/qualitative/results/nw_hmmer_score_calibration.tsv` —
  not committed (`benchmarks/qualitative/results/` is gitignored); regenerate by
  running the script above.
