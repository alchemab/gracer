# `--bit-score-threshold` scale investigation

## Problem

The CLI flag `--bit-score-threshold` (default 80) and the equivalent Python
kwarg `bit_score_threshold` are applied uniformly to both alignment backends:

- **`--backend hmmer`**: pyhmmer per-domain bit-score (log2 likelihood ratio vs
  the null model).
- **`--backend nw`**: profile Needleman-Wunsch log2-odds against the winning
  germline PSSM. No null model.

Docstrings in [gracer/cli/run.py:186](../gracer/cli/run.py#L186),
[gracer/models.py:56-66](../gracer/models.py#L56-L66), and
[gracer/numbering/profile_nw.py:16-17](../gracer/numbering/profile_nw.py#L16-L17)
describe the scales as "similar but not identical to within a small offset".
This document quantifies that offset.

## Method

Script: [benchmarks/qualitative/nw_hmmer_score_calibration.py](../benchmarks/qualitative/nw_hmmer_score_calibration.py)

1. Load N sequences per corpus (default N=2000) from the OAS/OTS/PLAbDab-nano
   datasets already used elsewhere in `benchmarks/`.
2. Run both backends with `bit_score_threshold=20` so nothing is filtered;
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

## Calibration options

Ranked by cost vs benefit:

1. **Single global constant, ~+18 bits added to NW scores at emit time
   in [gracer/numbering/profile_nw.py](../gracer/numbering/profile_nw.py).**
   Collapses the bulk of the gap. Introduces ±2 bits chain-dependent error
   and up to ~7 bits length-dependent error on long sequences. Makes
   `bit_score_threshold=80` mean the same thing on either backend for
   typical human IG sequences. Docstrings become literally true.
2. **Per-chain constant + length correction.** `delta ≈ intercept(chain) +
   slope · length`. Residual ~1-bit noise. More code; still one number per
   chain class stored alongside the profile.
3. **Per-profile empirical offset stored in the DB.** One calibration
   constant per HMM profile, computed at `db build` time from a reference
   set. Most accurate; most machinery. Probably overkill given the ~2-bit
   residual from option 1 is already smaller than typical threshold-tuning
   granularity.

Preferred next step: **option 1**, gated on re-measuring against mouse /
TCR / VHH / VNAR profiles via a direct-score script to check that the ~18
bit constant generalizes beyond human IG.

## Related pain points surfaced during this investigation

Documented here because they showed up while measuring but are logically
separate from the threshold problem.

- **TCR sequences silently misclassify to IGK/IGL** in both backends
  when TCR profiles are also in the DB. 224/2000 (11%) of TCR-α samples
  get *different* light-chain assignments from NW vs HMMER; the remaining
  89% get the same (wrong) assignment. Neither the classifier nor the CLI
  warns that TCR profiles were considered and lost. If the user passes
  `--restrict A B`, the returned result is 0 domains with no explanation.
- **`gracer db save-config` doesn't reflect actual DB contents.** During
  this investigation, the local DB held human IG HMMs on disk but the
  resolved-config metadata pointed at Chondrichthyes VNAR. `gracer db info`
  and `gracer db save-config` emitted the stale metadata rather than
  inspecting the built HMM file. The "reproducible restore" workflow from
  the README breaks when the resolved metadata drifts from the HMM file.

## Output artefacts

- Script: [benchmarks/qualitative/nw_hmmer_score_calibration.py](../benchmarks/qualitative/nw_hmmer_score_calibration.py)
- Per-sequence TSV: [benchmarks/qualitative/results/nw_hmmer_score_calibration.tsv](../benchmarks/qualitative/results/nw_hmmer_score_calibration.tsv)
