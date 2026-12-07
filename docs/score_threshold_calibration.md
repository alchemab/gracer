# Score Thresholds

`--score-threshold` (`score_threshold=` in Python) is the minimum score a hit needs to become a numbered domain. A sequence whose best hit falls below it is written as an `annotated=F` row, with `top_score` showing how close it came.

## The two backends score on different scales

- **`hmmer`**: HMMER's per-domain bit-score, a log2 likelihood ratio against HMMER's null model.
- **`nw`**: the profile Needleman–Wunsch log2-odds score against the winning germline profile, with no null model.

For the same hit, the `nw` score is 15–24 bits higher, more on longer queries, because HMMER's null model corrects for the query's length and NW has none. Measured on human IG chains (the same hit on both backends):

| Query length | Median `hmmer` − `nw` (bits) |
| --- | --- |
| ≤ 60 | −15.2 |
| 76–90 | −16.2 |
| 106–120 | −18.8 |
| 141–250 | −21.9 |
| 251–600 | −23.9 |

The offset follows the log of the length, as HMMER's null model does.

## Defaults

| Backend | Default |
| --- | --- |
| `hmmer` | 80 |
| `nw` | `98 + 4.7 × ln(L / 110)` for a query of L residues: 98 for a V domain, ~95 for a 60-residue fragment, ~105 for a 500-residue chain with its constant region |

The `nw` default is set so that both backends apply the same stringency at every length. Every domain of a multi-domain query uses the query's full length, as HMMER does. Scores are reported as computed: the `nw` `bitscore` column is the raw log2-odds, not shifted onto HMMER's scale.

Both defaults sit far above chance: residue-shuffled copies of real sequences score at most 13 on `hmmer` and 27 on `nw`.

The offset table, the length fit, the shuffled-sequence null and the check of what the `nw` default accepts and rejects against `hmmer`'s 80 come from `benchmarks/qualitative/nw_threshold_length_calibration.py`.

## Real proteins either side of the `hmmer` default

Shuffled sequences are an easy null. Real proteins test the default harder. On the human IG database (`--preset antibody`), with no threshold:

| Proteins | Best `hmmer` score (bits) |
| --- | --- |
| Reviewed human proteome without IG and TR genes (20,115; 135 give any hit) | 36 (CD8B; CD7 and CD8A 35, PD-1 28) |
| T-cell receptor chains, against IG profiles only | 39–63, called kappa or lambda |
| Surrogate light chain: VPREB1, VPREB3 | 102–109, numbered as lambda |
| HIV-1 broadly neutralising antibody light chains from the PDB, up to 40% V mutation (229) | lowest 109 |
| Their heavy chains, up to 40% V mutation (239) | lowest 108 |

- **Margins:** 80 sits 44 bits above any non-antibody human protein and 17 above a T-cell receptor scored against IG profiles. Below about 64, TCRs in a sample would be numbered as antibody light chains unless the database has TR genes.
- **Real chains clear it easily:** none of these antibodies needs a lower threshold. The one antibody chain under 80 is a 35O22 scFv heavy-chain variant in PDB 8D53 (69 bits, 46% from germline); the other 35O22 heavy chains score 89–115.
- **Simulated chains do not:** reads mutated without selection fall below 80 from about 30% amino-acid mutation. At 30–50%, 2–15% of simulated human kappa and 16–49% of lambda chains do, more the more of Cys23 and Trp41 are mutated. Those that miss score a median of 73–75 bits and those that pass 93–103, while every real light chain at 30–40% scores 109 or more. Selection keeps a real chain's framework, Cys23 and Trp41 among it, and the HMM score depends on it. Benchmarks on heavily mutated simulated reads therefore measure the simulator as much as the threshold.
- **Long proteins:** proteins over 2,000 residues are never aligned, so they cannot be false hits at any threshold.

From `benchmarks/qualitative/threshold_real_null.py` (UniProt 2026_04; the PDB entries found by searching for 44 antibody names); `--simulated` adds the GenAIRR light chains of `germline_call_accuracy.py`.

## Choosing a threshold

- The defaults suit V domains, fragments and full-length chains alike; most users never need to change them.
- To keep weaker hits (heavily mutated or unusual domains, short fragments), lower it and check `bitscore`, `v_aa_identity` and `complete_vdj` on what it adds.
- An explicit value is applied as given, on that backend's own scale, so pick it per backend: 80 on `hmmer` corresponds to about 98 on `nw` for a V domain.
- Scores are only comparable within a backend ([output format](output-format.md#scores)). The threshold is ignored by the igblast backends.
