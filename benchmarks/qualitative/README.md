# Qualitative benchmarks

Is the numbering and annotation right, and where do tools disagree? These
scripts produce the accuracy and concordance results. Setup and datasets are in the [benchmarks README](../README.md). All
examples run from the repository root. Outputs go to `results/`. It is
gitignored, but it holds the numbers the paper quotes, and most scripts
overwrite their files there; copy it aside before re-running one (see
[Regression checks](../README.md#regression-checks)).

## Cross-tool comparison: `compare.py`, then analyses

Most of the paper's tables come from one two-step flow.

**Step 1: number every sequence with every tool.**

```bash
python benchmarks/qualitative/compare.py --datasets paired ots_paired --n 10000
```

`compare.py` runs GRACER (hmmer and nw), ANARCI, ANARCII, AntPack and
immunum on the first `n` sequences of each dataset (`utils.load_sequences`).
It writes one CSV per tool per dataset to `results/data/<tool>_<dataset>.csv`:
chain type, V/J call, numbering and the seven region strings, with one row
per input sequence in input order. Cross-tool comparisons join on that row
index, never on matching residue strings.

**Step 2: run the analysis for the result you want.** These only read the CSVs:

| Script | Reads | Paper |
| --- | --- | --- |
| `visualize.py` | all datasets | Supplementary Section S8, Table S4 (coverage / concordance; plus overview plots) |
| `partial_seq_analysis.py` | `oas_heavy` (+ `paired` clean control) | Table 2, Supplementary Section S11, Table S7 |
| `j_frameshift_replication.py` | `oas_heavy` + the three `hiv_bulk_heavy` runs | Table 2, Supplementary Table S8 |
| `plot_j_frameshift_fr4.py` | `results/j_frameshift_analysis_oas_heavy.csv` from `partial_seq_analysis.py` | Supplementary Figure S1 |
| `oas_frameshift_prevalence.py` | every OAS human heavy-chain unit (ENA platform lookup, sampled runs; needs network) | Supplementary Section S11, Table S9 |
| `oas_artefact_survey.py` | 40 sampled OAS Illumina heavy-chain studies, every tool (needs network) | not reported in the paper |
| `vhh_classifier_eval.py` | `plabdab_nano_vhh`, `paired`, `therasabdab`, OAS mouse heavy, Li 2016 camelid libraries (needs network) | Supplementary Section S13, Table S12 |
| `analyze_tcr.py` | `ots_paired` | Table 2, Supplementary Section S14, Table S14 |
| `tcr_vj_concordance.py` | `ots_paired`; scores TCR V/J calls against the IgBLAST calls shipped with OTS | Supplementary Section S14 |
| `camelid_germline_type.py` | `camelid_scores.csv` from `vhh_classifier_eval.py`; types each camel read by the VH/VHH class of its called alpaca germline (needs a database with alpaca IGH) | Supplementary Section S13 |
| `trg_fr4_comparison.py` | three PDB human γ chains + a germline TRGV9/TRGJP1 chain (embedded) | Supplementary Section S14, Table S16 (TRG FR4) |
| `analyze_vnar.py` | PLAbDab-nano VNAR release (downloaded on first use) | Supplementary Section S15, Table S17 |
| `analyze_camelid_bulk.py` | `oas_camelid_heavy` | Table 2, Supplementary Table S13 |
| `plot_vhh_score_distribution.py` | `oas_camelid_heavy` (GRACER-NW) | not reported in the paper |
| `analyze_camelid_rescue.py` | `oas_camelid_heavy` | not reported in the paper |
| `analyze_vhh.py` | `plabdab_nano_vhh` | not reported in the paper |
| `plot_plabdab_nano.py` | `plabdab_nano_vhh` | not reported in the paper |

## Self-contained analyses

These scripts run the tools themselves. Several double as regression checks;
see [Regression checks](../README.md#regression-checks) for what to run after
which change.

| Script | What it does | Paper |
| --- | --- | --- |
| `analyze_hiv_rescue.py` | Long-CDR3 retune ablation (GRACER-HMMER, retune on vs off) on the three HIV-donor bulk repertoires, plus every tool on the long-CDR3 subset. Caches per-donor CSVs in `results/data/hiv_bulk/` | Table 2, Supplementary Section S12, Tables S10–S11 |
| `plot_hiv_rescue_curve.py` | Full-FR4 share by CDR3 length, retune on vs off, from those cached CSVs | Supplementary Figure S2 |
| `long_cdr3_failure_rate.py` | HMM truncation rate at swept I→I junction values | Supplementary Section S3 |
| `scheme_fidelity.py` | Per-scheme match vs ANARCI on the therapeutic mAbs in `tests/anarci_output/` | Supplementary Section S2 |
| `scheme_concordance.py` | Exact and per-position agreement with ANARCI in all five schemes on the `paired` chains `compare.py` numbers, GRACER-HMMER and GRACER-NW (needs ANARCI) | Supplementary Section S2 |
| `scheme_invariants.py` | Scheme invariants (label order, residues, insertion sites, conserved anchors, region bounds, span, idempotence) in all five schemes on OAS heavy, kappa and lambda reads from the CDR3-length and truncation tails; no reference tool | not reported in the paper |
| `germline_numbering_audit.py` | Test A: numbering of every shipped IGHV germline vs IMGT's own gapping | not reported in the paper |
| `mutated_cdr2_audit.py` | Test B: CDR2 gap pattern on somatically mutated sequences vs their germline | not reported in the paper |
| `cdr2_disagreement_audit.py` | CDR2 gap pattern on the OAS heavy sequences where the tools disagree, scored against the called germline | regression check, not in the paper |
| `multi_domain_support.py` | Domains returned by every tool on synthetic scFv and tandem constructs built from Thera-SAbDab | Table 1, Supplementary Section S1 |
| `fwr1_fill_accuracy.py` | `--fill-fwr1` cut-and-restore accuracy on `paired` (5' RACE, so FWR1 is observed), plus how often `oas_heavy` reads start inside FWR1 and what the fill does for them. `--ablang` adds AbLang2 restore, alone and with the partner chain (needs `ablang2`) | Supplementary Section S16, Tables S18–S19 |
| `c_tail_length.py` | C-call identity by tail length against the installed database's C genes: real C prefixes (unmutated and substituted), isotypes and subclasses missing from the references, non-C tails (V alone or behind a linker or tag, shuffled C, another chain's C) and tails out of register. `--reads` scores the CH1 tails of real 10x heavy reads from OAS paired files against 10x's own isotype call. Sets the 20-residue minimum and the `_C_MIN_IDENTITY` floor; needs a database with C genes (OGRDB) | not reported in the paper |
| `light_chain_vj_attribution.py` | V/J identity attribution on light chains, GRACER vs AntPack vs igblastp | not reported in the paper |
| `germline_call_accuracy.py` | V and J gene and allele call accuracy of GRACER (hmmer, nw), igblastn, igblastp, ANARCI and AntPack: against AIRRship-simulated truth on human IGH (`airrship`) and GenAIRR-simulated truth on human and mouse IGH, IGK and IGL (`genairr`), by mutation band, and against igblastn on real OAS human heavy, kappa, lambda and mouse heavy repertoires (`real`). Scores 1/k over classes of alleles identical over the read's IMGT span, so unbreakable ties cost nothing and wide ties earn nothing. Builds its own database from `lockfiles/human_mouse_ig_tr.lock.yml` | regression check, not in the paper |
| `d_call_agreement.py` | D/D2 calls vs IgBLAST's nucleotide `d_call` in OAS (gene and CDR3 position, stratified by IgBLAST's D length), plus the call rate on shuffled junctions — `--null-reps` for a spread on the small inverted and D-D counts, which is how inverted D was evaluated and then dropped (the `p0`/`p1`/`p2` labels are inverted-frame penalties of 0, 1 and 2). Results merge into `results/d_call_agreement_<dataset>.json` by `--label` | regression check, not in the paper |
| `inverted_d_composition.py` | Orientation skew of the database's D translations and of called D windows. A negative result: the reverse-complement rows are intrinsically His/Pro/Lys-rich, so composition cannot validate an inverted D call — the docstring records why. Inverted D is no longer called, so only the germline arm is informative | negative result, not in the paper |
| `inverted_d_nt_decoy.py` | Target-decoy test of the published nucleotide filter for inverted D (Prabakaran et al. 2025) on CDR3 nucleotides: real inverted D queries vs shuffled and reversed decoys, forward D as positive control. A negative result: the filter does not separate inverted D from decoys, which is why gracer does not call it. Needs the IgBLAST nucleotide databases | negative result, not in the paper |
| `plot_gracer_nw_schematic.py` | Pipeline diagram | Figure 1 |
| `plot_graphical_abstract.py` | Graphical abstract, drawn from Table 2's values | graphical abstract |
| `nw_threshold_length_calibration.py` | Fits the `hmmer` − `nw` offset against ln(query length) on trimmed and flanked queries (OAS heavy held out), and checks what the length-aware `nw` default accepts and rejects against `hmmer`'s flat 80 | [docs/score_threshold_calibration.md](../../docs/score_threshold_calibration.md) |
| `threshold_real_null.py` | Best `hmmer` score, with no threshold, of the reviewed human proteome (IG and TR genes, surrogate light chain and everything else apart) and of human chains from PDB structures of HIV-1 broadly neutralising antibodies by V mutation: what the default 80 lets through and what it would cost real, heavily mutated chains. `--simulated` contrasts the GenAIRR light chains of `germline_call_accuracy.py`, by mutation from the true germline and mutated Cys23/Trp41. Downloads from UniProt and RCSB into `data/threshold_null/` | [docs/score_threshold_calibration.md](../../docs/score_threshold_calibration.md) |
| `nw_hmmer_agreement.py` | Per-residue numbering agreement between the `hmmer` and `nw` backends on heavy, light, TCR, VHH, VNAR, therapeutic, long-CDR3 and truncated inputs; disagreements scored against the conserved anchors and written out for review. Re-run after HMM, Phase 2 or scheme changes | regression check, not in the paper |
| `nucleotide_input_eval.py` | `number(nucleotide=True)`: frame choice against IgBLAST, frameshifts, the J-tail motif and speed against `igblastn` (modes `frames`, `frameshift`, `motif`, `speed`) | Supplementary Section S6; [docs/nucleotide-input.md](../../docs/nucleotide-input.md) |
| `test_boost_neutrality.py` | Numbering agreement with the I108 junction boost on vs off, by CDR3 length | regression check, not in the paper |
| `junction_ii_sensitivity.py` | Sweeps the I108 I→I value over HMMs rebuilt in memory from gene subsets, every allele, OGRDB human, mouse, alpaca and a multi-species set; reports truncation, Cys104 misanchoring and IMGT changes per value, plus the two long-CDR3 guard sequences | Supplementary Section S3 |
| `species_preclassifier.py` | Species narrowing of the unrestricted HMMER scan: how far below the top ungapped score the full scan's winning species sits, profiles kept per margin, and (`--identity`) output with narrowing on vs off | regression check, not in the paper |
| `preclassifier_equivalence.py` | Numbers OAS heavy/kappa/lambda/paired, PLAbDab-nano VHH and OTS TCR with the chain-class pre-filter on and off and compares every domain, call and bit score | Supplementary Section S1 |
| `v_call_label_ties.py` | Resolves GRACER's and ANARCI's V labels on `paired` to germline proteins: gene-level, allele-level and gene-or-same-sequence agreement | Supplementary Section S8 |
| `cross_species_numbering.py` | Leave-one-species-out: builds an 11-species GENE-DB + OGRDB database into its own `GRACER_DB_DIR` and compares numbering under each `species=` restriction with the source species' own HMMs | not reported in the paper |
| `vertebrate_preset_mining.py` | Numbers germline V+J joins of the 20 IMGT/GENE-DB species the `vertebrate` preset lacks, against the preset and against each species' own germlines; `--mutation-rate` substitutes V residues, `--anarcii` adds ANARCII's accuracy model on the same domains, scored by the same rule | Supplementary Section S17 |

Three scripts change gracer's HMM tuning by editing module globals in
`gracer.numbering.hmm`: `long_cdr3_failure_rate.py`,
`test_boost_neutrality.py` and `junction_ii_sensitivity.py`. That only affects HMMs loaded in the same
process, so all three keep the scan in-process: `run_hmmer` directly, or
`number(ncpu=1)`. Spawned pool workers re-import the module with the
defaults, and a comparison run through them would compare the default
against itself.

## D–D fusion study: `dd_fusion/` (Supplementary Section S5)

A self-contained pipeline over OAS Jaffe 2022 and Rubelt 2016 files.
Run the steps in order:

1. `select_units.py` picks the OAS files for the 2×2 design and writes
   `download_manifest.tsv`.
2. `download.py` fetches them (resumable) into `benchmarks/data/`.
3. `pool_qc_subsample.py` applies QC and subsamples 10k per (cell, donor)
   into `pools/`.
4. `run_gracer.py` gets V/D/D2/J calls into `gracer_results/`.
5. `analyse.py` computes the per-donor and per-cell D–D rates and draws the
   plots.
6. Controls: `length_stratified.py` (CDR3-length confound), `shuffle_null.py`
   (shuffled-CDR3 false-positive rate), `nt_validation.py` (nucleotide-level
   confirmation).

The summary `.tsv` files and `plots/` in that folder are the committed
results the paper cites. They were regenerated after the D-calling rewrite
(D confined to the junction V and J leave
unexplained, local alignment, minimum scores), which cut D-D calls about
sevenfold. `run_gracer.py` skips pools whose output already exists, so
delete `gracer_results/` before re-running after a caller change.
`analyse.py`, `length_stratified.py`, `shuffle_null.py` and
`nt_validation.py` need matplotlib (see the benchmarks README setup).

## Germline pinning

For the paper's exact germline set, build from
[publication.lock.yml](../lockfiles/publication.lock.yml) first. The scripts
that build their own databases (S3, S4, S17) do so from the other lockfiles in
[lockfiles/](../lockfiles/); see
[Germline databases](../README.md#germline-databases) in the benchmarks README.
