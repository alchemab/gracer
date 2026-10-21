# Output Format

## AIRR conformance note

GRACER is an **amino-acid-first** tool. Its TSV output is **AIRR-schema-conformant for the amino-acid-derivable subset** of the [AIRR Community rearrangement schema](https://docs.airr-community.org/en/stable/datarep/rearrangements.html): field names, types, T/F booleans, empty-string nulls, 1-based coordinates, and locus names (`IGH`, `IGK`, `IGL`, `TRA`, `TRB`, `TRG`, `TRD`) all follow the standard. Germline references default to IMGT/GENE-DB (canonical IMGT allele nomenclature); OGRDB, the AIRR Community-endorsed germline database, is a first-class opt-in source configured via `build_config.yml`.

**This is not equivalent to full AIRR compliance or AIRR Software WG endorsement.** The rearrangement schema marks several nucleotide-level fields as MANDATORY, which GRACER cannot produce from amino-acid input: `sequence` (NT) and `rev_comp` (both written on `igblastn` only), `sequence_alignment`, `germline_alignment`, `junction` (NT), and the CIGAR strings (`v_cigar`, `d_cigar`, `j_cigar`). The `productive` flag likewise has a nucleotide-level definition in AIRR (V-J in-frame, no stop codons, `junction % 3 == 0`) that an AA-only tool can only approximate.

The nucleotide `--backend igblastn` engine reads IgBLAST's official AIRR (outfmt 19) output, and from it writes nucleotide gene identities (`v_identity`, …) and germline-reference coordinates (`v_germline_start`, …) under their AIRR names. It also writes the read as IgBLAST oriented it to `sequence` (reverse-complemented when `rev_comp` is `T`; `sequence_start`/`sequence_end` index this, not the raw input), and IgBLAST's translation to `sequence_aa`. It writes the same column set as the other backends otherwise: IgBLAST's nucleotide alignments, nucleotide junction and CIGAR strings are not carried through.

The output also includes GRACER-specific extension columns (e.g. `hmm_species`, `v_call_species`, `v_aa_mismatch`, `annotated`) alongside the AIRR-standard field names and numbered position columns.

**An AIRR name is used only where the value means what AIRR defines.** AIRR's `v_identity` etc. are identities of a nucleotide alignment, and its `v_germline_start`/`_end` are coordinates in the germline reference sequence. The `hmmer`, `nw` and `igblastp` backends align amino acids, so they report `v_aa_identity` etc. instead; and `hmmer`/`nw` report where the V and J regions sit in the chosen numbering scheme as `v_numbering_start`/`_end` and `j_numbering_start`/`_end`. Only the backend that produces a column's values writes it, so each output carries one of each pair.

---

## TSV columns

Output follows the [AIRR Community rearrangement schema](https://docs.airr-community.org/en/stable/datarep/rearrangements.html) for the fields it emits (see conformance note above). Each row is one numbered domain.

V/J columns are populated with `--assign-germline`. D gene columns (`d_call`, `d2_call`, …) additionally require `--assign-d-gene`. C gene columns (`c_call`, …) additionally require `--assign-c-gene`. FWR1 fill columns (`fwr1_fill_aa`, …) require `--fill-fwr1`, and mutation columns (`v_mutations_aa`, …) `--mutations` (both `hmmer`, `nw`).

| Column | Description |
| --- | --- |
| `sequence_id` | Input sequence identifier |
| `sequence` | Nucleotide read as IgBLAST oriented it (`igblastn` only) |
| `sequence_aa` | Input sequence. On `igblastn`, IgBLAST's translation from the V start, in the V frame, to the end of the read (a 5′ leader is dropped, a 3′ constant region kept); empty when no V gene was found |
| `rev_comp` | `T` when IgBLAST reverse-complemented the read (`igblastn` only) |
| `locus` | AIRR locus name (e.g. `IGH`) |
| `hmm_species` | Species assigned by the HMM hit |
| `top_score` | Best bitscore seen for the query, regardless of threshold. See *Score fields* below |
| `bitscore` | Bitscore of the accepted domain. Backend-dependent — see *Score fields* below |
| `evalue` | E-value of the accepted domain. Empty on the `nw` backend (no null model) |
| `v_call` | V gene name |
| `v_call_species` | Species of the assigned V gene. When alleles of more than one species tie (they all appear in `v_call`), every species, comma-separated, the one J/D/C were scored against first |
| `v_aa_identity` | Fractional amino-acid identity of the V region to the assigned germline (`hmmer`, `nw`, `igblastp`). On `hmmer`/`nw`, scored over the germline positions between the read's first and last numbered residue, so a truncated read is not penalised for what it never covered |
| `v_identity` | Fractional nucleotide identity of the V alignment, from IgBLAST (`igblastn` only) |
| `v_aa_mismatch` | Mismatch count in the V region. On `hmmer`/`nw`, the positions `v_mutations_aa` lists: an `X` in the query and the V gene's last codon, next to the recombination junction, are not counted (see [how_it_works.md](how_it_works.md#germline-mutations)) |
| `v_mutations_aa` | Where the domain differs from the V call, comma-separated, as germline residue, position in `--scheme`, query residue (`S35T,G58D`, or `A82AT` at an insertion code); against the first allele of a tied call. Empty for a domain identical to its germline |
| `v_mutations_ambiguous` | Comma-separated positions in `v_mutations_aa` where another allele tied for the call carries the query's residue |
| `v_numbering_start`, `v_numbering_end` | First and last scheme position numbered in the V region (up to the end of FWR3), in the chosen `--scheme` (`hmmer`, `nw`) |
| `v_germline_start`, `v_germline_end` | 1-based start and end of the V alignment in the germline reference sequence, from IgBLAST (amino-acid positions on `igblastp`, nucleotide on `igblastn`) |
| `fwr1_fill_aa` | For a domain that starts inside IMGT FWR1 (positions 2–26): the FWR1 residues it is missing, from the V call, in order, to go before its first residue (`sequence_start`). Where alleles tied for the call disagree, the residue most of them carry (the first-sorting allele's on an even split). Empty when nothing is missing; empty, with the other fill columns, for a domain that starts later. These residues are inferred, not observed: numbering, regions and identities leave them out. Accuracy, and a comparison with AbLang2: [how_it_works.md](how_it_works.md#fwr1-fill) |
| `fwr1_fill_ambiguous` | Comma-separated 1-based positions in `fwr1_fill_aa` where the tied alleles disagreed |
| `fwr1_unfilled` | FWR1 positions left out of the fill because no tied V reference reaches them (some references start inside FWR1). `0` when the fill reaches the start of FWR1 |
| `d_call` | D gene name (IGH, TRB, TRD only); empty when no stretch of the junction scores high enough. An amino-acid-level hint, not a gene-usage estimate: see the D-call note in [python-api.md](python-api.md#domainresult) |
| `d_call_species` | Species of the assigned D gene |
| `d_aa_identity` | Fractional amino-acid identity of the matched CDR3 stretch to the D germline (`d_identity` on `igblastn`, nucleotide) |
| `d_aa_mismatch` | Mismatch count in the matched CDR3 stretch |
| `d_frame` | Reading frame of the D gene (1, 2 or 3; only forward frames are called, see the D-call note in [python-api.md](python-api.md#domainresult)) |
| `d2_call` | Second D gene of a candidate D-D fusion, 3' of `d_call` and not overlapping it. NT-level validation is recommended before treating any specific call as a confirmed D-D fusion |
| `d2_call_species` | Species of the assigned second D gene |
| `d2_aa_identity` | Fractional amino-acid identity of the second D gene CDR3 window |
| `d2_aa_mismatch` | Mismatch count in the second D gene window |
| `d2_frame` | Reading frame of the second D gene |
| `j_call` | J gene name |
| `j_call_species` | Species of the assigned J gene |
| `j_aa_identity` | Fractional amino-acid identity of the J region to the assigned germline (`j_identity` on `igblastn`, nucleotide). Scored over the read's span as `v_aa_identity` is |
| `j_aa_mismatch` | Mismatch count in the J region. On `hmmer`/`nw`, the positions `j_mutations_aa` lists, which leave out the J gene's first two codons (three on heavy, TRB and TRD chains) |
| `j_mutations_aa`, `j_mutations_ambiguous` | As `v_mutations_aa` / `v_mutations_ambiguous`, for the J call |
| `j_numbering_start`, `j_numbering_end` | First and last scheme position numbered in the J region (from the start of FWR4) (`hmmer`, `nw`) |
| `j_germline_start`, `j_germline_end` | As `v_germline_*`, for the J alignment (IgBLAST backends) |
| `c_call` | C gene (isotype) name; populated when the input includes the constant region |
| `c_call_species` | Species of the assigned C gene |
| `c_aa_identity` | Fractional amino-acid identity of the post-J tail to the C germline |
| `c_aa_mismatch` | Mismatch count in the scored C region |
| `junction_aa` | FWR3 C-anchor + CDR3 + FWR4 N-anchor |
| `annotated` | `T` for a numbered domain. `F` for a sequence with no numbered domain: no hit above the threshold, or a hit whose CDR was too long for the scheme's insertion codes (see [long CDRs](numbering-schemes.md#long-cdrs-and-insertion-codes)). An `F` row keeps `top_score` |
| `<position columns>` | One column per numbered position (e.g. `1`, `2`, `111A`), holding the residue; `-` for a gap, i.e. a position inside the stretch the domain's alignment covers (first to last numbered residue) that holds none, insertion codes included; empty (null in Parquet, NaN in `to_pandas()`) for a position outside that stretch, which the read did not reach. So `-` always means a deletion, never truncation |
| `fwr1_aa`–`fwr4_aa`, `cdr1_aa`–`cdr3_aa` | Region sequences (present when `--regions` or `--cdr-definition` is used). They follow `--cdr-definition` when given, otherwise the scheme's own boundaries; see [region boundaries](numbering-schemes.md#region-boundaries) |

## Score fields

`bitscore`, `top_score`, and `evalue` are backend-dependent — do not compare them across backends without translation.

| Backend | `bitscore` / `top_score` | `evalue` |
| --- | --- | --- |
| `--backend hmmer` (default) | pyhmmer per-domain bitscore: log2 likelihood ratio of the sequence under the germline HMM vs its null model. Roughly length-dependent. | Independent per-domain e-value from pyhmmer. |
| `--backend nw` | NW log2-odds alignment score against the winning germline profile. Runs 15–24 bits higher than HMMER bitscores for on-target hits, more on longer queries, so `--score-threshold` defaults differ per backend (80 for hmmer; for nw 98 on a V domain, scaled with length); see [score_threshold_calibration.md](score_threshold_calibration.md). | Empty (no null model exists for a pure alignment score). |
| `--backend igblastp` | BLAST bitscore of the V-gene hit that anchored the annotation (from IgBLAST's tabular output). | E-value of the same V-gene hit. |
| `--backend igblastn` | `0.0` — placeholder. IgBLAST's AIRR (outfmt 19) output does not expose the V-hit BLAST score directly, so no real score is currently plumbed through. | `0.0` — placeholder. Same reason. |

Use `bitscore` as a numbering-confidence signal *within* a backend; use `v_aa_identity` / `j_aa_identity` (`v_identity` / `j_identity` on `igblastn`) and region completeness for germline-fit QC. Amino-acid and nucleotide identities are not interchangeable.

### How `bitscore`, `top_score`, `evalue`, and `--score-threshold` relate

They answer different questions and are only partially redundant:

- **`bitscore`** is the score of *this accepted domain*. Per-domain: an scFv row for the light domain shows the light domain's own bitscore.
- **`evalue`** is the significance of *this accepted domain* (HMMER: per-domain independent e-value; nw: empty; igblastp: V-gene hit e-value).
- **`top_score`** is the best score any profile produced for the *whole query*, before threshold filtering. Per-sequence: on multi-domain output the same value is repeated on every domain row. On the `igblast*` backends it is a `0.0` placeholder (no HMM was scanned).
- **`--score-threshold`** gates whether a candidate domain becomes an accepted domain. It applies to `bitscore` (and its NW analogue). `top_score` is computed *before* the threshold, so it survives filtering — sequences that fail to number emit one row with empty domain fields and a populated `top_score`, so you can see how close the peak came to the cut.

Common single-domain case (no `--hmmer-species` filter, one accepted domain): `top_score == bitscore`. They diverge when: (a) the sequence is multi-domain — each domain has its own `bitscore` but `top_score` is the single per-sequence peak, so `bitscore <= top_score` for every row; (b) the top-scoring HMM hit was filtered out by `--hmmer-species`; or (c) two profiles hit the same query interval and the interval-dedup step (walked by i-evalue) kept a slightly-lower-bitscore hit.
