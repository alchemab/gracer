# Output Format

`gracer annotate` (and `annotate()`, `to_dataframe()`, `GracerResults.to_pandas()`) writes one row per numbered domain: a multi-domain construct (scFv, bispecific) gets one row per domain, and a sequence with no numbered domain gets one `annotated=F` row. The format follows the `--outfile` extension: TSV or CSV (optionally `.gz`), or Parquet.

## AIRR conformance

GRACER is an amino-acid-first tool. Its output conforms to the amino-acid-derivable subset of the [AIRR Community rearrangement schema](https://docs.airr-community.org/en/stable/datarep/rearrangements.html): field names, types, `T`/`F` booleans, empty-string nulls, 1-based coordinates and locus names (`IGH`, `IGK`, `IGL`, `TRA`, `TRB`, `TRG`, `TRD`).

This is not full AIRR compliance. The schema's mandatory nucleotide fields (`sequence_alignment`, `germline_alignment`, nucleotide `junction`, the CIGAR strings) cannot come from amino-acid input, and `productive` has a nucleotide-level definition that an amino-acid tool can only approximate. `--backend igblastn` writes `sequence` and `rev_comp` from IgBLAST's AIRR output, but not its nucleotide alignments or CIGAR strings.

An AIRR name is used only where the value means what AIRR defines. AIRR's `v_identity` is the identity of a nucleotide alignment, so the amino-acid backends (`hmmer`, `nw`, `igblastp`) report `v_aa_identity` instead, and `hmmer`/`nw` report where the V and J regions sit in the chosen scheme as `v_numbering_start`/`_end` rather than germline coordinates. Each output carries only the columns its backend fills. Columns beyond the schema (`hmm_species`, `v_call_species`, `vhh_score`, the position columns, …) are GRACER extensions.

## Columns

V/J columns need `--assign-germline`; D columns also `--assign-d-gene`, C columns `--assign-c-gene`; the FWR1-fill columns need `--fill-fwr1`, the mutation columns `--mutations` and the top-allele columns `--top-v-alleles` / `--top-j-alleles` and the top-gene columns `--top-v-genes` / `--top-j-genes` (all `hmmer`/`nw` only). Region columns need `--regions` or `--cdr-definition`.

### Sequence and domain

| Column | Description |
| --- | --- |
| `sequence_id` | Input identifier: the first token of a FASTA description, the `sequence_id` column of a table (else the row index), or the index of a plain sequence |
| `sequence` | `igblastn` only: the nucleotide read as IgBLAST oriented it |
| `sequence_aa` | The input sequence. On `igblastn`, IgBLAST's translation from the V start, in the V frame, to the end of the read |
| `rev_comp` | `igblastn` only: `T` when IgBLAST reverse-complemented the read |
| `annotated` | `T` for a numbered domain. `F` for a sequence with no numbered domain: no hit above the threshold, a CDR too long for the scheme's insertion codes ([long CDRs](numbering-schemes.md#long-cdrs-and-insertion-codes)), or characters outside the amino-acid alphabet |
| `domain_idx` | 0-based index of the domain within its sequence, N to C |
| `sequence_start`, `sequence_end` | 1-based first and last residue of the domain in `sequence_aa` (in `sequence` on `igblastn`) |
| `locus` | AIRR locus (`IGH`, `IGK`, …) |
| `hmm_species` | Species of the best-scoring HMM. For the species of the germline, use `v_call_species` |
| `productive` | `F` on a stop codon (`stop_codon`). Otherwise `T` when the domain reaches FWR4, and empty when it ends in FWR3 or CDR3, where an amino-acid read cannot show whether V and J are in frame. Empty on `igblastp`, which has no reading frame |
| `stop_codon` | `T` when the domain contains `*`, or ends before the end of FWR4 and the residues after it (up to the next domain) do, as on a read frameshifted before J |
| `contains_x` | `T` when the domain contains an `X` |
| `complete_vdj` | `T` when the domain starts at FWR1 and reaches FWR4 |
| `truncation_nterm` | Where the domain starts: `none` (at FWR1's first position), `fwr1_short` (inside FWR1), `fwr1_missing` (CDR1 intact), `cdr1_partial`, `cdr1_missing` |
| `truncation_cterm` | Where it ends: `none` (FWR4 complete), `fwr4_short`, `fwr4_missing` (CDR3 intact), `cdr3_partial`, `cdr3_missing` |
| `vhh_score` | Heavy chains under IMGT/Kabat/Chothia/Martin: 0–1 from the FR2 hallmark tetrad (IMGT 42/49/50/52), 1 for the VHH tetrad F/E/R/G, 0 for the classical VH tetrad V/G/L/W. A score, not a probability |

### Alignment scores

| Column | Description |
| --- | --- |
| `top_score` | Best score any profile gave the whole query, before the threshold; kept on `annotated=F` rows |
| `bitscore` | Score of this domain |
| `evalue` | E-value of this domain (`hmmer`, `igblastp`); empty on `nw` |

See [Scores](#scores) below.

### V, D, J and C calls

| Column | Description |
| --- | --- |
| `v_call`, `j_call` | Germline allele; tied alleles comma-separated |
| `v_call_species`, `j_call_species` | Species of the call. For a V call tied across species, every species, the one J/D/C were scored against first |
| `v_aa_identity`, `j_aa_identity` | Amino-acid identity to the call (`hmmer`, `nw`, `igblastp`). On `hmmer`/`nw`, over the germline positions between the domain's first and last residue, so a truncated read is not penalised for what it never covered |
| `v_identity`, `j_identity` | `igblastn` only: nucleotide identity of IgBLAST's alignment |
| `v_aa_mismatch`, `j_aa_mismatch` | Mismatch count. On `hmmer`/`nw`, the positions listed in `*_mutations_aa`: the codons next to the recombination junction and `X` are not counted ([details](how_it_works.md#germline-mutations)) |
| `v_call_top`, `j_call_top` | With `--top-v-alleles N` / `--top-j-alleles N`: the N best alleles, best first, scored as `v_call` / `j_call` are. Equal identities list in allele-name order, so the V list starts with the first allele of `v_call`. Alleles of the winning gene usually come first, so a larger N is needed to see other genes. The J list ranks the J alleles of every allowed species, while `j_call` takes the V call's species, so `j_call` need not come first |
| `v_call_top_species`, `j_call_top_species` | Species of each allele in `*_call_top`, in the same order |
| `v_call_top_identities`, `j_call_top_identities` | Identity of each allele in `*_call_top`, in the same order, scored as `*_aa_identity` and rounded to 3 places. The order uses the unrounded values, so equal rounded identities are not necessarily an exact tie |
| `v_gene_top`, `j_gene_top` | With `--top-v-genes N` / `--top-j-genes N`: the N best genes, best first. A gene (the allele name before `*`) scores its best allele's identity, so the winning gene's other alleles don't fill the list; equal identities list in gene-name order. The V list starts with the gene of `v_call`'s first allele; the J list, as `j_call_top`, ranks every allowed species |
| `v_gene_top_species`, `j_gene_top_species`, `v_gene_top_identities`, `j_gene_top_identities` | As the `*_call_top` species and identity columns, for each gene in `*_gene_top` |
| `v_mutations_aa`, `j_mutations_aa` | Differences from the call as germline residue, position in `--scheme`, query residue (`S35T,G58D`; `A82AT` at an insertion code), against the first allele of a tied call |
| `v_mutations_ambiguous`, `j_mutations_ambiguous` | Positions in `*_mutations_aa` where another tied allele carries the query's residue |
| `v_numbering_start`, `v_numbering_end` | `hmmer`/`nw`: first and last position of the V region (to the end of FWR3) in `--scheme` |
| `j_numbering_start`, `j_numbering_end` | `hmmer`/`nw`: first and last position of the J region (from FWR4) |
| `v_germline_start`, `v_germline_end`, `j_germline_start`, `j_germline_end` | IgBLAST backends: 1-based alignment coordinates in the germline (amino acids on `igblastp`, nucleotides on `igblastn`) |
| `fwr1_fill_aa` | For a domain starting inside IMGT FWR1 (positions 2–26): the missing FWR1 residues from the V call, in order, to go before `sequence_start`. Where tied alleles disagree, the residue most carry. Inferred, not observed: numbering, regions and identities leave them out ([details](how_it_works.md#fwr1-fill)) |
| `fwr1_fill_ambiguous` | 1-based positions in `fwr1_fill_aa` where the tied alleles disagreed |
| `fwr1_unfilled` | FWR1 positions no tied allele reaches (some references start inside FWR1); `0` when the fill reaches FWR1's start |
| `d_call`, `d2_call` | IGH, TRB, TRD: D allele, and the 3′ D of a candidate D-D fusion. An amino-acid hint, not a gene-usage estimate ([D calls](python-api.md#d-calls)) |
| `d_call_species`, `d2_call_species` | Species of the D call |
| `d_aa_identity`, `d2_aa_identity` | Identity of the matched CDR3 stretch to the D germline (`d_identity`, `d2_identity` on `igblastn`, nucleotide) |
| `d_aa_mismatch`, `d2_aa_mismatch` | Mismatches in the matched stretch |
| `d_frame`, `d2_frame` | Reading frame of the D (1–3; only forward frames are called) |
| `c_call`, `c_call_species` | C gene (isotype), when the input includes the constant region and the database has C genes |
| `c_aa_identity`, `c_identity` | Identity of the post-J tail to the C germline (`c_identity` on `igblastn`) |
| `c_aa_mismatch` | Mismatches in the scored C region |

### Regions and positions

| Column | Description |
| --- | --- |
| `fwr1_aa` … `fwr4_aa`, `cdr1_aa` … `cdr3_aa` | Region sequences, by `--cdr-definition` when given, else the scheme's own boundaries ([region boundaries](numbering-schemes.md#region-boundaries)) |
| `junction_aa`, `junction_aa_length` | Last FWR3 residue + CDR3 + first FWR4 residue, and its length. Empty when the domain lacks CDR3 or either anchor |
| `1`, `2`, …, `111A`, … | One column per numbered position, holding the residue. `-` is a gap: a position inside the domain's aligned stretch (first to last numbered residue) that holds none. Empty (null in Parquet, NaN in pandas) is a position outside that stretch, which the read did not reach. So `-` always means a deletion, never truncation |

## Scores

`bitscore`, `top_score` and `evalue` depend on the backend, so do not compare them across backends.

| Backend | `bitscore` / `top_score` | `evalue` |
| --- | --- | --- |
| `hmmer` (default) | HMMER per-domain bit-score (log2 likelihood ratio against its null model) | Per-domain independent e-value |
| `nw` | Profile Needleman–Wunsch log2-odds; 15–24 bits above HMMER for the same hit, so `--score-threshold` defaults differ ([score thresholds](score_threshold_calibration.md)) | Empty (no null model) |
| `igblastp` | BLAST bit-score of the V hit | E-value of the V hit |
| `igblastn` | `0.0` placeholder (IgBLAST's AIRR output does not carry the V-hit score) | `0.0` placeholder |

- `bitscore` is per domain; `top_score` is per sequence and repeats on every domain row of a multi-domain sequence, so `bitscore <= top_score`.
- `--score-threshold` decides whether a candidate becomes a domain. `top_score` is computed before it, so an `annotated=F` row shows how close the best hit came.
- They differ on a single-domain sequence when the best hit was filtered out (by `--restrict-locus` / `--restrict-species`) or overlapped a slightly lower-scoring hit kept for its better e-value.

Use `bitscore` for numbering confidence within a backend, and `v_aa_identity` / `j_aa_identity` (`v_identity` / `j_identity` on `igblastn`) with `complete_vdj` and `truncation_*` for germline-fit and completeness QC.
