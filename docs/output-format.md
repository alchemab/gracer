# Output Format

`gracer annotate` (and `annotate()`, `to_dataframe()`, `GracerResults.to_pandas()`) writes one row per numbered domain: a multi-domain construct (scFv, bispecific) gets one row per domain, and a sequence with no numbered domain gets one `annotated=F` row. The format follows the `--outfile` extension: TSV or CSV (optionally `.gz`), or Parquet.

## AIRR conformance

GRACER is an amino-acid-first tool. Its output follows the [AIRR Community rearrangement schema](https://docs.airr-community.org/en/stable/datarep/rearrangements.html)'s conventions for the fields it writes: field names, types, `T`/`F` booleans, empty-string nulls, 1-based coordinates and locus names (`IGH`, `IGK`, `IGL`, `TRA`, `TRB`, `TRG`, `TRD`).

By default the output is not a complete AIRR rearrangement file:

- **Nucleotide fields:** the schema's required `sequence_alignment`, `germline_alignment` and CIGAR strings cannot be filled from amino-acid input (nucleotide input fills them: `--nucleotide` on `hmmer`/`nw`, or `igblastn`), so GRACER leaves those columns out rather than writing them empty. The optional `sequence_alignment_aa` is not written either.
- **Empty columns:** a column empty in every row is dropped, apart from the calls a run asks for: `v_call` and `j_call` under `--assign-germline` (or an option that implies it), `d_call` under `--assign-d-gene` and `c_call` under `--assign-c-gene` are kept even when no row gets one (`to_dataframe` drops those too).
- **`productive`** has a nucleotide-level definition that an amino-acid tool can only approximate.
- **Nucleotide input:** `--backend igblastn` passes IgBLAST's `sequence`, `rev_comp`, `sequence_alignment`, `germline_alignment`, CIGAR strings, gene coordinates, N/P regions (`np1`, `np2`) and (with `--regions`) nucleotide `junction` through. These are the columns Change-O's DefineClones and CreateGermlines read. IgBLAST's `sequence_alignment` is not IMGT-gapped, so give CreateGermlines ungapped germlines from the same release the database was built from (the GENE-DB and OGRDB versions its lockfile records), such as the database's `germlines/` FASTA with the gaps removed (`sed '/^>/!s/\.//g'`). CreateGermlines reads IgBLAST's germline coordinates against whatever sequence carries the allele's name, so IMGT-gapped references, or another release's, build the wrong germline without an error. For IMGT-gapped alignments, run IgBLAST and Change-O's MakeDb with IMGT-gapped references instead. `--nucleotide` on `hmmer`/`nw` writes the same columns, laid out as Change-O's MakeDb writes them (IMGT-gapped `sequence_alignment`), so DefineClones and CreateGermlines take the file as it is, with the database's `germlines/gracer/` FASTA ([nucleotide-input.md](nucleotide-input.md#airr-alignment-fields), [changeo.md](changeo.md)).

`--airr-strict` (`annotate(airr_strict=True)`) writes every required column, so the file passes the AIRR Community's `airr` library validator (`airr.validate_rearrangement`, checked against airr-standards 2.0). It implies `--regions`, which fills `junction_aa`. Columns GRACER has no value for stay empty, which the schema allows: on amino-acid input that is `sequence`, `rev_comp`, `sequence_alignment`, `germline_alignment`, `junction` and the CIGARs, so the file is schema-valid without carrying a nucleotide annotation. Nucleotide input fills them all (`igblastn`, or `--nucleotide` on `hmmer`/`nw`). The `airr` library reads TSV; CSV and Parquet output carry the same columns.

Names and types:

- **An AIRR name is used only where the value means what AIRR defines.** AIRR's `v_identity` is the identity of a nucleotide alignment, so the amino-acid backends (`hmmer`, `nw`, `igblastp`) report `v_aa_identity` instead; `hmmer`/`nw` on `--nucleotide` report both. `hmmer`/`nw` report where the V and J regions sit in the chosen scheme as `v_numbering_start`/`_end`, not as germline coordinates.
- **Coordinates:** AIRR's Rearrangement schema has no domain coordinates in `sequence_aa`, so `sequence_aa_start`/`_end` are GRACER extensions. AIRR's nucleotide `v_sequence_start` and `j_sequence_end` appear only for nucleotide input (`igblastn`, or `--nucleotide`).
- **Extensions:** columns beyond the schema (`hmm_species`, `v_call_species`, `vhh_score`, the position columns, …) are GRACER's. Each output carries only the columns its backend fills.
- **`sequence_id`** departs from the schema's type on purpose: it is the input position, an integer in Parquet and pandas where AIRR has a string, so output joins back to its input without a cast.

## Joining output to input

`sequence_id` is the input record's 0-based position, whatever the input: a FASTA record, a table row or a list item. A table's own `sequence_id` column and FASTA header text are not read, so the key is unique even when the input's own IDs are not. Output has one row per numbered domain, and one `annotated=F` row for a record with none. So a multi-domain sequence (an scFv, a tandem) gives several rows sharing its `sequence_id`, told apart by `domain_idx`, and `(sequence_id, domain_idx)` is unique per row.

A table joins back on its row position. For FASTA, read the records with any parser that keeps records with an empty sequence, as Biopython does:

```python
import pandas as pd
from Bio import SeqIO

fa = pd.DataFrame(
    [(r.id, str(r.seq)) for r in SeqIO.parse("in.fasta", "fasta")],
    columns=["name", "input_seq"],
)
out = pd.read_csv("out.tsv", sep="\t")
joined = out.merge(fa, left_on="sequence_id", right_index=True, how="left")
```

For gzipped FASTA, pass `gzip.open("in.fasta.gz", "rt")` to `SeqIO.parse`.

## Run record

Every file `gracer annotate` writes (and `annotate()` in Python) gets a run record beside it, `<outfile>.gracer.yml`: `results.tsv` comes with `results.tsv.gracer.yml`. The output itself is unchanged, so every reader opens it as before. A Parquet output also carries the same record in its file metadata under the key `gracer`, so it survives the file being moved on its own:

```python
import pyarrow.parquet as pq

record = pq.read_metadata("results.parquet").metadata[b"gracer"].decode()
```

The record's `run:` section holds what the output depends on: the GRACER version that ran, the time, the input path (`<iterable>` for an in-memory list), the backend and every option that changes the output, resolved (`species` as the database spells it, `score_threshold` at the backend's default when unset, the IgBLAST version on the igblast backends). `ncpu` and `batch_size` are left out because they don't change the output. Below `run:` is the installed database's lockfile, verbatim, so the record is also a build config: `gracer db build --build-config results.tsv.gracer.yml` rebuilds the database that produced the result ([Lockfiles](build-config.md#lockfiles)).

```yaml
run:
  gracer_version: 1.0.0
  created_at: '2026-11-19T12:00:00Z'
  input: reads.fasta
  sequence_column: sequence_aa
  backend: hmmer
  scheme: imgt
  cdr_definition: null
  score_threshold: 80.0
  species:
  - Homo sapiens
  restrict: null
  regions: true
  assign_germline: true
  ...
build_info:
  database_sha256: 84e070eb…
  hmm_sha256: e41d70da…
  ...
gene_db: ...
schema_version: 1
```

Writing to stdout (`-o -`) writes no record. A rerun into the same file removes the old record first, so a run that fails leaves no record describing an output it did not finish.

## Columns

V/J columns need `--assign-germline`; D columns also `--assign-d-gene`, C columns `--assign-c-gene`; the FWR1-fill columns need `--fill-fwr1`, the mutation columns `--mutations` and the top-germline columns `--top-germlines` (all `hmmer`/`nw` only). Region columns need `--regions` or `--cdr-definition`.

### Sequence and domain

| Column | Description |
| --- | --- |
| `sequence_id` | The input record's 0-based position: FASTA record, table row or list item. Shared by the rows of a multi-domain sequence; see [joining output to input](#joining-output-to-input) |
| `sequence` | Nucleotide input only: the read as IgBLAST oriented it (`igblastn`), or reverse-complemented when the chosen frame is (`--nucleotide`) |
| `sequence_aa` | The input sequence. On `igblastn`, IgBLAST's translation from the V start, in the V frame, to the end of the read; under `--nucleotide`, the whole read translated in the chosen frame. Empty on an unannotated row whose input no backend aligns: a character outside the amino-acid alphabet, or more than 2,000 residues |
| `rev_comp` | Nucleotide input only: `T` when the read was reverse-complemented |
| `sequence_alignment`, `germline_alignment` | Nucleotide input: the read and the germline aligned from the V start to the J end. `igblastn`: IgBLAST's, as its AIRR output writes them (not IMGT-gapped). `--nucleotide`: IMGT-gapped over V, as MakeDb writes them ([details](nucleotide-input.md#airr-alignment-fields)) |
| `annotated` | `T` for a numbered domain. `F` for a sequence with no numbered domain: no hit above the threshold, a CDR too long for the scheme's insertion codes ([long CDRs](numbering-schemes.md#long-cdrs-and-insertion-codes)), or characters outside the amino-acid alphabet |
| `domain_idx` | 0-based index of the domain within its sequence, N to C |
| `sequence_aa_start`, `sequence_aa_end` | 1-based first and last residue of the domain in `sequence_aa`, on every backend |
| `v_sequence_start`, `j_sequence_end` | Nucleotide input only: 1-based first nucleotide of the V alignment and last of the J alignment in `sequence` |
| `locus` | AIRR locus (`IGH`, `IGK`, …) |
| `hmm_species` | Species of the best-scoring HMM. For the species of the germline, use `v_call_species` |
| `productive` | `F` on a stop codon (`stop_codon`). Otherwise `T` when the domain reaches FWR4, and empty when it ends in FWR3 or CDR3, where an amino-acid read cannot show whether V and J are in frame. On `igblastp`, empty unless there is a stop codon, since a protein has no reading frame |
| `stop_codon` | `T` when the domain contains `*`, or ends before the end of FWR4 and the residues after it (up to the next domain) do, as on a read frameshifted before J. On `igblastp`, the residues after count only when the domain stops before FWR4 (its J alignment has no J motif). On `igblastn`, IgBLAST's own `stop_codon` |
| `contains_x` | `T` when the domain contains an `X` |
| `complete_vdj` | `T` when the domain runs from FWR1's first position to its J germline's last residue (both `truncation_*` are `none`), as AIRR defines it. On `igblastp`, `T` when it starts at FWR1 and reaches FWR4, and `F` when the V alignment ends before Cys 104, which leaves CDR3 and `fwr4_aa` empty (IgBLAST reports no CDR3 then; when the alignment ends at Cys 104, CDR3 starts after it) |
| `truncation_nterm` | Where the domain starts: `none` (at FWR1's first position), `fwr1_short` (inside FWR1), `fwr1_missing` (CDR1 intact), `cdr1_partial`, `cdr1_missing` |
| `truncation_cterm` | Where it ends: `none` (FWR4 complete: through the called J allele's last residue or, with no J call, the position most of the species' J alleles end on: IMGT 127 for IGK, IGL, TRB and human TRG, 128 for the others), `fwr4_short`, `fwr4_missing` (CDR3 intact), `cdr3_partial`, `cdr3_missing` |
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
| `v_call`, `j_call` | Germline allele; tied alleles comma-separated ([ties and order](#ties-and-order)). The first allele is the reference for the single-value columns: `*_aa_mismatch`, `*_mutations_aa` and the species D and C are scored in |
| `v_call_species`, `j_call_species` | Species of each allele of the call, comma-separated in the same order, so the k-th species is the k-th allele's; an allele name tied in two species appears once for each. The first is the one D and C were scored against |
| `v_aa_identity`, `j_aa_identity` | Amino-acid identity to the call (`hmmer`, `nw`, `igblastp`). On `hmmer`/`nw`, over the read's span, so a truncated read is not penalised for what it never covered; a read residue the germline lacks inside its span (a longer CDR, an insertion) is a non-match. A score chooses the call, so another allele can be more identical ([details](how_it_works.md#what-identity-reports)) |
| `v_identity`, `j_identity` | `igblastn`, or `--nucleotide` on `hmmer`/`nw`: nucleotide identity of the alignment |
| `v_aa_mismatch`, `j_aa_mismatch` | Mismatch count. On `hmmer`/`nw`, the candidate somatic mutations, the positions listed in `*_mutations_aa`: the codons next to the recombination junction, which trimming and N/P addition change as mutation does, and `X` are not counted ([details](how_it_works.md#germline-mutations)), while `*_aa_identity` counts every position. On `igblastp`/`igblastn`, every mismatch in IgBLAST's alignment |
| `v_call_top`, `j_call_top` | With `--top-germlines N`: the N best V genes and N best J genes, best first, each gene once, named by its best allele ([ties and order](#ties-and-order)) |
| `v_call_top_species`, `j_call_top_species` | Species of each entry in `*_call_top`, in the same order |
| `v_call_top_identities`, `j_call_top_identities` | Identity of each entry in `*_call_top`, in the same order, scored as `*_aa_identity` and rounded to 3 places |
| `v_mutations_aa`, `j_mutations_aa` | Differences from the call as germline residue, position in `--scheme`, query residue (`S35T,G58D`; `A82AT` at an insertion code), against the first allele of a tied call |
| `v_mutations_ambiguous`, `j_mutations_ambiguous` | Positions in `*_mutations_aa` where another tied allele carries the query's residue |
| `v_numbering_start`, `v_numbering_end` | `hmmer`/`nw`: first and last position of the V region (to the end of FWR3) in `--scheme` |
| `j_numbering_start`, `j_numbering_end` | `hmmer`/`nw`: first and last position of the J region (from FWR4) |
| `v_germline_start`, `v_germline_end`, `j_germline_start`, `j_germline_end` | 1-based alignment coordinates in the germline: amino acids on `igblastp`, nucleotides on `igblastn` and `--nucleotide`. On `--nucleotide`, V's are in the IMGT-gapped germline with `v_germline_start` 1, as MakeDb writes them |
| `fwr1_fill_aa` | For a domain starting inside IMGT FWR1 (positions 2–26): the missing FWR1 residues from the V call, in order, to go before `sequence_aa_start`. Where tied alleles disagree, the residue most carry. Inferred, not observed: numbering, regions and identities leave them out ([details](how_it_works.md#fwr1-fill)) |
| `fwr1_fill_ambiguous` | 1-based positions in `fwr1_fill_aa` where the tied alleles disagreed |
| `fwr1_unfilled` | FWR1 positions no tied allele reaches (some references start inside FWR1); `0` when the fill reaches FWR1's start |
| `d_call`, `d2_call` | IGH, TRB, TRD: D allele, and the 3′ D of a candidate D-D fusion. On amino-acid input an amino-acid hint, not a gene-usage estimate ([D calls](python-api.md#d-calls)); on `--nucleotide`, the best nucleotide alignment between V and J, and no `d2_call` ([details](nucleotide-input.md#airr-alignment-fields)) |
| `d_call_species`, `d2_call_species` | Species of the D call |
| `d_aa_identity`, `d2_aa_identity` | Identity of the matched CDR3 stretch to the D germline (`d_identity`, `d2_identity` on nucleotide input, nucleotide) |
| `d_aa_mismatch`, `d2_aa_mismatch` | Mismatches in the matched stretch |
| `d_frame`, `d2_frame` | Reading frame of the D (1–3; only forward frames are called). Empty for a D given as amino acids in a custom FASTA |
| `c_call`, `c_call_species` | C gene (isotype), when the input includes the constant region and the database has C genes. Scored on the residues between the domain and the next one (or the read's end), at least 20 of them, compared from the first residue on with each reference over the length the two share (a GENE-DB reference is the first exon only, see [Germline sources](build-config.md#germline-sources)); a best identity under 60% is no call |
| `c_aa_identity`, `c_identity` | Identity of the post-J tail to the C germline (`c_identity` on `igblastn`) |
| `c_aa_mismatch` | Mismatches in the scored C region |
| `v_cigar`, `d_cigar`, `j_cigar` | `igblastn`, or `--nucleotide` on `hmmer`/`nw`: CIGAR strings against `sequence`, in AIRR's convention (`I` a germline base the read lacks) |
| `v_sequence_end`, `d_sequence_start`, `d_sequence_end`, `j_sequence_start` | `igblastn`, or `--nucleotide` on `hmmer`/`nw`: 1-based coordinates of each gene's alignment in `sequence` |
| `d_germline_start`, `d_germline_end` | `igblastn`, or `--nucleotide` on `hmmer`/`nw`: 1-based coordinates of the D alignment in the D germline |
| `np1`, `np1_length`, `np2`, `np2_length` | `igblastn`, or `--nucleotide` on `hmmer`/`nw`: N/P nucleotides between V and D (V and J on a chain without D) and between D and J, and their lengths |

#### Ties and order

`v_call` and `j_call` list every allele the codon tie-break leaves ([details](how_it_works.md#choosing-the-call)), sorted by name as plain text (`IGHV1-18*01` before `IGHV1-2*01`), which says nothing about which is likelier. The one exception is a V call tied across species: the alleles of the species its J came from go first. Ties are common and often span more than one gene, so a consumer that takes the first entry, or strips alleles, should expect that.

`v_call_top` and `j_call_top` rank genes by the score that chooses the call, so the identities along a list need not fall. Equal scores list by the codon tie-break (fewest nucleotide changes first, so the call's alleles lead), then by allele name; where a gene's alleles tie, the first by name stands for it. Each list starts with the first allele of its call. J ranks within the V call's species, as `j_call` does.

### Regions and positions

| Column | Description |
| --- | --- |
| `fwr1_aa` … `fwr4_aa`, `cdr1_aa` … `cdr3_aa` | Region sequences, by `--cdr-definition` when given, else the scheme's own boundaries ([region boundaries](numbering-schemes.md#region-boundaries)) |
| `junction`, `junction_length` | Nucleotide input only: the codons of `junction_aa` in `sequence` (`--nucleotide`), or IgBLAST's junction (`igblastn`), and its length |
| `junction_aa`, `junction_aa_length` | Conserved Cys (IMGT 104) through the J motif's Trp/Phe (IMGT 118), the AIRR junction: the same residues under every scheme and CDR definition, whatever CDR3 they draw, and its length. Empty when the domain lacks CDR3 or either anchor |
| `1`, `2`, …, `111A`, … | One column per numbered position, holding the residue. `-` is a gap: a position inside the domain's aligned stretch (first to last numbered residue) that holds none. Empty (null in Parquet, NaN in pandas) is a position outside that stretch, which the read did not reach. So `-` always means a deletion, never truncation |

## Scores

`bitscore`, `top_score` and `evalue` depend on the backend, so do not compare them across backends.

| Backend | `bitscore` (and `top_score`) | `evalue` |
| --- | --- | --- |
| `hmmer` (default) | HMMER per-domain bit-score (log2 likelihood ratio against its null model) | Per-domain independent e-value |
| `nw` | Profile Needleman–Wunsch log2-odds; 15–24 bits above HMMER for the same hit, so `--score-threshold` defaults differ ([score thresholds](score_threshold_calibration.md)) | Empty (no null model) |
| `igblastp` | BLAST bit-score of the V hit | E-value of the V hit |
| `igblastn` | IgBLAST's `v_score`: nucleotide bit-score of the V alignment | IgBLAST's `v_support`: e-value of the V alignment |

- The igblast backends write no `top_score` column: IgBLAST reports only the hits it keeps.
- `bitscore` is per domain; `top_score` is per sequence and repeats on every domain row of a multi-domain sequence, so `bitscore <= top_score`.
- `--score-threshold` decides whether a candidate becomes a domain. `top_score` is computed before it, so an `annotated=F` row shows how close the best hit came.
- `bitscore` and `top_score` differ on a single-domain sequence when the best hit was filtered out (by `--restrict-locus` / `--restrict-species`) or overlapped a slightly lower-scoring hit kept for its better e-value.
- On `hmmer`, `bitscore`, `evalue` and `top_score` can differ in their last digits between platforms (macOS and Linux round HMMER's single-precision maths differently). Every other column is the same, so compare these three with a tolerance (1e-3 relative is ample) when checking output across machines.

Use `bitscore` for numbering confidence within a backend, and `v_aa_identity` / `j_aa_identity` (`v_identity` / `j_identity` on `igblastn`) with `complete_vdj` and `truncation_*` for germline-fit and completeness QC.
