# Python API Reference

```python
import gracer

results = gracer.number(sequences, scheme="imgt", assign_germline=True)
df = results.to_pandas()
```

A germline database must be built first (`gracer db build --preset antibody`, or [`build_database()`](#germline-database) below).

**Contents**

- [Numbering](#numbering)
- [Results](#results): [`GracerResults`](#gracerresults), [`SequenceResult`](#sequenceresult), [`DomainResult`](#domainresult), [D calls](#d-calls), [CDR3 attribution](#cdr3-attribution)
- [Warnings and errors](#warnings-and-errors)
- [Examples](#examples)
- [Structures: `renumber`](#structures-renumber)
- [Machine learning](#machine-learning): [`encode_positions`](#encode_positionsdf-positionsnone-encodingonehot), [`align_embeddings`](#align_embeddingsdf-embeddings-positionsnone-offset0-dtypefloat32)
- [Germline database](#germline-database)

---

## Numbering

| Function | Use |
| --- | --- |
| `number(sequences, ...)` | Number everything and return `GracerResults`, one `SequenceResult` per input in input order. Identical sequences are aligned once across the whole input |
| `stream(sequences, ...)` | Generator of `SequenceResult`, one batch at a time, for bounded memory; duplicates are removed per batch |
| `annotate(input, outfile, ...)` | File (or iterable) in, AIRR TSV/CSV/Parquet out; what the `gracer` CLI runs. `progress=fn` is called with the number of sequences finished since the last call. `airr_strict=True` writes every column the AIRR Rearrangement schema requires, empty where GRACER has no value ([AIRR conformance](output-format.md#airr-conformance)) |
| `number_dataframe(df, sequence_column=None, annotate_regions=False, ...)` | Number a DataFrame column and return it joined with the results. Where an input column shares a name with an output one, the input's is kept, with a warning naming them: drop GRACER's columns before numbering its output again |

They share these parameters:

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `sequences` / `input` | iterable of `str`, or `str \| Path` | — | Amino-acid sequences (nucleotide with `nucleotide=True` or `backend="igblastn"`), or a FASTA/TSV/CSV/Parquet path (optionally `.gz`) |
| `scheme` | `str` | `"imgt"` | `imgt`, `chothia`, `chothia_legacy`, `kabat`, `martin`, `aho` ([numbering-schemes.md](numbering-schemes.md)) |
| `cdr_definition` | `str \| None` | `None` | CDR/FWR boundaries independent of `scheme`: `imgt`, `kabat`, `chothia`, `chothia_legacy`, `abm`, `contact`, `north`. Region strings, `v_region` and `j_region` follow it (`junction_aa` stays Cys 104 to Trp/Phe 118); numbering and position fields follow `scheme`; D calls read the IMGT CDR3 under every scheme and definition. Antibody chains only, apart from `imgt` ([details](numbering-schemes.md#choosing-the-cdr-definition-separately---cdr-definition)). In `annotate()` and `number_dataframe()` it implies `annotate_regions` |
| `restrict` | iterable of `str` | all chains | Chain types to accept: chain codes (`H`, `K`, `L`, `A`, `B`, `G`, `D`) or AIRR loci (`IGH` … `TRD`), any case |
| `species` | `list[str] \| None` | `None` | Restrict the profile scan and germline calls to these species (case-insensitive, `_` read as a space); `None` uses every species in the database. Also the fastest way to run when the species is known |
| `assign_germline` | `bool` | `False` | V/J germline calls (implied by the five options below) |
| `assign_d_gene` | `bool` | `False` | D calls (IGH, TRB, TRD) |
| `assign_c_gene` | `bool` | `False` | C gene / isotype; needs the constant region in the input and C genes in the database for the species |
| `fill_fwr1` | `bool` | `False` | For a domain starting inside IMGT FWR1 (positions 2–26), the missing residues from its V call, as `fwr1_fill_aa` ([details](how_it_works.md#fwr1-fill)) |
| `mutations` | `bool` | `False` | List differences from the V and J calls as `v_mutations` / `j_mutations` ([details](how_it_works.md#germline-mutations)) |
| `top_germlines` | `int` | `0` | List each domain's that many best V genes and best J genes, each named by its best allele, as `v_call_top` / `j_call_top` ([details](output-format.md#v-d-j-and-c-calls)) |
| `backend` | `str` | `"hmmer"` | `"hmmer"`, `"nw"` (faster), `"igblastp"` (amino acid) or `"igblastn"` (nucleotide); the igblast backends ignore `scheme` and the numbering options ([igblast.md](igblast.md)) |
| `score_threshold` | `float \| None` | `None` | Minimum domain score; `None` uses the backend default, 80 for `hmmer` and a length-scaled ~98 for `nw` ([score thresholds](score_threshold_calibration.md)) |
| `ncpu` | `int \| None` | `None` | Worker processes; `None` or `0` uses every core the process may run on (its CPU affinity, capped by a container or cgroup CPU quota) |
| `batch_size` | `int` | `2000` | Sequences per batch; bounds the memory of `stream()` and `annotate()` |
| `sequence_column` | `str \| None` | `None` | Sequence column of a TSV/CSV/Parquet input (and of `number_dataframe`'s DataFrame); `None` reads `sequence_aa`, or `sequence` for nucleotide input (`nucleotide=True` or `igblastn`) |
| `nucleotide` | `bool` | `False` | `hmmer`/`nw`: the input is nucleotide sequences; each is translated in six frames and numbered in the best one ([nucleotide-input.md](nucleotide-input.md)). Implied by `igblastn`; `igblastp` raises |

Options are checked before any input is read: a bad `backend`, `scheme`, `cdr_definition`, `restrict`, `species` (a bare string or a species not in the database), `score_threshold` (not a number), `batch_size`, `ncpu` or `top_germlines` raises at once, as do an input path that does not exist (`FileNotFoundError`) and a TCR chain in `restrict` that the `scheme` (other than IMGT or AHo) or the `cdr_definition` (other than IMGT) cannot number (`SchemeError`). `annotate()` also rejects an `outfile` whose suffix is not `.tsv`, `.csv` (either optionally `.gz`) or `.parquet`, and one that is the input file under any name (a symlink, a hard link, or a differently cased name on a case-insensitive filesystem).

---

## Results

### `GracerResults`

Returned by `number()`: iterable, indexable and sliceable, one `SequenceResult` per input. `.to_pandas(seq_ids=None, annotate_regions=False)` returns a DataFrame with the columns of the [output format](output-format.md); `to_dataframe(results, ...)` does the same for any list of `SequenceResult`.

### `SequenceResult`

One per input sequence.

| Attribute | Description |
| --- | --- |
| `sequence_id` | The record's 0-based position in the input (an `int`), whatever the input shape. Unique per input record: join output back to input row *i* on `sequence_id == i` ([output-format.md](output-format.md#joining-output-to-input)) |
| `sequence` | The input sequence (the nucleotide sequence on `igblastn` or with `nucleotide=True`) |
| `domains` | `list[DomainResult]`, N to C; empty when nothing was numbered |
| `unnumbered_domains` | Domains found but not numbered: a CDR too long for the scheme's insertion codes ([long CDRs](numbering-schemes.md#long-cdrs-and-insertion-codes)), or a shark VNAR hit under a non-IMGT scheme or CDR definition |
| `top_score` | Best score any profile gave the sequence, before the threshold; 0.0 on the igblast backends |
| `hit_table` | The aligner's hits, one dict each with `id` (the profile), `description`, `evalue`, `bitscore`, `bias` and the 0-based, half-open `query_start` / `query_end`. On `hmmer`, every profile hit above the threshold in e-value order, overlapping ones included; on `nw`, one per domain found, N to C, adding `species` and `chain_type` (`evalue` is NaN, `bias` 0); empty on the igblast backends |
| `nucleotide` | True for nucleotide input (`igblastn`, or `nucleotide=True`) |
| `frame` | `nucleotide=True` only: the frame numbered, 0-2 forward and 3-5 on the reverse complement (offset `frame % 3`); None when the read was not translated |
| `translation` | Nucleotide input: the amino-acid sequence the domains' `start`/`end` index (the read in `frame`; IgBLAST's translation on `igblastn`) |
| `rev_comp` | Nucleotide input: whether the read was reverse-complemented |
| `mutate(mutations, domain=0)` | `sequence` with residues substituted by scheme position, `{"64": "A", "111B": "Y"}`, in `domains[domain]`; returns the variant string. `KeyError` for a position the numbering does not list, `ValueError` for a gap position (filling it is an insertion) or a replacement that is not one amino-acid letter |

A sequence that is missing (an empty table cell, `None`) or holds a character outside the amino-acid alphabet (letters in either case and `*` for a stop) is not aligned and has no domains: a digit, whitespace, the gap marks `-`, `.` and `~`, and `_`, which some tools write for a stop (write it as `*`). Such a sequence also issues a [`GracerWarning`](#warnings-and-errors). Whitespace counts as such a character in a list item or a table cell. Only FASTA input has whitespace removed, since its sequences may be wrapped over several lines.

Every `DomainResult` attribute is also available on `SequenceResult`, delegating to `domains[0]` (`None` without a domain): `results[0].cdr3_aa` is `results[0].domains[0].cdr3_aa`. On a multi-domain sequence these return the first domain only, with a one-time `UserWarning`; iterate `.domains` instead.

### `DomainResult`

One numbered variable domain.

| Attribute | Type | Description |
| --- | --- | --- |
| `numbering` | `list` | `[((pos, ins_code), aa), ...]` from the first numbered residue to the last; a skipped position inside that stretch is a gap, `aa == "-"`. Also indexed and sliced by scheme position: `numbering["111B"]`, `numbering["105":"117"]` ([examples](#examples)) |
| `sequence_index(label)` | `int \| None` | Index in `sequence` of the residue at scheme position `label` (`"64"`, `"111B"`), to edit the sequence by its numbering; `None` for a gap, `KeyError` for a position the numbering does not list |
| `start` / `end` | `int` | 0-based inclusive slice of the domain in `sequence` |
| `chain_type` | `str` | `H`, `K`, `L`, `A`, `B`, `G`, `D` |
| `species` | `str` | Species of the best-scoring HMM; for the germline's species use `v_call_species` |
| `scheme` | `str` | Numbering scheme |
| `cdr_definition` | `str \| None` | The CDR definition, when one other than the scheme's own was requested |
| `evalue` / `bitscore` | `float` | Domain e-value and score ([scores](output-format.md#scores)) |
| `fwr1_aa` … `fwr4_aa`, `cdr1_aa` … `cdr3_aa` | `str \| None` | Region sequences |
| `junction_aa` | `str \| None` | Conserved Cys (IMGT 104) through the J motif's Trp/Phe (IMGT 118), the AIRR junction: the same residues under every scheme and CDR definition, whatever CDR3 they draw; None when the domain lacks CDR3 or either anchor |
| `productive` | `bool \| None` | `False` on a stop codon; otherwise `True` when the domain reaches FWR4, `None` when it ends in FWR3 or CDR3. On `igblastp`, `None` unless there is a stop codon |
| `stop_codon` / `contains_x` | `bool` | The domain contains `*` / `X`. `stop_codon` also counts a `*` after a domain that ends before the end of FWR4, up to the next domain (on `igblastp`, only after one that stops before FWR4); on `igblastn` it is IgBLAST's own call |
| `complete_vdj` | `bool \| None` | Runs from FWR1's first position to the J germline's last residue (both `truncation_*` are `none`); on `igblastp`, starts at FWR1 and reaches FWR4, and `False` when the V alignment ends before Cys 104, which leaves CDR3 and `fwr4_aa` empty |
| `truncation_nterm` / `truncation_cterm` | `str \| None` | Where the domain starts and ends relative to FWR1/CDR1 and CDR3/FWR4 (values in the [output format](output-format.md#sequence-and-domain)) |
| `vhh_score` | `float \| None` | 0–1 from the FR2 hallmark tetrad, 1 = VHH-like; heavy chains only |
| `germlines` | `dict` | Raw germline-assignment data; prefer the properties below |
| `v_call` / `j_call` | `str \| None` | Germline alleles |
| `v_call_species` / `j_call_species` | `str \| None` | Species of each allele of the call, comma-separated in the same order; the first is the one D and C were scored against |
| `v_call_identity` / `j_call_identity` | `float \| None` | Identity to the call: amino acid, or nucleotide on `igblastn` |
| `v_aa_mismatch` / `j_aa_mismatch` | `int \| None` | Mismatches against the call; on `hmmer`/`nw`, the positions in `v_mutations` / `j_mutations` |
| `v_mutations` / `j_mutations` | `list[tuple[str, str, str]] \| None` | With `mutations=True`: `(position, germline residue, query residue)` per difference, positions in the domain's scheme; `[]` for a domain identical to its germline |
| `v_mutations_ambiguous` / `j_mutations_ambiguous` | `list[str] \| None` | Positions where another tied allele carries the query's residue |
| `v_call_top` / `j_call_top` | `list[tuple[str, str, float]] \| None` | With `top_germlines`: the best genes as `(species, best allele, identity)`, best first, identities unrounded; `None` when the domain has no germline in its span |
| `v_region` / `j_region` / `d_region` | `str \| None` | The domain split into V, D and J parts ([CDR3 attribution](#cdr3-attribution)) |
| `d_call`, `d2_call` | `str \| None` | IGH, TRB, TRD: D allele and the 3′ D of a candidate D-D fusion ([D calls](#d-calls)) |
| `d_call_species`, `d_call_identity`, `d_aa_mismatch` (and `d2_*`) | | Species, identity and mismatches of the matched CDR3 stretch |
| `c_call`, `c_call_species`, `c_call_identity`, `c_aa_mismatch`, `c_region` | | C gene call on the post-J tail, up to the next domain, when the input includes the constant region; no call under 60% identity |
| `fwr1_fill_aa` / `fwr1_fill_ambiguous` / `fwr1_unfilled` | | With `fill_fwr1=True`: the missing FWR1 residues, where tied alleles disagreed, and positions no allele reaches ([output format](output-format.md#v-d-j-and-c-calls)) |
| `translation` | `str \| None` | `igblastn` only: IgBLAST's amino-acid translation from the V start; pass it to `hmmer`/`nw` to number the read |
| `rev_comp` | `bool \| None` | `igblastn` only: True when IgBLAST reverse-complemented the read; `start`/`end` then index the reverse complement |

### D calls

D calls are an amino-acid-level hint, not a gene-usage estimate. A D segment contributes only a few residues after trimming, so most CDR3s get no call: 25–60% of human IGH sequences get one across the repertoires tested, where IgBLAST on nucleotides assigns a D to ~97%. Where IgBLAST's D is at least 12 nt with at most one mismatch, the GRACER call contains IgBLAST's gene about 79% of the time; below 12 nt, about chance. For D usage, use nucleotide data (`backend="igblastn"`).

How they are called: residues the V and J calls explain are set aside, and each D translation, in its three forward frames, is aligned ungapped to the rest of CDR3, +1 per matching residue and −1 per mismatch over its best stretch. `d_call` is the best stretch scoring at least 4 (IGH) or 3 (TRB, TRD). A D-D fusion is reported only when two non-overlapping stretches each score at least 5 and together beat the best single one; `d_call` is then the 5′ D and `d2_call` the 3′ one. Inverted D is not called: on amino acids it cannot be told from chance. About one shuffled junction in ten still gets a D at these thresholds.

### CDR3 attribution

`v_region` and `j_region` include the CDR3 residues their germlines explain: an IMGT V gene runs a few residues past the conserved Cys (from IMGT 105), and a J gene starts a few residues before FWR4 (up to IMGT 117), but trimming removes some of them and N additions take their place. So, as for the D call, V takes the CDR3 residues its germline explains from CDR3's start, and J those its germline explains from the end of what V leaves; a residue both explain is V's. The split is counted in IMGT, so it is the same under every scheme and CDR definition. On IGH, TRB and TRD, `d_region` is the rest of CDR3 (D gene plus N/P additions), so `v_region + d_region + j_region` is the whole domain; on light chains `d_region` is `None`. All three are `None` without germline calls.

A CDR3 ending `AKY` on IGHV3-23 (`…CAK`) and IGHJ4 (`FDY…`) splits as `AK` / `""` / `Y`: one J residue, not the germline's three. On the igblast backends the split is IgBLAST's own (where its V and J alignments end).

```python
d = gracer.number([vh], assign_germline=True)[0].domains[0]
d.v_region  # ...AVYYC + AK
d.d_region  # DRGYSSGWY  (D gene plus N/P additions)
d.j_region  # FDY + WGQGTLVTVSS
```

---

## Warnings and errors

A run that completes but may not give what was asked for issues a `gracer.GracerWarning` (a `UserWarning`), at most once per call per kind: sequences with characters outside the amino-acid alphabet, input that looks like nucleotides (almost all A/C/G/T/N; pass `nucleotide=True`), reads with a character outside the IUPAC nucleotide codes under `nucleotide=True`, domains the scheme could not number, a species × chain filter that matches no profile, C-gene assignment without C-gene references, or a database built by another major GRACER version. Use the standard filters, e.g. `warnings.simplefilter("error", gracer.GracerWarning)`; the CLI prints them as `gracer: …` lines.

Errors derive from `GracerError`: `SchemeError` (an unknown scheme or CDR definition, or one that cannot number the requested chains), `DatabaseError` (a missing database or a failed build), `AlignmentError` and `WorkerError` (a worker process of a pooled run was killed or crashed, or failed to start). Misused options raise `TypeError`/`ValueError`. `gracer.__version__` is the installed version.

---

## Examples

```python
from gracer import number

results = number(sequences, scheme="imgt", assign_germline=True, assign_d_gene=True)

for r in results:
    if not r.domains:
        print(f"not numbered: {r.sequence_id}")
        continue
    for d in r.domains:  # one per domain of an scFv or tandem
        print(d.chain_type, d.v_call, d.d_call, d.j_call, d.cdr3_aa)

# numbered positions
numbering = results[0].domains[0].numbering
for (pos, ins), aa in numbering:
    print(f"{pos}{ins.strip()} {aa}")

# one position, by its label in the scheme
numbering["111B"]  # == numbering[(111, "B")]; '-' for a gap, KeyError if absent
numbering.get("111B")  # None if absent
"111B" in numbering
numbering["105":"117"]  # pairs from 105 to 117, both included, in numbering order
numbering[0]  # an int still indexes the list: ((1, " "), "Q")

# variants by scheme position (substitutions only; number them to read theirs)
variant = results[0].mutate({"64": "A", "111B": "Y"})  # domain=1 for an scFv's second
results[0].domains[0].sequence_index("64")  # the residue's index in the sequence

# to a DataFrame / file
results.to_pandas(annotate_regions=True).to_csv("numbered.csv", index=False)
```

---

## Structures: `renumber`

```python
from gracer import renumber

result = renumber("1fvc.cif.gz", scheme="chothia")
result.save("1fvc_chothia.pdb")  # or .cif; .gz compresses; fmt= for a stream
result.save_mapping("1fvc_chothia.tsv")  # old number -> new number per residue

result.chains["B"].domains[0].cdr3_aa  # the SequenceResult of each protein chain
result.chain_breaks  # [ChainBreak(chain, domain, before, after, distance, missing, missing_from)]
result.structure  # the renumbered Bio.PDB Structure
```

`renumber(structure, scheme="imgt", ...)` renumbers the antibody and TCR chains of a structure, as `gracer renumber` does.

- **Input:** a PDB or mmCIF path, optionally gzipped, or a Biopython `Structure`, which is copied, not modified.
- **Options:** `restrict`, `species`, `score_threshold` and `backend` (`"hmmer"` or `"nw"`), as for `number()`.
- **Errors:** a domain that would need a two-letter insertion code, or that the scheme cannot number at all, raises `SchemeError` before anything is renumbered.

| Result | Holds |
| --- | --- |
| `chains` | Each protein chain's `SequenceResult`, numbered on its deposited sequence (see below) |
| `residues` | One `ResidueMapping(chain, resname, old_resseq, old_icode, new_resseq, new_icode, domain, locus)` per residue |
| `chain_breaks` | Breaks inside a domain that the file does not account for, as `ChainBreak(chain, domain, before, after, distance, missing, missing_from)`: `missing` unknown residues, counted from the residue numbers (`missing_from="numbering"`) or the CA–CA distance (`"distance"`). Each is named in a `GracerWarning` |
| `structure` | The renumbered Bio.PDB `Structure` |
| `save(path)` | Writes PDB or mmCIF by extension; `.gz` compresses, `fmt=` writes to a stream. A PDB input saved as PDB keeps its SSBOND, LINK, CONECT and other records, renumbered, and a `GracerWarning` names any it leaves out |
| `save_mapping(path)` | Writes `residues` as a TSV, old number to new |

**Missing residues.** A chain is numbered on its deposited sequence, because a CDR's numbering depends on its length:

1. Residues the file lists as missing are numbered in place, then left out. For a Biopython structure, `header["missing_residues"]` is read the same way.
2. Where the file lists none, its full sequence places them: PDB `SEQRES`, mmCIF `_pdbx_poly_seq_scheme`, or `header["seqres"]` (residue names per chain id).
3. A break neither explains is filled with an estimated count, and reported in `chain_breaks`.

How residues outside a domain, multi-domain chains, missing density and insertion codes are numbered is in the [CLI reference](cli-reference.md#gracer-renumber-renumber-a-structure); which PDB records `save` keeps is there too.

---

## Machine learning

### `encode_positions(df, positions=None, encoding="onehot")`

Encodes the position columns of a GRACER DataFrame (`to_pandas()`, `number_dataframe()`, or an `annotate` file read back with pandas) as a fixed-width array, one row per DataFrame row. Returns `(array, positions)`, `positions` naming the second axis.

| `encoding` | Shape, dtype | Values |
| --- | --- | --- |
| `"onehot"` (default) | `(rows, len(positions), 21)`, `bool` | One channel per letter of `ACDEFGHIKLMNPQRSTVWY-` (20 amino acids, then gap) |
| `"blosum62"` | `(rows, len(positions), 21)`, `int8` | The residue's BLOSUM62 row (−4 to 11) against the 20 amino acids, gap channel 0; a gap is 1 in the gap channel only |
| `"index"` | `(rows, len(positions))`, `uint8` | `0`–`20` index that alphabet, `21` a non-standard residue, `22` a position the row did not reach; suits an embedding layer |

In `"onehot"` and `"blosum62"`, a non-standard residue (`X`) and a position the row did not reach are all zeros. A gap (a deleted position inside the domain) and a position the read never reached are encoded differently, as in the output. An unannotated row is "not reached" throughout.

**Encode a second dataset on the same axis.** GRACER writes no column for a position that only ever holds a gap, so separately numbered datasets usually have different columns. Pass the training `positions` when encoding the test set:

```python
train = gracer.number(train_seqs).to_pandas()
X_train, positions = gracer.encode_positions(train)

test = gracer.number(test_seqs).to_pandas()
X_test, _ = gracer.encode_positions(test, positions=positions)
```

A listed position the test frame lacks is encoded as a gap inside a row's numbered stretch; a test column not in `positions` is dropped, with a warning when it holds a residue. Size the training axis to cover the longest CDRs you expect.

### `align_embeddings(df, embeddings, positions=None, offset=0, dtype="float32")`

Places per-residue language-model embeddings (ESM-2, AbLang2, AntiBERTy, …) on the numbered positions, so that sequences of different lengths become one `(rows, len(positions), D)` array on the same axis as `encode_positions`. GRACER never imports a model or torch.

```python
df = gracer.number(seqs).to_pandas()
# your model: one (L + 2, D) array per row, <cls> first
embs = [embed(s) for s in df["sequence_aa"]]
arr, codes, positions = gracer.align_embeddings(df, embs, offset=1)
```

- **`embeddings`**: one `(L, D)` array per row, computed on the row's whole `sequence_aa` (a domain's residues sit at `sequence_aa_start - 1` to `sequence_aa_end - 1`). Anything `numpy.asarray` accepts; an unannotated row may be `None`. The two rows of an scFv share a `sequence_aa` and can share an array.
- **`offset`**: leading tokens to skip, e.g. `1` for ESM-2's `<cls>`; one value per row when the prefix varies (a paired model's light chain).
- **`positions`**: the axis, as for `encode_positions`; a subset (CDR-H3 only) keeps the array small.
- **Returns** `(array, codes, positions)`: a residue's cell holds its vector, a gap or unreached position zeros; `codes` is the `"index"` encoding on the same axis, telling them apart.

The array is `rows × len(positions) × D`: 100,000 rows × 150 positions × 1,280 is 77 GB in float32, so for large inputs pass a `positions` subset, `dtype="float16"`, or slices of the frame. Each row's numbered residues must spell `sequence_aa[sequence_aa_start - 1:sequence_aa_end]`, else it raises `ValueError` naming the rows; this fails on a `pd.concat` of separately numbered frames (number the combined input in one call), on arrays shorter than `offset + sequence_aa_end` (a tokenizer mismatch), and on `igblastn` output.

---

## Germline database

```python
from gracer import build_database

build_database(preset="antibody")  # human IG from IMGT/GENE-DB
build_database(preset=["antibody", "tcr"])  # combined
build_database(preset="antibody", species="Rattus norvegicus")  # plus rat
build_database(species={"label": "Macaca mulatta", "source": "ogrdb"})  # OGRDB first
build_database(build_config="gracer-build.lock.yml")  # reproduce a lockfile
build_database(custom_fasta="my_v_genes.fasta")  # own germlines only, no downloads
build_database(species="Ovis aries", add=True)  # add to the installed database
build_database(preset="vhh", force=True)  # replace an existing database
```

A build replaces the installed database rather than adding to it: name everything it should hold, or pass `add=True`. Rerunning the request the installed database was built from does nothing. `number()` and the other entry points read the new database straight away, in the same process too.

| Parameter | Default | Description |
| --- | --- | --- |
| `preset` | `None` | `"antibody"`, `"tcr"`, `"vhh"`, `"vnar"`, `"vertebrate"`, or a list ([presets](build-config.md#presets)) |
| `species` | `None` | A label, a mapping with `label` and optional `loci` and `source`, or a list of either ([requesting species](build-config.md#requesting-species)) |
| `build_config` | `None` | A build config or exported lockfile; relative `custom_fasta` paths resolve against its directory |
| `custom_fasta` | `None` | One or more IMGT-gapped FASTA paths; alone, builds from them with no downloads |
| `force` | `False` | Replace the installed database, even with an identical build |
| `add` | `False` | Add to the installed database: rebuild it from its lockfile plus this request |
| `latest` | `False` | Resolve entries that name no version against the newest upstream release instead of GRACER's pinned one |
| `allow_mismatch` | `False` | Install even when the build does not reproduce the lockfile's hashes |
| `reporter` | `None` | Called with a progress message as each build step starts |

Returns a dict with `database_dir`, `built_at`, `gracer_version`, `hmm_sha256` and `database_sha256`. Presets, species, the build config and custom FASTA combine, each layered over the one before. Raises `DatabaseError` when there is nothing to build, the config is invalid, no source carries a requested species, a source is unreachable, a custom FASTA is missing or changed, a database built from a different request is installed and neither `force` nor `add` is set, or a lockfile is not reproduced (the installed database is then left as it was).

| Function | Description |
| --- | --- |
| `export_lockfile(dest=None)` | Write the installed database's lockfile (default `./gracer-build.lock.yml`); returns its `Path` ([lockfiles](build-config.md#lockfiles)) |
| `init_build_config(dest=None)` | Write the annotated build config template (default `./build_config.yml`); refuses to overwrite |
| `get_database_info()` | Build metadata: `built_at`, `gracer_version`, the two hashes, the lockfile's `filters` and `sources`, `contents` (one row per species and locus: `species`, `locus`, `source`, and the `V`, `J` and `D` allele counts, as the build's contents table shows), and `igblast` (`protein` and `nucleotide`: whether the BLAST databases the `igblastp` and `igblastn` backends need are installed) |
| `available_species()` | Species the installed database has V genes for; the values `species=` accepts |
| `scheme_supports_species(scheme, species, cdr_definition=None)` | False only for a shark VNAR species under a non-IMGT scheme or CDR definition |
| `list_ogrdb_available(query=None)`, `list_genedb_available(date=None, exclude_pseudogenes=False, exclude_partial="none")`, `list_vquest_available(version=None, query=None)` | What the upstream sources offer, for writing a build config; `gracer db list-species` prints all three. `query` keeps labels containing it (case ignored); the filters count only what a build with them keeps |
| `get_genedb_dataframe(species=None, date=None)`, `get_ogrdb_dataframe(species=None, version="latest")` | An upstream release's germlines as a DataFrame (`gene_type`, `chain_type`, `species`, `gene_name`, `sequence`, `functional`, `partial`) |

`gracer.LOCUS_TO_CHAIN` and `gracer.CHAIN_TYPE_TO_LOCUS` map AIRR loci to chain codes and back.
