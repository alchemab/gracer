# Python API Reference

## `build_database(...)`

Programmatic equivalent of `gracer db build`. Downloads germlines and compiles the HMM database used by all numbering calls.

```python
from gracer import build_database

# Preset build
info = build_database(preset="antibody")  # human IG from IMGT/GENE-DB
info = build_database(preset=["antibody", "tcr"])  # combined

# Reproducible rebuild from a lockfile
info = build_database(build_config="gracer-build.lock.yml")

# Install it even if it does not reproduce the lockfile's hashes
info = build_database(build_config="gracer-build.lock.yml", force=True, allow_mismatch=True)

# Custom germlines only, no remote downloads
info = build_database(custom_fasta="my_v_genes.fasta")

# Rebuild an existing database
info = build_database(preset="vhh", force=True)
```

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `preset` | `str \| list[str] \| None` | `None` | Named preset(s): `"antibody"`, `"tcr"`, `"vhh"`, `"vnar"`, `"vertebrate"`. Mutually exclusive with `build_config`. |
| `build_config` | `str \| Path \| None` | `None` | Path to a `build_config.yml` or previously-exported `gracer-build.lock.yml` (same schema). Relative `custom_fasta` paths in it resolve against its directory. Mutually exclusive with `preset`. |
| `custom_fasta` | `str \| Path \| list \| None` | `None` | One or more IMGT-formatted FASTA paths. When passed alone (no preset/config), builds a custom-only database with no remote downloads. |
| `force` | `bool` | `False` | Rebuild even if a database already exists. |
| `latest` | `bool` | `False` | With `preset`, resolve against the newest upstream release instead of the versions the presets pin. |
| `allow_mismatch` | `bool` | `False` | Install the build even when it does not reproduce the hashes in the `build_config` lockfile. |
| `reporter` | `Callable[[str], None] \| None` | `None` | Called with a progress message (Rich markup) as each build step starts. |

At least one of `preset`, `build_config` and `custom_fasta` is required.

Returns a dict with `database_dir`, `built_at`, `gracer_version`, `hmm_sha256`, and `database_sha256`.

Raises `DatabaseError` when there is nothing to build, on invalid config, unreachable sources, a missing or changed custom FASTA, an existing database when `force=False`, or a lockfile the build does not reproduce (the installed database is then left unchanged) unless `allow_mismatch=True`.

---

## `export_lockfile(dest=None)`

Export the installed database's lockfile: the version of every germline set, the filters, each custom FASTA with its SHA-256, and the build metadata (hashes, timestamp, gracer version). No rebuild required. Custom FASTA paths in *dest*'s directory are written relative to it.

```python
from gracer import export_lockfile

# After build_database(...), or any prior CLI build, snapshot the lockfile.
path = export_lockfile("my_repo/gracer-build.lock.yml")

# Default destination is ./gracer-build.lock.yml
export_lockfile()
```

Returns the `Path` written. Raises `DatabaseError` if no database has been built yet.

## `init_build_config(dest=None)`

Write the annotated build config template to *dest* (default `./build_config.yml`), to edit and pass to `build_database(build_config=...)`. Returns the `Path` written; raises `DatabaseError` if *dest* already exists.

## `get_database_info()`

Build metadata for the installed database: `built_at`, `gracer_version`, `hmm_sha256`, `database_sha256`, and, from its lockfile, `filters` and `sources`. Raises `DatabaseError` if no database has been built.

## Listing upstream germlines

These fetch from the upstream source on every call, for choosing what to put in a build config. `gracer db list-species` prints all three.

| Function | Returns |
| --- | --- |
| `list_ogrdb_available()` | One dict per OGRDB (species, strain): `label`, `strain`, `loci`, and per-locus V/J/D allele `counts` |
| `list_genedb_available(date=None)` | `(release_date, entries)` for an IMGT/GENE-DB release (`None` or `"latest"` for the newest) |
| `list_vquest_available(version=None)` | `(imgt_release, entries)` for an IMGT/V-QUEST reference release |
| `get_genedb_dataframe(species=None, date=None)` | A GENE-DB release's sequences as a DataFrame: `gene_type`, `chain_type`, `species`, `gene_name`, `sequence`, `functional`, `partial` |
| `get_ogrdb_dataframe(species=None, version="latest")` | OGRDB germline sets as a DataFrame with the same columns |

## Species in the installed database

- `available_species()`: the species the loaded germline database holds V genes for; the values `species=` accepts.
- `scheme_supports_species(scheme, species)`: False only for a shark VNAR species under a scheme other than IMGT, whose domains `number()` would leave out (counted in `unnumbered_domains`).

---

## `number(sequences, ...)`

```python
from gracer import number

results = number(sequences, scheme="imgt", assign_germline=True)
```

Returns `GracerResults`: one `SequenceResult` per input sequence, in the same order. Iterable, indexable, and sliceable; call `.to_pandas()` to get a DataFrame.

Related entry points share the same parameters:

- `stream(sequences, ...)`: generator variant; yields `SequenceResult` per input (bounded memory). Duplicates are removed per batch rather than across the whole input.
- `number_dataframe(df, ...)`: takes a DataFrame with a `sequence_aa` column, returns a joined DataFrame.
- `annotate(input, outfile, ...)`: end-to-end file-in-file-out, writes TSV/CSV/Parquet. This is what the `gracer` CLI runs; the CLI only parses and validates arguments, then calls it. Pass `progress=fn` to be called with the number of input sequences finished since the last call (per batch on the `hmmer`/`nw` backends), which is how the CLI drives its progress display.

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `sequences` | iterable of `str` or `(id, str)`, or `str \| Path` | — | Amino-acid sequences (or nucleotide when `backend="igblastn"`), `(id, sequence)` pairs, or path to FASTA/TSV/CSV/Parquet |
| `scheme` | `str` | `"imgt"` | Numbering scheme: `imgt`, `chothia`, `chothia_legacy`, `kabat`, `martin`, `aho`. `chothia_legacy` numbers as `chothia` but keeps the pre-June-2021 CDR boundaries (see `docs/cli-reference.md`) |
| `cdr_definition` | `str \| None` | `None` (→ the scheme's own) | CDR/FWR boundaries chosen independently of `scheme`: `imgt`, `kabat`, `chothia`, `chothia_legacy`, `abm`, `contact`, `north`. Region strings, `junction_aa`, `v_region` and `j_region` follow it; numbering, D calls and position-valued fields follow `scheme`. Antibody chains only, apart from `imgt`. Ignored by igblast backends. See [numbering-schemes.md](numbering-schemes.md#choosing-the-cdr-definition-separately---cdr-definition) |
| `mutations` | `bool` | `False` | List where each domain differs from its V and J calls as `v_mutations` / `j_mutations`, with tied-allele ambiguity in `v_mutations_ambiguous` / `j_mutations_ambiguous`. Implies `assign_germline`. Ignored by igblast backends. See [how_it_works.md](how_it_works.md#germline-mutations) |
| `assign_germline` | `bool` | `False` | Assign closest V/J germline genes (implied by `assign_d_gene` / `assign_c_gene`) |
| `assign_d_gene` | `bool` | `False` | Also assign D gene (IGH, TRB, TRD only; implies `assign_germline=True`) |
| `assign_c_gene` | `bool` | `False` | Also assign C gene / isotype (implies `assign_germline=True`; only useful when the input includes the constant region and the database has C genes, which IMGT/GENE-DB builds don't; a `GracerWarning` is issued when none are available) |
| `species` | `list[str] \| None` | `None` | Restrict both the HMM/NW profile scan and germline assignment to these species, matched case-insensitively with `_` read as a space; `None` uses every species present in the loaded database. A bare string (`TypeError`) and a species the database does not hold (`ValueError`) are rejected |
| `restrict` | iterable of `str` | all chains | Chain types to accept, as chain codes (`H`, `K`, `L`, `A`, `B`, `G`, `D`) or AIRR loci (`IGH` … `TRD`), in any case. Any array-like works (list, tuple, set, numpy array); a bare string (`TypeError`), an unknown chain type and an empty collection (`ValueError`) are rejected |
| `fill_fwr1` | `bool` | `False` | Give a domain that starts inside IMGT FWR1 (positions 2–26, as FR1-primer reads do) the missing residues from its V call, as `fwr1_fill_aa`. They are germline residues, so numbering, regions and identities leave them out. Implies `assign_germline`. Ignored by igblast backends |
| `score_threshold` | `float \| None` | `None` (→ backend default) | Minimum domain score. Default is 80 for `hmmer` (bit-score); for `nw` (log2-odds) it scales with the query's length, 98 for a V domain, equivalent stringency to hmmer's 80 at every length. Ignored by igblast backends. See [score_threshold_calibration.md](score_threshold_calibration.md). |
| `backend` | `str` | `"hmmer"` | Alignment backend: `"hmmer"`, `"nw"`, `"igblastp"` (AA input), or `"igblastn"` (NT input). The igblast backends bypass `scheme` |
| `ncpu` | `int \| None` | `None` | CPU cores; `None` or `0` uses all available |
| `batch_size` | `int` | `2000` | Sequences per batch, a positive integer. `stream()` and `annotate()` hold one batch at a time, so it bounds their memory. `number()` keeps every result anyway and uses it only on the serial `nw` path |
| `sequence_column` | `str` | `"sequence_aa"` | Column holding the sequences in a TSV/CSV/Parquet input |
| `id_column` | `str` | `"sequence_id"` | Column holding the IDs in a TSV/CSV/Parquet input; the row index is used when it is absent or a cell is empty |

The options are checked before any input is read, so a bad `scheme`, `restrict`, `species` or `batch_size` fails at once rather than after a large file has been scanned. `annotate()` also rejects an `outfile` whose suffix is not `.tsv`, `.csv` (either optionally `.gz`) or `.parquet`, and one that is the input file.

```text
input sequence → number() → SequenceResult
                                   ├── sequence_id
                                   ├── sequence
                                   ├── top_score
                                   ├── hit_table
                                   └── domains: [DomainResult, ...]
                                                     ├── chain_type
                                                     ├── numbering
                                                     ├── cdr3_aa
                                                     └── ...
```

Most sequences yield a single `DomainResult`. Multi-domain constructs (scFv, bispecifics) yield one per domain, ordered N to C, on both the `hmmer` and `nw` backends.

## `to_dataframe(results, seq_ids=None, annotate_regions=False)`

Flattens a list of `SequenceResult` into a pandas DataFrame, one row per domain (a sequence with no domain gets one `annotated=False` row), with a column per numbered position: the residue, `-` for a gap inside the domain's aligned stretch, and NaN where the alignment never reached. `GracerResults.to_pandas()` calls it. `seq_ids` overrides each result's `sequence_id`; `annotate_regions=True` adds the `fwr1_aa` … `fwr4_aa` and CDR columns.

## Errors and version

Every gracer exception derives from `GracerError`: `SchemeError` (an unknown scheme or CDR definition, or one that cannot number the requested chains), `DatabaseError` (a build that fails, or a database that is missing), and `AlignmentError`. Option misuse raises the built-in `TypeError`/`ValueError`. `gracer.__version__` is the installed version.

A run that completes but may not give what was asked for issues a `gracer.GracerWarning` (a `UserWarning`): sequences with characters outside the amino-acid alphabet, domains the scheme could not number, a species × chain filter that matches no profile, C-gene assignment without C-gene references, or a database built by another major version. Each is issued at most once per call. Control them with the standard filters, e.g. `warnings.simplefilter("error", gracer.GracerWarning)` to fail instead, or `"ignore"` to silence them; the CLI prints them as `gracer: …` lines.

---

## `renumber(structure, scheme="imgt", ...)`

```python
from gracer import renumber

result = renumber("1fvc.cif.gz", scheme="chothia")
result.save("1fvc_chothia.pdb")  # or .cif; .gz compresses; fmt= for a stream
result.save_mapping("1fvc_chothia.tsv")  # old number -> new number per residue

result.chains["B"].domains[0].cdr3_aa  # the SequenceResult of each protein chain
result.chain_breaks  # [ChainBreak(chain, domain, before, after, distance)]
result.structure  # the renumbered Bio.PDB Structure
```

Renumbers the antibody / TCR chains of a PDB or mmCIF file (path, optionally gzipped) or a Biopython `Structure` (copied, not modified), as `gracer renumber` does; see the [CLI reference](cli-reference.md#gracer-renumber-renumber-a-structure) for how residues outside a domain, multi-domain chains, missing density and insertion codes are handled. `restrict`, `species`, `score_threshold` and `backend` (`"hmmer"` or `"nw"`) are as for `number()`. `result.residues` is a list of `ResidueMapping(chain, resname, old_resseq, old_icode, new_resseq, new_icode, domain, locus)`.

---

## `encode_positions(df, positions=None, encoding="onehot")`

Encodes the numbered position columns of a gracer DataFrame as a fixed-width numeric array for machine learning, one row per DataFrame row. It takes any frame with gracer's position columns: `results.to_pandas()`, `number_dataframe(...)`, or an `annotate` TSV/CSV/Parquet read back with pandas. Returns `(array, positions)`, where `positions` names the array's second axis.

| `encoding` | Shape, dtype | Values |
| --- | --- | --- |
| `"onehot"` (default) | `(rows, len(positions), 21)`, `bool` | One channel per letter of `ACDEFGHIKLMNPQRSTVWY-` (the 20 amino acids, then gap) |
| `"blosum62"` | `(rows, len(positions), 21)`, `int8` | A residue's BLOSUM62 row (unscaled, -4 to 11) against the 20 amino acids in that order, gap channel 0; a gap is 0 everywhere but 1 in the gap channel. The matrix is Biopython's |
| `"index"` | `(rows, len(positions))`, `uint8` | `0`–`20` index that alphabet, `21` is a non-standard residue, `22` a position the row did not reach. 21× smaller than the others; suits an embedding layer |

In `"onehot"` and `"blosum62"`, a non-standard residue (`X`, an unreadable one) and a position the row did not reach are all zeros: neither says which amino acid is there.

A gap (`-`, a position inside the domain the residue is deleted from) and a position the read never reached (before its first numbered residue or after its last) are encoded differently, as in the [output](output-format.md). An unannotated row is "not reached" throughout.

**Encode a second dataset on the same axis.** gracer writes no column for a position that only ever holds a gap, so two separately numbered datasets usually have different columns (a test set without a training set's longest CDR3 lacks its insertion codes). Pass the training `positions` when encoding the test set:

```python
import gracer

train = gracer.number(train_seqs, scheme="imgt").to_pandas()
X_train, positions = gracer.encode_positions(train)

test = gracer.number(test_seqs, scheme="imgt").to_pandas()
X_test, _ = gracer.encode_positions(test, positions=positions)
```

A listed position the test frame has no column for is encoded as a gap inside a row's numbered stretch, which is what gracer would have written had the column existed. A test column not in `positions` is dropped, with a warning naming it when it holds a residue. Size the training axis to cover the longest CDRs you expect, since residues outside it are lost.

---

## `align_embeddings(df, embeddings, positions=None, offset=0, dtype="float32")`

Places per-residue protein language model embeddings (ESM-2, AbLang2, AntiBERTy, …) on the numbered positions, so that a batch of different-length sequences becomes one `(rows, len(positions), D)` array with the same axis as `encode_positions`. gracer takes the arrays as given and never imports a model or torch.

```python
import gracer

df = gracer.number(seqs, scheme="imgt").to_pandas()
# your model: one (L + 2, D) array per row, <cls> first
embs = [embed(s) for s in df["sequence_aa"]]
arr, codes, positions = gracer.align_embeddings(df, embs, offset=1)

h3 = [p for p in positions if 105 <= int(p.rstrip("ABCDEFGHIJKLMNOPQRSTUVWXYZ")) <= 117]
arr_h3, codes_h3, _ = gracer.align_embeddings(df, embs, positions=h3, offset=1)
```

- **`embeddings`**: one `(L, D)` array per DataFrame row, computed on that row's `sequence_aa` (the whole input, so a domain's residues sit at `sequence_start - 1` to `sequence_end - 1`). Anything `numpy.asarray` accepts; convert a torch tensor with `.detach().cpu().numpy()`. An unannotated row may be `None`. The two rows of an scFv share a `sequence_aa`, so they can share one array.
- **`offset`**: leading tokens to skip, e.g. `1` for ESM-2's `<cls>`. Pass one value per row when the prefix varies, as for a paired model's light chain after the heavy chain and a separator.
- **`positions`**: the axis, as for `encode_positions`. A subset (CDR-H3 only, as above) keeps the array small. Columns left out are dropped without a warning.
- **Returns** `(array, codes, positions)`. A residue's cell holds its vector; a gap or a position the row did not reach holds zeros. `codes` is the `"index"` encoding of `encode_positions` on the same axis and tells them apart: a cell has a vector where `codes` is neither 20 (gap) nor 22 (not reached). A non-standard residue (`X`, code 21) keeps its vector.

**Memory.** The array is `rows × len(positions) × D` values: 100,000 rows × 150 positions × 1,280 (ESM-2 650M) is 77 GB in float32. For large inputs, pass a `positions` subset, `dtype="float16"`, or call it on slices of the frame.

**Checks.** For every row, the numbered residues read in column order must spell `sequence_aa[sequence_start - 1:sequence_end]`, or it raises a `ValueError` naming the rows. This fails on a `pd.concat` of separately numbered frames (it appends the second frame's extra columns at the end, out of order); number the combined input in one call instead. It also raises when an array is shorter than `offset + sequence_end`, the usual sign of a tokenizer mismatch, and on `igblastn` output, whose `sequence_start` counts nucleotides.

The CDR3's middle positions are not homologous across CDR3 lengths, so comparing CDR3 embeddings position by position across clones has the same limits as one-hot encoding.

---

## `SequenceResult`

One result per input sequence (`sequence_id`, `sequence`, `domains`, `top_score`, `hit_table`, `unnumbered_domains`, `nucleotide`). `nucleotide` is True on `igblastn`, whose `sequence` is the nucleotide input. `sequence_id` is the first token of the FASTA description, the tabular `id_column` value (else the row index, also used for an empty ID cell), the ID of an `(id, sequence)` pair, or the 0-based index of a plain sequence, always as a string. Tabular cells are read as text, so an ID like `007` keeps its zeros. A missing sequence (an empty CSV/TSV cell, a Parquet null, or `None`/NaN in memory) gives a result with `sequence == ""` and no domains, written as an `annotated=F` row. So does a sequence holding a character outside the amino-acid alphabet (residue letters in either case, `*`, `-`, `.`, `_`, `~`): a digit, whitespace, other punctuation or a non-ASCII character. It is not aligned, keeps its text in `sequence`, and gracer prints a one-time warning naming the first such sequence; `to_pandas()` and the AIRR writers put it in the `sequence_id` column. `unnumbered_domains` counts domains the aligner found but the numbering scheme could not number: a region needed more insertion codes than the scheme has (see [long CDRs](numbering-schemes.md#long-cdrs-and-insertion-codes)), or a shark VNAR hit under a scheme or CDR definition other than IMGT. They are not in `domains`. All `DomainResult` attributes are also accessible directly on `SequenceResult` as convenience properties that delegate to `domains[0]` and return `None` when no domain was found: `results[0].chain_type` is equivalent to `results[0].domains[0].chain_type`.

For **multi-domain sequences** (scFv, bispecifics under `backend="hmmer"`) the convenience properties still return `domains[0]` only; iterate `.domains` for full coverage. A `UserWarning` is emitted the first time this happens so silent data loss is easy to spot.

---

## `DomainResult`

One numbered variable domain. Multiple `DomainResult` objects appear in `SequenceResult.domains` for tandem or multispecific constructs (e.g. scFv, bispecifics).

| Attribute | Type | Description |
| --- | --- | --- |
| `numbering` | `list` | `[((pos, ins_code), aa), ...]` from the first numbered residue to the last; a position skipped between them is a gap, `aa == '-'`. Positions before the first residue or after the last were not observed and have no entry |
| `start` / `end` | `int` | 0-based slice of this domain in the input sequence |
| `chain_type` | `str` | `H`, `K`, `L`, `A`, `B`, `G`, `D` |
| `species` | `str` | HMM-assigned species |
| `scheme` | `str` | Numbering scheme |
| `cdr_definition` | `str \| None` | The CDR definition the regions follow when one other than the scheme's own was requested; `None` otherwise |
| `evalue` / `bitscore` | `float` | HMMER statistics for this domain hit |
| `germlines` | `GermlinesDict` | Germline assignment data (typed dict, keys optional); populated only with `assign_germline=True`. Prefer the convenience properties below |
| `v_call` / `j_call` | `str \| None` | Germline gene names |
| `v_call_species` / `j_call_species` | `str \| None` | Species of the assigned germline; for a V call tied across species, every species, comma-separated, the one J was scored against first |
| `v_call_identity` / `j_call_identity` | `float \| None` | Fractional identity to the assigned germline: amino-acid, or nucleotide on `igblastn` |
| `v_aa_mismatch` / `j_aa_mismatch` | `int \| None` | Mismatch count vs assigned germline; on `hmmer`/`nw`, the positions `v_mutations` / `j_mutations` list |
| `v_mutations` / `j_mutations` | `list[tuple[str, str, str]] \| None` | With `mutations=True`: `(position, germline residue, query residue)` for each difference from the V / J call, positions labelled in the domain's scheme, in sequence order; `[]` for a domain identical to its germline |
| `v_mutations_ambiguous` / `j_mutations_ambiguous` | `list[str] \| None` | Positions in `v_mutations` / `j_mutations` where another allele tied for the call carries the query's residue |
| `v_region` / `j_region` | `str \| None` | V/J gene region sequences, including each germline's share of CDR3; `None` without a V / J call (see [CDR3 attribution](#cdr3-attribution)) |
| `d_call` | `str \| None` | D gene name; IGH, TRB, TRD only (see note below) |
| `d_call_species` | `str \| None` | Species of the assigned D gene |
| `d_call_identity` | `float \| None` | Fractional identity of the matched CDR3 stretch to the D germline |
| `d_aa_mismatch` | `int \| None` | Mismatch count in the matched CDR3 stretch |
| `d_region` | `str \| None` | IGH, TRB, TRD only: the CDR3 residues between `v_region` and `j_region` (D gene plus N/P additions), `""` when they meet; `None` without both V and J calls. Needs `assign_germline`, not `assign_d_gene`. The stretch the D call matched is `germlines["d_region_seq"]` |
| `d2_call` | `str \| None` | Second D gene of a candidate D-D fusion, 3' of `d_call` and not overlapping it; `None` when absent. NT-level validation is recommended before treating any specific call as a confirmed D-D fusion |
| `d2_call_species` | `str \| None` | Species of the assigned second D gene |
| `d2_call_identity` | `float \| None` | Fractional identity of the second D gene CDR3 window |
| `d2_aa_mismatch` | `int \| None` | Mismatch count in the second D gene window |
| `c_call` | `str \| None` | C gene (isotype) name, populated when the input includes the constant region |
| `c_call_species` | `str \| None` | Species of the assigned C gene |
| `c_call_identity` | `float \| None` | Fractional identity of the post-J tail to the C germline |
| `c_aa_mismatch` | `int \| None` | Mismatch count in the scored C region |
| `c_region` | `str \| None` | Post-J tail sequence used for C gene scoring |
| `fwr1_aa` … `fwr4_aa` | `str \| None` | Framework region sequences |
| `cdr1_aa` … `cdr3_aa` | `str \| None` | CDR sequences |
| `junction_aa` | `str \| None` | FWR3 anchor + CDR3 + FWR4 anchor |
| `translation` | `str \| None` | `igblastn` only: IgBLAST's amino-acid translation of the read, from the V start in the V frame to the end of the read. Pass it to `hmmer`/`nw` to number the read |
| `rev_comp` | `bool \| None` | `igblastn` only: True when IgBLAST reverse-complemented the read; `start`/`end` then index the reverse complement |

**D calls are an amino-acid-level hint, not a gene-usage estimate.** A D
segment contributes only a few residues after trimming, so most CDR3s get no
call: 25-60% of human IGH sequences receive one across the repertoires
tested, where IgBLAST on nucleotides assigns a D to ~97% (OAS). Where
IgBLAST's D is at least 12 nt with at most one mismatch, the gracer call
contains IgBLAST's gene about 79% of the time; below 12 nt the calls are at
about the chance rate. Whether a D is called depends on how much of it
survives trimming and how distinctive its translation is, so D usage tallied
from `d_call` is not comparable to nucleotide tools. For D usage, use nucleotide
data (`--backend igblastn`).

The CDR3 is read as V tail, N, D, N, J head. Residues the assigned V and J
germlines explain are set aside, and each D translation, in its three forward
frames, is aligned ungapped to the rest, scoring +1 per matching residue and
-1 per mismatch over its best stretch (so trimmed D ends cost nothing).
Inverted D (reverse-complement frames) is not called: on amino acids it cannot
be told apart from chance. `d_call` is
the best stretch scoring at least 4 (IGH) or 3 (TRB, TRD, whose D genes
translate to only 3-5 residues). A D-D fusion is reported only when two
non-overlapping stretches each score at least 5 and together outscore the
best single one; `d_call` is then the 5' D and `d2_call` the 3' one. Tied
alleles in `d_call`/`d2_call` are those scoring as well on a stretch
overlapping that D. At these thresholds about one shuffled junction in ten
still gets a D, and a D-D fusion almost never does; `benchmarks/qualitative/d_call_agreement.py`
measures this and agreement with IgBLAST's nucleotide calls.

---

## Examples

**Access CDRs and germline calls:**

```python
from gracer import number

sequences = [
    "QVQLVQSGVEVKKPGASVKVSCKASGYTFTNYYMYWVRQAPGQGLEWMGGINPSNGGTNFNEKFKNRVTLTTDSSTTTAYMELKSLQFDDTAVYYCARRDYRFDMGFDYWGQGTTVTVSS",
    "DIEIVLTQSPATLSLSPGERATLSCRASKGVSTSGYSYLHWYQQKPGQAPRLLIYLASYLESGVPARFSGSGSGTDFTLTISSLEPEDFAVYYCQHSRDLPLTFGGGTKVEIK",
]

results = number(
    sequences,
    scheme="imgt",
    assign_germline=True,
    assign_d_gene=True,  # D gene scoring (IGH/TRB/TRD only)
    assign_c_gene=True,  # C gene / isotype (requires constant region in input)
)

for r in results:
    if not r.domains:
        print(f"not numbered: {r.sequence[:20]}...")
        continue
    print(r.chain_type, r.cdr3_aa, r.v_call, r.d_call, r.j_call, r.c_call)
```

**Iterate numbered positions:**

```python
r = results[0]
for (pos, ins), aa in r.numbering:
    print(f"{pos}{ins or ''} {aa}")
```

**Multi-domain sequences** (scFv, bispecific, tandem-VH):

```python
results = number([scfv_sequence], scheme="imgt", backend="hmmer")
for domain in results[0].domains:
    print(domain.chain_type, domain.start, domain.end, domain.cdr3_aa)
```

**Export to a DataFrame:**

```python
from gracer import number

results = number(sequences, scheme="imgt", assign_germline=True)
df = results.to_pandas(annotate_regions=True)
df.to_csv("numbered.csv", index=False)
```

---

## CDR3 attribution

`v_region` and `j_region` include the CDR3 residues their germlines carry. The germline database sets the boundaries: an IMGT V gene runs a few residues past the conserved Cys into CDR3 (from IMGT position 105), and a J gene begins a few residues before FWR4 (up to IMGT position 117). Each germline's share is precomputed from the stored alignments, and the split is counted in IMGT, so it is the same under every `scheme` and `cdr_definition`. Without germline calls the shares are unknown and both properties are `None`.

The share is the germline's length, not what survived trimming: where a V end was trimmed, the residues `v_region` takes from CDR3 can include N additions.

On the `igblastp` / `igblastn` backends the split is IgBLAST's own: `v_region` ends where its V alignment ends and `j_region` starts where its J alignment starts (on `igblastn`, at the codons each alignment fully covers, as in IgBLAST's `v_sequence_alignment_aa` / `j_sequence_alignment_aa`). Local alignment stops at a mismatch near the end, so these can be a residue or two shorter than the germline share `hmmer` and `nw` use.

For a light chain:

```python
results = number(
    [
        "DIEIVLTQSPATLSLSPGERATLSCRASKGVSTSGYSYLHWYQQKPGQAPRLLIYLASYLESGVPARFSGSGSGTDFTLTISSLEPEDFAVYYCQHSRDLPLTFGGGTKVEIK"
    ],
    scheme="imgt",
    assign_germline=True,
)
d = results[0].domains[0]

d.v_region  # ...AVYYC + QHSR  (FWR1–FWR3 + 4 V-germline CDR3 residues)
d.j_region  # T + TFGGGTKVEIK  (1 J-germline CDR3 residue + FWR4)
# DLPL remains unattributed: the non-templated junction (no D gene in light chains)
d.d_region  # None
```

On IGH, TRB and TRD, `d_region` is the rest of CDR3 between the two, so `v_region + d_region + j_region` is the whole domain:

```python
d = number([vh], assign_germline=True)[0].domains[0]
d.v_region  # ...AVYYC + AK
d.d_region  # DRGYSSGWY  (D gene plus N/P additions)
d.j_region  # FDY + WGQGTLVTVSS
```
