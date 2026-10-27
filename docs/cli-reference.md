# CLI Reference

GRACER is organised as four verbs:

```text
gracer annotate [OPTIONS] [INPUT_FILE]   # number sequences (default action)
gracer renumber [OPTIONS] STRUCTURE      # renumber a PDB / mmCIF structure
gracer db       {build|info|export-lock|init-config|list-species}
gracer validate                          # run bundled example, verify install
```

Two shortcuts:

- `gracer <INPUT_FILE>` is equivalent to `gracer annotate <INPUT_FILE>`: the quick-start form.
- `gracer --version` (or `-V`) prints the version and exits.

`gracer --help` shows the top-level verbs. Each verb has its own `--help` with only the flags that shape *that* action.

---

## `gracer annotate`: number sequences

```text
gracer annotate [OPTIONS] [INPUT_FILE]
```

AIRR-schema numbering, germline assignment, and region extraction for antibody (IG), TCR, VHH, and VNAR sequences.

### Arguments

| Argument | Description |
| --- | --- |
| `INPUT_FILE` | FASTA (`.fa`/`.fasta`/`.faa`/`.fna`[`.gz`]), AIRR TSV (`.tsv`[`.gz`]), CSV (`.csv`[`.gz`]), or Parquet (`.parquet`). TSV/CSV/Parquet files must contain a `sequence_aa` column. Omit (or pass `-`) to read FASTA or AIRR TSV from stdin (auto-detected: streams starting with `>` are parsed as FASTA, otherwise TSV). |

### Input / Output

| Option | Description |
| --- | --- |
| `--sequence-column`, `-c` | Column name containing amino acid sequences (default: `sequence_aa`) |
| `--outfile`, `-o` | Output file: AIRR TSV (`.tsv`[`.gz`]), AIRR CSV (`.csv`[`.gz`]), or Parquet (`.parquet`). Format is inferred from the extension. Pass `-` to write TSV to stdout. Default: `<input_stem>_gracer_output.tsv` next to the input file (e.g. `foo.csv` → `foo_gracer_output.tsv`); `gracer_output.tsv` when reading from stdin. |

### Numbering

| Option | Description |
| --- | --- |
| `--scheme`, `-s` | Numbering scheme: `imgt` (default), `chothia`, `chothia_legacy`, `kabat`, `martin`, `aho` (case-insensitive). TCR chains (TRA/TRB/TRG/TRD) support only `imgt` and `aho`; VNAR supports only `imgt`. `chothia_legacy` numbers identically to `chothia` but uses the wider CDR boundaries that bioinf.org.uk superseded in June 2021; pick it to match ANARCI-derived tooling such as AbNumber. |
| `--restrict-locus` | Restrict to AIRR loci: `IGH`, `IGK`, `IGL`, `TRA`, `TRB`, `TRG`, `TRD` (repeatable, case-insensitive) |
| `--restrict-species` | Restrict HMM profiles and germline assignment to a species, e.g. `Homo sapiens` (repeatable; case-insensitive, `_` reads as a space) |
| `--score-threshold`, `-t` | Minimum domain score. Default is backend-specific: 80 for `hmmer` (bit-score); for `nw` (log2-odds) it scales with the query's length, 98 for a V domain, equivalent stringency to hmmer's 80 at every length. Ignored by igblast backends. See [score_threshold_calibration.md](score_threshold_calibration.md). |
| `--backend` | Alignment backend: `hmmer` (default, pyhmmer, multi-domain capable), `nw` (profile Needleman-Wunsch, multi-domain capable, faster), `igblastp` (NCBI IgBLAST, AA input), or `igblastn` (NCBI IgBLAST, NT input). `igblastp`/`igblastn` bypass `--scheme`. |
| `--regions`, `-r` | Add `fwr1`/`cdr1`/`fwr2`/`cdr2`/`fwr3`/`cdr3`/`fwr4` columns to output |
| `--cdr-definition` | CDR/FWR boundaries to use regardless of `--scheme`: `imgt`, `kabat`, `chothia`, `chothia_legacy`, `abm`, `contact`, `north` (case-insensitive; default: the scheme's own). For example `-s imgt --cdr-definition kabat` gives IMGT position columns with Kabat region columns. Implies `--regions`. Antibody chains only, apart from `imgt`. Ignored by igblast backends. See [numbering-schemes.md](numbering-schemes.md#choosing-the-cdr-definition-separately---cdr-definition) |

### Germline assignment

| Option | Description |
| --- | --- |
| `--assign-germline`, `-a` | Assign the closest V/J germline genes (implied by `--assign-d-gene` / `--assign-c-gene` / `--fill-fwr1` / `--mutations` / any of the `--top-*` options below) |
| `--assign-d-gene`, `-d` | Assign D and D2 genes (heavy/TRB/TRD only; implies `--assign-germline`). An amino-acid-level hint, not a gene-usage estimate; see the D-call note in [python-api.md](python-api.md#d-calls) |
| `--assign-c-gene` | Assign C gene (implies `--assign-germline`; only useful when the input includes the constant region and the database has C genes, which IMGT/GENE-DB builds don't, so add an OGRDB source or a custom FASTA with C-REGION records; gracer warns once when none are available) |
| `--fill-fwr1` | For domains that start inside FWR1 (as reads from FR1 primers do), report the missing residues from the V germline call in the `fwr1_fill_aa`, `fwr1_fill_ambiguous` and `fwr1_unfilled` columns, see [output-format.md](output-format.md#columns). Implies `--assign-germline`; ignored by the igblast backends |
| `--mutations` | List where each domain differs from its V and J calls, as `S35T,G58D` in the `v_mutations_aa` / `j_mutations_aa` columns, positions labelled in `--scheme`; tied alleles that carry the query's residue are noted in `v_mutations_ambiguous` / `j_mutations_ambiguous`. The codons next to the recombination junction are left out, see [how_it_works.md](how_it_works.md#germline-mutations). Implies `--assign-germline`; ignored by the igblast backends |
| `--top-v-alleles N` | List each domain's N best V alleles, best first, in `v_call_top`, with their species and identities in `v_call_top_species` / `v_call_top_identities` (parallel comma-separated lists). Alleles are scored and ordered as `v_call` is, so the list starts with `v_call`'s first allele. Implies `--assign-germline`; ignored by the igblast backends |
| `--top-j-alleles N` | As `--top-v-alleles`, for J alleles, in the `j_call_top` columns. Set separately, so `--top-v-alleles 5 --top-j-alleles 3` works. The list ranks J alleles of every allowed species, while `j_call` takes the V call's species; see [output-format.md](output-format.md#v-d-j-and-c-calls) |
| `--top-v-genes N` | List each domain's N best V genes, best first, in `v_gene_top`, with `v_gene_top_species` / `v_gene_top_identities`. A gene is the allele name before `*` and appears once, at its best allele's identity, so the winning gene's other alleles don't fill the list. Can be combined with `--top-v-alleles`. Implies `--assign-germline`; ignored by the igblast backends |
| `--top-j-genes N` | As `--top-v-genes`, for J genes, in the `j_gene_top` columns; like `--top-j-alleles`, it ranks every allowed species |

### Execution

| Option | Description |
| --- | --- |
| `--ncpu`, `-p` | Number of parallel workers (0 = all CPU cores; default: 0) |

### Piping

GRACER reads FASTA from stdin when no input file is given and writes to stdout when `-o -` is passed:

```bash
cat sequences.fasta | gracer -o - | downstream_tool
```

Pass `-` explicitly to read from stdin with an output file:

```bash
gracer - -o output.tsv < sequences.fasta
```

Stdin is streamed rather than read up front, so an input never has to be stored locally, for example a remote file decompressed on the fly:

```bash
curl -s https://example.org/reads.fasta.gz | gunzip | gracer - -o output.parquet
```

---

## `gracer renumber`: renumber a structure

```text
gracer renumber [OPTIONS] STRUCTURE
```

Rewrite the residue numbers of every antibody / TCR chain in a PDB (`.pdb`, `.ent`) or mmCIF (`.cif`, `.mmcif`) file, optionally gzipped, to their positions under `--scheme`, so structures can be compared position by position. Every protein chain is numbered in one pass; chains with no domain (antigen, MHC) are written unchanged. Only the first model is written.

| Option | Description |
| --- | --- |
| `--outfile`, `-o` | Output structure; PDB or mmCIF by extension, `.gz` compresses. Default: stdout, in the input's format. |
| `--map`, `-m` | Also write a TSV with one row per protein residue of a numbered chain: `chain`, `resname`, `old_number`, `new_number` (number + insertion code), `domain` (0-based, empty outside a domain), `locus`. |
| `--scheme`, `-s` | `imgt` (default), `chothia`, `chothia_legacy`, `kabat`, `martin`, `aho`. TCR chains only under `imgt` / `aho`. |
| `--restrict-locus` | Restrict to AIRR locus (repeatable). |
| `--restrict-species` | Restrict the HMM profiles to a species (repeatable). |
| `--backend` | `hmmer` (default) or `nw` (faster); both number every domain of a chain. |
| `--score-threshold`, `-t` | Minimum domain score (80 for hmmer; for nw 98 on a V domain, scaled with length). |

Residues outside a numbered domain get numbers that cannot collide with it:

- **Before the first domain** (tags, a stray N-terminal residue): counting down to 0, so the residue just before the domain is 0.
- **After a domain** (constant domain, linker, C-terminal tag): counting up from one past the scheme's last position (IMGT 129, Kabat light 108, Chothia heavy 114, AHo 150), or past the domain's last numbered position if that is higher.
- **A second domain in the same chain** (scFv, bispecific, single-chain TCR) is offset by 1000: an scFv's VL keeps IMGT 1–128, its linker continues from 129, and its VH reads 1001–1128.
- **Waters and ligands** keep their numbers unless a protein residue now holds that number; those few move past the chain's highest number (and appear in `--map`).

**Missing density.** A gap in the structure is numbered from the observed residues only, so the alignment treats the missing ones as deletions. For a short gap in a framework that is right. For a disordered CDR the residues after the gap can land a few positions early (they fill the CDR from its N-terminal side). Each break inside a domain (backbone C–N over 2 Å) is reported on stderr.

**Insertion codes.** PDB and mmCIF hold one character. A residue that would need gracer's two-letter codes (more than 26 insertions at one position, possible for very long IMGT CDR-H3s) is an error naming the residue.

```bash
gracer renumber 1fvc.cif -s chothia -o 1fvc_chothia.pdb --map 1fvc_chothia.tsv
gracer renumber model.pdb.gz > model_imgt.pdb
```

---

## `gracer db`: manage the germline HMM database

### `gracer db build`

```text
gracer db build [OPTIONS]
```

Download germlines and build the HMM database. Name what to build with `--preset`, `--build-config`, or `--custom-fasta` on its own; with none of them the command errors. Also builds IgBLAST BLAST databases alongside the HMM database when `makeblastdb` is found in PATH. The database goes to `$GRACER_DB_DIR` when that is set (see [Database location](build-config.md#database-location)).

| Option | Description |
| --- | --- |
| `--build-config PATH` | Build config or exported lockfile to build from. Relative `custom_fasta` paths in it resolve against its directory. |
| `--preset` | Build preset (repeatable): `antibody` (GENE-DB human IG), `tcr` (GENE-DB human+mouse TCR), `vhh` (GENE-DB alpaca IGH), `vnar` (V-QUEST Chondrichthyes IGH; IMGT scheme only), `vertebrate` (an IG panel of one or two species per clade, for mining mixed-origin data). Mutually exclusive with `--build-config`. |
| `--custom-fasta PATH` | Path to a custom IMGT-formatted FASTA to include in the build (repeatable). Sequence type (nt/aa) is auto-detected. Appends to any `custom_fasta` entries in `--build-config`; when used alone, builds a custom-only database with no remote downloads. |
| `--force`, `-f` | Force rebuild even if database already exists |
| `--latest` | With `--preset`, fetch the newest upstream germline release instead of the versions the presets pin |
| `--allow-mismatch` | Install the build even if it does not reproduce the hashes in the `--build-config` lockfile. Without it, a mismatch fails and leaves the installed database unchanged. |

### `gracer db info`

Print build metadata (timestamp, version, SHA-256 hashes of the HMMs and germline table, sequence filters) for the current database, along with the sources and species that fed the build (read from its lockfile).

### `gracer db export-lock [PATH]`

Export the installed database's lockfile, to rebuild it with `gracer db build --build-config PATH`. `PATH` defaults to `./gracer-build.lock.yml`. See [Lockfiles](build-config.md#lockfiles).

### `gracer db init-config [PATH]`

Write an annotated build config template to edit and pass to `--build-config`. `PATH` defaults to `./build_config.yml`; an existing file is not overwritten.

### `gracer db list-species`

List species and loci available from OGRDB, IMGT/GENE-DB and the IMGT/V-QUEST reference (latest releases). Useful when writing a custom `build_config.yml`.

---

## `gracer validate`

Run bundled example sequences and verify expected output. Checks that the install and the built database work end-to-end.
