# CLI Reference

GRACER is organised as four verbs:

```text
gracer annotate [OPTIONS] [INPUT_FILE]   # number sequences
gracer renumber [OPTIONS] STRUCTURE      # renumber a PDB / mmCIF structure
gracer db       {build|add|info|export-lock|init-config|list-species}
gracer validate                          # run bundled example, verify install
```

`gracer --version` (or `-V`) prints the version and exits. There is no shortcut for `annotate`: `gracer <INPUT_FILE>` fails and suggests the `gracer annotate <INPUT_FILE>` command to run instead.

`gracer --help` shows the top-level verbs. Each verb has its own `--help` with only the flags that shape *that* action.

Tab completion of verbs, flags and choices (e.g. `--scheme <Tab>`) is opt-in: run `gracer --install-completion` once, then open a new shell. It detects bash, zsh, fish or PowerShell. `gracer --show-completion` prints the script instead of installing it.

---

## `gracer annotate`: number sequences

```text
gracer annotate [OPTIONS] [INPUT_FILE]
```

AIRR-schema numbering, germline assignment, and region extraction for antibody (IG), TCR, VHH, and VNAR sequences.

### Arguments

| Argument | Description |
| --- | --- |
| `INPUT_FILE` | FASTA (`.fa`/`.fasta`/`.faa`/`.fna`[`.gz`]), AIRR TSV (`.tsv`[`.gz`]), CSV (`.csv`[`.gz`]), or Parquet (`.parquet`). TSV/CSV/Parquet files must contain a `sequence_aa` column (`sequence` for nucleotide input; see `--sequence-column`). Omit (or pass `-`) to read FASTA or AIRR TSV from stdin (auto-detected: streams starting with `>` are parsed as FASTA, otherwise TSV). Input is read as UTF-8; a byte-order mark is ignored. |

### Input / Output

| Option | Description |
| --- | --- |
| `--sequence-column`, `-c` | Column name containing the sequences (default: `sequence_aa`; `sequence` for nucleotide input, `--nucleotide` or `--backend igblastn`) |
| `--nucleotide`, `-n` | Input is nucleotide reads: `hmmer`/`nw` translate each in six frames and number the best-scoring one, writing the read to `sequence` ([nucleotide-input.md](nucleotide-input.md)). Implied by `--backend igblastn`; not with `igblastp` |
| `--airr-strict` | Write every column the AIRR Rearrangement schema requires, empty where GRACER has no value, so the file passes AIRR validation. Implies `--regions`. See [AIRR conformance](output-format.md#airr-conformance) |
| `--outfile`, `-o` | Output file: AIRR TSV (`.tsv`[`.gz`]), AIRR CSV (`.csv`[`.gz`]), or Parquet (`.parquet`). Format is inferred from the extension. Pass `-` to write TSV to stdout. Default: `<input_stem>_gracer_output.tsv` next to the input file (e.g. `foo.csv` → `foo_gracer_output.tsv`); `gracer_output.tsv` when reading from stdin. |

### Numbering

| Option | Description |
| --- | --- |
| `--scheme`, `-s` | Numbering scheme: `imgt` (default), `chothia`, `chothia_legacy`, `kabat`, `martin`, `aho` (case-insensitive). TCR chains (TRA/TRB/TRG/TRD) support only `imgt` and `aho`; VNAR supports only `imgt`. `chothia_legacy` numbers identically to `chothia` but uses the wider CDR boundaries that bioinf.org.uk superseded in June 2021; pick it to match ANARCI-derived tooling such as AbNumber. |
| `--restrict-locus` | Restrict to AIRR loci: `IGH`, `IGK`, `IGL`, `TRA`, `TRB`, `TRG`, `TRD` (repeatable, case-insensitive) |
| `--restrict-species` | Restrict HMM profiles and germline assignment to a species, e.g. `Homo sapiens` (repeatable; case-insensitive, `_` reads as a space) |
| `--score-threshold`, `-t` | Minimum domain score. Default is backend-specific: 80 for `hmmer` (bit-score); for `nw` (log2-odds) it scales with the query's length, 98 for a V domain, equivalent stringency to hmmer's 80 at every length. Ignored by igblast backends. See [score_threshold_calibration.md](score_threshold_calibration.md). |
| `--backend` | Alignment backend: `hmmer` (default, pyhmmer, multi-domain capable), `nw` (profile Needleman-Wunsch, multi-domain capable, faster), `igblastp` (NCBI IgBLAST, AA input), or `igblastn` (NCBI IgBLAST, NT input). `igblastp`/`igblastn` bypass `--scheme` and need IgBLAST and BLAST+ installed ([setup](igblast.md#setup)). |
| `--regions`, `-r` | Add `fwr1`/`cdr1`/`fwr2`/`cdr2`/`fwr3`/`cdr3`/`fwr4` and `junction_aa`/`junction_aa_length` columns to output, and on nucleotide input (`--nucleotide`, `igblastn`) `junction`/`junction_length` |
| `--cdr-definition` | CDR/FWR boundaries to use regardless of `--scheme`: `imgt`, `kabat`, `chothia`, `chothia_legacy`, `abm`, `contact`, `north` (case-insensitive; default: the scheme's own). For example `-s imgt --cdr-definition kabat` gives IMGT position columns with Kabat region columns. Implies `--regions`. Antibody chains only, apart from `imgt`. Ignored by igblast backends. See [numbering-schemes.md](numbering-schemes.md#choosing-the-cdr-definition-separately---cdr-definition) |

### Germline assignment

| Option | Description |
| --- | --- |
| `--assign-germline`, `-a` | Assign the closest V/J germline genes (implied by `--assign-d-gene` / `--assign-c-gene` / `--fill-fwr1` / `--mutations` / `--top-germlines`) |
| `--assign-d-gene`, `-d` | Assign D and D2 genes (heavy/TRB/TRD only; implies `--assign-germline`). An amino-acid-level hint, not a gene-usage estimate; see the D-call note in [python-api.md](python-api.md#d-calls) |
| `--assign-c-gene` | Assign C gene (implies `--assign-germline`; only useful when the input includes the constant region and the database has C genes for the species, from IMGT/GENE-DB, OGRDB or a custom FASTA with C-REGION records; gracer warns once when none are available) |
| `--fill-fwr1` | For domains that start inside FWR1 (as reads from FR1 primers do), report the missing residues from the V germline call in the `fwr1_fill_aa`, `fwr1_fill_ambiguous` and `fwr1_unfilled` columns, see [output-format.md](output-format.md#columns). Implies `--assign-germline`; ignored by the igblast backends |
| `--mutations` | List where each domain differs from its V and J calls, as `S35T,G58D` in the `v_mutations_aa` / `j_mutations_aa` columns, positions labelled in `--scheme`; tied alleles that carry the query's residue are noted in `v_mutations_ambiguous` / `j_mutations_ambiguous`. The codons next to the recombination junction are left out, see [how_it_works.md](how_it_works.md#germline-mutations). Implies `--assign-germline`; ignored by the igblast backends |
| `--top-germlines N` | List each domain's N best V genes and N best J genes, best first, in `v_call_top` / `j_call_top`, with their species and identities in `*_call_top_species` / `*_call_top_identities` (parallel comma-separated lists). Each gene appears once, named by its best allele; J ranks within the V call's species, so each list starts with its call ([details](output-format.md#v-d-j-and-c-calls)). Implies `--assign-germline`; ignored by the igblast backends |

### Execution

| Option | Description |
| --- | --- |
| `--ncpu`, `-p` | Number of parallel workers (0 = all CPU cores; default: 0) |

### Piping

GRACER reads FASTA from stdin when no input file is given and writes to stdout when `-o -` is passed:

```bash
cat sequences.fasta | gracer annotate -o - | downstream_tool
```

Pass `-` explicitly to read from stdin with an output file:

```bash
gracer annotate - -o output.tsv < sequences.fasta
```

Stdin is streamed rather than read up front, so an input never has to be stored locally, for example a remote file decompressed on the fly:

```bash
curl -s https://example.org/reads.fasta.gz | gunzip | gracer annotate - -o output.parquet
```

---

## `gracer renumber`: renumber a structure

```text
gracer renumber [OPTIONS] STRUCTURE
```

Rewrite the residue numbers of every antibody / TCR chain in a PDB (`.pdb`, `.ent`) or mmCIF (`.cif`, `.mmcif`) file, optionally gzipped, to their positions under `--scheme`, so structures can be compared position by position. Every protein chain is numbered in one pass; chains with no domain (antigen, MHC) are written unchanged. A protein residue is any amino acid Biopython knows (modified ones such as MSE included) or any ATOM record with backbone N, CA and C, so files from modelling and MD tools number correctly: forcefield names (AMBER HID/HIE/HIP, CYX, ASH, GLH, LYN; CHARMM HSD/HSE/HSP; GROMACS HISD/HISE/HISH) read as their standard residue, and an unknown name as X, keeping its place. Only the first model is written, with the unit cell and space group when the input has them.

A PDB input written as PDB keeps its other records. Those that name residues (SSBOND, LINK, HELIX, SHEET, CISPEP, SITE, HET, MODRES, SEQADV, DBREF, REMARK 465/470/610) are rewritten with the residues' new numbers; CONECT is copied as it was, since atoms keep their serial numbers; the rest (HEADER, TITLE, COMPND, SOURCE, SEQRES, REMARK 350, ...) are copied unchanged. A REMARK that cites residues in free text (REMARK 500 geometry outliers, REMARK 3 TLS ranges, REMARK 800 sites, ...) cannot be rewritten, so it is left out and a `gracer:` notice names it; so is MASTER, whose counts no longer hold. ANISOU records are not written. mmCIF output, and PDB output of an mmCIF input, carry only the coordinates and the unit cell: disulfides (`_struct_conn`) and the other mmCIF categories are not carried over.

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

- **Before the first domain** (tags, a stray N-terminal residue): counting down to 0, so the residue just before the domain is 0 (or below, if the residues between are listed as missing).
- **After a domain** (constant domain, linker, C-terminal tag): counting up from one past the scheme's last position (IMGT 129, Kabat light 108, Chothia heavy 114, AHo 150), or past the domain's last numbered position if that is higher.
- **A second domain in the same chain** (scFv, bispecific, single-chain TCR) is offset by 1000: an scFv's VL keeps IMGT 1–128, its linker continues from 129, and its VH reads 1001–1128.
- **Waters and ligands** keep their numbers unless a protein residue now holds that number; those few move past the chain's highest number (and appear in `--map`).

**Missing density.** Residues the file lists as missing (mmCIF `_pdbx_poly_seq_scheme`, PDB `REMARK 465`) are numbered with the rest of the deposited sequence and left out of the output, so the residues either side keep their places; numbers after them skip the missing ones. This matters because a CDR's numbering depends on its length: numbered from the observed residues alone, a gap in a Chothia or Kabat CDR almost always relabels its neighbours, and even a framework gap can shift a residue. A break the listed residues do not cover (backbone C–N over 2 Å with nothing listed between) is resolved in turn by:

1. **The full sequence the file gives** (PDB `SEQRES`, mmCIF `_pdbx_poly_seq_scheme`): the observed residues are aligned to it, each run of bonded residues at consecutive positions, and the rest is numbered as listed missing residues are. This also covers IMGT-numbered files, whose numbers do not increase along the chain (CDR3 runs 112A, 112), so their listed missing residues cannot be placed by number. A sequence that does not fit the chain (under 90% of its residues match, or its runs cannot be placed in order) is ignored, with a notice.
2. **An estimate**: the break is filled with unknown residues (X), as many as the jump in residue numbers across it when the numbers increase along the chain and neither residue has an insertion code; otherwise, or when the jump is too short for the distance, the fewest that span the distance between the two CA atoms (3.8 Å each). The count is wrong when insertion codes inside the gap hide residues (Kabat 27 → 30 skipping 27A–27H), and a wrong count shifts the residues next to the break, so each such break inside a domain is named in a `gracer:` notice. Deposited PDB and mmCIF entries list their missing residues; a file stripped of its header (only ATOM records kept) needs this step. The step assumes physical backbone geometry: a predicted model that has not been energy-minimised can stretch a peptide bond past 2 Å, which reads as a break and inserts residues that do not exist; minimise the model before renumbering it. When any break was counted from the distance, the notice says so.

**Insertion codes.** PDB and mmCIF hold one character. A domain that would need gracer's two-letter codes (more than 26 insertions at one position: an IMGT-defined heavy CDR3 over 36 residues under Chothia, Kabat or Martin, 58 under AHo, 65 under IMGT) is an error naming the chain and residue and a scheme that covers it, and nothing is written: a structure with one chain left in its old numbering would look complete. A domain the scheme cannot number at all (a CDR3 past its two-letter limit, or a VNAR outside IMGT) is the same error.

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

Download germlines and build the HMM database. Name what to build with any mix of `--preset`, `--species`, `--build-config` and `--custom-fasta`; they combine into one database, and with none of them the command errors. Rerunning the presets or lockfile the installed database was built from does nothing; a `--species`, `--custom-fasta` or `--latest` request is resolved afresh, so rerunning one needs `--force`, and a script that reruns a build should use the database's lockfile (`gracer db export-lock`). A different request needs `--force` to replace the database, or `gracer db add` to add to it. Also builds IgBLAST BLAST databases alongside the HMM database when `makeblastdb` is found in PATH. The database goes to `$GRACER_DB_DIR` when that is set (see [Database location](build-config.md#database-location)).

| Option | Description |
| --- | --- |
| `--build-config PATH` | Build config or exported lockfile to build from. Relative `custom_fasta` paths in it resolve against its directory. |
| `--preset` | Build preset (repeatable): `antibody` (GENE-DB human IG), `tcr` (GENE-DB human TCR), `vhh` (GENE-DB alpaca IGH), `vnar` (V-QUEST Chondrichthyes IGH; VNAR hits IMGT scheme only), `vertebrate` (an IG panel of one or two species per clade, for mining mixed-origin data). |
| `--species LABEL` | A species to build from whichever source has it (repeatable), e.g. `"Rattus norvegicus"`; see [Requesting species](build-config.md#requesting-species). |
| `--loci LOCI` | Loci for every `--species` (repeatable or comma-separated), e.g. `IGH,IGK`. Default: every locus the sources have for the species. |
| `--source SOURCE` | `gene_db`, `ogrdb` or `v_quest`: the source to try first for every `--species`; loci it lacks still come from the others. |
| `--custom-fasta PATH` | Path to a custom IMGT-formatted FASTA to include in the build (repeatable). Sequence type (nt/aa) is auto-detected. When used alone, builds a custom-only database with no remote downloads. |
| `--force`, `-f` | Replace the installed database, even with an identical build. Not needed to rerun the presets or lockfile it was built from, which does nothing |
| `--latest` | Fetch the newest upstream germline release for every entry that names no version, instead of the releases this gracer version pins |
| `--allow-mismatch` | Install the build even if it does not reproduce the hashes a lockfile records, for the database or a custom FASTA. Without it, a mismatch fails and leaves the installed database unchanged. |

### `gracer db add`

```text
gracer db add [OPTIONS]
```

Add germlines to the installed database: it is rebuilt from its own lockfile plus what you name, so it keeps everything it held. Takes `--species`, `--loci`, `--source`, `--preset`, `--build-config`, `--custom-fasta`, `--latest` and `--allow-mismatch`, as `db build` does (`--allow-mismatch` matters when a custom FASTA the database was built from has changed since). A species the database already holds is resolved afresh; with no database installed, `db add` builds one. An unchanged result is not reinstalled.

```bash
gracer db add --species "Rattus norvegicus"
gracer db add --species "Macaca mulatta" --source ogrdb
```

### `gracer db info`

Print the database's path, its build metadata (timestamp, version, SHA-256 hashes of the HMMs and germline table, sequence filters) for the current database, along with the sources and species that fed the build (read from its lockfile), a contents table (species, locus, source, and how many V, J and D alleles it holds), and how many replaced databases' lockfiles are kept in its `history/` directory (see [Rebuilding](build-config.md#rebuilding)).

### `gracer db export-lock [PATH]`

Export the installed database's lockfile, to rebuild it with `gracer db build --build-config PATH`. `PATH` defaults to `./gracer-build.lock.yml`. See [Lockfiles](build-config.md#lockfiles).

### `gracer db init-config [PATH]`

Write an annotated build config template to edit and pass to `--build-config`. `PATH` defaults to `./build_config.yml`; an existing file is not overwritten.

### `gracer db list-species [QUERY] [--latest]`

List species and loci available from OGRDB, IMGT/GENE-DB and the IMGT/V-QUEST reference, at the GENE-DB and V-QUEST releases a build uses: the ones this gracer version pins, or with `--latest` the newest, as `gracer db build --latest` uses (OGRDB has no release to pin: it versions each germline set on its own, so its table lists each set at its newest version, the one an unversioned build takes). `QUERY` shows only labels containing it, case ignored (`gracer db list-species rattus`), and skips fetching the other species' OGRDB sets, the slow part of the listing. Useful when writing a custom `build_config.yml`. A source that cannot be reached gets a warning in place of its table; the command exits 1 only when none of the three could be listed.

---

## `gracer validate`

Run bundled example sequences and verify expected output. Checks that the install and the built database work end-to-end, and prints the path of the database it checked.
