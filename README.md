# GRACER — Germline-Resolved Adaptive receptor Characterization Engine for Repertoires

- **Declarative and versioned germline build pipeline** — driven by a single `build_config.yml`; downloads from OGRDB and IMGT/GENE-DB
- **AIRR-compliant output** — TSV output follows the [AIRR Community rearrangement schema](https://docs.airr-community.org/en/stable/datarep/rearrangements.html)
- **No external binaries** — HMM operations use [pyhmmer](https://pyhmmer.readthedocs.io); no HMMER3 or muscle installation required
- **Optimised post-processing** — vectorised germline scoring and O(n) result handling for higher throughput
- **Profile NW backend** — profile Needleman-Wunsch alignment engine (~3x faster than pyhmmer per CPU core)
- **IgBLAST engines** — `--igblastp` (amino-acid input) and `--igblastn` (nucleotide input) route through [NCBI IgBLAST](https://ncbi.github.io/igblast/) for V/J/D assignment and FWR/CDR annotation in a single pass

---

## Contents

- [GRACER — Germline-Resolved Adaptive receptor Characterization Engine for Repertoires](#gracer--germline-resolved-adaptive-receptor-characterization-engine-for-repertoires)
  - [Contents](#contents)
  - [Installation](#installation)
  - [Quick start](#quick-start)
    - [Number a FASTA file](#number-a-fasta-file)
    - [Number sequences in Python](#number-sequences-in-python)
    - [Reproducible germline databases](#reproducible-germline-databases)
    - [Running with Docker Compose](#running-with-docker-compose)
    - [Pipe FASTA through stdin/stdout](#pipe-fasta-through-stdinstdout)
  - [CLI reference](#cli-reference)
  - [Python API reference](#python-api-reference)
    - [`run_gracer(sequences, ...)`](#run_gracersequences-)
    - [`SequenceResult`](#sequenceresult)
    - [`DomainResult`](#domainresult)
    - [Examples](#examples)
  - [Numbering schemes](#numbering-schemes)
  - [Customising the build](#customising-the-build)
    - [Default config](#default-config)
    - [Germline sources](#germline-sources)
    - [Adding species only available in GENE-DB](#adding-species-only-available-in-gene-db)
    - [Custom FASTA files](#custom-fasta-files)
    - [Strains](#strains)
    - [Restricting chain types](#restricting-chain-types)
    - [Pinning versions](#pinning-versions)
  - [Output format](#output-format)
    - [AIRR compliance note](#airr-compliance-note)
    - [TSV](#tsv)
  - [Light-chain CDR3 attribution](#light-chain-cdr3-attribution)
  - [IgBLAST engines](#igblast-engines)
    - [Prerequisites](#prerequisites)
    - [Usage](#usage)
    - [Differences from the HMM pipeline](#differences-from-the-hmm-pipeline)
  - [Performance and backends](#performance-and-backends)
    - [Backends](#backends)
    - [Post-processing optimisations](#post-processing-optimisations)
  - [Benchmark: CDR annotation on OAS bulk data](#benchmark-cdr-annotation-on-oas-bulk-data)
  - [References](#references)
  - [Acknowledgements](#acknowledgements)
  - [Licence](#licence)

---

## Installation

```bash
pip install gracer
```

After installing, build the germline HMM database (required before numbering):

```bash
gracer --build
```

This downloads the latest releases from [OGRDB](https://ogrdb.airr-community.org) for *Homo sapiens* and *Mus musculus* (C57BL/6 and C57BL/6J), formats the alignments, and builds the HMM database.

For TCR or VHH databases, use `--preset`:

```bash
gracer --build --preset tcr    # human + mouse TRA/B/G/D from IMGT/GENE-DB
gracer --build --preset vhh    # Vicugna pacos IGH from IMGT/GENE-DB
gracer --build --preset antibody --preset tcr --preset vhh    # combined
```

See [Customising the build](#customising-the-build) for full source/species control.

---

## Quick start

### Number a FASTA file

```bash
gracer sequences.fasta
```

Output is written to `gracer_output.tsv` (AIRR-compliant TSV).

### Number sequences in Python

```python
from gracer import run_gracer

sequences = [
    "QVQLVQSGVEVKKPGASVKVSCKASGYTFTNYYMYWVRQAPGQGLEWMGGINPSNGGTNFNEKFKNRVTLTTDSSTTTAYMELKSLQFDDTAVYYCARRDYRFDMGFDYWGQGTTVTVSS",
    "DIEIVLTQSPATLSLSPGERATLSCRASKGVSTSGYSYLHWYQQKPGQAPRLLIYLASYLESGVPARFSGSGSGTDFTLTISSLEPEDFAVYYCQHSRDLPLTFGGGTKVEIK",
]

results = run_gracer(sequences, scheme="imgt", assign_germline=True, assign_d_gene=True)
df = results.to_pandas()

# Include FWR/CDR region columns
df_with_regions = run_gracer(sequences, scheme="imgt", annotate_regions=True).to_pandas()
```

### Reproducible germline databases

The build config records the exact germline source and version used to construct the database. Export it after building and share it alongside your data — collaborators can rebuild the identical database with one command:

```bash
# After building, export the config that produced this database
gracer --save-build-config

# Share gracer-build.lock.yml with your data; anyone can reproduce the database with:
gracer --build --build-config gracer-build.lock.yml
```

### Running with Docker Compose

[Dockerfile](Dockerfile) and [docker-compose.yml](docker-compose.yml) build the image and run `gracer --build` during the image build step which downloads the latest available releases from OGRDB.

**Build the image** (first time, or after updating the repo):

```bash
docker compose build
```

**Number a FASTA file** in the current directory:

```bash
docker compose run --rm gracer sequences.fasta
```

Pass any CLI options as normal:

```bash
docker compose run --rm gracer sequences.fasta --scheme chothia --assign-germline --annotate-regions
```

> **Custom germline config:** Place a `build_config.yml` in the repo root before running `docker compose build`. The `COPY . .` step puts it at `/app/build_config.yml`, where `gracer --build` finds it automatically. Remove it to revert to the package default on the next build.

### Pipe FASTA through stdin/stdout

GRACER reads FASTA from stdin when no input file is given and stdout when `-o -` is passed, so it composes naturally in pipelines:

```bash
# Chain with upstream and downstream tools
cat sequences.fasta | gracer -o - | downstream_tool
```

Pass `-` explicitly to read a file path that happens to need stdin:

```bash
gracer - -o output.tsv < sequences.fasta
```

---

## CLI reference

```text
gracer [OPTIONS] [INPUT_FILE]
```

| Option | Description |
| --- | --- |
| `INPUT_FILE` | FASTA (`.fa`/`.fasta`/`.faa`/`.gz`), AIRR TSV (`.tsv`), CSV (`.csv`), or Parquet (`.parquet`). TSV/CSV/Parquet files must contain a `sequence_aa` column. Omit (or pass `-`) to read FASTA from stdin. |
| `--scheme`, `-s` | Numbering scheme: `imgt` (default), `chothia`, `kabat`, `martin`, `aho`, `wolfguy` |
| `--outfile`, `-o` | Output TSV path (default: `gracer_output.tsv`). Pass `-` to write to stdout. |
| `--restrict`, `-r` | Restrict to chain types: AIRR locus names (`IGH`, `IGK`, `IGL`, `TRA`, `TRB`, `TRG`, `TRD`) or groups (`ig`, `tr`, `heavy`, `light`) |
| `--assign-germline`, `-a` | Assign closest V/J germline genes |
| `--assign-d-gene`, `-d` | Also assign D gene (IGH, TRB, TRD only; requires `--assign-germline`) |
| `--assign-c-gene`, `-c` | Also assign C gene / isotype (requires `--assign-germline`; only useful when the input includes the constant region) |
| `--use-species` | Restrict germline assignment to one species (e.g. `Homo sapiens`) |
| `--bit-score-threshold` | Alignment score threshold (default: 80) |
| `--backend` | Alignment backend: `hmmer` (default) or `profile_nw` (~3× faster scan, single domain per sequence) |
| `--database-info` | Print build metadata (timestamp, version, SHA-256 hash) for the current database and exit |
| `--annotate-regions`, `-R` | Append `fwr1_aa`/`cdr1_aa`/`fwr2_aa`/`cdr2_aa`/`fwr3_aa`/`cdr3_aa`/`fwr4_aa` region columns to output |
| `--ncpu`, `-p` | Parallel workers (default: all CPU cores) |
| `--outfile-hits`, `-ht` | Write domain hit table to this file |
| `--igblastp` | Use `igblastp` (AA input) instead of the HMM pipeline for annotation and germline assignment. Requires NCBI IgBLAST in PATH and IgBLAST databases built via `--build`. `--scheme` and `--backend` are ignored in this mode. |
| `--igblastn` | Use `igblastn` (NT input) instead of the HMM pipeline. Same requirements as `--igblastp`. Mutually exclusive with `--igblastp`. |
| `--build`, `-b` | Download germlines and build HMM database. Also builds IgBLAST BLAST databases when `makeblastdb` is found in PATH. |
| `--build-config PATH` | Path to `build_config.yml` to use when building (default: auto-detect) |
| `--force`, `-f` | Force database rebuild even if one already exists |
| `--save-build-config` | Export the resolved build config (with pinned versions and build metadata) to `./gracer-build.lock.yml` and exit |

---

## Python API reference

### `run_gracer(sequences, ...)`

```python
from gracer import run_gracer

results = run_gracer(sequences, scheme="imgt", assign_germline=True)
```

Returns `GracerResults` — one `SequenceResult` per input sequence, in the same order. Iterable and indexable like a list; call `.to_pandas()` to get a DataFrame.

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `sequences` | `list[str]` | — | Amino-acid sequences to number (or nucleotide when `igblastn=True`) |
| `scheme` | `str` | `"imgt"` | Numbering scheme: `imgt`, `chothia`, `kabat`, `martin`, `aho`, `wolfguy` |
| `assign_germline` | `bool` | `False` | Assign closest V/J germline genes |
| `assign_d_gene` | `bool` | `False` | Also assign D gene (IGH, TRB, TRD only; requires `assign_germline=True`) |
| `assign_c_gene` | `bool` | `False` | Also assign C gene / isotype (requires `assign_germline=True`; only useful when the input includes the constant region) |
| `species` | `list[str] \| None` | `None` | Restrict germline assignment to these species; defaults to `["Homo sapiens", "Mus musculus"]` |
| `restrict` | `frozenset` | all chains | Chain types to accept: `H`, `K`, `L`, `A`, `B`, `G`, `D` |
| `bit_score_threshold` | `float` | `80` | Alignment score threshold for accepting hits |
| `backend` | `str` | `"hmmer"` | Alignment backend: `"hmmer"` or `"profile_nw"` |
| `igblastp` | `bool` | `False` | Route through `igblastp` (AA input) instead of HMM pipeline |
| `igblastn` | `bool` | `False` | Route through `igblastn` (NT input) instead of HMM pipeline |
| `annotate_regions` | `bool` | `False` | Include `fwr1_aa`/`cdr1_aa`/…/`fwr4_aa` columns when calling `.to_pandas()` |
| `ncpu` | `int \| None` | `None` | CPU cores; `None` uses all available |
| `database` | `str` | `"germline"` | HMM database name (advanced) |

```text
input sequence → run_gracer() → SequenceResult
                                       ├── sequence
                                       ├── top_score
                                       ├── hit_table
                                       └── domains: [DomainResult, ...]
                                                         ├── chain_type
                                                         ├── numbering
                                                         ├── cdr3_aa
                                                         └── ...
```

Most sequences yield a single `DomainResult`. Multi-domain constructs (scFv, bispecifics) yield more (with the default `hmmer` backend; the `profile_nw` backend always returns at most one domain).

### `SequenceResult`

One result per input sequence (`sequence`, `domains`, `top_score`, `hit_table`). All `DomainResult` attributes are also accessible directly on `SequenceResult` as convenience properties that delegate to `domains[0]` and return `None` when no domain was found — `results[0].chain_type` is equivalent to `results[0].domains[0].chain_type`.

### `DomainResult`

One numbered variable domain. Multiple `DomainResult` objects appear in `SequenceResult.domains` for tandem or multispecific constructs (e.g. scFv, bispecifics).

| Attribute | Type | Description |
| --- | --- | --- |
| `numbering` | `list` | `[((pos, ins_code), aa), ...]` for all numbered positions |
| `start` / `end` | `int` | 0-based slice of this domain in the input sequence |
| `chain_type` | `str` | `H`, `K`, `L`, `A`, `B`, `G`, `D` |
| `species` | `str` | HMM-assigned species |
| `scheme` | `str` | Numbering scheme |
| `evalue` / `bitscore` | `float` | HMMER statistics for this domain hit |
| `germlines` | `dict` | Germline assignment data; populated only with `assign_germline=True` |
| `v_call` / `j_call` | `str \| None` | Germline gene names |
| `v_call_species` / `j_call_species` | `str \| None` | Species of the assigned germline |
| `v_call_identity` / `j_call_identity` | `float \| None` | Fractional identity to the assigned germline |
| `v_aa_mismatch` / `j_aa_mismatch` | `int \| None` | Mismatch count vs assigned germline |
| `v_region` / `j_region` | `str \| None` | V/J gene region sequences |
| `d_call` | `str \| None` | D gene name — IGH, TRB, TRD only (see note below) |
| `d_call_species` | `str \| None` | Species of the assigned D gene |
| `d_call_identity` | `float \| None` | Fractional identity of the best CDR3 window to the D germline |
| `d_aa_mismatch` | `int \| None` | Mismatch count in the matched CDR3 window |
| `d_region` | `str \| None` | CDR3 substring that best matched the D germline |
| `d2_call` | `str \| None` | Second D gene when a D-D fusion is detected in the CDR3 flanks; `None` when absent |
| `d2_call_species` | `str \| None` | Species of the assigned second D gene |
| `d2_call_identity` | `float \| None` | Fractional identity of the second D gene CDR3 window |
| `d2_aa_mismatch` | `int \| None` | Mismatch count in the second D gene window |
| `c_call` | `str \| None` | C gene (isotype) name — populated when the input includes the constant region |
| `c_call_species` | `str \| None` | Species of the assigned C gene |
| `c_call_identity` | `float \| None` | Fractional identity of the post-J tail to the C germline |
| `c_region_mismatch` | `int \| None` | Mismatch count in the scored C region |
| `c_region` | `str \| None` | Post-J tail sequence used for C gene scoring |
| `fwr1_aa` … `fwr4_aa` | `str \| None` | Framework region sequences |
| `cdr1_aa` … `cdr3_aa` | `str \| None` | CDR sequences |
| `junction_aa` | `str \| None` | FWR3 anchor + CDR3 + FWR4 anchor |

### Examples

**Access CDRs and germline calls:**

```python
from gracer import run_gracer

sequences = [
    "QVQLVQSGVEVKKPGASVKVSCKASGYTFTNYYMYWVRQAPGQGLEWMGGINPSNGGTNFNEKFKNRVTLTTDSSTTTAYMELKSLQFDDTAVYYCARRDYRFDMGFDYWGQGTTVTVSS",
    "DIEIVLTQSPATLSLSPGERATLSCRASKGVSTSGYSYLHWYQQKPGQAPRLLIYLASYLESGVPARFSGSGSGTDFTLTISSLEPEDFAVYYCQHSRDLPLTFGGGTKVEIK",
]

results = run_gracer(
    sequences,
    scheme="imgt",
    assign_germline=True,
    assign_d_gene=True,   # D gene scoring (IGH/TRB/TRD only)
    assign_c_gene=True,   # C gene / isotype (requires constant region in input)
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
results = run_gracer([scfv_sequence], scheme="imgt")
for domain in results[0].domains:
    print(domain.chain_type, domain.start, domain.end, domain.cdr3_aa)
```

**Export to a DataFrame:**

```python
from gracer import run_gracer

results = run_gracer(sequences, scheme="imgt", assign_germline=True, annotate_regions=True)
df = results.to_pandas()
df.to_csv("numbered.csv", index=False)
```

---

## Numbering schemes

| Scheme | Chains | Notes |
| --- | --- | --- |
| IMGT | All (IG + TR) | 128 positions; structurally equivalent across all receptor types |
| Chothia | IG only | Insertions placed at CDRH1 per Chothia definition |
| Kabat | IG only | Classic Kabat insertion placement |
| Martin | IG only | Enhanced Chothia; framework insertion positions differ from Chothia |
| AHo | All (IG + TR) | 149 positions; no insertion codes needed |
| Wolfguy | IG only | Region-based numbering; CDRL1 canonical structure detected automatically |

---

## Customising the build

The build is driven by `build_config.yml`, which controls germline sources, species, and versioning. Place a custom copy in your working directory and run `gracer --build`, or point to it explicitly with `gracer --build --build-config path/to/config.yml`.

### Default config

```yaml
filters:
  exclude_pseudogenes: true
  exclude_partial: true

ogrdb:
  enabled: true
  version: latest
  species:
    - label: "Homo sapiens"
    - label: "Mus musculus"
      strains:
        - "C57BL/6"
        - "C57BL/6J"

gene_db:
  enabled: false
  version: latest
  species:
    - label: "Rattus norvegicus_BN; Sprague-Dawley"
      loci: [IGH]
    - label: "Rattus norvegicus_BN/SsNHsdMCW"
      loci: [IGK, IGL]
    - label: "Oryctolagus cuniculus"
      loci: [IGH, IGK]
    - label: "Oryctolagus cuniculus_Thorbecke inbred"
      loci: [IGL]
    - label: "Sus scrofa"
      loci: [IGH, IGK, IGL]
    - label: "Vicugna pacos"
      loci: [IGH]
    - label: "Bos taurus_Holstein"
      loci: [IGH]
    - label: "Bos taurus_Hereford"
      loci: [IGK, IGL]

custom_fasta: []
```

To export a copy of the package default config to your working directory:

```bash
gracer --save-build-config
```

This writes `gracer-build.lock.yml` in the current directory. Edit it and rebuild with:

```bash
gracer --build --build-config gracer-build.lock.yml
```

In Python:

```python
import gracer
gracer.save_build_config()                    # → ./gracer-build.lock.yml
gracer.save_build_config("custom/path.yml")   # custom destination
```

### Germline sources

**OGRDB** (default) — [Open Germline Receptor Database](https://ogrdb.airr-community.org). Curated, versioned, AIRR-compliant germline sets. Currently covers *Homo sapiens*, *Mus musculus*, and *Macaca mulatta*.

**GENE-DB** (optional) — weekly snapshots of IMGT/GENE-DB archived at [JamieHeather/genedb-releases](https://github.com/JamieHeather/genedb-releases). Provides broader species coverage. Disabled by default (`enabled: false`); set `enabled: true` to activate.

When both sources are active, **OGRDB takes priority**: any species present in OGRDB is taken from OGRDB only.

### Adding species only available in GENE-DB

GENE-DB species labels are matched **verbatim** against the IMGT FASTA header field 3. Strain suffixes are part of the label (e.g. `Bos taurus_Hereford`). Use the optional `loci:` key to restrict which chain types are downloaded.

```yaml
ogrdb:
  enabled: true
  version: latest
  species:
    - label: "Homo sapiens"
    - label: "Mus musculus"
      strains:
        - "C57BL/6"
        - "C57BL/6J"
    - label: "Macaca mulatta"

gene_db:
  enabled: true
  version: latest
  species:
    - label: "Oryctolagus cuniculus"
      loci: [IGH, IGK]
    - label: "Oryctolagus cuniculus_Thorbecke inbred"
      loci: [IGL]
    - label: "Sus scrofa"
      loci: [IGH, IGK, IGL]
```

### Custom FASTA files

In addition to OGRDB and GENE-DB, you can supply your own germline sequences via `custom_fasta`. Each entry is a path to a FASTA file. Use `sequence_type: nt` for nucleotide sequences or `sequence_type: aa` for amino acid; omit to auto-detect:

```yaml
custom_fasta:
  - path: my_germlines.fasta        # amino acid (default / auto-detected)
  - path: nt_germlines.fasta
    sequence_type: nt
```

The sequences must follow the IMGT alignment format (gaps represented as `.`). Custom FASTA entries are processed after OGRDB and GENE-DB and are not de-duplicated against them — use this for novel or proprietary germlines not present in either public database.

### Strains

For species with strain-specific germline sets in OGRDB (currently *Mus musculus*), a `strains:` key is required. Using an unknown strain name is a hard error — the build stops and lists the available strains:

```yaml
# single strain
- label: "Mus musculus"
  strains:
    - "C57BL/6"

# multiple strains — each is fetched independently and merged
- label: "Mus musculus"
  strains:
    - "C57BL/6"
    - "BALB/c"
```

For GENE-DB, strains are part of the label string (e.g. `"Bos taurus_Hereford"`).

### Restricting chain types

The optional `loci:` key accepts a list of AIRR locus names and limits which chain types are downloaded. Supported values: `IGH`, `IGK`, `IGL`, `TRA`, `TRB`, `TRG`, `TRD`. Omitting `loci:` includes all available chains.

```yaml
- label: "Sus scrofa"
  loci: [IGH, IGK, IGL]       # IG only; skip TCR

- label: "Mustela putorius furo_sable"
  loci: [TRB]                 # TRB only from this strain
```

### Pinning versions

Use `version: N` under `ogrdb` to pin all germline sets to a specific integer version. Under `gene_db`, set a global `version: "YYYY-MM-DD"` snapshot, or override per entry with a `version:` key on individual species. A per-species `version:` always overrides the database-level `version:`.

```yaml
ogrdb:
  enabled: true
  version: 9           # all sets at version 9
  species:
    - label: "Homo sapiens"
    - label: "Mus musculus"
      strains:
        - "C57BL/6"

gene_db:
  enabled: true
  version: "latest"
  species:
    - label: "Oryctolagus cuniculus"
      loci: [IGH, IGK]
    - label: "Rattus norvegicus_BN/SsNHsdMCW"
      loci: [IGK, IGL]
      version: "2024-06-01"   # this entry pinned; others use global "latest"
```

For exact reproducibility, use `gracer --save-build-config` after a build. The exported `gracer-build.lock.yml` contains per-set pinned versions and the SHA-256 hash of the HMM database:

```yaml
build_info:
  gracer_version: 1.4.2
  built_at: 2026-04-22T10:15:00Z
  hmm_sha256: a3f9c2e1b8d47f3c...
ogrdb:
  species:
  - label: Homo sapiens
    set_versions:
      IGHC: 1
      IGH_VDJ: 9
      IGKappa_VJ: 4
      IGLambda_VJ: 3
  - label: Mus musculus
    strains: C57BL/6
    set_versions:
      C57BL/6 IGH: 5
```

---

## Output format

### AIRR compliance note

GRACER is an **amino-acid-first** tool. The [AIRR rearrangement schema](https://docs.airr-community.org/en/stable/datarep/rearrangements.html) requires several nucleotide-level fields that GRACER does not produce: `sequence` (NT), `rev_comp`, `sequence_alignment`, `germline_alignment`, `junction` (NT), and CIGAR strings (`v_cigar`, `d_cigar`, `j_cigar`). These fields are inherently unavailable from amino-acid input.

The fields that are output follow AIRR field names and conventions (T/F booleans, empty-string nulls, 1-based coordinates). By default the output also includes GRACER-specific extension columns (e.g. `hmm_species`, `v_call_species`, `v_aa_mismatch`, `annotated`). Use `--strict-airr` to suppress these and emit only AIRR-standard fields plus the numbered position columns.

### TSV

Output follows the [AIRR Community standard](https://docs.airr-community.org/en/stable/datarep/rearrangements.html). Each row is one numbered domain. Key columns:

V/J columns are populated with `--assign-germline`. D gene columns (`d_call`, `d2_call`, …) additionally require `--assign-d-gene`. C gene columns (`c_call`, …) additionally require `--assign-c-gene`.

| Column                                    | Description                                                                   |
| ----------------------------------------- | ----------------------------------------------------------------------------- |
| `sequence_id`                             | Input sequence identifier                                                     |
| `sequence_aa`                             | Input sequence                                                                |
| `locus`                                   | AIRR locus name (e.g. `IGH`)                                                  |
| `hmm_species`                             | Species assigned by the HMM hit                                               |
| `v_call`                                  | V gene name                                                                   |
| `v_call_species`                          | Species of the assigned V gene                                                |
| `v_identity`                              | Fractional identity of the V region to the assigned germline                  |
| `v_aa_mismatch`                           | Mismatch count in the V region                                                |
| `d_call`                                  | D gene name (IGH, TRB, TRD only)                                              |
| `d_call_species`                          | Species of the assigned D gene                                                |
| `d_identity`                              | Fractional identity of the best CDR3 window to the D germline                 |
| `d_aa_mismatch`                           | Mismatch count in the matched CDR3 window                                     |
| `d_frame`                                 | Reading frame of the D gene (1/2/3 forward, -1/-2/-3 reverse complement)     |
| `d2_call`                                 | Second D gene; present when a D-D fusion is detected in the CDR3 flanks       |
| `d2_call_species`                         | Species of the assigned second D gene                                         |
| `d2_identity`                             | Fractional identity of the second D gene CDR3 window                         |
| `d2_aa_mismatch`                          | Mismatch count in the second D gene window                                    |
| `d2_frame`                                | Reading frame of the second D gene                                            |
| `j_call`                                  | J gene name                                                                   |
| `j_call_species`                          | Species of the assigned J gene                                                |
| `j_identity`                              | Fractional identity of the J region to the assigned germline                  |
| `j_aa_mismatch`                           | Mismatch count in the J region                                                |
| `c_call`                                  | C gene (isotype) name; populated when the input includes the constant region  |
| `c_call_species`                          | Species of the assigned C gene                                                |
| `c_identity`                              | Fractional identity of the post-J tail to the C germline                      |
| `c_region_mismatch`                       | Mismatch count in the scored C region                                         |
| `junction_aa`                             | FWR3 C-anchor + CDR3 + FWR4 N-anchor                                          |
| `<position columns>`                      | One column per numbered position (e.g. `1`, `2`, `111A`)                      |
| `fwr1_aa`-`fwr4_aa`, `cdr1_aa`-`cdr3_aa`  | Region sequences (present when `--annotate-regions` is used)                  |

## Light-chain CDR3 attribution

ANARCI and IgBLAST treat light chains like heavy chains for V/J region extraction: `v_region` covers only up to FWR3 and `j_region` covers only FWR4, leaving the entire CDR3 unattributed.

GRACER uses the germline database itself to determine the correct boundaries. IMGT V gene sequences extend 4 residues past the conserved Cys into CDR3 (IMGT positions 105–108), and J gene sequences begin 1 residue before FWR4 (IMGT position 117). These positions are precomputed from the stored germline alignments at startup.

For light chains (IGK/IGL), `v_region` and `j_region` therefore include the germline-attributed CDR3 residues:

```python
results = run_gracer(
    ["DIEIVLTQSPATLSLSPGERATLSCRASKGVSTSGYSYLHWYQQKPGQAPRLLIYLASYLESGVPARFSGSGSGTDFTLTISSLEPEDFAVYYCQHSRDLPLTFGGGTKVEIK"],
    scheme="imgt",
    assign_germline=True,
)
d = results[0].domains[0]

d.v_region  # ...AVYYC + QHSR  (FWR1–FWR3 + 4 V-germline CDR3 residues)
d.j_region  # T + TFGGGTKVEIK  (1 J-germline CDR3 residue + FWR4)
# DLPL remains unattributed — the non-templated junction (no D gene in light chains)
```

For heavy chains the behaviour is unchanged: `v_region` = FWR1–FWR3, `j_region` = FWR4, and the CDR3 spans the V tail, D gene, and J head.

---

## IgBLAST engines

GRACER can route through [NCBI IgBLAST](https://ncbi.github.io/igblast/) instead of the HMM pipeline. IgBLAST performs V/J/D assignment and FWR/CDR annotation in a single pass and supports both amino-acid (`igblastp`) and nucleotide (`igblastn`) input.

### Prerequisites

1. Install [NCBI IgBLAST](https://ncbi.github.io/igblast/) and [NCBI BLAST+](https://blast.ncbi.nlm.nih.gov/doc/blast-help/downloadblastdata.html) so that `igblastp`, `igblastn`, and `makeblastdb` are on your PATH. 
```sh
conda install bioconda::igblast==1.22.0 bioconda::blast==2.16.0
```
2. Build the databases — `gracer --build` automatically builds the IgBLAST BLAST databases alongside the HMM database when `makeblastdb` is available:

```bash
gracer --build
```

This produces two sets of BLAST databases inside the package data directory:

- `igblast/` — protein databases for `--igblastp`
- `igblast_nt/` — nucleotide databases for `--igblastn`

### Usage

```bash
# Amino-acid input
gracer sequences.faa --igblastp

# Nucleotide input
gracer sequences.fna --igblastn

# With region annotation and species restriction
gracer sequences.faa --igblastp --annotate-regions --use-species "Homo sapiens"
```

```python
from gracer import run_gracer

# Amino-acid input via igblastp
results = run_gracer(aa_sequences, igblastp=True)

# Nucleotide input via igblastn
results = run_gracer(nt_sequences, igblastn=True)
```

### Differences from the HMM pipeline

| | HMM pipeline | igblastp | igblastn |
| --- | --- | --- | --- |
| Input | Amino acid | Amino acid | Nucleotide |
| Per-residue IMGT numbering | Yes | No | No |
| Multi-domain detection | Yes (hmmer backend) | No | No |
| Numbering schemes | All | — | — |
| FWR/CDR annotation | From IMGT positions | From IgBLAST auxiliary file | From IgBLAST auxiliary file |
| External binary required | No | `igblastp` | `igblastn` |

---

## Performance and backends

### Backends

GRACER ships two alignment backends selectable via `backend=` (Python API) or `--backend` (CLI):

| Backend | Speed | Multi-domain | Notes |
| --- | --- | --- | --- |
| `hmmer` (default) | baseline | Yes | pyhmmer Viterbi HMM scan |
| `profile_nw` | ~1.8× faster end-to-end; ~3× faster scan | No (single domain per sequence) | JIT-compiled via numba |

```bash
# CLI
gracer sequences.fasta --backend profile_nw

# Python
results = run_gracer(sequences, backend="profile_nw")
for result in stream_gracer(sequences, backend="profile_nw"):
    ...
```

The `profile_nw` backend extracts a PSSM and position-specific gap penalties directly from the same HMM objects used by the `hmmer` backend, then runs a semi-global profile NW alignment using a numba JIT-compiled inner loop. The overall end-to-end speedup is ~1.8× rather than ~3× because the numbering and germline-assignment phases are unchanged and account for ~10% of total runtime.

**Limitation:** the `profile_nw` backend detects at most one domain per sequence. Use `backend="hmmer"` (the default) for multi-domain constructs such as scFv or bispecific antibodies.

### Post-processing optimisations

Post-processing of alignment output has been optimised to reduce overhead after the scan phase:

| Area | Change |
| --- | --- |
| Hit name decoding | Decoded once per hit rather than repeated per alignment position |
| Sequence reconstruction | `list.append` + `"".join` instead of string concatenation — eliminates O(n²) allocation |
| Germline scoring | Vectorised with numpy — up to 200× faster than the previous per-gene Python loop |
| Result concatenation | `itertools.chain.from_iterable` instead of `sum(generator, [])` — O(n) |
| AIRR TSV writes | 1 MB write buffer; single `write()` call per row removes per-row flush overhead |

---

## Benchmark: CDR annotation on OAS bulk data

50,000 sequences each from OAS heavy-chain (`ERR220445`) and light-chain (`ERR3004231`, `ERR3004232`) bulk datasets were annotated with GRACER-HMMER, GRACER-NW, ANARCI, ANARCI-II, and immunum under IMGT numbering. All tools agreed on CDR1 and CDR2 lengths for sequences with a complete annotation. The differences that matter are entirely in CDR3, and they only emerge on **partial sequences** — reads that end before FWR4.

### Partial sequences in bulk repertoire data

Roughly 4% of heavy-chain reads in OAS bulk data have no FWR4 annotation from any tool. These arise from two sources:

- **3′-truncated reads** — the sequencing read ends within or just after CDR3.
- **Library prep artefacts** — some OAS datasets append primer/adapter sequences after the CDR3 (e.g. `...WFDPGPGNPGHRLL`, `...WFDPGAREPWSPSPQ`). These adapter sequences follow the real CDR3 and begin with a `W` residue that mimics the conserved Trp at FWR4 position 118.

Light-chain reads are almost always complete (fewer than 0.01% partial in 50K sequences), so the discussion below is specific to heavy chains.

### How each tool handles incomplete sequences

The key question for data quality is: does the tool annotate a plausible-looking CDR3 and FWR4 on an artefact sequence, allowing it to pass standard QC filters?

**immunum** — extends CDR3 through the entire artefact and assigns the adapter sequence (`PGPGNPGHRLL`, `GAREPWSPSPQ`, …) as FWR4. Under a `CDR3 ≥ 8 aa AND FWR4 ≥ 8 aa` filter, **81.5% of adapter-contaminated sequences pass** as apparent valid annotations.

**ANARCI-II** — similar behaviour: annotates very long CDR3 (15–22 aa) by extending into the adapter. **34.4% of adapter-contaminated sequences pass** the same filter.

**GRACER-NW** — uses the conserved Trp anchor correctly: the NW profile identifies the `W` in `WFDP` as FWR4 position 118, assigns CDR3 as everything before it, then halts because the adapter residues following `W` do not score against the FWR4 profile states. This produces a 1–2 aa FWR4 stub (`'W'`, `'WF'`) that is obvious in the output and easy to filter. Under the same length filter, only **~0.5% of adapter-contaminated sequences pass** — almost all of which turn out to be genuine sequences with an unusual but real FWR4 that GRACER-HMMER fails to annotate. Approximately 10–12 sequences in 50K are genuine false positives from this backend; a motif check on FWR4 (`starts with WG[QAK]G`) removes most of them.

**GRACER-HMMER** — the HMM alignment scores the adapter residues poorly against CDR3 profile states and stops early, producing a short CDR3 (3–7 aa) and no FWR4. This ensures the sequence is trivially filtered by length. The trade-off is that GRACER-HMMER misses some genuine sequences with very long or structurally unusual CDR3 that GRACER-NW annotates correctly. **0.2% of adapter-contaminated sequences pass** the length filter.

**ANARCI (classic)** — behaves similarly to GRACER-HMMER: conservative CDR3 call, no FWR4 on artefacts. **0.3% pass the length filter.** ANARCI is a reasonable baseline but not the ground truth; treat it as an independent check rather than a reference.

### Summary

| Tool | False positives (CDR3 ≥ 8 aa, FWR4 ≥ 8 aa, heavy chain) |
| ---- | -------------------------------------------------------- |
| immunum | 81.5% of incomplete reads |
| ANARCI-II | 34.4% of incomplete reads |
| GRACER-NW | ~0.5% of incomplete reads |
| ANARCI | 0.3% of incomplete reads |
| GRACER-HMMER | 0.2% of incomplete reads |

### Recommendations for OAS bulk data

- **Prefer GRACER-HMMER or GRACER-NW** for bulk repertoire annotation. Both produce negligible false-positive rates under realistic length filters.
- **Avoid immunum and ANARCI-II** when processing raw bulk data without prior adapter trimming — they silently annotate adapter sequences as valid FWR4, and the resulting CDR3/FWR4 lengths look indistinguishable from real antibodies.
- **Filter on minimum length, not null checks**: requiring `CDR3 ≥ 5 aa AND FWR4 ≥ 5 aa` is far more effective than `CDR3 is not null AND FWR4 is not null` at removing artefacts with any tool.
- **If using GRACER-NW**, add a FWR4 motif check (`FWR4 starts with WG[QAK]G`) to catch the small number of adapter sequences whose `WGQ…` prefix mimics a canonical FWR4.
- **GRACER-NW recovers some real sequences that GRACER-HMMER drops** — particularly heavy chains with very long CDR3 where the HMMER alignment exits CDR3 early. GRACER-NW is the better choice when sensitivity on unusual sequences matters more than the absolute minimum false-positive rate.

---

## References

- Eddy, S.R. (2011). Accelerated Profile HMM Searches. *PLOS Computational Biology*, 7(10), e1002195. [https://doi.org/10.1371/journal.pcbi.1002195](https://doi.org/10.1371/journal.pcbi.1002195)
- Dunbar, J. & Deane, C.M. (2016). ANARCI: antigen receptor numbering and receptor classification. *Bioinformatics*, 32(2), 298–300. [https://doi.org/10.1093/bioinformatics/btv552](https://doi.org/10.1093/bioinformatics/btv552)
- Lees, W.B. *et al.* (2020). OGRDB: a reference database of inferred immune receptor genes. *Nucleic Acids Research*, 48(D1), D964–D970. [https://doi.org/10.1093/nar/gkz822](https://doi.org/10.1093/nar/gkz822)
- Larralde, M. & Zeller, G. (2023). pyHMMER: a Python library binding to HMMER for efficient sequence analysis. *Bioinformatics*, 39(5), btad214. [https://doi.org/10.1093/bioinformatics/btad214](https://doi.org/10.1093/bioinformatics/btad214)

---

## Acknowledgements

IMGT/GENE-DB snapshots are accessed via [JamieHeather/genedb-releases](https://github.com/JamieHeather/genedb-releases), maintained by Jamie Heather.

---

## Licence

BSD 3-Clause. See [LICENCE](LICENCE)
