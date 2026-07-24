# CLI Reference

```text
gracer [OPTIONS] [INPUT_FILE]
```

AIRR compliant antibody and TCR sequence numbering.

## Arguments

| Argument | Description |
| --- | --- |
| `INPUT_FILE` | FASTA (`.fa`/`.fasta`/`.faa`[`.gz`]), AIRR TSV (`.tsv`[`.gz`]), CSV (`.csv`[`.gz`]), or Parquet (`.parquet`). TSV/CSV/Parquet files must contain a `sequence_aa` column. Omit (or pass `-`) to read FASTA from stdin. |

## Input / Output

| Option | Description |
| --- | --- |
| `--sequence-column`, `-c` | Column name containing amino acid sequences in TSV/CSV/Parquet input (default: `sequence_aa`) |
| `--outfile`, `-o` | Output file path (default: `gracer_output.tsv`). Pass `-` to write to stdout (TSV only). Format is inferred from the extension (`.tsv`, `.tsv.gz`, `.parquet`). |
| `--output-format` | Override the format inferred from `--outfile`: `tsv` (AIRR TSV) or `parquet`. Errors if it disagrees with the outfile extension. |

## Meta

| Option | Description |
| --- | --- |
| `--version`, `-v` | Print version and exit |
| `--validate` | Run bundled example sequences and verify expected output (checks installation) |

## Database build

| Option | Description |
| --- | --- |
| `--build`, `-b` | Download germlines and build HMM database. Also builds IgBLAST BLAST databases when `makeblastdb` is found in PATH. |
| `--build-config PATH` | Path to `build_config.yml` to use when building the database |
| `--preset` | Build preset (repeatable): `antibody` (OGRDB human+mouse IG), `tcr` (GENE-DB human+mouse TCR), `vhh` (GENE-DB alpaca IGH), `vnar` (V-QUEST Chondrichthyes IGH; IMGT scheme only). Mutually exclusive with `--build-config`. |
| `--custom-fasta PATH` | Path to a custom IMGT-formatted FASTA to include in the build (repeatable). Sequence type (nt/aa) is auto-detected. Appends to any `custom_fasta` entries in `--build-config`; when used alone, builds a custom-only database with no remote downloads. |
| `--force`, `-f` | Force rebuild even if database already exists |
| `--save-build-config` | Save the resolved build config (lockfile) to `./gracer-build.lock.yml` and exit |
| `--build-info` | Print build metadata (timestamp, version, SHA-256 hash) for the current database and exit |
| `--list-species` | List species and loci available from OGRDB and IMGT/GENE-DB, then exit. Useful when writing a custom `build_config.yml`. |

## Numbering

| Option | Description |
| --- | --- |
| `--scheme`, `-s` | Numbering scheme: `imgt` (default), `chothia`, `kabat`, `martin`, `aho` (case-insensitive). TCR chains (TRA/TRB/TRG/TRD) support only `imgt` and `aho`. |
| `--restrict`, `-r` | Restrict to AIRR locus names: `IGH`, `IGK`, `IGL`, `TRA`, `TRB`, `TRG`, `TRD` (case-insensitive) |
| `--restrict-species` | Restrict HMM profiles and germline assignment to this species (case-insensitive, e.g. `Homo sapiens`) |
| `--bit-score-threshold`, `-t` | HMMER bit score threshold (default: 80) |
| `--backend` | Alignment backend: `nw` (default, profile Needleman-Wunsch, single domain per sequence), `hmmer` (multi-domain), `igblastp` (NCBI IgBLAST, AA input), or `igblastn` (NCBI IgBLAST, NT input). `igblastp`/`igblastn` bypass `--scheme`. |
| `--annotate-regions` | Add `fwr1`/`cdr1`/`fwr2`/`cdr2`/`fwr3`/`cdr3`/`fwr4` columns to output |

## Execution

| Option | Description |
| --- | --- |
| `--ncpu`, `-p` | Number of parallel workers (0 = all CPU cores; default: 0) |

## Germline assignment

| Option | Description |
| --- | --- |
| `--assign-germline`, `-a` | Assign the closest V/J germline genes (implied by `--assign-d-gene` / `--assign-c-gene`) |
| `--assign-d-gene`, `-d` | Assign D and D2 genes (heavy/TRB/TRD only; implies `--assign-germline`) |
| `--assign-c-gene` | Assign C gene (implies `--assign-germline`; only useful when the input includes the constant region) |

## Piping

GRACER reads FASTA from stdin when no input file is given and writes to stdout when `-o -` is passed:

```bash
cat sequences.fasta | gracer -o - | downstream_tool
```

Pass `-` explicitly to read from stdin with an output file:

```bash
gracer - -o output.tsv < sequences.fasta
```
