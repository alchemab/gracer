# CLI Reference

```text
gracer [OPTIONS] [INPUT_FILE]
```

| Option | Description |
| --- | --- |
| `INPUT_FILE` | FASTA (`.fa`/`.fasta`/`.faa`[`.gz`]), AIRR TSV (`.tsv`[`.gz`]), CSV (`.csv`[`.gz`]), or Parquet (`.parquet`). TSV/CSV/Parquet files must contain a `sequence_aa` column. Omit (or pass `-`) to read FASTA from stdin. |
| `--scheme`, `-s` | Numbering scheme: `imgt` (default), `chothia`, `kabat`, `martin`, `aho`, `wolfguy`. TCR sequences (TRA/TRB/TRG/TRD) can only be numbered with `imgt` or `aho`. |
| `--outfile`, `-o` | Output TSV path (default: `gracer_output.tsv`). Pass `-` to write to stdout. |
| `--restrict`, `-r` | Restrict to AIRR locus names: `IGH`, `IGK`, `IGL`, `TRA`, `TRB`, `TRG`, `TRD` |
| `--assign-germline`, `-a` | Assign closest V/J germline genes |
| `--assign-d-gene`, `-d` | Also assign D gene (IGH, TRB, TRD only; requires `--assign-germline`) |
| `--assign-c-gene`, `-c` | Also assign C gene / isotype (requires `--assign-germline`; only useful when the input includes the constant region) |
| `--use-species` | Restrict germline assignment to one species (e.g. `Homo sapiens`) |
| `--bit-score-threshold` | Alignment score threshold (default: 80) |
| `--backend` | Alignment backend: `nw` (default, profile Needleman-Wunsch, single domain per sequence) or `hmmer` (multi-domain) |
| `--build-info` | Print build metadata (timestamp, version, SHA-256 hash) for the current database and exit |
| `--annotate-regions`, `-R` | Append `fwr1_aa`/`cdr1_aa`/`fwr2_aa`/`cdr2_aa`/`fwr3_aa`/`cdr3_aa`/`fwr4_aa` region columns to output |
| `--ncpu`, `-p` | Parallel workers (default: all CPU cores) |
| `--outfile-hits`, `-ht` | Write domain hit table to this file |
| `--igblastp` | Use `igblastp` (AA input) instead of the HMM pipeline for annotation and germline assignment. Requires NCBI IgBLAST in PATH and IgBLAST databases built via `--build`. `--scheme` and `--backend` are ignored in this mode. |
| `--igblastn` | Use `igblastn` (NT input) instead of the HMM pipeline. Same requirements as `--igblastp`. Mutually exclusive with `--igblastp`. |
| `--build`, `-b` | Download germlines and build HMM database. Also builds IgBLAST BLAST databases when `makeblastdb` is found in PATH. |
| `--build-config PATH` | Path to `build_config.yml` to use when building (default: auto-detect) |
| `--force`, `-f` | Force database rebuild even if one already exists |
| `--save-build-config` | Export the resolved build config (with pinned versions and build metadata) to `./gracer-build.lock.yml` and exit |

## Piping

GRACER reads FASTA from stdin when no input file is given and writes to stdout when `-o -` is passed:

```bash
cat sequences.fasta | gracer -o - | downstream_tool
```

Pass `-` explicitly to read from stdin with an output file:

```bash
gracer - -o output.tsv < sequences.fasta
```
