# ANARCI to GRACER

GRACER is derived from [ANARCI](https://github.com/oxpig/ANARCI). This page documents the improvements and changes made during the initial development of GRACER before the project moved to git.

## Package and project structure

- Renamed package from `anarci` to `gracer`; CLI entry point changed from `ANARCI` to `gracer`
- Replaced `setup.py` + `distutils` with `pyproject.toml` (setuptools build backend)
- Python minimum version raised to 3.10; uses built-in `pathlib`, `dataclasses`, and PEP 604 union types
- All internal path handling migrated from `os.path` to `pathlib.Path`
- `lib/python/anarci/` → `gracer/` at project root
- Build pipeline moved into `gracer/build_pipeline/`
- HMM database written to `gracer/build_pipeline/hmms/` (was `dat/HMMs/`)
- Germline assignment logic extracted to `germline.py`; HMM search logic to `hmm.py`; output formatting to `output.py`

## CLI

- Replaced legacy shell script `bin/ANARCI` with a `typer`-based CLI (`gracer/cli.py`)
- Rich-formatted console output (colours, progress labels)
- Input accepts FASTA (`.fa`, `.fasta`, `.faa`, `.gz`), AIRR TSV, CSV, and Parquet files
- `--restrict-locus` (renamed from ANARCI's `--restrict`) accepts AIRR locus names (`IGH`, `IGK`, `IGL`, `TRA`, `TRB`, `TRG`, `TRD`) in addition to legacy shortcuts
- `--ncpu 0` (default) uses all available CPU cores
- Added `--numbering-only` flag to skip germline assignment and validation for maximum throughput
- `--hmmerpath` removed — HMMER binaries are no longer required at run-time

## HMM execution

- Replaced external `hmmscan` subprocess with `pyhmmer` (pure-Python HMMER3 bindings) — no system-level HMMER installation required for numbering or building
- `hmmbuild` / `hmmpress` replaced by `pyhmmer`

## Build pipeline

- Germline database building moved out of install time into an explicit `gracer db build` command
- Build is configured via `build_config.yml`; a default config ships with the package
- Two germline sources supported and can be mixed per species:
  - **IMGT/GENE-DB** (default) — downloads snapshots from the [genedb-releases](https://github.com/JamieHeather/genedb-releases) GitHub archive; supports `version: YYYY-MM-DD` to pin a specific snapshot. Preserves the canonical IMGT allele nomenclature ANARCI used, so downstream tooling that expects IMGT names (IgBLAST, published pipelines) needs no changes when migrating.
  - **OGRDB** — downloads from the [Open Germline Receptor Database](https://ogrdb.airr-community.org) API; evidence-based curation; per-set integer versioning; strain-level filtering. Enable for species where OGRDB's stricter inclusion criteria or exact per-set pinning matter.
- OGRDB nucleotide sequences are translated to amino acid and IMGT-gapped (108-position V-region alignment) within the build pipeline
- Build pipeline scripts have no CLI interface; `cli.py` imports and calls them directly, passing an explicit `output_dir`/`work_dir` so no files are written to the installed package during the build
- Validation added: unknown species or unavailable OGRDB versions raise a clear error before any download begins
- `exclude_pseudogenes` and `exclude_partial` filters applied during the build; both default to `true`
- HTTP requests to OGRDB and genedb-releases time out after 10 seconds
- **J gene `muscle` dependency removed** — `format_j_genes` previously invoked the `muscle` binary to produce a multiple sequence alignment used only to right-anchor sequences against a reference motif. Replaced with direct right-justification of the last 14 characters of each J gene sequence, which is equivalent because IMGT J-REGION sequences are already right-anchored at the conserved C-terminal end. The build pipeline now has no external binary dependencies.
- **J gene processing is species- and database-agnostic** — the old approach required *Mus musculus* IGHJ3\*01 to be present in the input; a human-only or OGRDB-only build would fail silently. The new approach works for any species combination and germline source.
- `gracer db save-config` exports a lock file (`gracer-build.lock.yml`) capturing exact germline versions and the HMM SHA-256 hash for reproducibility

## Germline assignment

- `germlines.py` (Python `repr` literal) replaced with `germlines.json`; loaded at runtime via `json.load`
- Species identifiers standardised to underscore-normalised Latin names (e.g. `Homo_sapiens`, `Mus_musculus`) — English common names (`human`, `mouse`, etc.) removed
- **No D genes in light chains** — D gene assignment is skipped for IGK and IGL; the light-chain CDR3 has no D-gene contribution and assigning one produced spurious results in ANARCI
- **Species filtering robustness** — adding a species not present in the database no longer silently falls back to all species; an unknown species raises a clear error before any download begins

## Output

- Numbered results written as AIRR-schema-conformant TSV — AA subset (replaces the custom text format); see [output-format.md](output-format.md#airr-conformance-note) for the scope
- Numbered sequences in the TSV output are already aligned; no post-processing step is needed
- Sequence and region columns use the `_aa` suffix (e.g. `sequence_aa`, `cdr1_aa`) for consistency with the AIRR schema
- FWR and CDR region columns (`fwr1_aa`–`fwr4_aa`, `cdr1_aa`–`cdr3_aa`) appended when `--regions` / `annotate_regions=True` is passed
- Results exposed as a `pandas.DataFrame` via `to_dataframe()`
- `airr_tsv_output()` public function for programmatic use

## Performance

- **Eliminated redundant `.decode()` calls in `_parse_hmmer_query`** — each HMMER hit name was decoded from bytes to `str` three or four times per hit. The name is now decoded once upfront and passed through the pipeline, removing tens of millions of superfluous conversions at scale.
- **Fixed O(n²) string concatenation in `validate_numbering`** — replaced `nseq += a.replace("-", "")` with `list.append` + `"".join`.

## Numbering schemes

- `schemes.py` refactored — the dispatch table replaces the previous if/elif chain

## Testing

- Test sequences read from FASTA files rather than inline string literals
- Test suite covers FASTA, CSV, and AIRR TSV input paths, as well as numbering-only and numbering-with-germline modes
- Dedicated tests for the build pipeline covering germline fetching, alignment formatting, and HMM construction
