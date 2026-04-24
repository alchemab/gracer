# Changelog

## [Unreleased]

### Build pipeline

- **Removed muscle dependency from J gene formatting.** `format_j_genes` previously invoked the `muscle` binary to produce a multiple sequence alignment, using a high gap-open penalty (`-10`) that effectively made the alignment gapless. The alignment was used solely to right-anchor sequences against a reference motif (`WFAYWGQGTLVTVSA` from *Mus musculus* IGHJ3\*01). This has been replaced with a direct right-justification of the last 14 characters of each J gene sequence — equivalent because IMGT J-REGION sequences are already right-anchored at the conserved C-terminal end, and the final extraction always took `[-14:]` from the aligned window anyway. The `write_fasta` helper and all `subprocess` / intermediate-file plumbing have been removed. The build pipeline now has no external binary dependencies.

- **J gene processing is now species- and database-agnostic.** The old approach required *Mus musculus* IGHJ3\*01 to be present in the input (to locate the anchor motif), meaning a human-only or OGRDB-only build would fail silently. The new approach works for any species combination and any germline source.

### Performance

- **Eliminated redundant `.decode()` calls in `_parse_hmmer_query`.** Each HMMER hit name was decoded from bytes to `str` three or four times per hit (species filter, entry construction, `species/chain` split, and again in `_hmm_alignment_to_states`). The name is now decoded once upfront and stored as the third element of the `(hit, domain, hit_name)` tuple that flows through the rest of the function. For millions of sequences with several hits each, this removes tens of millions of superfluous bytes → str conversions.

- **`_hmm_alignment_to_states` accepts `hit_name` to avoid a fourth decode.** The function previously called `hit.name.decode()` independently to extract `species` and `chain_type` from the HMM name. An optional `hit_name` parameter is now accepted and used when provided; the `.decode()` fallback is kept for callers that invoke the function directly.

- **Fixed O(n²) string concatenation in `validate_numbering`.** The loop that reconstructed the numbered sequence used `nseq += a.replace("-", "")`, allocating a new string on every iteration. Replaced with `list.append` inside the loop and a single `"".join(nseq_parts)` after it.

---

## [1.3] — current

### Package

- Renamed package from `anarci` to `airrnarci`; CLI entry point changed from `ANARCI` to `airrnarci`
- Replaced `setup.py` + `distutils` with `pyproject.toml` (setuptools build backend)
- Python minimum version raised to 3.10; uses built-in `pathlib`, `dataclasses`, and PEP 604 union types
- All internal path handling migrated from `os.path` to `pathlib.Path`

### CLI (`airrnarci`)

- Replaced legacy shell script `bin/ANARCI` with a `typer`-based CLI (`airrnarci/cli.py`)
- Rich-formatted console output (colours, progress labels)
- Input accepts FASTA (`.fa`, `.fasta`, `.faa`, `.gz`), AIRR TSV, and CSV files; output is AIRR-compliant TSV
- `--restrict` now accepts AIRR locus names (`IGH`, `IGK`, `IGL`, `TRA`, `TRB`, `TRG`, `TRD`) in addition to legacy shortcuts
- `--ncpu 0` (default) uses all available CPU cores
- Added `--numbering-only` flag to skip germline assignment and validation for maximum throughput
- `--hmmerpath` removed — HMMER binaries are no longer required at run-time (see below)

### HMM execution

- Replaced external `hmmscan` subprocess with `pyhmmer` (pure-Python HMMER3 bindings)
- No system-level HMMER installation required for numbering

### Database build (`airrnarci --build`)

- Germline database building moved out of install time into an explicit `airrnarci --build` command
- Build is configured via `build_config.yml`; a default config ships with the package
- Two germline sources supported and can be mixed per species:
  - **GENE-DB** — downloads IMGT/GENE-DB snapshots from the [genedb-releases](https://github.com/JamieHeather/genedb-releases) GitHub archive; supports `date: YYYY-MM-DD` to pin a specific snapshot
  - **OGRDB** — downloads from the [Open Germline Receptor Database](https://ogrdb.airr-community.org) API; per-gene-type versioning (`V`, `J`, `D`, `C`); strain-level filtering via `species_subgroup`
- OGRDB nucleotide sequences are translated to amino acid and IMGT-gapped (108-position V-region alignment) within the build pipeline
- `hmmbuild` / `hmmpress` replaced by `pyhmmer` — no external HMMER installation required for building
- Build pipeline scripts (`fetch_genedb.py`, `fetch_ogrdb.py`, `format_alignments.py`) have no CLI interface; `cli.py` imports and calls them directly, passing an explicit `output_dir`/`work_dir` so no files are written to the installed package during the build
- Validation added: unknown species or unavailable OGRDB versions raise a clear error before any download begins

### Germline lookup

- `germlines.py` (Python `repr` literal) replaced with `germlines.json`; loaded at runtime via `json.load`
- Species identifiers throughout the codebase standardised to underscore-normalised Latin names (e.g. `Homo_sapiens`, `Mus_musculus`) — English common names (`human`, `mouse`, etc.) removed

### Output

- Numbered results written as AIRR-compliant TSV (replaces the custom text format)
- Results exposed as a `pandas.DataFrame` via `results_to_dataframe()`
- `airr_tsv_output()` public function for programmatic use

### Modules restructured

- `lib/python/anarci/` → `airrnarci/` at project root
- Build pipeline moved into `airrnarci/build_pipeline/`
- HMM database written to `airrnarci/build_pipeline/hmms/` (was `dat/HMMs/`)
- Germline assignment logic extracted to `germline.py`
- HMM search logic extracted to `hmm.py`
- Output formatting extracted to `output.py`

# other
* test with input from anarci_API_example where four sequences are listed DONE
* accept parquet DONE
* test CLI with fasta input, csv, and AIRR input DONE
* test numbering only and numbering with germline sequences DONE
* what happens if running code when database is not built? DONE
* J gene muscle bit can be simpified? DONE
* refactor schemes.py DONE
* read test sequences from the fasta files instead DONE
* option to remove partial genes and pseudogenes when building DONE
* OGRDB V genes are not aligned DONE
* default DB should be OGRDB since it's AIRR version of ANARCI DONE
* tests for build pipeline DONE
* check if output is the same with anarci DONE
* add github actions, for building and testing. test with multiple python versions DONE
* export yml as a database backup DONE
* requests should time out after 10s DONE
* add fwr and cdr annotations DONE
* no D genes in light chains DONE
* check adding llama does stop numbering - run a test with all species and then with explicit list that contains llama DONE
* anarci licensing DONE
* alignments - the numbered sequences in the output are already aligned DONE
* review and update README.md DONE
* sequences, and region columns should have _aa suffix DONE