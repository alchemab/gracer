# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What GRACER is

A numbering tool for antibody, TCR, VHH, and VNAR amino-acid sequences, with AIRR-style output (amino-acid subset of the rearrangement schema; see [docs/output-format.md](docs/output-format.md#airr-conformance)). The alignment backends (profile Needleman-Wunsch JIT-compiled with numba; pyhmmer without external HMMER/muscle binaries), the OGRDB/GENE-DB-driven build pipeline, and the typer-based CLI are gracer's own. The numbering-scheme rules (IMGT/Chothia/Kabat/Martin/AHo), the CDR-junction insertion smoothing and the HMM domain parsing are adapted from [ANARCI](https://github.com/oxpig/ANARCI), which gracer began from (commit 79f6c57); see the per-file `Attribution:` docstrings for exact scope and [LICENSE.ANARCI](LICENSE.ANARCI) for the upstream BSD-3 licence. CLI entrypoint is `gracer`.

## Commands

Dependency management is via [uv](https://docs.astral.sh/uv/) (`uv.lock` is committed).

```bash
uv sync --extra dev        # install runtime + dev (pytest, mypy)
uv pip install -e .        # editable install if not using uv

pytest                     # runs the full suite; see the note below on the DB rebuild
pytest tests/test_run_gracer.py -q            # single file
pytest tests/test_run_gracer.py::test_name    # single test

mypy gracer                # strict mode (configured in pyproject.toml)
ruff format . && ruff check --fix .   # formatter + lint; CI fails on any diff
git config core.hooksPath .githooks   # once per clone: pre-commit runs the same ruff checks on staged files
```

**Note: `pytest` builds its own germline database.** [tests/conftest.py](tests/conftest.py) sets `GRACER_DB_DIR` to a temporary directory before anything imports gracer, then a session-scoped autouse fixture runs `gracer db build --build-config tests/test_build_config.yml --force` into it and deletes it on teardown; the production database is never touched. Scripts run outside pytest still hit the production database. First run in a fresh checkout also pays numba JIT compilation cost.

Building the database manually (needed once before any `gracer` invocation):

```bash
gracer db build --preset antibody         # human IG from IMGT/GENE-DB; a bare `db build` errors
gracer db build --preset tcr              # or vhh, vnar (repeatable)
gracer db build --build-config foo.yml    # from a config or lockfile; mismatched hashes fail before install
gracer db info                            # show build metadata
gracer db export-lock                     # write the installed database's lockfile
GRACER_DB_DIR=/some/dir gracer ...        # keep the database outside the package (read at import)
```

`gracer <fasta>` is a shortcut for `gracer annotate <fasta>`; see [docs/cli-reference.md](docs/cli-reference.md) for the full CLI. High-level architecture and backend semantics live in [docs/how_it_works.md](docs/how_it_works.md).

## Architecture

The pipeline is strictly two phases and the boundary matters: alignment backends are hot-swappable because they all emit the same **`StateVector`** (three parallel int32 arrays: IMGT state, kind m/i/d, residue index with -1 for a deletion; defined in [gracer/numbering/\_\_init\_\_.py](gracer/numbering/__init__.py), with `from_pairs` / `pairs()` for the historical `((imgt_position, kind), sequence_index)` form tests write by hand). Phase 2 (numbering + germline) consumes state vectors and doesn't know or care which backend produced them; it numbers a whole batch in one numpy pass (`schemes.engine.number_batch`), so no numba is needed there and hmmer workers stay numba-free.

```text
Phase 1: Alignment           Phase 2: Numbering + germline
─────────────────────        ─────────────────────────────
backend="hmmer"  (default)   scheme dispatch (imgt/chothia/kabat/martin/aho)
backend="nw"             →   → StateVector →  _batch_germline_assignment
backend="igblastp"           (batched across a batch's domains)
backend="igblastn"           igblast bypasses Phase 2 entirely
```

Key modules:

- [gracer/runner/](gracer/runner/): the numbering pipeline. Its `__init__.py` is deliberately empty (pool workers import `runner.workers` and must not drag in the orchestration), so tests patch the defining submodule. [core.py](gracer/runner/core.py) orchestrates: public entry points `number` and `stream` (plus `annotate` / `number_dataframe` in [tables.py](gracer/runner/tables.py), layered on core's `_stream_iter`); every `SequenceResult` they produce carries its input's `sequence_id`. Handles input dispatch (list / FASTA / TSV / CSV / Parquet; stdin is read by the CLI), global deduplication (`number` only; `stream` dedups per batch), Pool spawning, batch dispatch, and the igblast branch. The pipeline's other pieces live beside it:
  - [gracer/runner/workers.py](gracer/runner/workers.py): everything a pool worker runs (initializers, the hmmer/nw workers, AIRR rows built in the worker) plus the per-batch dispatch and the serial no-pool path. The `_hmmer_scan_batch` helper runs the ungapped-score pre-classifier (`scan_targets` in `profiles.py`: numpy on a small batch, so a few-sequence run never imports numba, else `predict_scan_targets` in `profile_nw.py`) to narrow the HMMER profile set per sequence to one chain class and the species scoring near its top (Z stays the full set's, so e-values don't move); the `nw` backend applies the same narrowing inside `_process_sequence` via `bucket_profiles`. Workers import this module, not `core.py`.
  - [gracer/runner/domains.py](gracer/runner/domains.py): Phase 2. `number_sequences_from_alignment` turns state vectors into numbered, germline-annotated `DomainResult`s; also scheme validation, `restrict` resolution, and the public `available_species` / `scheme_supports_species`.
  - [gracer/runner/pool.py](gracer/runner/pool.py): pool sizing (`_pool_width`, `_count_input_sequences`, the streaming gates), `_GrowingPool`, `_WatchedPool` (every pool gracer spawns: its waits raise `WorkerError` when a worker dies, where a plain `Pool` hangs), and the GC tuning for pooled runs.
  - [gracer/runner/notices.py](gracer/runner/notices.py): the run notices (unalignable characters, unnumbered domains, no C genes, empty profile filter, database version), issued as `GracerWarning` through `warnings` so callers filter them; the streaming loop issues each at most once per call, and the CLI prints them as `gracer: …` lines (`cli/common.py::_show_warning`). Tests assert them with `pytest.warns`.
- **`annotate` does not go through `stream`.** On the `hmmer`/`nw` backends it drives `_stream_iter` in a private rows mode (`_emit_rows`, `_pool_holder`): the pool workers build the AIRR column batches (`output.columns.Columns`) and `parallel_writer.write_row_batches` only merges column bookkeeping, spills the compressed batches, and formats them back in a fresh pool of the same width (`_formatting_pool` terminates the numbering pool first: formatting on the heap numbering had churned cost ~0.85 GB of peak on a 2M-sequence nw run). Every other output (igblast, `airr_*_output`, `to_dataframe`) builds the same batches on the main process and goes through the same writer, so there is one output path. Columns have one type for the whole run (`columns.META_SCHEMA`), so a value prints the same whichever rows share its file chunk. Numbering workers never import pyarrow (~11 MB footprint each); Arrow is used only for Parquet and DataFrame output. The writer runs in a pool because, serial on the main process, it was ~70% of CLI wall time.
- [gracer/numbering/hmm.py](gracer/numbering/hmm.py): default `hmmer` backend via pyhmmer. Multi-domain capable. Also owns junction transition tuning (`_tune_junction_transitions` rewrites I108→I108 from ~0.46 to 0.92 on IG chains only, so long CDR3s number natively without a rescue pass; the usable window is [0.91, 0.94] on GENE-DB, see the comment above `_JUNCTION_II`).
- [gracer/numbering/profiles.py](gracer/numbering/profiles.py): germline PSSMs, gap costs, chain-class buckets, the pre-classifier's decision rule and its numpy scorer for small batches. Pure numpy, **no numba**: `runner/core.py` and `runner/workers.py` import these eagerly, while the three numba-backed names (`predict_scan_targets`, `_process_sequence`, `run_profile_nw`) are imported inside the functions that call them. A numba import costs ~44 MB and hmmer pool workers never call one (pre-classification runs in the parent), so this keeps ~395 MB off every hmmer run at `ncpu=10`. `tests/test_run_gracer.py::TestNumbaIsNotImportedEagerly` pins it.
- [gracer/numbering/profile_nw.py](gracer/numbering/profile_nw.py): opt-in `nw` backend (`backend="nw"`). Derives a PSSM and position-specific gap costs from the same pyhmmer `HMM` objects the `hmmer` backend uses, runs a semi-global DP compiled with `@numba.njit(cache=True)`. Multi-domain by re-aligning each unaligned stretch of ≥70 residues the best domain leaves (`_MIN_SEGMENT_RESIDUES`). Numba's disk cache means first run is slow.
- [gracer/numbering/germline_layout.py](gracer/numbering/germline_layout.py): germline-guided V layout. Consensus HMMs give a V gene with a gene-specific framework gap (TRAV12-1, TRAV36/DV7, TRAV30, TRBV6-8) the locus layout, on both backends. `runner/domains.py::_apply_germline_layouts` V-calls every domain (`annotation/germline.py::v_layout_alleles`, which settles in numpy those already in their allele's layout), re-lays the rest segment by segment between the conserved Cys23/Trp41/Cys104 (one indel per segment, placed in a CDR unless a framework indel gains two identical residues per indel) when that beats the aligner's layout, and renumbers them before scheme numbering, so numbering does not depend on `assign_germline`. V match counts are a one-hot matrix product (`_match_counts`), exact and ~5× faster than the elementwise comparison.
- [gracer/numbering/schemes/](gracer/numbering/schemes/): the numbering schemes as data. [tables.py](gracer/numbering/schemes/tables.py) declares each scheme per chain class (region boundaries in IMGT states, insertion-only states, and a relabelling rule per region: `Anchored` gap order + insertion anchor, `FromStart` for FW1, `Symmetric` for IMGT CDRs); `SCHEMES[scheme][chain]` looks one up. [engine.py](gracer/numbering/schemes/engine.py) interprets them; `_base.py` holds the steps that still walk pair lists, on the rare paths only (`smooth_insertions` for CDR-junction insertions, adapted from ANARCI; `gap_missing` for repeated labels). Fixing or adding a scheme rule is a table edit; `tests/test_scheme_tables.py` checks the tables against the published anchor positions.
- [gracer/output/](gracer/output/): AIRR output (empty `__init__.py`, as for `runner/`). [regions.py](gracer/output/regions.py) holds the per-scheme CDR/FWR boundaries (`_REGION_DEFS`), the `cdr_definition` choices with their native schemes (`CDR_DEFINITIONS`; `runner/domains.py` numbers a domain a second time under that scheme to read its regions) and `extract_regions`; [rows.py](gracer/output/rows.py) builds one domain's AIRR metadata and the column bookkeeping; [columns.py](gracer/output/columns.py) holds the fixed schema, the column batches, and their TSV/CSV/Parquet/DataFrame serialisation; [parallel_writer.py](gracer/output/parallel_writer.py) is the one writer; [writers.py](gracer/output/writers.py) has the public `airr_*_output` and `to_dataframe` wrappers; [encoding.py](gracer/output/encoding.py) has `encode_positions`, the fixed-width ML encoding of a DataFrame's position columns.
- [gracer/annotation/germline.py](gracer/annotation/germline.py): V/J/D/C germline calling. Germline data is loaded lazily via `_ensure_loaded()`; germline scoring is vectorised over a numpy matrix and batched across all domains in a batch (`_batch_germline_assignment`).
- [gracer/annotation/igblast.py](gracer/annotation/igblast.py): routes `igblastp`/`igblastn` backends to NCBI IgBLAST binaries and normalises their output into `SequenceResult`s, skipping Phase 2.
- [gracer/germline_db/](gracer/germline_db/): the `gracer db build` pipeline, one subpackage per stage (`builder/`, not `build/`, which `.gitignore` excludes); shared helpers (species keys in `__init__.py`, IMGT FASTA conventions in `_imgt.py`, codon translation in `translate.py`) sit at the top. [sources/](gracer/germline_db/sources/) fetches germlines (`genedb`, `ogrdb`, `vquest`, `custom_fasta`, `list_available`); [alignments/](gracer/germline_db/alignments/) turns them into IMGT alignments and database.json (`formatting`, `regap`); [builder/](gracer/germline_db/builder/) orchestrates: [pipeline.py](gracer/germline_db/builder/pipeline.py) runs the build, `config` resolves and validates it, `steps` drives the two stages and builds the HMMs, `lockfile` records and checks the result, `igblast` builds the optional BLAST databases. The build raises `DatabaseError` and reports progress through an injected `reporter` callback (`builder/_common.py`; `_report` looks the reporter up at call time), so it stays free of typer and Rich. In short, it fetches from OGRDB / GENE-DB / V-QUEST (or ingests custom FASTA), translates + IMGT-gaps nucleotide germlines, builds HMMs with pyhmmer (no external `hmmbuild`), optionally builds IgBLAST BLAST databases if `makeblastdb` is on PATH. Reproducible builds work through `gracer-build.lock.yml`.
- [gracer/structure.py](gracer/structure.py): `renumber` numbers a PDB/mmCIF structure's protein chains in one `number()` call and rewrites residue ids via Bio.PDB (Biopython is already a runtime dep). Relies on a domain's non-gap residues being exactly `sequence[start:end+1]`; the sequence is the deposited one, with the residues the file lists as missing (mmCIF `_pdbx_poly_seq_scheme`, PDB `REMARK 465`) numbered in place and then dropped, since a CDR's numbering depends on its length. Out-of-domain residues count down to 0 before the first domain and up from past the scheme's last position after one; a chain's k-th domain is offset by `DOMAIN_OFFSET` (1000). Fixtures are unmodified RCSB entries in `tests/test_structures/`.
- [gracer/models.py](gracer/models.py): `DomainResult`, `SequenceResult`, `GracerResults`. `SequenceResult` has convenience properties that transparently delegate to `domains[0]` and warn if multiple domains are present.
- [gracer/cli/](gracer/cli/): typer-based CLI, and nothing but a layer over the Python API: it parses and validates arguments, then calls `runner.tables.annotate` / `structure.renumber` / `germline_db.builder.pipeline`. `gracer/cli/__main__.py` does argv-rewriting so `gracer file.fasta` implicitly becomes `gracer annotate file.fasta`. Nothing under `gracer/` outside this directory may import from it.
- [gracer/loci.py](gracer/loci.py), [gracer/paths.py](gracer/paths.py): leaf modules (no gracer imports) holding the locus↔chain mapping and the package data paths, so every layer shares one declaration.

Top-level [gracer/\_\_init\_\_.py](gracer/__init__.py) exports everything via a lazy `__getattr__` so that `import gracer` doesn't pay for pyhmmer / numba / germline JSON load until a public function is actually touched. When adding a new public API entry, register it in both `__all__` and the `__getattr__` dispatch.

## Benchmarking

**A performance suite already exists in [benchmarks/performance/](benchmarks/performance/). Use it before writing anything custom.** Run it through the unified entry point from the repo root:

```bash
python -m benchmarks.performance speed --counts 1000 5000 50000   # wall time, per tool
python -m benchmarks.performance memory --counts 1000 50000       # peak memory, per tool
python -m benchmarks.performance germline                         # V/J call accuracy
python -m benchmarks.performance regions                          # CDR/FWR agreement
python -m benchmarks.performance profile --count 500              # cProfile the pipeline
```

Each tool runs in an isolated subprocess so HMM databases, numba JIT caches and worker pools don't leak between them; results land in `benchmarks/performance/results/` and the plotters run automatically. Comparison tools (antpack, immunum, anarci, anarcii, polars) are **not** in the repo `.venv`; they live in the `gracer` conda env, so invoke the suite with that interpreter.

A throwaway script is justified only for something the suite genuinely cannot express (isolating one function, A/B-ing two git revisions). When that happens, prefer extending the suite. Two properties are easy to get wrong by hand and are already handled there:

- **Memory must be sampled over the whole process tree, from outside it, as physical footprint** (`utils.peak_memory_mb`). gracer does its work in a spawned Pool, so parent-only sampling reported it at 2–5 MB against a real ~2 GB. An in-process sampler thread starves while a tool holds the GIL (AntPack's peak was read from ~4 samples per run), and RSS drops compressed and swapped pages, so on a 16 GB laptop AntPack's 19 GB peak at 2M read as 4.4 GB.
- **Wall-clock timings on a dev machine drift ~30% with thermal state.** Only same-session, alternating A/B pairs mean anything; the suite's repeat/median handling covers the single-revision case.

## Non-obvious gotchas

- **`nw` finds further domains by re-alignment, not in one pass.** The default backend is `hmmer`; `nw` is opt-in via `backend="nw"` for speed. Its DP returns one best domain; `_process_sequence` then re-aligns each unaligned stretch of ≥70 residues, so scFvs and tandems come back whole. The threshold argument (`score_threshold`) has a backend-specific default: 80 for `hmmer` (bit-score) vs 98 for `nw` (log2-odds); the scales sit ~18 bits apart, so a single default would filter unevenly. See [docs/score_threshold_calibration.md](docs/score_threshold_calibration.md).
- **`species` restricts the HMM/NW profile scan itself, not just germline assignment.** Profiles/HMMs for excluded species are not loaded. A species or chain type the database does not know raises `ValueError` before any input is read (`runner/domains.py::_canonical_species` / `_as_chain_set`, matched case-insensitively, loci accepted); a valid but empty species×chain intersection warns and numbers nothing rather than falling back to every profile.
- **VNAR / shark species are locked to IMGT.** `domains.py` hard-fails on Chothia/Kabat/Martin/AHo for hits classified against `_VNAR_SPECIES_LABELS` because those schemes assume a canonical CDR2 that VNAR lacks.
- **Pool width is sized from the input, and every entry point now does it the same way.** `_pool_width` allocates one worker per 1,250 sequences (`hmmer`) or 2,500 (`nw`), capped at `ncpu`, and returns 1 to mean "no pool, run serially". `number()` applies it to the unique count it already has. `stream()` and `annotate()` apply it to `_count_input_sequences(input)`, which is free for a list/tuple and one cheap scan for an uncompressed FASTA/CSV/TSV/Parquet path, and spawn before the first batch when that count justifies a pool. Streaming dispatch is pipelined (batch k+1 is queued before batch k is collected), so parent-side per-batch work overlaps the workers. When the total is genuinely unknowable (a generator), they fall back to spawning at a cumulative gate (`_POOL_THRESHOLD_HMMER_STREAM` 2,500 / `_POOL_THRESHOLD_PROFILE_STREAM` 5,000) and then *growing* the pool via `_GrowingPool`, which adds workers rather than replacing them. Spawning at full width on the gate crossing used to put a cliff in the memory curve: 12 MB at 2,000 hmmer sequences against 1,128 MB at 2,500. See [docs/how_it_works.md](docs/how_it_works.md#pool-sizing).

- **Stale package snapshots shadow local edits, and stale *metadata* shadows the version.** If `pip install .` was run in the past, `site-packages/gracer/` may shadow the working tree when scripts are invoked from other directories; sanity-check with `python -c "import gracer; print(gracer.__file__)"` or run with `PYTHONPATH=.`. Separately, an editable install pins its `dist-info` at the version current when it was created: the code stays live but `importlib.metadata.version("gracer")` goes stale, so `gracer --version`, `gracer db info`, and the `gracer_version` stamped into `build_info.yml` and exported `gracer-build.lock.yml` lockfiles all report the old number. Re-run `uv pip install -e .` (or `uv sync`) after a version bump and check `gracer --version` matches `pyproject.toml`.
- **Formatting is ruff's, enforced in CI** (`ruff format --check`, `ruff check`, `mypy gracer` in the `lint` job). ruff is pinned exactly in the `dev` extra because its style shifts between releases; the VS Code ruff extension picks up the venv's ruff, so format-on-save leaves files unchanged. The one-off reformat commit is listed in `.git-blame-ignore-revs` (`git config blame.ignoreRevsFile .git-blame-ignore-revs` to use it locally; GitHub applies it automatically).
- **`mypy` is `strict`** and configured to `ignore_missing_imports` for Bio / pyarrow / yaml / requests only. Don't add per-file `# type: ignore` without checking whether the type could be spelled properly.

## Guidance for proposing changes here

- **Don't propose `igblastp`/`igblastn` as an accuracy rescue, fallback, or hybrid for the HMM / profile_nw path.** igblast doesn't produce IMGT-style numbering (gracer's core deliverable) and is slow; its role is limited to "backend the user explicitly selects for AIRR output." For long-CDR3 quality or accuracy trade-offs, the option set is HMM rescue heuristics, HMM construction tuning, or length-stratified HMMs: igblast is not on that list.
- **Justify refactors with concrete present-day wins only.** gracer is a small, niche tool with a fixed backend set (HMM, NW, igblast; no new engines planned). Arguments like "easier to add a fourth backend" or "cleaner extension point later" don't apply; the user has vetoed refactors sold on that basis. Weight only real LOC reduction, duplication that bites today, or a live bug surface. If a refactor's main case is future-extensibility, flag that upfront so it can be rejected early. Count new scaffolding before quoting an LOC delta.
