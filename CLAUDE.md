# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What GRACER is

An AIRR-compliant numbering tool for antibody, TCR, VHH, and VNAR amino-acid sequences. It is a modernised, restructured fork of [ANARCI](https://github.com/oxpig/ANARCI) with a different alignment backend (profile Needleman-Wunsch, JIT-compiled with numba), no external HMMER/muscle binaries, and an OGRDB/GENE-DB-driven build pipeline. Package name changed from `anarci` to `gracer`; CLI entrypoint is `gracer`. See [LICENSE.ANARCI](LICENSE.ANARCI) for the upstream BSD-3 licence covering the numbering-scheme code that was ported over.

## Commands

Dependency management is via [uv](https://docs.astral.sh/uv/) (`uv.lock` is committed).

```bash
uv sync --extra dev        # install runtime + dev (pytest, mypy)
uv pip install -e .        # editable install if not using uv

pytest                     # runs the full suite — see WARNING below
pytest tests/test_run_gracer.py -q            # single file
pytest tests/test_run_gracer.py::test_name    # single test

mypy gracer                # strict mode (configured in pyproject.toml)
```

**WARNING — `pytest` triggers a full database rebuild.** [tests/conftest.py](tests/conftest.py) is a session-scoped autouse fixture that runs `gracer db build --build-config tests/test_build_config.yml --force` before every test session and restores any pre-existing production database on teardown. Expect the first `pytest` invocation of a session to spend real time downloading from OGRDB/GENE-DB. There is no way to skip this — the tests assume the freshly-built test database exists.

Building the database manually (needed once before any `gracer` invocation):

```bash
gracer db build                           # IMGT/GENE-DB default (human + mouse IG); OGRDB is opt-in
gracer db build --preset tcr              # or vhh, vnar, antibody (repeatable)
gracer db build --build-config foo.yml    # reproducible from a lockfile
gracer db info                            # show build metadata
```

`gracer <fasta>` is a shortcut for `gracer annotate <fasta>`; see [docs/cli-reference.md](docs/cli-reference.md) for the full CLI. High-level architecture and backend semantics live in [docs/how_it_works.md](docs/how_it_works.md).

## Architecture

The pipeline is strictly two phases and the boundary matters: alignment backends are hot-swappable because they all emit the same **`StateVector`** (list of `((imgt_position, kind), sequence_index)` pairs, defined in [gracer/numbering/\_\_init\_\_.py](gracer/numbering/__init__.py)). Phase 2 (numbering + germline) consumes state vectors and doesn't know or care which backend produced them.

```text
Phase 1: Alignment           Phase 2: Numbering + germline
─────────────────────        ─────────────────────────────
backend="nw"     (default)   scheme dispatch (imgt/chothia/kabat/martin/aho)
backend="hmmer"          →   → StateVector →  _batch_germline_assignment
backend="igblastp"           (batched across a batch's domains)
backend="igblastn"           igblast bypasses Phase 2 entirely
```

Key modules:

- [gracer/runner.py](gracer/runner.py) — orchestrates the pipeline. Public entry points: `number`, `stream`, `stream_with_ids`, `number_dataframe`, `annotate`. Handles input dispatch (list / FASTA / TSV / CSV / Parquet / stdin), global deduplication (`number` only — `stream` dedups per batch), Pool spawning, and batch dispatch. Contains all four backend-branch code paths — the `_hmmer_scan_batch` helper does an NW-based pre-classification to narrow the HMMER profile set per sequence.
- [gracer/numbering/profile_nw.py](gracer/numbering/profile_nw.py) — default `nw` backend. Derives a PSSM and position-specific gap costs from the same pyhmmer `HMM` objects the `hmmer` backend uses, runs a semi-global DP compiled with `@numba.njit(cache=True)`. Single-domain only (picks best-scoring profile). Numba's disk cache means first run is slow.
- [gracer/numbering/hmm.py](gracer/numbering/hmm.py) — `hmmer` backend via pyhmmer. Multi-domain capable. Also owns junction transition tuning (`_tune_junction_transitions` rewrites I108→I108 from ~0.46 to 0.95 so long CDR3s number natively without a rescue pass).
- [gracer/numbering/schemes/](gracer/numbering/schemes/) — IMGT / Chothia / Kabat / Martin / Aho scheme implementations, dispatched via `_scheme_dispatch` in `runner.py`. IMGT and Aho are chain-class-agnostic; the others branch on H vs L.
- [gracer/annotation/germline.py](gracer/annotation/germline.py) — V/J/D/C germline calling. Germline data is loaded lazily via `_ensure_loaded()`; germline scoring is vectorised over a numpy matrix and batched across all domains in a batch (`_batch_germline_assignment`).
- [gracer/annotation/igblast.py](gracer/annotation/igblast.py) — routes `igblastp`/`igblastn` backends to NCBI IgBLAST binaries and normalises their output into `SequenceResult`s, skipping Phase 2.
- [gracer/build_database/](gracer/build_database/) — the `gracer db build` pipeline: fetches from OGRDB / GENE-DB / V-QUEST (or ingests custom FASTA), translates + IMGT-gaps nucleotide germlines, builds HMMs with pyhmmer (no external `hmmbuild`), optionally builds IgBLAST BLAST databases if `makeblastdb` is on PATH. Reproducible builds work through `gracer-build.lock.yml`.
- [gracer/models.py](gracer/models.py) — `DomainResult`, `SequenceResult`, `GracerResults`. `SequenceResult` has convenience properties that transparently delegate to `domains[0]` and warn if multiple domains are present.
- [gracer/cli/](gracer/cli/) — typer-based CLI. `gracer/cli/__main__.py` does argv-rewriting so `gracer file.fasta` implicitly becomes `gracer annotate file.fasta`.

Top-level [gracer/\_\_init\_\_.py](gracer/__init__.py) exports everything via a lazy `__getattr__` so that `import gracer` doesn't pay for pyhmmer / numba / germline JSON load until a public function is actually touched. When adding a new public API entry, register it in both `__all__` and the `__getattr__` dispatch.

## Non-obvious gotchas

- **`nw` backend is single-domain by design.** If a caller expects multi-domain output (scFv, bispecifics), they must pass `backend="hmmer"`. The threshold argument (`bit_score_threshold`, default 80) is applied to both HMMER bitscores and NW log2-odds — the scales are similar within a small offset, not identical.
- **`species` restriction only applies when `assign_germline=True`** in the HMM/NW backends. It's a post-scan filter on the germline database; if no hit clears the threshold the filter is lifted with a warning.
- **VNAR / shark species are locked to IMGT.** `runner.py` hard-fails on Chothia/Kabat/Martin/Aho for hits classified against `_VNAR_SPECIES_LABELS` because those schemes assume a canonical CDR2 that VNAR lacks.
- **Numbering `Pool` almost never engages at default `batch_size=2_000`.** The threshold `_POOL_THRESHOLD_PER_CPU` is 7_500 unique sequences per CPU, so serial and parallel wall-times are effectively identical at default settings. Alignment `Pool`s do engage. See [docs/how_it_works.md](docs/how_it_works.md#why-gracer-single--gracer-parallel).
- **Stale package snapshots shadow local edits.** If `pip install .` was run in the past, `site-packages/gracer/` may shadow the working tree when scripts are invoked from other directories. Sanity-check with `python -c "import gracer; print(gracer.__file__)"` or run with `PYTHONPATH=.`.
- **`mypy` is `strict`** and configured to `ignore_missing_imports` for Bio / pyarrow / yaml / requests only. Don't add per-file `# type: ignore` without checking whether the type could be spelled properly.
- **`_hmmsearch_pivot_parallel` in [gracer/numbering/hmm.py](gracer/numbering/hmm.py) is the minimum working code for threaded pyhmmer 0.12 — do not "simplify" it.** Empirically verified on 2026-07-28 that `pyhmmer.hmmer.hmmsearch(parallel="targets")`, manual `TopHits.merge` with a shared HMM, and manual `TopHits.merge` with per-worker `hmm.copy()` all segfault (exit 139) at 10 threads. The pivot-per-hit workaround avoids `TopHits.merge` entirely. Retest before touching this if `pyhmmer` is bumped past 0.12.

## Guidance for proposing changes here

- **Don't propose `igblastp`/`igblastn` as an accuracy rescue, fallback, or hybrid for the HMM / profile_nw path.** igblast doesn't produce IMGT-style numbering (gracer's core deliverable) and is slow; its role is limited to "backend the user explicitly selects for AIRR output." For long-CDR3 quality or accuracy trade-offs, the option set is HMM rescue heuristics, HMM construction tuning, or length-stratified HMMs — igblast is not on that list.
- **Justify refactors with concrete present-day wins only.** gracer is a small, niche tool with a fixed backend set (HMM, NW, igblast — no new engines planned). Arguments like "easier to add a fourth backend" or "cleaner extension point later" don't apply; the user has vetoed refactors sold on that basis. Weight only real LOC reduction, duplication that bites today, or a live bug surface. If a refactor's main case is future-extensibility, flag that upfront so it can be rejected early. Count new scaffolding before quoting an LOC delta.
