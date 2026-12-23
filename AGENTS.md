# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

What goes where: rules an agent would break before thinking to look something up, and the module map, live here (module-level ones in `gracer/<package>/AGENTS.md`); how and why things work lives in [docs/](docs/), linked from here. Don't restate an algorithm or its tuned thresholds in an `AGENTS.md`: link the doc section, so there is one place to update.

## What GRACER is

A numbering tool for antibody, TCR, VHH, and VNAR amino-acid and nucleotide sequences, with AIRR-style output (the amino-acid subset of the rearrangement schema, plus the nucleotide alignment fields on nucleotide input; see [docs/output-format.md](docs/output-format.md#airr-conformance)). The alignment backends (profile Needleman-Wunsch JIT-compiled with numba; pyhmmer without external HMMER/muscle binaries), the OGRDB/GENE-DB-driven build pipeline, and the typer-based CLI are gracer's own, and so is everything else. gracer began from [ANARCI](https://github.com/oxpig/ANARCI) (commit 79f6c57) but no longer carries its code; the licence is MIT only, so do not copy ANARCI code back in. ANARCI's numbering is still the snapshot reference in `tests/anarci_output/`. CLI entrypoint is `gracer`.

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

**Note: `pytest` builds its own germline database.** [tests/conftest.py](tests/conftest.py) sets `GRACER_DB_DIR` to a temporary directory (and turns the download cache off with `GRACER_CACHE_DIR=""`, so stubbed fetchers are never answered from a real cache) before anything imports gracer, then a session-scoped autouse fixture runs `gracer db build --build-config tests/test_build_config.yml --force` into it and deletes it on teardown; the production database is never touched. Scripts run outside pytest still hit the production database. First run in a fresh checkout also pays numba JIT compilation cost.

Building the database manually (needed once before any `gracer` invocation):

```bash
gracer db build --preset antibody         # human IG from IMGT/GENE-DB; a bare `db build` errors
gracer db build --preset tcr              # or vhh, vnar (repeatable)
gracer db build --species "Ovis aries"    # any species; each locus from the first of GENE-DB, OGRDB, V-QUEST with V and J
gracer db build --build-config foo.yml    # from a config or lockfile; mismatched hashes fail before install
gracer db add --species "Rattus norvegicus"   # rebuild the installed database from its lockfile plus this
```

Presets, `--species`, `--build-config` and `--custom-fasta` combine into one build. Rerunning the installed database's own request is a no-op; any other request needs `--force` or `db add`. See [docs/build-config.md](docs/build-config.md).

```bash
gracer db info                            # show build metadata
gracer db export-lock                     # write the installed database's lockfile
GRACER_DB_DIR=/some/dir gracer ...        # keep the database outside the package (read at import)
```

`gracer <fasta>` is not a shortcut for `gracer annotate <fasta>` (removed because it confused users; the root group's `resolve_command` turns it into an error suggesting the explicit command). See [docs/cli-reference.md](docs/cli-reference.md) for the full CLI. High-level architecture and backend semantics live in [docs/how_it_works.md](docs/how_it_works.md).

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

Key modules (the four packages with their own `AGENTS.md` keep their module-level detail there; Claude Code loads it through the sibling `CLAUDE.md` when working in that directory):

- [gracer/runner/](gracer/runner/): the numbering pipeline: `number` / `stream` ([core.py](gracer/runner/core.py)), `annotate` / `number_dataframe` ([tables.py](gracer/runner/tables.py)), pool workers, Phase 2 ([domains.py](gracer/runner/domains.py)), pool sizing and run notices. Its `__init__.py` is deliberately empty, so tests patch the defining submodule. `annotate` does not go through `stream`. Details: [gracer/runner/AGENTS.md](gracer/runner/AGENTS.md).
- [gracer/numbering/](gracer/numbering/): the alignment backends ([hmm.py](gracer/numbering/hmm.py), the default; [profile_nw.py](gracer/numbering/profile_nw.py), opt-in `nw`), the numba-free [profiles.py](gracer/numbering/profiles.py), germline-guided V layout, and the numbering schemes as data. Details: [gracer/numbering/AGENTS.md](gracer/numbering/AGENTS.md).
- [gracer/output/](gracer/output/): AIRR output: region boundaries, row and column building, the one parallel writer, the public `airr_*_output` / `to_dataframe` wrappers. Details: [gracer/output/AGENTS.md](gracer/output/AGENTS.md).
- [gracer/annotation/germline.py](gracer/annotation/germline.py): V/J/D/C germline calling. Germline data is loaded lazily via `_ensure_loaded()`; germline scoring is vectorised over a numpy matrix and batched across all domains in a batch (`_batch_germline_assignment`).
- [gracer/nucleotide.py](gracer/nucleotide.py): `nucleotide=True` on `hmmer`/`nw`: six-frame translation, the J-tail trim, the frame choice (`frame_chooser`, best ungapped score, one frame per read) and `attach_frames`, which makes each result one of a read after Phase 2. Frames are chosen in the parent, per slice or batch, and shipped to the workers with each read (`FrameMeta`), so `hmmer` workers stay numba-free; the module itself is numba-free. The writer derives `sequence`, `rev_comp`, `v_sequence_start` and `j_sequence_end` from `SequenceResult.frame`. Thresholds and their evidence: [docs/nucleotide-input.md](docs/nucleotide-input.md).
- [gracer/annotation/igblast.py](gracer/annotation/igblast.py): routes `igblastp`/`igblastn` backends to NCBI IgBLAST binaries and normalises their output into `SequenceResult`s, skipping Phase 2.
- [gracer/germline_db/](gracer/germline_db/): the `gracer db build` pipeline (fetch, translate + IMGT-gap, build HMMs with pyhmmer, optional IgBLAST databases, lockfiles). Orchestration lives in `builder/`, not `build/`, which `.gitignore` excludes. Details: [gracer/germline_db/AGENTS.md](gracer/germline_db/AGENTS.md).
- [gracer/structure/](gracer/structure/): `renumber` ([core.py](gracer/structure/core.py)) numbers a PDB/mmCIF structure's protein chains in one `number()` call and rewrites residue ids via Bio.PDB (Biopython is already a runtime dep). Relies on a domain's non-gap residues being exactly `sequence[start:end+1]`; the sequence is the deposited one, with the residues the file lists as missing (mmCIF `_pdbx_poly_seq_scheme`, PDB `REMARK 465`) numbered in place and then dropped, since a CDR's numbering depends on its length ([deposited.py](gracer/structure/deposited.py) builds that sequence); a break they do not cover is placed from the file's full sequence (SEQRES / `_pdbx_poly_seq_scheme`), else filled with an estimated count of X and warned about ([Missing density](docs/cli-reference.md#gracer-renumber-renumber-a-structure)). Out-of-domain residues count down to 0 before the first domain and up from past the scheme's last position after one; a chain's k-th domain is offset by `DOMAIN_OFFSET` (1000). PDBIO writes atoms only, so `_read` ([files.py](gracer/structure/files.py), all file reading and writing) keeps a PDB's other lines and `save` writes them back, rewriting the residues they name through `_renamed` (old id → new id for every residue of a renumbered chain, missing ones included) and keeping atom serials so CONECT holds (PDB only; mmCIF output keeps coordinates and cell). Fixtures are unmodified RCSB entries in `tests/test_structures/`.
- [gracer/models.py](gracer/models.py): `DomainResult`, `SequenceResult`, `GracerResults`. `SequenceResult` has convenience properties that transparently delegate to `domains[0]` and warn if multiple domains are present.
- [gracer/cli/](gracer/cli/): typer-based CLI, and nothing but a layer over the Python API: it parses and validates arguments, then calls `runner.tables.annotate` / `structure.renumber` / `germline_db.builder.pipeline`. Nothing under `gracer/` outside this directory may import from it, except [gracer/\_\_main\_\_.py](gracer/__main__.py), the `python -m gracer` entry point.
- [gracer/loci.py](gracer/loci.py), [gracer/paths.py](gracer/paths.py), [gracer/\_version.py](gracer/_version.py): leaf modules (no gracer imports) holding the locus↔chain mapping, the package data paths and gracer's version (`gracer_version()`, which falls back to pyproject.toml when no distribution is installed; use it, not `importlib.metadata.version`), so every layer shares one declaration.
- [gracer/\_ncbi.py](gracer/_ncbi.py): leaf module every BLAST+/IgBLAST subprocess goes through (`find_tool`, `run`): a private empty cwd, a curated environment, absolute binary and `Path` arguments, so a config or `internal_data` planted in the user's cwd is never read. Pass file arguments as `Path`, not `str`. Likewise numba is imported only through [gracer/numbering/\_numba.py](gracer/numbering/_numba.py), which refuses a `.numba_config.yaml` in the cwd.

Top-level [gracer/\_\_init\_\_.py](gracer/__init__.py) exports everything via a lazy `__getattr__` so that `import gracer` doesn't pay for pyhmmer / numba / germline JSON load until a public function is actually touched. When adding a new public API entry, register it in `__all__`, in `_LAZY_MODULES` and in the `TYPE_CHECKING` import block (which gives mypy its type); `tests/test_public_api.py` checks the three agree.

## Benchmarking

**A performance suite already exists in [benchmarks/performance/](benchmarks/performance/). Use it before writing anything custom.** The full procedure (pre-flight, A/B across revisions, output-identity checks, reporting) is the `/benchmark` skill in [.claude/skills/benchmark/SKILL.md](.claude/skills/benchmark/SKILL.md). Run the suite through the unified entry point from the repo root:

```bash
python -m benchmarks.performance speed --counts 1000 5000 50000   # wall time, per tool
python -m benchmarks.performance memory --counts 1000 50000       # peak memory, per tool
python -m benchmarks.performance germline                         # V/J call accuracy
python -m benchmarks.performance regions                          # CDR/FWR agreement
python -m benchmarks.performance profile --count 500              # cProfile the pipeline
```

Each tool runs in an isolated subprocess so HMM databases, numba JIT caches and worker pools don't leak between them; results land in `benchmarks/performance/results/` and the plotters run automatically. Comparison tools (antpack, immunum, anarci, anarcii, polars, matplotlib) are **not** in the repo `.venv`. Their pinned versions are in [benchmarks/requirements.txt](benchmarks/requirements.txt); create the env with `conda env create -f benchmarks/environment.yml` (it adds ANARCI from bioconda and PyTorch from conda-forge, since pip's PyTorch aborts on a second OpenMP runtime) and invoke the suite with that env's interpreter.

A throwaway script is justified only for something the suite genuinely cannot express (isolating one function, A/B-ing two git revisions). When that happens, prefer extending the suite. Two properties are easy to get wrong by hand and are already handled there:

- **Memory must be sampled over the whole process tree, from outside it, as physical footprint** (`utils.peak_memory_mb`). gracer does its work in a spawned Pool, so parent-only sampling reported it at 2–5 MB against a real ~2 GB. An in-process sampler thread starves while a tool holds the GIL (AntPack's peak was read from ~4 samples per run), and RSS drops compressed and swapped pages, so on a 16 GB laptop AntPack's 19 GB peak at 2M read as 4.4 GB.
- **Wall-clock timings on a dev machine drift ~30% with thermal state.** Only same-session, alternating A/B pairs mean anything; the suite's repeat/median handling covers the single-revision case.

## Non-obvious gotchas

- **`nw` finds further domains by re-alignment, not in one pass.** The default backend is `hmmer`; `nw` is opt-in via `backend="nw"` for speed. Its DP returns one best domain; `_process_sequence` then re-aligns each unaligned stretch of ≥70 residues, so scFvs and tandems come back whole. The threshold argument (`score_threshold`) has a backend-specific default: 80 for `hmmer` (bit-score); on `nw` (log2-odds) it grows with the query's length, 98 at 110 residues. The scales sit 15–24 bits apart, so a single default would filter unevenly. See [docs/score_threshold_calibration.md](docs/score_threshold_calibration.md).
- **`species` restricts the HMM/NW profile scan itself, not just germline assignment.** Profiles/HMMs for excluded species are not loaded. A species or chain type the database does not know raises `ValueError` before any input is read (`runner/domains.py::_canonical_species` / `_as_chain_set`, matched case-insensitively, loci accepted); a valid but empty species×chain intersection warns and numbers nothing rather than falling back to every profile.
- **VNAR species are locked to IMGT.** Under Chothia/Kabat/Martin/AHo, or a non-IMGT `cdr_definition`, `domains.py` skips hits classified against `loci.VNAR_SPECIES_LABELS` (nurse shark and wobbegong, the two V-QUEST taxa with VNAR germlines; the other cartilaginous fish in `loci.CHONDRICHTHYES_LABELS` carry conventional V genes and number under every scheme) (counted in `unnumbered_domains`, with a run notice) rather than failing the run, because those schemes assume a canonical CDR2 that VNAR lacks (`scheme_supports_species`).
- **Pool width is sized from the input**, one worker per 1,250 (`hmmer`) or 2,500 (`nw`) sequences up to `ncpu`, with a growing pool for inputs of unknown length; see [gracer/runner/AGENTS.md](gracer/runner/AGENTS.md#pool-sizing).

- **Stale package snapshots shadow local edits, and stale *metadata* shadows the version.** If `pip install .` was run in the past, `site-packages/gracer/` may shadow the working tree when scripts are invoked from other directories; sanity-check with `python -c "import gracer; print(gracer.__file__)"` or run with `PYTHONPATH=.`. Separately, an editable install pins its `dist-info` at the version current when it was created: the code stays live but `importlib.metadata.version("gracer")` goes stale, so `gracer --version`, `gracer db info`, and the `gracer_version` stamped into `build_info.yml` and exported `gracer-build.lock.yml` lockfiles all report the old number. Re-run `uv pip install -e .` (or `uv sync`) after a version bump and check `gracer --version` matches `pyproject.toml`.
- **Bumping a germline pin changes every database built without a version.** `_PINNED_GENEDB_VERSION` / `_PINNED_VQUEST_VERSION` in [builder/config.py](gracer/germline_db/builder/config.py) are what presets, `--species` requests and unversioned config entries resolve to, not just presets ([Pinning versions](docs/build-config.md#pinning-versions)). A bump therefore changes preset hashes and users' own configs alike; say so in the release notes, and update `tests/test_build_config.yml` to the same release (a test checks they agree). A new pin also needs its archive commit in [sources/_pinned.py](gracer/germline_db/sources/_pinned.py) (`test_every_pin_has_a_commit` checks).
- **Formatting is ruff's, enforced in CI** (`ruff format --check`, `ruff check`, `mypy gracer` in the `lint` job). ruff is pinned exactly in the `dev` extra because its style shifts between releases; the VS Code ruff extension picks up the venv's ruff, so format-on-save leaves files unchanged. The one-off reformat commit is listed in `.git-blame-ignore-revs` (`git config blame.ignoreRevsFile .git-blame-ignore-revs` to use it locally; GitHub applies it automatically).
- **`mypy` is `strict`** and configured to `ignore_missing_imports` for Bio / pyarrow / yaml / requests only. Don't add per-file `# type: ignore` without checking whether the type could be spelled properly.

## Guidance for proposing changes here

- **Don't propose `igblastp`/`igblastn` as an accuracy rescue, fallback, or hybrid for the HMM / profile_nw path.** igblast doesn't produce IMGT-style numbering (gracer's core deliverable) and is slow; its role is limited to "backend the user explicitly selects for AIRR output." For long-CDR3 quality or accuracy trade-offs, the option set is HMM rescue heuristics, HMM construction tuning, or length-stratified HMMs: igblast is not on that list.
- **Justify refactors with concrete present-day wins only.** gracer is a small, niche tool with a fixed backend set (HMM, NW, igblast; no new engines planned). Arguments like "easier to add a fourth backend" or "cleaner extension point later" don't apply; the user has vetoed refactors sold on that basis. Weight only real LOC reduction, duplication that bites today, or a live bug surface. If a refactor's main case is future-extensibility, flag that upfront so it can be rejected early. Count new scaffolding before quoting an LOC delta.
