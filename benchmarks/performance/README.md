# Performance benchmarks

Wall time, peak memory and profiles for GRACER and the tools it is compared
against (ANARCI, ANARCII, AntPack, immunum). Setup and shared conventions are
in the [benchmarks README](../README.md).

Everything runs through one entry point, from the repository root:

```bash
python -m benchmarks.performance speed    --counts 1000 5000 50000
python -m benchmarks.performance germline
python -m benchmarks.performance regions
python -m benchmarks.performance memory   --counts 1000 50000 --repeats 3
python -m benchmarks.performance profile  --count 500
python -m benchmarks.performance profile-workers --inputs oas_heavy:20000
```

Each command runs every tool in its own fresh interpreter, then redraws the
plot from everything recorded so far. Results land in [results/](results/).

## Commands

| Command | Measures | Tools | Output |
| --- | --- | --- | --- |
| `speed` | Numbering wall time | gracer (hmmer, nw), ANARCI, AntPack, immunum; ANARCII with `--anarcii` | `speed_<tool>_<dataset>.json`, `speed_<dataset>.png` |
| `germline` | Numbering + V/J assignment wall time | gracer (hmmer, nw, igblastp if on PATH), ANARCI, AntPack | `germline_<tool>_<dataset>.json`, `germline_<dataset>.png` |
| `regions` | Raw sequence → CDR/FWR strings | gracer, AntPack, immunum (numbering and regions; `segment()` alone as `immunum_segment`); ANARCII with `--anarcii` (ANARCI has no region API) | `regions_<dataset>.json`, `regions_<dataset>.png` |
| `memory` | Peak memory (physical footprint) over the whole process tree | gracer (hmmer, nw), ANARCI, AntPack, immunum, plus ANARCI at `ncpu=1` and immunum on Polars' streaming engine (`immunum_polars_streaming`); ANARCII with `--tools anarcii` | `memory_all.csv`, `memory_<dataset>.png` |
| `profile` | cProfile of `number()`, or `run_hmmer` across an ncpu sweep | gracer | stdout |
| `profile-workers` | Per-stage time inside the pool workers and the parent, worker busy %, straggler and format tails, GC pauses | gracer | stdout, `--out` JSON |

`speed`, `germline` and `regions` share `--dataset`, `--counts`, `--repeats`,
`--ncpu` (default 10) and `--outdir`. `speed` and `germline` also take
`--exclude-tools`. An excluded tool's earlier results are kept and still
plotted.

`memory`, `profile` and `profile-workers` pass every argument through to
[memory.py](memory.py), [profile_pipeline.py](profile_pipeline.py) and
[profile_workers.py](profile_workers.py); run
`python -m benchmarks.performance memory -h` for the options.
Memory-specific notes:

- `--tools` picks tools. The `gracer_*_number` and `gracer_*_annotate`
  variants measure `number()` and `annotate()` instead of `stream()`, and
  are opt-in.
- `--repeats N` records the median of N runs. Use 3 for anything you quote:
  gracer's peak depends on how many pool workers happen to be active, and a
  busy machine reads low.
- `peak_mb` is the absolute peak physical footprint (macOS `phys_footprint`,
  else USS + swap) summed over the process tree, measured by a sampler running
  in its own process: the interpreter, the tool's imports and its warmed-up
  database or model, plus what the run allocates. `baseline_mb` is the
  footprint when sampling began, after the tool was imported and warmed up,
  and `delta_mb` the rise over it. The input sample is written by a child
  process (`utils.memory_inputs`), so the measured process never holds the
  dataset it was drawn from. Footprint counts pages the OS has compressed or
  swapped, which RSS drops, and counts a shared page once rather than once per
  process. The summed RSS delta is kept in `peak_rss_mb`. `metric` says what
  `peak_mb` holds: `footprint_abs` the absolute peak; in older rows,
  `footprint` the delta alone and `rss` the RSS delta.

For gracer variants outside the defaults, call the tool script directly.
Its results are merged into the same JSON and plotted next to the rest:

```bash
python benchmarks/performance/tools/bench_gracer.py --apis number stream annotate
python benchmarks/performance/tools/bench_gracer.py --schemes imgt chothia
python benchmarks/performance/plot.py --kind speed    # redraw without re-running
```

## Reproducing the paper

| Paper | Command |
| --- | --- |
| Supplementary Table S5, numbering column | `python -m benchmarks.performance speed --counts 100000` |
| Supplementary Table S5, germline / region columns | `germline --counts 100000`, `regions --counts 100000` |
| Figure 2, Supplementary Table S6 | `python -m benchmarks.performance memory --datasets hiv_bulk_heavy --tools gracer_hmmer gracer_nw gracer_hmmer_annotate gracer_nw_annotate antpack_batch immunum_polars immunum_polars_streaming --counts 1000 5000 10000 50000 100000 250000 500000 1000000 2000000 --repeats 3` |
| Supplementary Table S6, ANARCI column | the same with `--tools anarci --counts 1000 5000 10000 50000 100000 250000 --repeats 3` |
| Supplementary Table S6, ANARCII column | the same with `--tools anarcii --counts 1000 5000 10000 50000 100000 --repeats 1` |
| Supplementary Section S10 (per-worker cost) | `python -m benchmarks.performance.tools.bench_worker_footprint --backend hmmer` (and `--backend nw`) |

## Layout

- [\_\_main\_\_.py](__main__.py): the entry point above.
- [memory.py](memory.py): memory coordinator. Runs `tools/bench_*_memory.py`
  per tool and point, then merges into `memory_all.csv`.
- [plot.py](plot.py): box plots for speed, germline and regions. It is also
  the one place tool colours and labels are defined; `memory.py` uses them
  too.
- [profile_pipeline.py](profile_pipeline.py): cProfile. Keep `--ncpu 1` (the
  default), because cProfile cannot see inside pool workers.
- [profile_workers.py](profile_workers.py): wall-clock timers wrapped around
  the pipeline's functions at import time. Spawned workers re-import the
  script, so the timers run inside every worker too. Use it with a pool;
  timers are inclusive and cost ~1 µs per call.
- [tools/](tools/): one script per tool and measurement.
  `bench_<tool>.py` is speed (`--germline` adds germline assignment for
  anarci and antpack; gracer's is `bench_gracer_germline.py`),
  `bench_<tool>_memory.py` memory, and `bench_regions.py` covers every tool's
  region extraction. `bench_worker_footprint.py` breaks one worker's RSS down
  by what it loads. `output_identity.py` is not a timing tool: it hashes
  `number()` and `annotate()` output per dataset × backend × scheme × filter,
  for proving a change output-neutral. Run it on both revisions (each from its
  own editable install, e.g. a `git worktree`) and diff the two JSON files.

Before adding a new script, check whether a new option on an existing
`tools/bench_*.py` would do. Throwaway scripts are for questions the suite
can't express (isolating one function, A/B-ing two git revisions); delete
them once the decision has landed.
