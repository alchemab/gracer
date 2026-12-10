# Performance

## Backends

| Backend | Speed (100k heavy chains, 10 cores) | Notes |
| --- | --- | --- |
| `hmmer` (default) | ~27,200 seq/s | HMMER3 via pyhmmer; reports e-values |
| `nw` | ~43,500 seq/s | Profile Needleman–Wunsch built from the same HMMs, compiled with numba; no e-values (`evalue` is empty) |
| `igblastp` / `igblastn` | ~1,000 seq/s with germline calls | NCBI IgBLAST; no per-position numbering ([igblast.md](igblast.md)) |
| `hmmer` / `nw` with `--nucleotide` | ~7,000-10,500 reads/s (20k full-length 10x reads; `igblastn` ~450 reads/s on the same) | Six-frame translation, best frame numbered ([nucleotide-input.md](nucleotide-input.md#speed)) |

Both HMM backends number every domain of a multi-domain construct and share the numbering, germline and output steps. Use `nw` when you want the extra speed; its first run compiles the alignment kernel, which is cached on disk afterwards.

## Getting the most speed

- **Restrict chains and species** when you know them: `--restrict-locus IGH --restrict-species "Homo sapiens"` (`restrict=["IGH"]`, `species=["Homo sapiens"]`). Only those HMMs are loaded and scanned, and only that species' germlines compete for calls. It is the single most effective option.
- **Use `nw`** for ~1.4–1.6× over `hmmer`.
- **Use every core** (the default, `--ncpu 0`). "Every core" is what the process may run on: its CPU affinity, capped by a container's or cgroup's CPU quota (`docker --cpus`, a Kubernetes limit, a Slurm job), not the host's core count. The worker pool is sized to the input, one worker per 1,250 sequences (`hmmer`) or 2,500 (`nw`), so small inputs run in a single process, where a pool would cost more than it saves.
- **Prefer `number()` for repetitive input**: it aligns each distinct sequence once across the whole input, where `stream()` and `annotate()` deduplicate per batch.
- **Germline calls and regions are cheap**: about 0.8 s per 100,000 sequences for V/J calls and 0.2–0.3 s for regions (table below). D calls (`-d`) cost more.

## Memory

`stream()` and `annotate()` hold one batch at a time, so their memory does not grow with the input: ~0.6 GB (`hmmer`) or just under 1 GB (`nw`) at 10 cores from 50,000 to 2 million sequences, and they can number files larger than RAM. Most of it is the worker pool, ~41 MB per `hmmer` worker and ~89 MB per `nw` worker, so `--ncpu` caps it. `number()` keeps every result in memory; use `stream()` or `annotate()` for large inputs.

## Benchmarks

Measured with the suite in `benchmarks/performance/` on an Apple M1 Pro (10 cores, 16 GB), `ncpu=10`, medians of three; speed and memory 2026-11-25, immunum's streaming column 2026-12-09.

**Speed**, 100,000 unique OAS heavy chains (ERR220445), restricted to human heavy chains, IMGT. The suite numbers an in-memory list, so file reading is not included:

| Tool | Numbering only | + germline | + regions |
| --- | ---: | ---: | ---: |
| immunum (Polars plugin) | **1.77 s** | N/A | **2.95 s** |
| GRACER-NW | *2.30 s* | **3.08 s** | *3.30 s* |
| GRACER-HMMER | 3.68 s | *4.46 s* | 4.73 s |
| AntPack | 9.56 s | 12.53 s | 12.79 s |
| GRACER-IgBLAST | N/A | 99.57 s | 99.97 s |
| ANARCI | 118.76 s | 143.19 s | N/A |

immunum has no call that returns numbering and regions together, so its region time is `number()` and `segment()` in one Polars expression; `segment()` alone, which returns only regions, takes 1.29 s. GRACER-IgBLAST was timed against a human IG database: IgBLAST slows as its germline database grows, while the HMM backends, restricted to human heavy chains, load only the human IGH HMM.

**Peak memory**, HIV-donor bulk heavy chains, physical footprint of the whole process tree (MB, 2²⁰ bytes). It includes the interpreter, the tool's imports and its loaded models, as a real caller's process would: each tool is first warmed up on 100 sequences, GRACER's in a separate process because a run's main process never loads its models. GRACER numbers with `stream()` from a FASTA file; AntPack and immunum hold the input in memory. immunum also runs through Polars' streaming engine, scanning a CSV and numbering every sequence without keeping the results, as `stream()` does:

| N | GRACER-NW | GRACER-HMMER | AntPack | immunum | immunum, streaming |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1,000 | 121 | 97 | 72 | 102 | 104 |
| 5,000 | 255 | 247 | 87 | 137 | 153 |
| 10,000 | 433 | 441 | 105 | 187 | 192 |
| 50,000 | 975 | 546 | 445 | 737 | 708 |
| 100,000 | 982 | 567 | 1,021 | 1,375 | 1,347 |
| 250,000 | 983 | 582 | 2,372 | 3,289 | 2,011 |
| 500,000 | 980 | 587 | 4,775 | 6,484 | 2,649 |
| 1,000,000 | 988 | 596 | 9,607 | 12,879 | 2,647 |
| 2,000,000 | 988 | 605 | 19,110 | 25,659 | 2,923 |

GRACER's peak is flat from 50,000 sequences, once the pool is full; below that it is the heaviest of these tools, the cost of its worker pool. AntPack and immunum grow with the input and pass both GRACER backends by 100,000 at 10 cores; with more cores the pool is larger, so they pass later. immunum's streaming route levels off from 500,000 sequences, at 2.6–2.9 GB. `annotate()`, which also writes the AIRR file, peaks up to 92 MB above `stream()` (`hmmer`) or 51 MB (`nw`, 1,020–1,039 MB from 50,000).

To reproduce, see [benchmarks/performance/README.md](https://github.com/alchemab/gracer/blob/master/benchmarks/performance/README.md).
