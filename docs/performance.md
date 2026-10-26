# Performance

## Backends

GRACER ships two alignment backends selectable via `backend=` (Python API) or `--backend` (CLI):

| Backend | Speed (100k OAS heavy) | Multi-domain | Notes |
| --- | --- | --- | --- |
| `hmmer` (default) | ~26,100 seq/s (32× ANARCI) | Yes | pyhmmer Viterbi HMM scan |
| `nw` | ~35,300 seq/s (43× ANARCI, 1.4× `hmmer`) | Yes | JIT-compiled via numba |

```bash
# CLI (opt into nw for speed)
gracer sequences.fasta --backend nw

# Python
results = number(sequences, backend="nw")
for result in stream(sequences, backend="nw"):
    ...
```

Both backends return every domain of a multi-domain construct (scFv, bispecifics, tandem VH). The `nw` backend extracts a PSSM and position-specific gap penalties directly from the same HMM objects used by the `hmmer` backend, then runs a semi-global profile NW alignment using a numba JIT-compiled inner loop. On 100K OAS heavy-chain sequences `nw` numbers in 2.83 s against 3.83 s for `hmmer` (see below), with both backends sharing the same post-alignment numbering and germline-assignment phases.

**When to opt into `nw`:** when you want the extra speed. `nw` reports no e-values (it has no null model), so its `evalue` column is empty.

---

## Speed vs other tools

`python -m benchmarks.performance speed` (and `germline`, `regions`), 100,000
unique OAS heavy-chain sequences (ERR220445), `restrict={"H"}`,
`species=["Homo sapiens"]`, IMGT, `ncpu=10`, Apple M1 Pro (10 cores, 16 GB),
medians of three; measured 2026-10-26 at `2ec3063`.

| Tool | Numbering only | + germline | + regions |
| --- | ---: | ---: | ---: |
| immunum (Polars plugin) | **1.49 s** | N/A | **1.42 s** |
| GRACER-NW | *2.83 s* | **3.80 s** | *4.03 s* |
| GRACER-HMMER | 3.83 s | *4.76 s* | 5.12 s |
| AntPack | 9.57 s | 12.63 s | 12.80 s |
| ANARCI | 121.98 s | 146.92 s | N/A |

The suite calls `number()` on an in-memory list: it times pool start-up,
alignment, numbering and returning results, but not reading an input file.

---

## Memory scaling vs other tools

`python -m benchmarks.performance memory`, HIV-donor bulk heavy chains
(`hiv_bulk_heavy`), `ncpu=10`, medians of three. Peak physical footprint
(macOS `phys_footprint`) summed over the whole process tree, sampled from a
separate process; see `benchmarks/performance/results/memory_all.csv`. MB:

| N | GRACER-NW | GRACER-HMMER | AntPack | immunum | immunum, streaming |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1,000 | 5 | 9 | 3 | 2 | 6 |
| 5,000 | 185 | 166 | 15 | 19 | 81 |
| 10,000 | 363 | 358 | 30 | 64 | 153 |
| 50,000 | 898 | 492 | 342 | 425 | 731 |
| 100,000 | 906 | 501 | 903 | 803 | 1,080 |
| 250,000 | 912 | 501 | 2,289 | 1,804 | 1,622 |
| 500,000 | 905 | 512 | 4,669 | 3,462 | 1,867 |
| 1,000,000 | 904 | 528 | 9,351 | 6,126 | 2,283 |
| 2,000,000 | 906 | 528 | 18,931 | 11,390 | 2,529 |

**GRACER's footprint is flat in input size; the others' is not.** `stream()`
holds one batch at a time, so its cost is the pool: each worker costs ~41 MB
on `hmmer` and ~89 MB on `nw` (numba), from a fit of peak against `ncpu` 2–10
at 50k (r² ≥ 0.99). One worker is spawned per 1,250 (`hmmer`) or 2,500 (`nw`)
sequences, so the curve rises to 10k–25k and is flat from there. AntPack and
immunum hold the whole input and grow with it, crossing both GRACER backends
between 100k and 250k; immunum on Polars' streaming engine grows more slowly
but stays above GRACER from 100k. Below ~50k GRACER is the heaviest of the
modern tools.

`annotate()`, which also builds and writes AIRR rows, sits 2–61 MB above
`stream()`: flat on `nw` (937–951 MB from 50k) and rising slowly on `hmmer`
(496 MB at 50k, 589 MB at 2M).

### ANARCI's fork cost, on HIV-donor bulk heavy (September 2026)

ANARCI was re-measured on `hiv_bulk_heavy` so the paper's Figure 2 could show
it without splicing two datasets. Only the 10-core series is published there,
since every other tool in that figure runs at `ncpu=10`; the 1-core run is kept
here because it is what isolates the fork cost.

| N | anarci 10cpu | anarci 1cpu | 10cpu / 1cpu |
| ---: | ---: | ---: | ---: |
| 1,000 | 1,158 | 20 | 58× |
| 5,000 | 1,235 | 25 | 49× |
| 10,000 | 1,549 | 69 | 22× |
| 50,000 | 2,694 | 750 | 3.6× |
| 100,000 | 4,070 | 2,684 | 1.5× |

Peak RSS in MB, whole process tree, single runs. Nearly all of ANARCI's
small-input footprint is the fork: ten workers each take a copy of the HMM
database before a sequence is read, so at 1,000 sequences it holds 1,158 MB
where one worker holds 20 MB. The ratio collapses as N grows and real per-input
work starts to dominate. Note that on macOS this summation counts fork-shared
pages once per process, so the 10-core column is an upper bound; gracer spawns
rather than forks, so its own figures are not inflated this way.

The 1-core column is also ~10× slower (1,472 s against 179 s at 100,000), so it
is not a practical way to run ANARCI; it is a measurement device.

---

## Post-processing optimisations

| Area | Change |
| --- | --- |
| Hit name decoding | Decoded once per hit rather than repeated per alignment position |
| Sequence reconstruction | `list.append` + `"".join` instead of string concatenation, which eliminates O(n²) allocation |
| Germline scoring | Vectorised with numpy, up to 200× faster than the previous per-gene Python loop |
| Result concatenation | `itertools.chain.from_iterable` instead of `sum(generator, [])`, O(n) |
| AIRR TSV writes | 1 MB write buffer; single `write()` call per row removes per-row flush overhead |
