# How AirrNARCI Works

## Pipeline Overview

Every call to `run_airrnarci` or `stream_airrnarci` executes the same two-phase pipeline:

```
Input sequences
      │
      ▼
┌─────────────────────────────────────────────────────────┐
│  Phase 1: Alignment scan (backend-selectable)           │
│                                                         │
│  backend="hmmer" (default)   backend="profile_nw"       │
│  ─────────────────────────   ──────────────────────     │
│  – digitise sequences        – build PSSM from HMM      │
│  – pyhmmer Viterbi scan      – semi-global profile NW   │
│  – parse hits → state vecs   – traceback → state vecs   │
└─────────────────────────────────────────────────────────┘
              │ state vectors + hit metadata
              ▼
┌─────────────────────────────────────┐
│  Phase 2: Numbering                 │
│  – apply scheme (IMGT, Kabat, …)    │
│  – optionally assign V/J germlines  │
└─────────────┬───────────────────────┘
              │
              ▼
      SequenceResult objects
```

The backend is selected by passing `backend="hmmer"` (default) or `backend="profile_nw"`. Both produce identically shaped state vectors consumed by the unchanged Phase 2.

---

## Phase 1: Alignment Scan

### The HMM database

AirrNARCI uses a compiled HMMER3 database of profile HMMs, one per
(species × chain type) combination — for example `homo_sapiens_H`,
`mus_musculus_K`, `homo_sapiens_A`, and so on. The database is built
locally on first use by running `airrnarci --build`, which fetches IMGT
germline sequences and compiles the HMM profiles. Each HMM encodes the
statistical signature of a VDJ or VJ domain under the IMGT reference
numbering framework (128 match states for heavy chain, 127 for light).

### Backend: `hmmer` (default)

The HMM scan is performed by [pyhmmer](https://pyhmmer.readthedocs.io),
a zero-dependency Python binding to the HMMER3 C library. No external
binaries are required. pyhmmer runs `hmmscan` in-process, using native
C threads for parallelism. The number of threads is controlled by the
`ncpu` argument and passed directly to `pyhmmer.hmmer.hmmscan(cpus=ncpu)`.

### How restricting chain type speeds things up

When you pass `restrict={"H"}`, the HMM database is filtered **before** the
scan:

```python
filtered = [h for h in hmms if h.name.split("_")[-1] in restrict]
hmms = filtered  # only H-chain HMMs remain
```

pyhmmer then scores each query sequence against only the H-chain HMMs
instead of the full database. Because `hmmscan` complexity scales linearly
with the number of HMMs, scanning against 1 chain type instead of 7
(H, K, L, A, B, G, D) is roughly 7× faster for the HMM step. If you know
your input is heavy-chain only, this is the single most impactful
performance flag.

### How restricting species speeds things up (germline mode)

`species` is only applied when `assign_germline=True`. It operates as a
post-scan filter: after pyhmmer returns hits, only hits matching the specified
species prefixes are accepted. If no qualifying hit clears the bitscore
threshold, the filter is lifted and all species are considered (with a printed
warning). This prevents false negatives on unusual sequences while still
keeping the germline assignment focused on the expected species. The speed
benefit comes from the germline assignment step itself, which searches a
smaller set of germline sequences when species are restricted.

### Deduplication

Before passing sequences to pyhmmer, `run_airrnarci` deduplicates globally
across the entire input. Identical sequences are scanned only once; results
are mapped back to every occurrence in the original input order. This can
give substantial speedups when datasets contain repeated sequences (e.g.
clonally expanded antibodies). `stream_airrnarci` deduplicates within each
batch only — a trade-off in favour of bounded memory (see below).

### Long CDR3 rescue (`check_for_j`)

When CDR3 length exceeds ~30 residues the V-region HMM alignment sometimes
terminates before reaching the J element, leaving the CDR3 unnumberable.
`check_for_j` detects this condition (no J state reached, residues remaining
after CDR3 start) and re-scans the C-terminal portion of the sequence alone
against the full HMM database. The best-scoring J-element alignment is
stitched onto the existing V-region alignment to produce a complete numbering.

This rescue pass always uses pyhmmer regardless of the active backend.

### Backend: `profile_nw`

The profile NW backend replaces the pyhmmer Viterbi scan with a
semi-global profile Needleman-Wunsch alignment. It is selected by passing
`backend="profile_nw"` and is approximately **3× faster per CPU core** for
the scan phase (and ~1.8× faster end-to-end because Phase 2 is unchanged).

#### How it works

The same HMM objects built by `airrnarci --build` expose `match_emissions`
(an M×20 probability matrix) and `transition_probabilities` (an M×7 matrix)
through pyhmmer's Python API. The profile NW backend derives:

1. **PSSM** — log2 odds scores per profile position and amino acid:

   ```text
   pssm[j, aa] = log2(match_emissions[j, aa] / background[aa])
   ```

2. **Position-specific gap costs** — open and extend costs for insertions and
   deletions at each profile position, derived from the HMM transition
   probabilities. Forbidden transitions (zero probability in the HMM) get a
   very large cost (~60 bits) that makes them effectively impossible:

   ```text
   ins_open[j] = -log2(P(M→I at j))
   ins_ext[j]  = -log2(P(I→I at j))
   del_open[j] = -log2(P(M→D at j))
   del_ext[j]  = -log2(P(D→D at j))
   ```

A **semi-global** DP then scores each query sequence against each profile:
free sequence-terminal gaps (the sequence can start and end anywhere in the
profile) with costs applied for internal gaps. Chain type is identified by
selecting the profile with the highest NW score.

#### Alignment engine

The forward DP inner loop is compiled to LLVM machine code via
`@numba.njit(cache=True)`. Compiled code is cached to disk after the first run,
so subsequent invocations skip compilation. The compiled function releases the
GIL, allowing thread-level parallelism via
`concurrent.futures.ThreadPoolExecutor` for multi-CPU runs.

#### Limitations vs the `hmmer` backend

- **Single domain per sequence.** The NW backend picks the best-scoring
  profile globally and returns one domain. Multi-domain constructs (scFv,
  bispecifics, tandem VH) are not supported; use `backend="hmmer"` for those.
- **Score scale.** The threshold applied to NW scores (`bit_score_threshold`)
  is in log2-odds units rather than HMMER bit-score units. The scales are
  similar and the default of 80 works well for typical antibody sequences,
  but may need adjustment for unusual inputs.
- **CDR3 rescue.** The long-CDR3 rescue pass (`check_for_j`) always calls
  pyhmmer internally, so pyhmmer must remain importable even when
  `profile_nw` is the active backend.

---

## Phase 2: Numbering

The state vector from pyhmmer (a list of `(IMGT_position, sequence_index)`
pairs) is passed to a scheme-specific numbering function. AirrNARCI supports
IMGT, Chothia, Kabat, Martin, Aho, and Wolfguy. The dispatch is a simple
dict lookup keyed on `(scheme, chain_class)`:

```python
_scheme_dispatch = {
    ("imgt",    None ): number_imgt,
    ("chothia", "H"  ): number_chothia_heavy,
    ("chothia", "L"  ): number_chothia_light,
    ...
}
```

IMGT and Aho do not depend on chain class; all others branch on H vs L.

### Germline assignment

When `assign_germline=True`, germline calling is batched across all domains
in a sequence batch at once (`_batch_germline_assignment`), rather than
called per-domain. This amortises the overhead of loading and searching the
germline BLAST-style database.

### Python Pool parallelism

For the numbering step, a `multiprocessing.Pool` is only spawned when:

```
ncpu > 1  AND  unique sequences in batch ≥ _POOL_THRESHOLD_PER_CPU × ncpu
```

With the default `_POOL_THRESHOLD_PER_CPU = 7_500` and `ncpu = 10`, Pool
kicks in only when a single batch contains ≥ 75,000 unique sequences.
Because the default `batch_size = 10,000`, Pool is effectively never used
in practice at default settings. All numbering runs single-threaded in the
main process.

---

## Why AirrNARCI Single ≈ AirrNARCI Parallel

Benchmarks show essentially identical wall-clock times for `ncpu=1` and
`ncpu=10` across all sequence counts tested (1k–100k). There are two
compounding reasons:

**1. The numbering Pool never engages at default batch size.**  
With `batch_size=10,000`, each batch has at most 10,000 unique sequences —
well below the 75,000 threshold required to spawn Pool workers. Every run,
regardless of `ncpu`, executes single-threaded Python numbering.

**2. pyhmmer's C-thread scan is already fast at ncpu=1.**  
pyhmmer's `hmmscan` uses SIMD-vectorised C code (SSE2/AVX2) internally.
At `ncpu=1` it processes sequences sequentially but each alignment is
already highly optimised at the instruction level. The overhead of spawning
10 C threads for a batch of 10,000 short antibody sequences (~120 residues
each) does not recover the thread management cost, so wall time stays flat.

The practical upshot: for datasets up to ~500k sequences, `ncpu=1` and
`ncpu=10` perform identically. Parallel speedup from the Pool would only
materialise if `batch_size` is raised above `_POOL_THRESHOLD_PER_CPU × ncpu`
(e.g. `batch_size=100_000` with `ncpu=10`), at the cost of higher peak
memory per batch.

---

## Streaming: `stream_airrnarci`

`stream_airrnarci` is a generator that wraps the same pipeline but **yields
one `SequenceResult` at a time** as each batch completes, rather than
collecting all results before returning.

```python
for result in stream_airrnarci(sequences, scheme="imgt", ncpu=4):
    process(result)   # batch memory is released here
```

### Memory profile

| API | Peak memory |
|---|---|
| `run_airrnarci` | O(total input) — all results held in memory |
| `stream_airrnarci` | O(batch_size) — one batch in memory at a time |

At 100k sequences with default `batch_size=10,000`, `run_airrnarci` holds
all 100k results simultaneously, while `stream_airrnarci` holds at most
10,000 at any moment. If the caller discards results as they arrive (e.g.
writing to a file), peak RSS stays flat regardless of input size.

### Trade-offs vs `run_airrnarci`

| | `run_airrnarci` | `stream_airrnarci` |
|---|---|---|
| Input type | `list[str]` | Any `Iterable[str]` (list, generator, file) |
| Deduplication | Global across all input | Per-batch only |
| Peak memory | O(N) | O(batch_size) |
| Return type | `list[SequenceResult]` | `Iterator[SequenceResult]` |

The per-batch deduplication trade-off means that if the same sequence
appears in two different batches it is scanned twice. For typical repertoire
data (high diversity, clonal expansion within a batch) this has negligible
impact. For highly redundant datasets, `run_airrnarci` with global
deduplication will be faster.

### When to use `stream_airrnarci`

`stream_airrnarci` only saves memory if results are **discarded as they
arrive** — i.e. never fully accumulated. Collecting all results into a list
or DataFrame negates the benefit entirely, because the final collection is
O(N) regardless.

Use `stream_airrnarci` only when writing results incrementally to an external
sink without accumulating them in memory:

- Writing to a file (TSV, CSV, database) row-by-row as each result arrives.
- Filtering or aggregating results on the fly and discarding originals.

In all other cases — including building a DataFrame, passing results to
`results_to_dataframe`, or any operation that requires all results at once —
use `run_airrnarci` instead. It has global deduplication and a simpler
`list` return type.
