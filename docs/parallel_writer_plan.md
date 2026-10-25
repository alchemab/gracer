# AIRR row building in the pool workers

Status: **implemented** (September 2026). This note keeps the measurements
that motivated the change and the design decisions that are not obvious from
the code. Companion notes:
[performance.md](performance.md#large-input-throughput-september-2026) and
[array_imgt_numbering_plan.md](../ideas/completed/array_imgt_numbering_plan.md) (the remaining
backend-side lever, still parked).

## The problem

`annotate(fasta → tsv)` ran the alignment in a `multiprocessing.Pool` but did
everything after it (building AIRR rows, a pandas DataFrame per 50k-row
chunk, the parquet spill, and the formatted merge) serially on the main
process, with no overlap against the pool.

163,052 OAS heavy sequences, `backend="hmmer"`, `restrict={"H"}`,
`species=["Homo sapiens"]`, 10-core M-series, `ncpu=10`, fresh process:

| stage | where | per seq | total |
| --- | --- | --- | --- |
| `stream()` (pool: scan + number, results unpickled on main) | pool | 58 µs wall | 9.5 s |
| `_build_result_rows` (44 meta fields + ~130 position keys per row) | main | 53.5 µs | 8.7 s |
| layout bookkeeping (13,700 distinct layouts, 417 position columns) | main | 3.7 µs | 0.6 s |
| `pd.DataFrame(chunk)` × 4 chunks | main | 43.4 µs | 7.1 s |
| parquet spill | main | 6.5 µs | 1.1 s |
| merge: read parquet, fill 417 columns, format, `csv.writer` | main | ~41 µs | 6.8 s |
| **`annotate()` end to end** | | **216 µs** | **35.3 s** |

Two stages scale with the column count, so both get worse as a run widens:
`pd.DataFrame` from list-of-dicts and the per-column fill/format in the merge
are ~4× more expensive per row at 163k (417 columns) than at 20k (~300).

**Threads do not help.** A prefetch thread draining `stream_with_ids()` into a
queue while the main thread wrote gave 40.8 s vs 40.7 s: the writer is pure
Python and holds the GIL almost continuously, so the producer never gets
enough scheduler time to dispatch the next batch and the pool idles. Overlap
had to come from making the main thread's per-sequence work small.

## What was built

1. **Workers build rows.** `_hmm_align_and_number_worker` and
   `_nw_shared_worker` take an `emit_rows` argument and return
   `_RowOutput` (rows per unique sequence, numbering layouts first seen in
   that chunk, the meta-column scan, and the NW truncation warning text)
   instead of `SequenceResult`s. `_stream_iter` gained two private arguments
   (`_emit_rows`, `_pool_holder`) so `annotate` can drive it in this mode;
   the public `stream()` contract is untouched, and igblast still takes the
   `SequenceResult` path.
2. **Main keeps bookkeeping and a cheap spill.** `write_row_batches` merges
   the layouts and column sets and spills parts of `chunk_size / 25` rows.
   Since 2026-09-30 it never touches a row: each producer returns its rows
   as one zlib-1 pickled blob, and a part is the blobs it needs plus each
   input's `(sequence_id, unique_index)` and a row range (see `_Segment`).
   The part reader assigns IDs and copies duplicates. Unpickling rows,
   stamping IDs and re-pickling them had cost the parent ~4 s per 100K and
   made it the bottleneck of a restricted nw run (workers ~70% busy).
   Part boundaries still fall on exactly the same rows, because the
   formatter's dtype inference sees one part at a time.
3. **Formatting runs in the pool.** Once `keep_cols` is known the parts are
   formatted by the same pool via `imap` (ordered), and the parent appends
   each result as it arrives.
4. **Rows carry numbering as bytes, and TSV/CSV skip pandas.** In this mode
   a domain's numbering travels as its compact `(pos, ins, aa)` bytes under
   `_NUMBERING_KEY` rather than ~130 position keys. The delimited formatter
   fills position cells straight from those bytes and prints metadata cells
   with `_format_meta_cells`, a plain-Python copy of what
   `convert_dtypes()` + `_format_frame_cells` print. That covers the
   part-dependent cases, such as a part whose identities are all 1.0
   printing "1". It returns None for any mix of types it does not model, and
   the pandas path then runs. Parquet expands the bytes back to keys and
   keeps pandas. The parity rules are pinned in
   `tests/test_output_formatting.py`, and every part of seven 20K–100K runs
   was compared against the pandas path, with no mismatch and no fallback.

## Decisions worth keeping

- **The layout cache is keyed per `annotate()` call.** Workers cache which
  numbering layouts they have already reported so repeats cost nothing, but
  the serial path runs in the *main* process, whose globals outlive the call.
  A process-wide cache made a second `annotate()` in the same process
  withhold layouts its writer had never seen, silently dropping position
  columns. Caught by the edge-case sweep, not by the unit tests;
  `test_repeated_calls_in_one_process_agree` now pins it.
- **`_layout_key` is content-based for both numbering forms.** It used to
  return `None` for the list form (two-char insertion codes), which was fine
  for a single-process walk but would have needed a collision-free
  placeholder once keys crossed process boundaries.
- **Integer columns printed as `2.0` here, and were fixed afterwards.** The
  cause was the parquet → pandas round trip: any 50k chunk containing an
  unannotated row widened the whole column to float64. This change reproduced
  it deliberately (each part was told its parent chunk's null/float column set
  and cast to match) because byte-identical output was what made the change
  verifiable. A follow-up switched the writers to pandas' nullable dtypes via
  `convert_dtypes()`, which fixed the rendering and deleted that machinery;
  the per-chunk float tracking existed only to reproduce the coercion.
- **Formatted text comes back through IPC, not files.** Writing parts to disk
  first put a second full copy of the output there (176 MB of `.txt` at 163k).
- **Parquet parts are re-joined by parent chunk** so row groups stay at
  `chunk_size` rows; formatting them finely for parallelism otherwise left
  33 small row groups and a ~6 % larger file.
- **zlib-1 on the spill.** Measured on a 5000-row part: plain pickle 815 B/row
  at 5.5 µs/row, zlib-1 164 B/row at 11.4 µs/row, pandas→parquet (the spill
  this replaced) 164 B/row at 36.6 µs/row. zlib-1 matches parquet's size at a
  third of the cost, and the spill has to survive until the column set is
  known, so its size is what bounds temp disk for the whole run.

## Result

163k OAS heavy, `ncpu=10`, alternating runs in one session:

| | master | this change |
| --- | --- | --- |
| `annotate(hmmer)` restricted | 33.1 s | 15.9 s |
| `annotate(hmmer)` defaults | 40.7 s | 23.0 s |
| `annotate(nw)` restricted | 34.1 s | 13.4 s |
| `annotate(nw)` defaults | 36.9 s | 16.1 s |
| main-process peak RSS (hmmer, restricted) | 1426 MB | 554 MB |
| whole-tree peak RSS (hmmer, restricted) | 2322 MB | 2653 MB |
| whole-tree peak RSS (nw, restricted) | 2489 MB | 2894 MB |
| peak writer temp disk | 23 MB | 32 MB |

Tree RSS rises because ten workers now build formatting DataFrames. The part
size (`_SUB_CHUNKS_PER_CHUNK`) trades that against wall time, and sweeping it
from `chunk/10` to `chunk/50` moved RSS by ~8 % and time by ~3 %, i.e. near
noise. `stream()` and `number()` are unaffected.

Tree-RSS figures are the median of three interleaved runs, sampled at 50 ms
over the parent plus all descendants and reported as a delta from a
post-warmup baseline. Run-to-run spread is ±250 MB, so treat the increase as
"a few hundred MB", not a precise figure. An earlier, coarser measurement of
this same change (absolute RSS, `ps` per sample) overstated it as ~1 GB.

### How that compares with other tools

Same 163k sequences, same harness (whole tree, delta from baseline):

| tool | work done | peak tree RSS | wall |
| --- | --- | --- | --- |
| antpack `SingleChainAnnotator` | numbering only, in memory | 834 MB | 20.6 s |
| immunum polars plugin | numbering only, into a DataFrame | 1125 MB | 3.1 s |
| gracer `stream(nw)` | numbering only, results discarded | 1797 MB | 5.8 s |
| gracer `stream(hmmer)` | numbering only, results discarded | 1883 MB | 9.1 s |
| gracer `annotate(hmmer)` | + full AIRR TSV (417 columns) written | 2653 MB | 15.4 s |
| gracer `annotate(nw)` | + full AIRR TSV written | 2894 MB | 12.5 s |
| ANARCI (10 cpu, 100k seqs) | numbering only | 4793 MB | 123.7 s |

gracer is not the lightest of these: on numbering alone it uses ~2× antpack
and ~1.6× immunum, both of which work in-process (C++ and Rust respectively)
while gracer spawns ten Python workers that each load pyhmmer profiles, numba
and the germline database; that per-worker baseline, not the writer, is the
dominant term. It remains far below ANARCI, which is the tool gracer replaced.
The `annotate` rows also do strictly more work than any other row in the
table: germline-free numbering *plus* building and writing a ~150 MB
417-column AIRR file.

The figures above came from an ad-hoc harness because the repo's own memory
benchmark was sampling the parent process only for gracer, antpack and
immunum, reporting gracer at 2–5 MB, the parent's bookkeeping, not the Pool
workers doing the work. That has since been fixed (`utils.peak_rss_mb` now
samples the whole tree by default) and the suite re-run, so use
`python -m benchmarks.performance memory` and
`benchmarks/performance/results/memory_all.csv` for current numbers rather
than this table.

With the writer no longer dominant, `annotate` is pool-bound again, which is
what makes the parked backend-side lever worth revisiting.

## Verification

- 140 byte-comparisons against the previous writer: 7 input shapes (single,
  mixed, duplicates in one batch, multi-domain scFv, nothing annotated,
  batch-boundary, empty) × both backends × `ncpu` 1 and 4 × TSV, TSV with
  regions, CSV, Parquet, gzipped TSV.
- 20k OAS heavy and 20k OAS paired, both backends: TSV and CSV byte-identical,
  Parquet tables and schemas equal with matching row-group structure.
- `tests/test_api_wrappers.py::TestAnnotateRowBatchWriter` covers the same
  shapes plus repeated calls in one process, gzip, stdout and FASTA ID
  preservation. Full suite 459 passed, 1 skipped; `mypy gracer` clean.

## Update: column batches, one output path (October 2026)

Workers now build `output.columns.Columns`, one list per metadata column plus
each row's compact numbering bytes, instead of row dicts. Every other writer
(igblast, `airr_*_output`, `to_dataframe`) builds the same batches on the main
process, so the separate SequenceResult writer (pandas chunks, parquet spill,
the frame formatter) is gone and with it the byte-identity contract between
two paths.

- **Fixed column types.** Each part used to be typed by `convert_dtypes()` on
  its own values, which `_format_meta_cells` then had to reproduce: a part
  whose identities were all 1.0 printed "1". Columns now have one type for
  the run (`columns.META_SCHEMA`), so that cell prints "1.0" whatever shares
  its part. On 7,886 OAS sequences under `-d -c -r --fill-fwr1` it changed one
  cell (a lone `d2_aa_identity`); every other TSV/CSV byte and every Parquet
  value is unchanged. Parquet strings are `string` rather than pandas'
  `large_string`, the same physical type.
- **No layout cache in the workers.** Workers send the distinct layout keys of
  their chunk and the parent walks each key once per run. The key already
  carries positions, codes and gap pattern, so the per-call cache, and the
  trap it guarded, are gone.
- **Formatting is vectorised.** Position cells are scattered into one residue
  matrix per part and cut out row by row; metadata goes through `csv.writer`
  as before. The part formatter went from 0.37 s to 0.08 s per 6,000 rows.
- **No pyarrow in numbering workers.** Its import is ~11 MB of footprint per
  worker, so batches are plain lists; Arrow appears only in the Parquet and
  DataFrame serialisers.
- Column-set bookkeeping stays: which insertion codes appear is only known
  from the data.

50k OAS heavy, `ncpu=10`, alternating runs: `annotate(hmmer)` 3.65 → 3.35 s,
`annotate(nw)` 3.11 → 2.76 s; peak memory −2 % on both.
