# Parked: array-based IMGT numbering path ("L4b")

Status: **investigated and sized, not implemented** (September 2026). This
note records the measurements and the design so the work can be picked up
without redoing the analysis. Companion context: the September 2026
throughput pass in [performance.md](../docs/performance.md#large-input-throughput-september-2026)
and the pre-classifier section of [how_it_works.md](../docs/how_it_works.md#chain-class-pre-classification).

## Why it exists

After the 2026-09 pass (rolling-row NW kernel, ungapped pre-classifier,
compact IMGT store, faster AIRR writer) the per-sequence cost inside a pool
worker is roughly:

| backend (restrict H + human, serial) | C scan / kernel | Python |
| --- | --- | --- |
| `hmmer` | ~230 µs pyhmmer pipeline | 40 µs alignment → StateVector, ~12 µs rest of `_parse_hmmer_query`, 61 µs numbering |
| `nw` | 68 µs `_nw_jit` | 31 µs paths → StateVector, 61 µs numbering, ~40 µs `_process_sequence` bookkeeping incl. encode |

The Python share is almost entirely the `StateVector` interface: a
`list[((imgt_pos, kind), seq_index)]` of ~130 tuples per domain that both
backends build and that `smooth_insertions` / `_number_regions` /
`number_imgt` then walk in pure Python before the result is packed into
`_CompactNumbering`. Nothing downstream needs the tuples: Phase 2 for IMGT
could consume three flat arrays and emit the compact `pos/ins/aa` buffers
directly.

## Measurements (10k OAS heavy, serial, same run — `l4b_measure.py` / `l4b_anchor.py`)

What the array path would replace, and a measured lower bound for the
replacement (a numba stub that walks ~130 states with gap fill and wraps a
`_CompactNumbering`, dispatch included):

| piece | today | array path |
| --- | --- | --- |
| hmmer `_hmm_alignment_to_states` (tuple list) | 40.4 µs | ~3 µs (byte-array kernel; prototyped, output identical, 28 → 28 µs when the tuple list was still required — the win only appears once the list goes) |
| nw `_state_vector_from_paths` (tuple list) | 30.7 µs | 0 (the traceback already returns arrays) |
| `smooth_insertions` | 3.9 µs | inside the kernel |
| `_imgt_regions` (smooth + `_number_regions` + CDR1/2/3 renumbering) | 59.3 µs | inside the kernel |
| `number_imgt_compact` (above + `from_regions`) | 61.1 µs | ~3.0 µs (stub) |
| `_build_state_bytes` for germline input (from tuple list) | 13.0 µs | 10.6 µs per-domain numpy; ~1 µs if batched in the kernel |
| rest of `number_sequences_from_alignment` (dicts, `DomainResult`, `SequenceResult`) | 2.4 µs | unchanged |

Worker totals, measured today and projected:

| path | worker today | after | change |
| --- | --- | --- | --- |
| hmmer, restrict H + human | 363 µs | ~267 µs | −26 % |
| hmmer, defaults (2 HMMs after narrowing) | 605 µs | ~510 µs | −16 % |
| nw, restrict H + human | 202 µs | ~113 µs | −44 % |
| nw, defaults (classifier + 2 profiles) | 349 µs | ~260 µs | −26 % |

Projected wall time at 163k OAS heavy, `ncpu=10`, 10-core M-series (scaling
the `pool.map` share by the worker ratio; ~1.5 s of spawn and main-side
assembly unchanged):

| path | today | projected |
| --- | --- | --- |
| `number(hmmer)` restricted | 8.2 s | ~6.5 s |
| `number(hmmer)` defaults | 13.9 s | ~11.9 s |
| `number(nw)` restricted | 5.3 s | ~3.6 s |
| `number(nw)` defaults | 7.6 s | ~6.0 s |
| `annotate(fasta → tsv)`, either backend | 27–28 s | ~25–26 s |

So: ~1.6–2.0 s per `number()` call at 163k, the last large lever inside the
backends. After it the nw worker is ~60 % kernel and hmmer ~70 % pyhmmer,
both at intrinsic cost (pyhmmer `null2` / `bias_filter` knobs were measured
at ≤1 % and change bitscores; not an option).

**Why it was parked.** On the CLI path it is only ~6 %: the AIRR writer runs
serially on the main process at ~102 µs/row, i.e. ~16.6 s of the 27 s run.
If the CLI matters more than the Python API, the bigger next step is moving
row construction (`_build_result_rows`) into the pool workers, not this.

## Design sketch

1. **Array StateVector for IMGT.** Both backends emit `(pos: int16/int32,
   kind: int8 {0=m,1=i,2=d}, si: int32, -1 for deletions)`:
   - hmmer: a numba kernel over the translated reference bytes and the
     posterior-probability bytes (the loop in `_hmm_alignment_to_states`,
     including the N-/C-terminal padding rules and "trailing insertions
     consume a residue but are not emitted").
   - nw: `_traceback` already produces `j_path / si_path / st_path`; pass
     them through untouched.
   The tuple `StateVector` stays for Chothia/Kabat/Martin/AHo and for
   external callers; build it lazily from the arrays only on those paths
   (the same one-comprehension conversion `_state_vector_from_paths` does now).
2. **`number_imgt_arrays(pos, kind, si, seq_bytes) -> (out_pos, out_ins, out_aa, n, start, end)`**,
   one `@numba.njit(cache=True, nogil=True)` kernel reproducing, in order:
   - `smooth_insertions` — the fast-path check (any insertion in a buffered
     region), the six CDR-junction buffer regions and the FW1 rule
     (insertions allowed only when N-terminal deletions ≥ insertions; the
     "extend match states backwards from the first match" rewrite).
   - `_number_regions` — region assignment (`region_arr`), `rels`
     adjustments for state_string `I` positions (all `X` for IMGT so this
     collapses), insertion letter index (A–Z then AA–ZZ, `_MAX_INS_LETTERS
     = 52`, reset in `exclude_deletions` regions 1/3/5, error above 52),
     start/end sequence indices.
   - IMGT CDR renumbering — CDR1 (27–38, max 12), CDR2 (56–65, max 10),
     CDR3 (105–117, max 13) symmetric fill from both ends with insertion
     codes placed around the centre (`get_imgt_cdr`), and the abort when
     CDR3 length > 117 (return empty numbering, keep start/end).
   - `gap_missing` — continuous numbering from 1 with `'-'` gaps, then the
     compact packing (single-byte insertion codes; fall back to the
     two-byte layout when any code has two letters).
   Output feeds `_CompactNumbering(pos, ins, aa)` directly.
3. **Germline input.** `_DomainSpec.state_vector` is only used by
   `_build_state_bytes`; give it the arrays and build the 128-byte match
   string with numpy fancy indexing (or in the kernel).
4. **Runner.** `number_sequences_from_alignment` takes the array form for
   IMGT and calls the kernel; other schemes reify to tuples first. Pool
   workers are unaffected (they already return `SequenceResult` with compact
   numbering).

Estimated size: 300–400 lines of numba plus tests. The kernel must be
byte-for-byte faithful to ANARCI-derived logic, so treat it as
correctness-bearing, not plumbing.

## Verification plan

- Differential run against the current tree on the 122k-sequence set used
  in the 2026-09 pass (OAS heavy 50k / kappa 20k / lambda 20k / paired 20k,
  PLAbDab-nano VHH 1,975, OTS TCR 10k), both backends, default and
  restricted settings; compare compact `pos/ins/aa` bytes, start/end,
  bitscore and `repr(evalue)` per domain. **Any** differing sequence is a
  bug. Run the baseline from a frozen `git worktree` so live edits cannot
  leak into spawned workers (see the memory note on the validation harness).
- Long-CDR3 and multi-char insertion tests (`tests/test_long_cdr3_numbering.py`),
  the ANARCI golden files (`tests/test_anarci_output.py`), and
  `test_extract_regions_compact_matches_list_fallback`.
- Adversarial inputs for the kernel: empty state vector, all-deletion
  vectors, N-terminal truncations that exercise the FW1 smoothing rule,
  CDR3 > 117, >26 insertions at one anchor (two-byte codes), unknown
  residues.
- `pytest` and `mypy gracer` (strict), then re-run the timing scripts and
  update the table above.

## Scratch material

The measurement scripts (`l4b_measure.py`, `l4b_anchor.py`, `bench_states.py`)
lived in the session scratchpad and are not in the repository; they are
~100 lines each and easy to recreate from the tables above: time each
replaced function on 10k sampled OAS heavy sequences, and time a stub
kernel that walks the states and wraps a `_CompactNumbering`.
