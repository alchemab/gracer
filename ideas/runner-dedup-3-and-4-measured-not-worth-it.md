# runner.py dedup #3 and #4 — implemented, measured, reverted

**Status:** investigated and rejected on 2026-09-16. Implemented in full, verified
correct, then reverted because neither reduces line count.
**Baseline:** `7be7f41`, `gracer/runner.py` at 1932 lines.

These were the last two items of the five-item ranked list from the
2026-09-15 `runner.py` refactor assessment. Items #1, #2 and #5 landed as
`0d6aa08`. This note records why #3 and #4 did not, so the question does not
need re-deriving.

## Result

| item | identical lines it factors | real net LOC |
|---|---|---|
| **#3** shared `number()` / `_stream_iter()` preamble | 22 (5 of them a duplicated comment block) | **0** — 31 insertions, 31 deletions |
| **#4** `_nw_pool_batch` helper | 10 (all of them tuple field names) | **+4** |
| combined | | **+4** (1932 → 1936) |

Both were correct: `mypy` strict clean on 40 files, 534 passed / 1 skipped, and
numbering byte-identical across 20 configurations (2 backends × 5 schemes ×
2 ncpu).

The original estimates were −18 and −11. Measurement falsified both. That is the
third time this pattern has appeared in this codebase, so it is worth stating as
a rule rather than an anecdote.

## Why they do not pay

**The shared text is argument lists and comments, not logic.**

For #3, the 22 shared lines are mostly one-line calls to helpers that already
exist — `_resolve_restrict`, `_ensure_loaded`, `_maybe_warn_empty_filter` — plus
a five-line comment about what `species` filters. Folding them into a
four-parameter helper with a mypy-strict signature and an honest docstring costs
precisely what it saves. The two preambles also cannot be spanned by a single
helper: the `igblast` early-returns sit in the middle of both and differ in shape
(`number` returns `GracerResults`, `_stream_iter` yields), so only the
post-igblast half is factorable.

For #4, the 10 shared lines are literally `score_threshold,` / `scheme,` /
`restrict,` / `assign_germline,` … — an eleven-parameter helper to factor an
argument list is structurally a losing trade.

## The same trade, elsewhere in the repo

| change | duplication removed | net LOC |
|---|---|---|
| `build_igblast_db` makeblastdb driver | 19 lines × 2 | **+4** as first written; −6 only after compacting both call sites to one line each |
| Tier 4 shared Chothia/Kabat/Martin heavy driver | 7 lines common to all three | **+56** (never implemented) |
| #3 preamble | 22 | **0** |
| #4 `_nw_pool_batch` | 10 | **+4** |

**Rule of thumb this supports:** in this codebase, factoring a block shared
between two call sites pays only when the block is ≥ ~25 lines of genuine logic.
Below that, a typed signature plus a docstring plus two call sites eats the
saving. Count the scaffolding before quoting a delta — measure the applied diff,
never the block ranges, because the ranges include lines that survive the
collapse.

## The one argument in #4's favour

`_nw_pool_batch` collapses the nw chunk-count policy into a single parameter at
two call sites. Today `number()` uses `pool_width * 4` while `_stream_iter()`
uses `max(ncpu, ncpu * 4)` — the same drift that `_hmm_pool_batch` already
exposes as `n_chunks` on the hmmer path, and which is still unmeasured. With #4
in place, equalising the two policies for an A/B is a one-line change.

That is a future-work argument, which `CLAUDE.md` says to discount, so it did not
carry the decision. **But if the streaming chunk-count A/B is ever taken up, #4
is the natural first step** — apply the patch below, then flip one argument.

## If revisiting

Apply the patch below to `gracer/runner.py` at `7be7f41` (or rebase it — both
hunks are in `number()` and `_stream_iter()`, which have been stable since
`0d6aa08`).

Do **not** re-run the LOC argument. It has been measured twice. Revisit only if
the motivation is one of:

- the streaming chunk-count A/B (see above), or
- a bug that the duplicated preamble actually causes — note the two preambles
  have already drifted once in ordering (`number` resolves `score_threshold`
  before the igblast returns, `_stream_iter` after), which is harmless today
  because igblast never reads it, but is the kind of drift that bites later.

```diff
diff --git a/gracer/runner.py b/gracer/runner.py
index 5bd5811..9149110 100644
--- a/gracer/runner.py
+++ b/gracer/runner.py
@@ -801,6 +801,44 @@ def _nw_shared_worker(args: tuple[Any, ...]) -> Any:
     return results
 
 
+def _nw_pool_batch(
+    batch_seqs: list[tuple[str, str]],
+    pool: Any,
+    n_chunks: int,
+    score_threshold: float,
+    scheme: str,
+    restrict: frozenset[str] | set[str],
+    assign_germline: bool,
+    assign_d_gene: bool,
+    assign_c_gene: bool,
+    species: list[str] | None,
+    emit_rows: tuple[bool, str] | None = None,
+) -> Any:
+    """Dispatch one batch through the shared-profile NW pool. Returns
+    list[SequenceResult], or a combined _RowOutput when ``emit_rows`` is set.
+
+    ``n_chunks`` is how many pieces the batch is cut into for ``pool.map``, and
+    is the caller's policy for the same unresolved reason as in
+    :func:`_hmm_pool_batch`: :func:`number` over-subscribes (4x the pool width)
+    so dynamic work-stealing masks per-chunk variance from long CDR3s, while
+    the streaming path asks for 4x ncpu. Equalising them needs an A/B.
+    """
+    chunksize = max(1, math.ceil(len(batch_seqs) / n_chunks))
+    chunk_args = [
+        (
+            batch_seqs[i:i + chunksize],
+            score_threshold, scheme, restrict,
+            assign_germline, assign_d_gene, assign_c_gene, species,
+            emit_rows,
+        )
+        for i in range(0, len(batch_seqs), chunksize)
+    ]
+    outputs = pool.map(_nw_shared_worker, chunk_args)
+    if emit_rows is not None:
+        return _combine_row_outputs(outputs)
+    return list(_chain.from_iterable(outputs))
+
+
 def _hmmer_scan_batch(
     batch_seqs: list[tuple[str, str]],
     pre_profiles: list[Profile],
@@ -1120,6 +1158,34 @@ def _dedup_batch(batch: list[str]) -> tuple[list[tuple[str, str]], list[int]]:
     return unique_seqs, batch_to_unique
 
 
+def _resolve_scheme_args(
+    scheme: str,
+    restrict: frozenset[str] | set[str] | None,
+    database: str,
+    species: list[str] | None,
+) -> tuple[str, frozenset[str] | set[str]]:
+    """Validate the scheme, resolve `restrict` against it, and load the database.
+
+    Shared by :func:`number` and :func:`_stream_iter`, which reach this point
+    with identical state once their igblast backends have returned. `species`
+    filters both the HMM/NW profile set (scan efficiency, and no off-species
+    classification) and germline scoring; it is not gated on
+    ``assign_germline``, which used to make the scan filter a no-op for callers
+    who wanted to restrict classification without paying for germline
+    assignment. The igblast backends never reach here, so the empty-filter
+    warning is only ever about the HMM/NW path.
+    """
+    scheme = scheme.lower()
+    if scheme not in valid_schemes:
+        raise SchemeError(
+            f"Unrecognised scheme: {scheme!r}. Choose from: {', '.join(sorted(valid_schemes))}"
+        )
+    restrict = _resolve_restrict(restrict, scheme)
+    _ensure_loaded()
+    _maybe_warn_empty_filter(database, species, frozenset(restrict))
+    return scheme, restrict
+
+
 def number(
     sequences: "list[str] | str | Path",
     ncpu: int | None = None,
@@ -1205,13 +1271,8 @@ def number(
             sequence_ids=sequence_ids,
         )
 
-    scheme = scheme.lower()
-    if scheme not in valid_schemes:
-        raise SchemeError(
-            f"Unrecognised scheme: {scheme!r}. Choose from: {', '.join(sorted(valid_schemes))}"
-        )
-    restrict = _resolve_restrict(restrict, scheme)
-    _ensure_loaded()
+    scheme, restrict = _resolve_scheme_args(scheme, restrict, database, species)
+    _hmmer_species = species
 
     # Global dedup distinguishes number() from stream() (which dedups
     # per batch only). Identical sequences across the full input are scanned once.
@@ -1232,14 +1293,6 @@ def number(
     )
     _t_hmm = time.perf_counter()
     unique_results: list[SequenceResult] = []
-    # `species` filters both the HMM/NW profile set (scan efficiency + no
-    # off-species classification) and germline scoring. Previously it was
-    # gated on `assign_germline`, which made the scan filter a no-op for
-    # users who wanted to restrict classification without paying for
-    # germline assignment.
-    _hmmer_species = species
-    # The igblast backends returned above, so this is only ever the HMM/NW path.
-    _maybe_warn_empty_filter(database, _hmmer_species, frozenset(restrict))
 
     # number() knows the whole input, so it can size the pool to it rather than
     # gating a jump to ncpu; a width of 1 means the serial path below.
@@ -1253,28 +1306,11 @@ def number(
         # re-pickled into each worker call.
         sp_profiles = get_filtered_profiles(database, _hmmer_species, restrict)
         all_named = [(str(i), s) for i, s in enumerate(unique_inputs)]
-        # Over-subscribe chunks (4× ncpu) so Pool's dynamic work-stealing masks
-        # per-chunk time variance. Single chunk-per-worker leaves the slowest
-        # chunk (long CDR3s, harder sequences) on the critical path; finer
-        # chunks let idle workers pick up more work while the slow one runs.
-        n_chunks = pool_width * 4
-        chunksize = max(1, math.ceil(len(all_named) / n_chunks))
-        worker_args = [
-            (
-                all_named[i:i + chunksize],
-                score_threshold,
-                scheme,
-                restrict,
-                assign_germline,
-                assign_d_gene,
-                assign_c_gene,
-                species,
-            )
-            for i in range(0, len(all_named), chunksize)
-        ]
         with _POOL_CTX.Pool(pool_width, initializer=_nw_pool_init, initargs=(sp_profiles,)) as pool:
-            unique_results = list(
-                _chain.from_iterable(pool.map(_nw_shared_worker, worker_args))
+            unique_results = _nw_pool_batch(
+                all_named, pool, pool_width * 4,
+                score_threshold, scheme, restrict,
+                assign_germline, assign_d_gene, assign_c_gene, species,
             )
     elif backend == "hmmer":
         # Dispatch every unique sequence in a single pool.map — number() keeps
@@ -1460,24 +1496,9 @@ def _stream_iter(
             yield from run_igblastn(named, species=species, restrict=restrict, ncpu=ncpu)
         return
 
-    scheme = scheme.lower()
-    if scheme not in valid_schemes:
-        raise SchemeError(
-            f"Unrecognised scheme: {scheme!r}. Choose from: {', '.join(sorted(valid_schemes))}"
-        )
-    restrict = _resolve_restrict(restrict, scheme)
-    _ensure_loaded()
-
+    scheme, restrict = _resolve_scheme_args(scheme, restrict, database, species)
     score_threshold = _resolve_score_threshold(score_threshold, backend)
-
-    # `species` filters both the HMM/NW profile set (scan efficiency + no
-    # off-species classification) and germline scoring. Previously it was
-    # gated on `assign_germline`, which made the scan filter a no-op for
-    # users who wanted to restrict classification without paying for
-    # germline assignment.
     _hmmer_species = species
-    # The igblast backends returned above, so this is only ever the HMM/NW path.
-    _maybe_warn_empty_filter(database, _hmmer_species, frozenset(restrict))
 
     def _yield_batch(
         unique_results: list[SequenceResult],
@@ -1559,28 +1580,11 @@ def _stream_iter(
                     _grow_stream_pool(nw_pool, seen_unique, ncpu, "nw")
                 unique_out: Any
                 if nw_pool is not None:
-                    # Over-subscribe chunks (4× ncpu) so dynamic work-stealing
-                    # masks per-chunk variance from long CDR3s.
-                    n_chunks = max(ncpu, ncpu * 4)
-                    chunksize = max(1, math.ceil(len(unique_seqs) / n_chunks))
-                    worker_args = [
-                        (
-                            unique_seqs[i:i + chunksize],
-                            score_threshold,
-                            scheme,
-                            restrict,
-                            assign_germline,
-                            assign_d_gene,
-                            assign_c_gene,
-                            species,
-                            _emit_rows,
-                        )
-                        for i in range(0, len(unique_seqs), chunksize)
-                    ]
-                    outputs = nw_pool.map(_nw_shared_worker, worker_args)
-                    unique_out = (
-                        _combine_row_outputs(outputs) if _emit_rows is not None
-                        else list(_chain.from_iterable(outputs))
+                    unique_out = _nw_pool_batch(
+                        unique_seqs, nw_pool, max(ncpu, ncpu * 4),
+                        score_threshold, scheme, restrict,
+                        assign_germline, assign_d_gene, assign_c_gene, species,
+                        _emit_rows,
                     )
                 else:
                     unique_out = _serial_out(_align_and_number_serial(
```
