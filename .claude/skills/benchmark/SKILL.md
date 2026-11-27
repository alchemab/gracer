---
name: benchmark
description: Measure gracer's speed, memory or accuracy, or check that a change left output identical. Use before timing anything, A/B-ing two revisions, quoting a performance number, or after changing HMM building, Phase 2 or the numbering schemes.
---

# Benchmarking gracer

The suite in `benchmarks/performance/` already handles per-tool subprocess
isolation, process-tree memory sampling and repeat/median. Its commands are in
[benchmarks/performance/README.md](../../../benchmarks/performance/README.md)
and the shared conventions in [benchmarks/README.md](../../../benchmarks/README.md);
read those rather than guessing flags. This skill is the procedure around them.

## 1. Pick the measurement

| Question | Run |
| --- | --- |
| Is it faster? | `python -m benchmarks.performance speed` (add `--exclude-tools` to skip comparators) |
| Where does the time go? | `profile`, or `profile-workers` for time inside pool workers |
| Peak memory | `memory ... --repeats 3` |
| Did V/J calls or regions change? | `germline`, `regions` |
| Did numbering change between backends? | `python benchmarks/qualitative/nw_hmmer_agreement.py` |
| Is output identical to before? | Section 4 |

Re-run the hmmer/nw agreement script after any change to HMM building, Phase 2
or the schemes. The two backends align independently, so where they disagree
one of them has a bug. Errors they share stay invisible to it.

If the suite cannot express what you need (isolating one function, comparing
two revisions), extend the suite and say so. Write a throwaway script only as a
last resort, and then in a file under `if __name__ == "__main__":`.

## 2. Pre-flight

- **Idle machine.** Check `ps -eo pid,etime,pcpu,command | grep -i python` for
  leftover runs, including orphaned pool workers from an earlier job that was
  reported as failed. Kill them by PID. Contention makes gracer's peak memory
  read *low*, because starved workers are not resident at once, and it
  makes wall time noisy.
- **Right code.** `python -c "import gracer; print(gracer.__file__)"` must
  point into the working tree, not `site-packages`.
- **Right interpreter.** The comparison tools (AntPack, immunum, ANARCI,
  ANARCII, polars) are not in the repo `.venv`. Create their environment with
  `conda env create -f benchmarks/environment.yml` (versions pinned in
  `benchmarks/requirements.txt`). Call that environment's `python` directly,
  and put its `bin/` on `PATH` so ANARCI finds `hmmscan`.
- **Never run pool-spawning code from stdin** (`python - <<EOF`). Workers use
  the `spawn` context, and a stdin run can loop re-spawning for hours.
- **Don't run `pytest` during a measurement.** It builds a germline database
  and saturates the CPU.

## 3. Comparing two revisions

Wall time drifts about 30% with thermal state, so only **same-session,
alternating A/B pairs** count (A B A B ...), with the median and spread reported
per side.

To get a baseline, freeze the old tree with
`git worktree add --detach <scratch>/baseline <rev>` and symlink the germline
database into it. Pool workers import gracer through the editable install's
finder, not `PYTHONPATH`, so for any revision after the change that stopped
workers re-running the caller's `__main__`, `PYTHONPATH=<worktree>` alone does
**not** redirect the workers. Give each revision its own venv with an editable
install, and confirm `gracer.__file__` from inside a worker if in doubt.

## 4. Proving output identity

For a change meant to be output-neutral, use
`benchmarks/performance/tools/output_identity.py`. Don't write a new hasher.
Run it once on each revision, each from its own editable install, and diff
the results:

```bash
git worktree add ../gracer-base <base-rev>   # then an editable install of it in its own venv
python benchmarks/performance/tools/output_identity.py --out a.json   # in the base worktree
python benchmarks/performance/tools/output_identity.py --out b.json   # in this tree
diff a.json b.json
```

- It hashes canonical `number()` rows for every combination of dataset,
  backend, scheme (IMGT, Kabat, AHo) and filter (defaults, human only), plus
  the Kabat and North CDR definitions.
- Each row holds chain, species, start, end, bit score, e-value, numbering,
  V/J/D/C calls and regions. As the final gate, it also hashes the bytes of
  the `annotate()` TSV.
- Each key that differs names a slice to investigate.
- The datasets cover heavy, kappa, lambda, VHH and TCR input. On a database
  whose species OTS doesn't cover, add `--datasets tcr_germline` to get TCR
  input built from the database's own germlines.
- `--n` sets the sequences per dataset (default 2000). `--ncpu` defaults to 4.
- E-values are hashed as `repr(float)`, never rounded. A ×2 e-value change
  (Z, the number of profiles scanned) once hid behind 6-decimal rounding.
  Keep it that way if you extend the script.
- Check that each worktree imports its own code
  (`python -c "import gracer; print(gracer.__file__)"`). A shared venv makes
  both runs measure the same tree, and the diff comes out empty for the wrong
  reason.
- The script covers TSV only. If the change touches CSV or Parquet output,
  byte-compare that output as well: `cmp` for CSV, `pyarrow.Table.equals`
  for Parquet.
- If you need a slice the script doesn't cover, add it to the script.
  Don't write a one-off.


## 5. Reporting

- Give the median and spread over repeats, the N, `ncpu`, backend, whether
  species/chain was restricted, and the commit.
- Say what the measurement does **not** cover. The speed suite times
  `number()` on an in-memory list, so input parsing and writing never show
  up there.
- Memory is physical footprint over the process tree, not RSS. Don't compare
  footprint against older rows tagged `metric=rss`.
- Results are merged into `benchmarks/performance/results/`. Don't commit a
  quick exploratory run's result files without asking.
