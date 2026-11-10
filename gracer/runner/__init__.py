"""The numbering pipeline: entry points and everything they orchestrate.

- core.py      ``number``, ``stream`` and the batch loop behind them
- tables.py    ``annotate`` and ``number_dataframe``, layered on core
- workers.py   everything a pool worker runs, and the serial path
- pool.py      pool sizing, ``_GrowingPool``, GC tuning for pooled runs
- domains.py   Phase 2: state vectors to numbered, germline-annotated domains
- notices.py   run notices, issued as GracerWarning

Deliberately empty: spawned pool workers import ``gracer.runner.workers``,
and a re-export here would make each of them load the orchestration code too.
Import from the submodules (the public names are on ``gracer`` itself).
"""
