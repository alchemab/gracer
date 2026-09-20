# Tests should build into their own database directory

**Status:** open. Partially mitigated on 2026-09-20 by the whole-tree snapshot in
`tests/conftest.py`; the remaining hole needs a code change.

## The residual problem

`tests/conftest.py` builds a test database over the user's real one and restores it
on teardown. After the whole-tree fix that restore is byte-identical — verified by
hashing `gracer/build_database/database` before and after a full run (`6e6f3a09…`
both sides). But the restore happens in a `finally`, so two holes remain:

1. **A killed run leaves the test database installed.** `Ctrl-C`, a crash, a SIGKILL
   from the OS, or `pytest.exit()` on a failed build can all skip or truncate the
   `finally`. The user is then silently running the test build — human IG only, one
   pinned GENE-DB release — with no indication anything changed other than
   `gracer db info`.
2. **Concurrent use during a run sees the test database.** Any `gracer` invocation
   from another shell while the suite is running gets the test build.

Neither is a snapshot bug; both are inherent to installing over the real database at
all.

## The fix

`DB_DIR` in [`gracer/paths.py`](../gracer/paths.py) is hardcoded package-relative
with no override:

```python
DB_DIR = PIPELINE_DIR / "database"
```

Add a `GRACER_DB_DIR` environment override, then have `conftest.py` point it at
`tmp_path` for the session. Tests never touch the user's build, so there is nothing
to snapshot, nothing to restore, and nothing to leak on a crash.

Two consumers read the database path independently of `paths.py` and must be
migrated in the same change, or they will keep reading the installed database while
the pipeline writes to the override:

- `gracer/annotation/germline.py` — `_germlines_path`, built from `__file__`
- `gracer/numbering/hmm.py` — `HMM_path`, built from `__file__`

Both are module-level constants resolved at import time, so the override has to be
read at import or the paths made lazy. The in-memory caches (`_hmm_cache`,
`_profile_cache`) are already cleared by `conftest._restore_db`, and that logic can
go away entirely once tests stop swapping databases underneath a live process.

## Why it is worth doing

The suite currently pays a full germline download and HMM build per session against
the user's install, and the CLAUDE.md note that this is "not a pain point" is about
the download cost, not about the swap. The swap is the part that can lose a user's
database. It also makes the `preserve_test_database` fixture and its cache
invalidation unnecessary.
