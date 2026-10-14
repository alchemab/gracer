"""Download all OAS CSVs listed in download_manifest.tsv.

Resumable: skips files already present at local_path with non-zero size.
Parallel: 8 concurrent downloads (polite to OAS).
"""

from __future__ import annotations

import csv
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

BASE = Path(__file__).resolve().parent
MANIFEST = BASE / "download_manifest.tsv"
DATA_DIR = BASE.parent.parent / "data"  # manifest local_path is relative to this
WORKERS = 8


def load_manifest() -> list[dict]:
    with open(MANIFEST) as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def download_one(row: dict) -> tuple[str, str, int]:
    local = DATA_DIR / row["local_path"]
    if local.exists() and local.stat().st_size > 0:
        return row["file"], "skip", local.stat().st_size
    local.parent.mkdir(parents=True, exist_ok=True)
    tmp = local.with_suffix(local.suffix + ".part")
    try:
        with urllib.request.urlopen(row["url"], timeout=120) as r, open(tmp, "wb") as fh:
            while True:
                buf = r.read(1 << 16)
                if not buf:
                    break
                fh.write(buf)
        size = tmp.stat().st_size
        if size == 0:
            tmp.unlink(missing_ok=True)
            return row["file"], "empty", 0
        tmp.rename(local)
        return row["file"], "ok", size
    except Exception as e:
        tmp.unlink(missing_ok=True)
        return row["file"], f"err:{e}", 0


def main():
    rows = load_manifest()
    print(f"Manifest: {len(rows)} files\n")
    t0 = time.time()
    n_ok = n_skip = n_err = 0
    bytes_total = 0
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        futs = {pool.submit(download_one, r): r for r in rows}
        for i, fut in enumerate(as_completed(futs)):
            name, status, size = fut.result()
            bytes_total += size
            if status == "ok":
                n_ok += 1
            elif status == "skip":
                n_skip += 1
            else:
                n_err += 1
                print(f"  [ERR] {name}: {status}", file=sys.stderr)
            if (i + 1) % 10 == 0 or (i + 1) == len(rows):
                elapsed = time.time() - t0
                rate_mbs = (bytes_total / 1e6) / elapsed if elapsed else 0
                print(
                    f"  [{i + 1:>3d}/{len(rows)}] ok={n_ok} skip={n_skip} err={n_err}"
                    f"  bytes={bytes_total / 1e6:.0f} MB  rate={rate_mbs:.1f} MB/s"
                )
    print(f"\nDone: {n_ok} downloaded, {n_skip} skipped, {n_err} errors")
    print(f"Total {bytes_total / 1e6:.0f} MB in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
