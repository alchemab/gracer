"""
Estimates how common J-segment frameshifts are across OAS human heavy-chain data.

1. Lists every OAS unpaired data unit (an empty search on the OAS web form) and
   looks up each run's sequencing platform in ENA.
2. Samples RUNS_PER_PLATFORM runs per platform (the largest human heavy-chain
   unit of each run), streams the first ROWS_PER_UNIT rows of each, and
   classifies reads from IgBLAST's J alignment as in Supplementary Section S11: frameshifted when
   the net J indel is not a multiple of 3, deep when the first indel lies
   >= DEEP_NT nt from the J end (five or more FR4 codons corrupted).
3. Combines per-platform rates, weighted by each unit's unique-sequence count,
   into an OAS-wide estimate weighted by each platform's sequence share, with
   bootstrap 95% CIs over sampled units.

Network access to opig.stats.ox.ac.uk and www.ebi.ac.uk is required. The unit
list, ENA lookup, per-unit counts and the streamed rows (rows/) are cached under
results/data/oas_frameshift_prevalence/.

Usage (from benchmarks/):
    python qualitative/oas_frameshift_prevalence.py
"""

from __future__ import annotations

import csv
import io
import re
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).parent))
from j_frameshift_replication import first_indel_from_end  # noqa: E402
from partial_seq_analysis import net_indel  # noqa: E402

RESULTS_DIR = Path(__file__).parent / "results"
CACHE_DIR = RESULTS_DIR / "data" / "oas_frameshift_prevalence"

OAS_SEARCH = "https://opig.stats.ox.ac.uk/webapps/oas/oas_unpaired/"
OAS_FIELDS = [
    "Species",
    "BSource",
    "BType",
    "Longitudinal",
    "Age",
    "Disease",
    "Subject",
    "Vaccine",
    "Chain",
    "Isotype",
    "Primer",
]
ENA_SEARCH = "https://www.ebi.ac.uk/ena/portal/api/search"

RUNS_PER_PLATFORM = {"ILLUMINA": 60, "LS454": 30}
ROWS_PER_UNIT = 5_000
DEEP_NT = 16
SEED = 0
BOOTSTRAP = 2_000


def list_units() -> pd.DataFrame:
    cache = CACHE_DIR / "oas_units.csv"
    if cache.exists():
        return pd.read_csv(cache)
    html = requests.post(OAS_SEARCH, files={f: (None, "*") for f in OAS_FIELDS}, timeout=600).text
    table = html[html.find("<table") : html.find("</table>")]
    rows = []
    for tr in re.findall(r"<tr[^>]*>(.*?)</tr>", table, re.S):
        cells = [
            re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", c)).strip()
            for c in re.findall(r"<td[^>]*>(.*?)</td>", tr, re.S)
        ]
        if cells:
            rows.append(cells[1:6])
    links = re.findall(
        r"(https?://opig\.stats\.ox\.ac\.uk/webapps/ngsdb/unpaired/([^/]+)/csv/"
        r"([^\"'\s<]+\.csv\.gz))",
        html,
    )
    if len(links) != len(rows):
        raise RuntimeError(f"{len(rows)} table rows but {len(links)} download links")
    df = pd.DataFrame(rows, columns=["study", "unique", "organism", "isotype", "chain"])
    df["unique"] = pd.to_numeric(df["unique"])
    df["url"] = [u for u, _, _ in links]
    df["file"] = [f for _, _, f in links]
    if not (df["study"] == [s for _, s, _ in links]).all():
        raise RuntimeError("table rows and download links are not in the same order")
    df["run"] = df["file"].str.split("_").str[0]
    df.to_csv(cache, index=False)
    return df


def ena_platforms(runs: list[str]) -> pd.DataFrame:
    cache = CACHE_DIR / "ena_platforms.csv"
    if cache.exists():
        return pd.read_csv(cache)
    parts = []
    for i in range(0, len(runs), 400):
        r = requests.post(
            ENA_SEARCH,
            data={
                "result": "read_run",
                "includeAccessions": ",".join(runs[i : i + 400]),
                "fields": "run_accession,instrument_platform,instrument_model",
                "format": "tsv",
            },
            timeout=120,
        )
        r.raise_for_status()
        parts.append(pd.read_csv(io.StringIO(r.text), sep="\t"))
        time.sleep(0.5)
    out = pd.concat(parts, ignore_index=True)
    out.to_csv(cache, index=False)
    return out


def stream_rows(url: str, n: int) -> pd.DataFrame:
    """First n data rows of a gzipped OAS CSV, without downloading the rest.

    OAS files are multi-member gzip (the metadata line is its own member), so
    a fresh decompressor is started whenever one member ends.
    """
    dec = zlib.decompressobj(16 + zlib.MAX_WBITS)
    raw, lines = b"", []
    with requests.get(url, stream=True, timeout=120) as r:
        r.raise_for_status()
        for chunk in r.iter_content(1 << 16):
            out = b""
            while chunk:
                out += dec.decompress(chunk)
                if not dec.eof:
                    break
                chunk = dec.unused_data
                dec = zlib.decompressobj(16 + zlib.MAX_WBITS)
            raw += out
            *done, raw = raw.split(b"\n")
            lines.extend(x.decode("utf-8", "replace") for x in done)
            if len(lines) > n + 2:
                break
    if raw:
        lines.append(raw.decode("utf-8", "replace"))
    reader = csv.reader(lines[1 : n + 2])  # line 0 is the OAS metadata header
    header = next(reader)
    return pd.DataFrame(list(reader), columns=header)


def unit_counts(row: pd.Series) -> dict:
    # The streamed rows are kept, so a rerun classifies the same sequences even
    # if OAS reprocesses the unit; OAS files carry no version.
    cache = CACHE_DIR / "rows" / row["file"]
    if cache.exists():
        df = pd.read_csv(cache, dtype=str, keep_default_na=False)
    else:
        df = stream_rows(row["url"], ROWS_PER_UNIT)
        cache.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(cache, index=False)
    df = df[df["sequence_alignment_aa"] != ""]
    fs = df["j_cigar"].map(net_indel) % 3 != 0
    dist = pd.Series(
        [
            first_indel_from_end(a, b)
            for a, b in zip(df["j_sequence_alignment"], df["j_germline_alignment"])
        ],
        index=df.index,
    )
    deep = fs & (dist >= DEEP_NT)
    return {"file": row["file"], "n": len(df), "fs": int(fs.sum()), "deep": int(deep.sum())}


def weighted_rate(units: pd.DataFrame, col: str) -> float:
    rate = units[col] / units["n"]
    return float((rate * units["unique"]).sum() / units["unique"].sum())


def main() -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    units = list_units()
    heavy = units[(units["organism"] == "human") & (units["chain"] == "Heavy")]
    runs = sorted({r for r in heavy["run"] if str(r)[:3] in ("SRR", "ERR", "DRR")})
    ena = ena_platforms(runs)
    heavy = heavy.merge(
        ena[["run_accession", "instrument_platform"]],
        left_on="run",
        right_on="run_accession",
        how="left",
    )
    share = heavy.groupby("instrument_platform")["unique"].sum()
    share = share / heavy["unique"].sum()
    print(
        f"OAS human heavy chain: {heavy['unique'].sum():,} unique sequences in "
        f"{len(heavy):,} units, {heavy['run'].nunique():,} runs"
    )
    print("Sequence share by platform:", {k: f"{100 * v:.1f}%" for k, v in share.items()})

    counts_cache = CACHE_DIR / "unit_counts.csv"
    done = (
        pd.read_csv(counts_cache)
        if counts_cache.exists()
        else pd.DataFrame(columns=["file", "n", "fs", "deep"])
    )
    rng = np.random.default_rng(SEED)
    sampled = []
    for platform, k in RUNS_PER_PLATFORM.items():
        # Units and runs tie on "unique": a total, stable order keeps the
        # sample from depending on the inventory's row order.
        largest = (
            heavy[heavy["instrument_platform"] == platform]
            .sort_values(
                ["unique", "run", "file", "url"],
                ascending=[False, True, True, True],
                kind="stable",
            )
            .drop_duplicates("run")
        )
        pick = largest.iloc[rng.permutation(len(largest))[:k]]
        sampled.append(pick.assign(platform=platform))
    sampled = pd.concat(sampled, ignore_index=True)
    for _, row in sampled.iterrows():
        if row["file"] in set(done["file"]):
            continue
        try:
            c = unit_counts(row)
        except Exception as exc:  # a missing or malformed unit is skipped, not fatal
            print(f"    skipped {row['file']}: {exc}", flush=True)
            continue
        print(
            f"    {row['platform']:8s} {row['file']:34s} n={c['n']:,} "
            f"fs={c['fs']} deep={c['deep']}",
            flush=True,
        )
        done = pd.concat([done, pd.DataFrame([c])], ignore_index=True)
        done.to_csv(counts_cache, index=False)

    res = sampled.merge(done, on="file")
    res.to_csv(RESULTS_DIR / "oas_frameshift_prevalence.csv", index=False)
    print()
    boot = np.random.default_rng(SEED)
    overall = {"fs": 0.0, "deep": 0.0}
    for platform, grp in res.groupby("platform"):
        for col in ("fs", "deep"):
            est = weighted_rate(grp, col)
            bs = [
                weighted_rate(grp.iloc[boot.integers(0, len(grp), len(grp))], col)
                for _ in range(BOOTSTRAP)
            ]
            lo, hi = np.percentile(bs, [2.5, 97.5])
            print(
                f"{platform:8s} {col:4s} {100 * est:6.2f}%  (95% CI {100 * lo:.2f}–{100 * hi:.2f}%)"
                f"  units={len(grp)}"
            )
            overall[col] += share.get(platform, 0) * est
    print(
        f"\nOAS-wide (weighted by platform share, Illumina + 454 only): "
        f"J-frameshifted {100 * overall['fs']:.2f}%, deep {100 * overall['deep']:.2f}% "
        f"≈ {overall['deep'] * heavy['unique'].sum():,.0f} sequences"
    )


if __name__ == "__main__":
    main()
