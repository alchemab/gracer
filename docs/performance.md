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
separate process; see `benchmarks/performance/results/memory_all.csv`. GRACER
rows are `stream()` from a FASTA path, measured 2026-10-26 at `2ec3063`;
AntPack and immunum the night before on in-memory input. MB:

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

The workers carry only what they use. Until `54b1f92` every spawned worker
re-ran the caller's main script, so a caller importing pandas (as the
benchmark scripts do) added ~30 MB a worker; until `940ed70` each also
imported Biopython (~8 MB). Before both, the same series read ~0.9 GB
(`hmmer`) and ~1.1 GB (`nw`).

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

### Pool sizing removed the cliff at the gate (September 2026)

The tables above were measured when the streaming path spawned at **full
width** the moment a cumulative gate was crossed, while `number()` sized its
pool to the input. That put a cliff in the memory curve rather than a step, and
it sat exactly where a reader first looks:

| N | hmmer `stream` before | after | nw `stream` before | after |
| ---: | ---: | ---: | ---: | ---: |
| 2,000 | 12 | 13 | 3 | 2 |
| 2,500 | 1,128 | 236 | 3 | 3 |
| 4,000 | 1,192 | 378 | 5 | 5 |
| 5,000 | 1,216 | 507 | 1,776 | 368 |
| 8,000 | 1,266 | 784 | 1,791 | 548 |
| 10,000 | 1,295 | 1,070 | 1,792 | 725 |
| 50,000 | 1,633 | 1,630 | 1,797 | 1,795 |
| 100,000 | 1,772 | 1,776 | 1,797 | 1,796 |

Peak RSS in MB, whole process tree, medians of three on an idle machine.
hmmer went 94× between 2,000 and 2,500 sequences, for 25% more input; nw went
355× between 4,000 and 5,000. Ten workers were doing two workers' work.

The fix was to stop treating the total as unknowable. `stream()` and
`annotate()` now count the input when counting is cheap (`len()` for a list,
one scan for an uncompressed FASTA/CSV/TSV/Parquet path) and size the pool
with the same `_pool_width` rule `number()` uses. Only a genuinely unsized
input (a generator, a gzipped file) keeps the old gate, and it then *grows* the
pool with `_GrowingPool` instead of jumping to full width.

Wall time is unchanged where throughput matters. Alternating A/B against the
previous revision in one session, `stream()` at ncpu=10:

| N | hmmer | nw |
| ---: | ---: | ---: |
| 10,000 | 1.15× | 1.07× |
| 50,000 | 0.98× | 0.99× |
| 100,000 | 1.02× | 0.99× |

`annotate()` at 100,000 is 1.01× (hmmer) and 1.00× (nw), with byte-identical
output. The residual at 10,000 is not overhead: it is `_pool_width`
deliberately choosing 8 and 4 workers rather than 10, which is the same trade
`number()` has always made, and it buys 225 MB on hmmer and 1,067 MB on nw.

---

## Post-processing optimisations

| Area | Change |
| --- | --- |
| Hit name decoding | Decoded once per hit rather than repeated per alignment position |
| Sequence reconstruction | `list.append` + `"".join` instead of string concatenation, which eliminates O(n²) allocation |
| Germline scoring | Vectorised with numpy, up to 200× faster than the previous per-gene Python loop |
| Result concatenation | `itertools.chain.from_iterable` instead of `sum(generator, [])`, O(n) |
| AIRR TSV writes | 1 MB write buffer; single `write()` call per row removes per-row flush overhead |

---

## Benchmark: CDR annotation on OAS bulk data

50,000 sequences each from OAS heavy-chain (`ERR220445`) and light-chain (`ERR3004231`, `ERR3004232`) bulk datasets were annotated with GRACER-HMMER, GRACER-NW, ANARCI, ANARCI-II, and immunum under IMGT numbering. All tools agree on CDR1 and CDR2 lengths for sequences with a canonical FWR4. The differences that matter are in CDR3 and FWR4, and they are concentrated in a specific subset of reads affected by **adapter contamination**.

### Adapter contamination in bulk repertoire data

Some OAS bulk datasets append primer or adapter sequences after the real CDR3 (e.g. `…WFDPGPGNPGHRLL`, `…WFDPGAREPWSPSPQ`). These adapters begin with a tryptophan residue that mimics the conserved Trp at FWR4 position 118. Tools that extend their alignment into the adapter produce CDR3 + FWR4 annotations that look like valid complete antibodies.

Light-chain reads in OAS are almost always complete (< 0.1% affected in 50K sequences), so the analysis below is specific to heavy chains.

### Identifying adapter-contaminated sequences

Adapter-contaminated sequences are identified using a **dual-consensus approach**: a sequence is flagged when **both** immunum and ANARCI-II (the two tools with the most aggressive extension behaviour) assign an FWR4 of length ≥ 5 aa that does **not** start with the canonical `WG` motif (conserved at IMGT positions 118–119 in all known human and mouse IGH J alleles). Requiring agreement from two independent annotators avoids mislabelling genuine sequences that happen to have an unusual but real FWR4.

This approach identifies **2,860 sequences (5.7%)** in the 50K OAS heavy-chain dataset as adapter-contaminated.

For each tool the **false-positive pass rate** is the fraction of adapter-contaminated sequences that produce output passing a `CDR3 ≥ 8 aa AND FWR4 ≥ 8 aa` QC filter, i.e., the fraction that are indistinguishable from complete antibodies under that filter.

### How each tool handles adapter-contaminated sequences

**immunum**: extends CDR3 through the entire adapter, assigning the adapter sequence (`PGPGNPGHRLL`, `GAREPWSPSPQ`, …) as FWR4. **97.2% of adapter-contaminated sequences pass** the `CDR3 ≥ 8 AND FWR4 ≥ 8` filter as apparent valid antibodies.

**ANARCI-II**: similar extension behaviour: annotates a very long CDR3 or assigns the adapter as FWR4. **97.8% of adapter-contaminated sequences pass** the same filter.

**GRACER-HMMER**: the HMM scores the adapter residues poorly and typically produces a short or absent FWR4 on artefact sequences, making them easy to filter by length. **26.0% of adapter-contaminated sequences pass** the length filter.

**GRACER-NW**: the NW profile generally identifies the conserved Trp anchor and halts after a short FWR4 stub on artefact sequences. **25.0% of adapter-contaminated sequences pass** the length filter.

**ANARCI (classic)**: similar conservative behaviour to GRACER. **25.8% of adapter-contaminated sequences pass** the length filter. ANARCI is a useful independent check but not ground truth.

### Summary

| Tool | False-positive pass rate on adapter-contaminated sequences |
| ---- | ---------------------------------------------------------- |
| ANARCI-II | 97.8% |
| immunum | 97.2% |
| GRACER-HMMER | 26.0% |
| ANARCI | 25.8% |
| GRACER-NW | 25.0% |

GRACER and ANARCI classic reject roughly three-quarters of adapter-contaminated sequences under a `CDR3 ≥ 8 AND FWR4 ≥ 8` filter. immunum and ANARCI-II pass virtually all of them.

> **Methodology note.** Because the contaminated set is defined using immunum and ANARCI-II as the detecting tools, their high pass rates (97–98%) partly reflect the definition. However, the GRACER and ANARCI pass rates are fully independent of the set definition and demonstrate genuine conservatism. A complementary FWR4 motif check (`FWR4 starts with WGxG`) further reduces pass rates for all tools.

### Recommendations for OAS bulk data

- **Prefer GRACER-HMMER or GRACER-NW** for bulk repertoire annotation. Both pass roughly 25% of adapter-contaminated reads under a length filter, comparable to ANARCI classic and dramatically better than immunum or ANARCI-II.
- **Avoid immunum and ANARCI-II** when processing raw bulk data without prior adapter trimming. They annotate adapter sequences as plausible FWR4 at a ~97% rate, producing CDR3/FWR4 lengths indistinguishable from real antibodies.
- **Add a FWR4 motif check** (`FWR4 starts with WGxG`) on top of any length filter. This removes the majority of the remaining false positives for all tools.
- **GRACER-NW recovers some real sequences that GRACER-HMMER drops**, particularly heavy chains with very long CDR3 where the HMMER alignment exits CDR3 early. Prefer GRACER-NW when sensitivity on unusual sequences matters more than the absolute minimum false-positive rate.
