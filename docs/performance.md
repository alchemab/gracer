# Performance

## Backends

GRACER ships two alignment backends selectable via `backend=` (Python API) or `--backend` (CLI):

| Backend | Speed | Multi-domain | Notes |
| --- | --- | --- | --- |
| `hmmer` (default) | baseline (still ~23× ANARCI) | Yes | pyhmmer Viterbi HMM scan |
| `nw` | ~4.5× faster end-to-end vs HMMER | No (single domain per sequence) | JIT-compiled via numba |

```bash
# CLI (opt into nw for single-domain speed)
gracer sequences.fasta --backend nw

# Python
results = number(sequences, backend="nw")
for result in stream(sequences, backend="nw"):
    ...
```

`hmmer` is the default because it handles multi-domain constructs (scFv, bispecifics, tandem VH) correctly; `nw` would silently return only the best-scoring domain on those inputs. The `nw` backend extracts a PSSM and position-specific gap penalties directly from the same HMM objects used by the `hmmer` backend, then runs a semi-global profile NW alignment using a numba JIT-compiled inner loop. End-to-end, `nw` runs in ~4.2s vs ~18.9s for `hmmer` on 50K OAS heavy-chain sequences (≈4.5× faster), with both backends sharing the same post-alignment numbering and germline-assignment phases.

**When to opt into `nw`:** when you know your inputs are single-domain (typical repertoire data, single-chain Fv fragments as separate records) and want the extra speed. Do not use `nw` on scFv or bispecific inputs.

---

## Large-input throughput (September 2026)

Measured on 163,052 unique OAS heavy-chain sequences, 10-core M-series
(8P+2E), `ncpu=10`, IMGT, no germline assignment, 4-HMM GENE-DB build
(human H/K/L + mouse H). "restricted" passes `restrict={"H"}` and
`species=["Homo sapiens"]`; "defaults" passes neither.

| path | before | after |
| --- | --- | --- |
| `number(backend="hmmer")`, restricted | ~10.9 s | 8.2 s |
| `number(backend="hmmer")`, defaults | 27.6 s | 13.9 s |
| `number(backend="nw")`, restricted | 7.8 s | 5.3 s |
| `number(backend="nw")`, defaults | 13.4 s | 7.6 s |
| `annotate(fasta → tsv, backend="hmmer")`, restricted | 68.1 s | 15.9 s |
| `annotate(fasta → tsv, backend="nw")`, restricted | 75.2 s | 13.4 s |

(The two `annotate` rows compare against master measured in the same session
as the final change; this machine's absolute timings drift by ~30 % with
thermal state, so only same-session pairs are meaningful.)

Since 2026-10-01 the default build also carries mouse IGK and IGL (6 HMMs),
because GENE-DB labels mouse alleles by strain and a bare species label now
selects every strain. The restricted rows load human HMMs only and are
unaffected. At defaults, alternating 4-HMM and 6-HMM pairs in one session
(medians of three, current code) gave `hmmer` 12.6 → 13.2 s and `nw`
8.0 → 8.3 s, about 5 % slower, with 8 (`hmmer`) and 26 (`nw`) more
sequences numbered.

What changed, in order of impact:

1. **AIRR writing moved into the pool workers**
   (`workers.py`, `output/writers.py`). Row building, the DataFrame, the
   spill and the formatted merge all ran serially on the main process — ~25 s
   of a 35 s run against 9.5 s of pool time. Workers now return AIRR row
   dicts plus column bookkeeping, the main process only merges bookkeeping and
   spills compressed parts, and the final formatting runs back in the pool.
   Main-process peak RSS drops 1426 → 554 MB; whole-tree peak RSS rises a few
   hundred MB (2322 → 2653 for `hmmer`, 2489 → 2894 for `nw`) because ten
   workers now do the formatting. Details, the tool-to-tool memory comparison
   and the trade-offs in [parallel_writer_plan.md](parallel_writer_plan.md).
2. **AIRR writer per-row cost** (`output/writers.py`, `models.py`,
   `vhh_score.py`): 254 → 102 µs per row. The per-row model properties no
   longer reify the compact numbering, `vhh_score` uses a precomputed residue
   table, column bookkeeping runs once per distinct numbering layout, and rows
   are written through `csv.writer` directly.
3. **Pre-classifier** (`profile_nw.py`): the per-sequence chain-class
   decision that narrows the HMM/profile set is now an ungapped score
   (~9 µs/profile) instead of a full NW DP (~70 µs/profile), and the `nw`
   backend narrows too. See [how_it_works.md](how_it_works.md#chain-class-pre-classification).
4. **NW kernel**: rolling-row DP with a packed traceback and a transposed
   PSSM, ~110 → ~68 µs per call.
5. **IMGT numbering** is built straight into the compact store, skipping the
   intermediate gapped list of tuples (−20 % on the numbering phase).

Per-sequence cost inside one worker after these changes (serial, restricted):
`hmmer` ≈ 180 µs C scan + 40 µs hit parsing + 48 µs numbering; `nw` ≈ 68 µs
kernel + 22 µs state-vector tail + 48 µs numbering. The pyhmmer pipeline
itself is at HMMER's intrinsic cost (disabling `null2`/`bias_filter` gains
≤1 % and changes bitscores). The remaining Python share was the
list-of-tuples `StateVector` / numbering interface. It is now arrays end to
end (October 2026): backends emit three int32 arrays per domain and Phase 2
numbers a batch in one numpy pass, ~16–23 µs per domain against ~65–76 µs, with
no numba in the hmmer workers. At 30k OAS heavy, `ncpu=10`: `number()` −6 to
−8 % (hmmer) and −10 to −12 % (nw), `annotate()` −5 %; peak memory at 50k
`stream()` −5 % (hmmer) and +3 % (nw, ~3 MB a worker). Output byte-identical
on `annotate()` for all five schemes and both backends.

Every change above was verified output-identical on 122k sequences across six
datasets for both backends (domains, numbering, bitscores) and byte-identical
on `annotate()` TSV/CSV/Parquet, with one exception: e-values move by ×2 for
the ≤0.2 % of sequences whose pre-classification decision changed, because
pyhmmer's e-value normalisation depends on how many HMMs were scanned.

---

## Memory scaling vs other tools

Peak RSS sampled over the whole process tree (`python -m benchmarks.performance memory`;
see `benchmarks/performance/results/memory_all.csv`), ncpu=10. gracer rows are
`stream()`.

HIV bulk heavy, 100k → 2M sequences, MB:

| N | gracer nw | gracer hmmer | antpack | immunum |
| --- | --- | --- | --- | --- |
| 100,000 | 1793 | 2130 | 885 | 821 |
| 250,000 | 1795 | 2383 | 2317 | 1853 |
| 500,000 | 1795 | 2549 | 3712 | 3705 |
| 1,000,000 | 1796 | 2709 | 4203 | 4499 |
| 2,000,000 | 1797 | 2789 | 4393 | 7175 |

**gracer's footprint is flat in input size; the others' is not.** `stream()`
holds one batch at a time, so its cost is the ten spawned workers each loading
pyhmmer profiles, numba and the germline database — about 1.8 GB for `nw`,
rising only to 2.8 GB for `hmmer` at 2M. antpack and immunum materialise the
whole input, so they start far lighter and cross over between 250k and 500k:
by 2M, immunum uses 2.6× gracer-nw and antpack 2.4×.

So the comparison depends entirely on scale. Below ~250k sequences gracer is
the heaviest of the three by a wide margin and the fixed pool cost dominates;
above ~500k it is the lightest and the only one that does not grow. On the
same runs gracer is also 2–4× faster than antpack throughout, while immunum
stays the fastest.

Smaller inputs, OAS heavy (includes ANARCI, which is the tool gracer replaced):

| N | gracer nw | gracer hmmer | antpack | immunum | anarci 10cpu | anarci 1cpu |
| --- | --- | --- | --- | --- | --- | --- |
| 1,000 | 1 | 1498 | 4 | 0 | 1244 | 21 |
| 10,000 | 1791 | 1689 | 82 | 42 | 1677 | 320 |
| 100,000 | 1795 | 2141 | 625 | 731 | 5066 | 3161 |

`gracer_nw` at N=1,000 is 1 MB because that is below the Pool gate, so the
backend runs serially in the parent and spawns no workers at all.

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
is not a practical way to run ANARCI — it is a measurement device.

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
`annotate()` now count the input when counting is cheap — `len()` for a list,
one scan for an uncompressed FASTA/CSV/TSV/Parquet path — and size the pool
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
| Sequence reconstruction | `list.append` + `"".join` instead of string concatenation — eliminates O(n²) allocation |
| Germline scoring | Vectorised with numpy — up to 200× faster than the previous per-gene Python loop |
| Result concatenation | `itertools.chain.from_iterable` instead of `sum(generator, [])` — O(n) |
| AIRR TSV writes | 1 MB write buffer; single `write()` call per row removes per-row flush overhead |

---

## Benchmark: CDR annotation on OAS bulk data

50,000 sequences each from OAS heavy-chain (`ERR220445`) and light-chain (`ERR3004231`, `ERR3004232`) bulk datasets were annotated with GRACER-HMMER, GRACER-NW, ANARCI, ANARCI-II, and immunum under IMGT numbering. All tools agree on CDR1 and CDR2 lengths for sequences with a canonical FWR4. The differences that matter are in CDR3 and FWR4, and they are concentrated in a specific subset of reads affected by **adapter contamination**.

### Adapter contamination in bulk repertoire data

Some OAS bulk datasets append primer or adapter sequences after the real CDR3 (e.g. `…WFDPGPGNPGHRLL`, `…WFDPGAREPWSPSPQ`). These adapters begin with a tryptophan residue that mimics the conserved Trp at FWR4 position 118. Tools that extend their alignment into the adapter produce CDR3 + FWR4 annotations that look like valid complete antibodies.

Light-chain reads in OAS are almost always complete (< 0.1% affected in 50K sequences), so the analysis below is specific to heavy chains.

### Identifying adapter-contaminated sequences

Adapter-contaminated sequences are identified using a **dual-consensus approach**: a sequence is flagged when **both** immunum and ANARCI-II — the two tools with the most aggressive extension behaviour — assign an FWR4 of length ≥ 5 aa that does **not** start with the canonical `WG` motif (conserved at IMGT positions 118–119 in all known human and mouse IGH J alleles). Requiring agreement from two independent annotators avoids mislabelling genuine sequences that happen to have an unusual but real FWR4.

This approach identifies **2,860 sequences (5.7%)** in the 50K OAS heavy-chain dataset as adapter-contaminated.

For each tool the **false-positive pass rate** is the fraction of adapter-contaminated sequences that produce output passing a `CDR3 ≥ 8 aa AND FWR4 ≥ 8 aa` QC filter — i.e., the fraction that are indistinguishable from complete antibodies under that filter.

### How each tool handles adapter-contaminated sequences

**immunum** — extends CDR3 through the entire adapter, assigning the adapter sequence (`PGPGNPGHRLL`, `GAREPWSPSPQ`, …) as FWR4. **97.2% of adapter-contaminated sequences pass** the `CDR3 ≥ 8 AND FWR4 ≥ 8` filter as apparent valid antibodies.

**ANARCI-II** — similar extension behaviour: annotates a very long CDR3 or assigns the adapter as FWR4. **97.8% of adapter-contaminated sequences pass** the same filter.

**GRACER-HMMER** — the HMM scores the adapter residues poorly and typically produces a short or absent FWR4 on artefact sequences, making them easy to filter by length. **26.0% of adapter-contaminated sequences pass** the length filter.

**GRACER-NW** — the NW profile generally identifies the conserved Trp anchor and halts after a short FWR4 stub on artefact sequences. **25.0% of adapter-contaminated sequences pass** the length filter.

**ANARCI (classic)** — similar conservative behaviour to GRACER. **25.8% of adapter-contaminated sequences pass** the length filter. ANARCI is a useful independent check but not ground truth.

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

- **Prefer GRACER-HMMER or GRACER-NW** for bulk repertoire annotation. Both pass roughly 25% of adapter-contaminated reads under a length filter — comparable to ANARCI classic and dramatically better than immunum or ANARCI-II.
- **Avoid immunum and ANARCI-II** when processing raw bulk data without prior adapter trimming. They annotate adapter sequences as plausible FWR4 at a ~97% rate, producing CDR3/FWR4 lengths indistinguishable from real antibodies.
- **Add a FWR4 motif check** (`FWR4 starts with WGxG`) on top of any length filter. This removes the majority of the remaining false positives for all tools.
- **GRACER-NW recovers some real sequences that GRACER-HMMER drops** — particularly heavy chains with very long CDR3 where the HMMER alignment exits CDR3 early. Prefer GRACER-NW when sensitivity on unusual sequences matters more than the absolute minimum false-positive rate.
