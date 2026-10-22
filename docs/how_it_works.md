# How GRACER Works

## Pipeline Overview

Every call to `number` or `stream` executes the same two-phase pipeline:

```
Input sequences
      │
      ▼
┌─────────────────────────────────────────────────────────┐
│  Phase 1: Alignment scan (backend-selectable)           │
│                                                         │
│  backend="hmmer" (default)   backend="nw"               │
│  ─────────────────────────   ──────────────────────     │
│  – digitise sequences        – build PSSM from HMM      │
│  – pyhmmer Viterbi scan      – semi-global profile NW   │
│  – parse hits → state vecs   – traceback → state vecs   │
└─────────────────────────────────────────────────────────┘
              │ state vectors + hit metadata
              ▼
┌─────────────────────────────────────┐
│  Phase 2: Numbering                 │
│  – apply scheme (IMGT, Kabat, …)    │
│  – optionally assign V/J germlines  │
└─────────────┬───────────────────────┘
              │
              ▼
      SequenceResult objects
```

The backend is selected by passing `backend="hmmer"` (default) or `backend="nw"`. Both produce identically shaped state vectors consumed by the unchanged Phase 2.

---

## Phase 1: Alignment Scan

### The HMM database

GRACER uses a compiled HMMER3 database of profile HMMs, one per
(species × chain type) combination — for example `homo_sapiens_H`,
`mus_musculus_K`, `homo_sapiens_A`, and so on. The database is built
locally on first use by running `gracer db build --preset antibody` (or another preset or build config), which fetches IMGT
germline sequences and compiles the HMM profiles. Each HMM encodes the
statistical signature of a VDJ or VJ domain under the IMGT reference
numbering framework (128 match states for heavy chain, 127 for light).
It is trained on every V joined to every J of its species and chain, taking
one allele per gene: the `*01` alleles, or, for a set with no `*01` (OGRDB
names many alleles with temporary labels such as `IGKV-YZJK`, which carry no
number), the lowest-numbered allele of each gene. Every allele, not only
these, is scored in germline calls.

### Backend: `hmmer` (default)

The HMM scan is performed by [pyhmmer](https://pyhmmer.readthedocs.io),
a zero-dependency Python binding to the HMMER3 C library. No external
binaries are required. Parallelism uses native C threads controlled by
the `ncpu` argument.

GRACER dispatches between two pyhmmer entry points based on the size
of the filter-narrowed HMM set relative to available CPUs:

- **`hmmsearch` (target-parallel)** — chosen when `len(hmms) < effective_cpus`,
  which is the common case after species/chain restriction (e.g. `restrict={"H"}`
  on a single-species database leaves ~1–7 HMMs). pyhmmer parallelises across
  target sequences per HMM. `Z` and `domZ` are pinned to `len(hmms)` so
  e-values match the hmmscan branch exactly.
- **`hmmscan` (query-parallel)** — the fallback for the many-HMM regime.
  pyhmmer parallelises across query sequences.

### How restricting chain type speeds things up

When you pass `restrict={"H"}`, the HMM database is filtered **before** the
scan:

```python
filtered = [h for h in hmms if h.name.split("_")[-1] in restrict]
hmms = filtered  # only H-chain HMMs remain
```

pyhmmer then scores each query sequence against only the H-chain HMMs
instead of the full database. HMMER3 scan complexity scales linearly
with the number of HMMs, so scanning against 1 chain type instead of 7
(H, K, L, A, B, G, D) is roughly 7× faster for the HMM step. A large
enough narrowing also flips the dispatch above from `hmmscan` to
`hmmsearch`. If you know
your input is heavy-chain only, this is the single most impactful
performance flag.

### How restricting species speeds things up

`species` filters the profile set **before** the scan — profiles for excluded
species are not loaded. This applies regardless of `assign_germline`; it is
not gated on germline assignment (that was the older behaviour). Two effects:

1. **Scan speedup.** Fewer profiles → less work per sequence, and — as with
   `restrict` — a small enough set flips the dispatch from `hmmscan` to
   `hmmsearch`.
2. **No off-species classification.** A sequence cannot be classified against
   a profile that was never loaded, so restricting `species` also prevents
   misassignment to a related species you didn't ask for.

If the species × chain intersection is empty (e.g. `species=["Danio rerio"]`
on a human-only build), GRACER raises upfront rather than silently falling
back to every profile. When `assign_germline=True`, `species` additionally
narrows the germline pool used for V/J/D/C calling.

### Deduplication

Before passing sequences to pyhmmer, `number` deduplicates globally
across the entire input. Identical sequences are scanned only once; results
are mapped back to every occurrence in the original input order. This can
give substantial speedups when datasets contain repeated sequences (e.g.
clonally expanded antibodies). `stream` deduplicates within each
batch only — a trade-off in favour of bounded memory (see below).

### Long CDR3 rescue

TODO

### Backend: `nw`

The profile NW backend replaces the pyhmmer Viterbi scan with a
semi-global profile Needleman-Wunsch alignment. It is selected by passing
`backend="nw"` and is approximately **3× faster per CPU core** for the scan
phase (and ~1.8× faster end-to-end because Phase 2 is unchanged). Like
`hmmer` it returns every domain of a multi-domain construct (see below).

#### How it works

The same HMM objects built by `gracer db build` expose `match_emissions`
(an M×20 probability matrix) and `transition_probabilities` (an M×7 matrix)
through pyhmmer's Python API. The profile NW backend derives:

1. **PSSM** — log2 odds scores per profile position and amino acid:

   ```text
   pssm[j, aa] = log2(match_emissions[j, aa] / background[aa])
   ```

2. **Position-specific gap costs** — open and extend costs for insertions and
   deletions at each profile position, derived from the HMM transition
   probabilities. Forbidden transitions (zero probability in the HMM) get a
   very large cost (~60 bits) that makes them effectively impossible:

   ```text
   ins_open[j] = -log2(P(M→I at j))
   ins_ext[j]  = -log2(P(I→I at j))
   del_open[j] = -log2(P(M→D at j))
   del_ext[j]  = -log2(P(D→D at j))
   ```

A **semi-global** DP then scores each query sequence against each profile:
free sequence-terminal gaps (the sequence can start and end anywhere in the
profile) with costs applied for internal gaps. Chain type is identified by
selecting the profile with the highest NW score.

#### Alignment engine

The forward DP inner loop is compiled to LLVM machine code via
`@numba.njit(cache=True)`. Compiled code is cached to disk after the first run,
so subsequent invocations skip compilation. The compiled function releases the
GIL, allowing thread-level parallelism via
`concurrent.futures.ThreadPoolExecutor` for multi-CPU runs.

Only the traceback needs the full (L+1)×(M+1) history, so the three score
matrices are kept as two rolling rows each and the three traceback matrices
are packed into one int8 matrix; the PSSM is stored transposed so the inner
loop over profile columns reads contiguous memory. That cut the kernel from
~110 to ~68 µs per call on 104-residue queries and, because per-call
allocation fell ~5×, lifted Pool parallel efficiency too.

### Chain-class pre-classification

Both backends narrow the HMM / profile set per sequence to one chain-class
bucket (`H`, `KL`, or `TR`; see `CHAIN_BUCKETS` in `profile_nw.py`) before
the expensive alignment. Off-target HMMs are not cheap: an IG heavy chain
passes the K/L HMMs' MSV/Viterbi filters and runs the full Forward/Backward
pipeline, so scanning 4 HMMs costs ~4× one HMM. The classifier is an
ungapped local score (the best gap-free diagonal segment, the idea behind
HMMER's SSV filter) over the same log-odds PSSM the NW kernel uses: ~9 µs per
profile against ~70 µs for a full DP, no traceback, and its cost is flat in
database size. `predict_scan_targets` batches one numba call per thread chunk
so the ThreadPoolExecutor fan-out is not serialised on Python dispatch.

Decision rule: best bucket by score, unless the top score is below 30 bits,
the margin over the runner-up bucket is below 10 bits, or the sequence is
longer than 170 residues. Any of those yields `None` and the sequence is
scanned against the full set, exactly as before, so a miss costs speed only.
The length gate is what keeps multi-domain constructs safe: an ungapped
score cannot tell a second real domain (scFv, bispecific) from ordinary
off-target similarity, but two V domains do not fit in 170 residues.

Calibration against the previous full-NW classifier on 122k sequences (OAS
heavy / kappa / lambda / paired, PLAbDab-nano VHH, OTS TCR): no bucket
conflicts at any floor/margin in [20, 50] × [10, 25]; decisions differ only as
bucket↔`None` on ≤0.2 % of antibody sequences, with identical domains,
numbering and bitscores end to end. One visible consequence of narrowing
(pre-existing, now affecting a slightly different 0.2 %): pyhmmer normalises
e-values by the number of HMMs scanned, so a sequence scanned against 2 HMMs
instead of 4 reports an e-value 2× smaller for the same bitscore.

**Species narrowing.** Without a `species` restriction, a
heavy chain is scanned against every species' heavy HMM: 11 in an antibody +
VHH + VNAR build, ~0.27 ms each, which made an unrestricted run ~5× slower
than a single-species one. The classifier's score matrix already ranks every
species, so within the predicted bucket the scan keeps only the species whose
profile scores within 20 bits of the bucket's top, 15 for shark VNAR species (`_PRECLASS_SPECIES_MARGIN`, `_PRECLASS_VNAR_MARGIN`,
`predict_scan_targets`), typically 2–6 of 19 profiles. Z is pinned to the size
of the full set, so e-values do not move. On 50,000 human heavy chains this
took an unrestricted `annotate -r` from ~16.6 s to ~10.4 s; a single-species
run is unchanged (nothing to drop). Output was identical on all but 2 of
~92,000 sequences, held-out repertoires included
(`benchmarks/qualitative/species_preclassifier.py`). Both were reads with a
large internal deletion that a shark VNAR HMM aligned over a longer span,
which an ungapped score cannot anticipate, and their V/J species were
unchanged. `--restrict-species` remains the fast path: it skips the other
species' HMMs outright and keeps germline competition to that species.

The `nw` backend applies the same two rules inside `_process_sequence`
(`_narrow_encoded`), to the profiles that run its gapped DP: serially, an
unrestricted run on 3,000 human heavy chains went from 3.2 s to 1.9 s, with
output identical on 22,168 sequences across eight datasets. Both backends
skip the classifier when the user's `restrict` sits inside one bucket and
the profile set holds one species, since there is nothing to drop.

#### Multiple domains

The alignment finds the single best-scoring domain. Each stretch it leaves
unaligned that is at least 70 residues long (`_MIN_SEGMENT_RESIDUES`) is then
aligned on its own, through the same pre-classifier, and so on until no
stretch yields a hit above `score_threshold`. An scFv, a four-domain tandem
or a VH-VH construct therefore returns every domain, ordered N to C as on
the `hmmer` backend; a single-domain sequence pays only the length check.

A stretch first has to clear 25 on the ungapped score
(`_MIN_SEGMENT_UNGAPPED`). Human IGHG1, IGKC and IGLC2 score at most 20.4
there, and V domains behind a (G4S)3 linker at least 34.3 (TCR, VHH, VNAR
and Thera-SAbDab VH/VL), so a full-length chain's constant region skips the
second full scan instead of costing ~65% more time. Its NW score would be
~11–16 anyway, far below the threshold of ~98.

On synthetic constructs from Thera-SAbDab
(`benchmarks/qualitative/multi_domain_support.py`), `nw` resolves every
scFv (both orientations), four-domain tandem and VH-VH construct, and
numbers 752 of 756 domains identically inside the construct and on their
own (`hmmer`: 713). The four differences sit at a domain's edge: a linker
serine taken as FW1's first residue, or a kappa domain's last residue left
to the linker.

#### Limitations vs the `hmmer` backend

- **Score scale.** The threshold applied to NW scores (`score_threshold`)
  is in log2-odds units, which run 15–24 bits higher than HMMER bit-scores
  for on-target hits: HMMER's null model normalises for the query's length
  and NW has none. The `nw` default therefore scales with length (98 for a
  110-residue V domain, ~95 for a 60-residue fragment, ~105 for a chain with
  its constant region), matching `hmmer`'s flat 80 at every length. See
  [score_threshold_calibration.md](score_threshold_calibration.md).

---

## Phase 2: Numbering

A backend's state vector (three parallel arrays: IMGT state, match/insert/
delete, residue index) is numbered by a scheme table, a batch of domains at a
time in one pass of numpy operations
([`numbering/schemes/engine.py`](../gracer/numbering/schemes/engine.py)). GRACER supports IMGT, Chothia, Kabat,
Martin, and Aho; each is declared as data in
[`numbering/schemes/tables.py`](../gracer/numbering/schemes/tables.py), one
table per chain class (`SCHEMES[scheme][chain]`; Chothia, Kabat and Martin
have heavy and light tables and no TCR entries). Every scheme is the same two
steps:

1. **State map.** The 128 IMGT states are split into regions, and each aligned
   residue is labelled `state + offset`. A state the scheme has no position
   for (Chothia heavy IMGT 31–34, for instance) makes its residue an insertion
   on the previous position.
2. **Length rules.** Some regions are relabelled from their length alone:
   - `Anchored`: fixed base positions, gapped in a stated order as the region
     shortens, with extra residues inserted on one anchor (Chothia H CDR3 on
     100, Kabat L CDR1 on 27, every AHo CDR).
   - `FromStart`: the same, counted from wherever the alignment starts (the
     FW1 rules), so an N-terminal truncation is not read as a deletion.
   - `Symmetric`: the IMGT CDRs, filled from both ends with insertions either
     side of the centre.

   A CDR3 rule only applies when the alignment saw the CDR whole; a domain
   that needs more than the 52 insertion codes at one anchor is declined.

### Germline-guided V layout

The germline HMMs are one consensus profile per species and chain, so they
cannot number a V gene whose IMGT gaps sit where the rest of its locus has
residues. A one-residue framework deletion carries no column-specific
signal, and the profile slides it to wherever the emissions fit best. On
human genes this hits TRAV12-1 (IMGT gaps 66, the locus fills it: the last
CDR2 residue lands in FWR3), TRAV36/DV7 (FWR2 47–49 shifted), TRAV30 (first
residue dropped) and TRBV6-8, on every read of those genes and both backends.
The same profile labels a CDR the read only partly covers (a read starting
inside CDR1) by length rules that do not know the germline's CDR length.

The V allele the read comes from settles both
([`numbering/germline_layout.py`](../gracer/numbering/germline_layout.py),
run from `runner/domains.py` before the domain is numbered). The read's
conserved Cys 23, Trp 41 and Cys 104 are pinned to the allele's (where both
carry them; the Cys of 104 is looked for within two columns, since an
aligner can put it on 105), which splits the V region into segments. A
segment with as many residues as the allele has filled columns there is laid
onto them in order. One with up to six more or fewer gets a single insertion
or deletion, placed where the most residues stay identical to the allele, in
a CDR rather than a framework when that is as good, leftmost among the rest
so both backends agree. The segment before the first anchor is laid
backwards from it, so a truncated read is not read as a deletion.

The result is kept only when it scores better than the aligner's layout:
residues identical to the allele minus two per framework indel against it (a
framework column of the allele left empty or a gapped one filled, or a
residue inserted in a framework), with two more against the aligner's for a
conserved anchor it put off its column. A framework indel has to be paid for
by two residues it makes identical. At one, a single chance match moved
Cobolimab's extra Ala at the FWR1/CDR1 edge into FWR1 (IMGT's convention and
other tools put it in CDR1), and a few moved a grafted CDR's extra residues
into the next framework (Olendalizumab's 15-residue CDR-L1 on an IGKV1-39
framework, read as a 4-residue FWR2 insertion). A real framework indel puts a
whole framework out of register and gains far more: Socazolimab's FWR3 is
missing the Pro of NRPSG, and is numbered so with CDR-L2 DVS kept whole.
Layouts that empty a CDR the allele has are not considered. Every allele tied for the call must
give the same layout, the call must be at least 75% identical, and at most
four residues the aligner left out are added. That floor leaves out heavily
mutated lineages: HIV bnAb reads at 66-68% identity to IGHV4-34 keep nw's
FWR1 insertion on 10-13 against hmmer's 14A-14C; at 0.65 nw agrees on 44 of
53, but the extra changes on truncated reads regress 4 in 21.

Every domain gets a V-only call, whether or not germlines are requested, so
numbering does not depend on `assign_germline`
(`annotation.germline.v_layout_alleles`). Most domains are settled there in
numpy: when a domain's filled IMGT states 1–104 match its best allele's over
the domain's span, the transfer cannot change anything. Only the rest (plus
domains with a V-region insertion code or residues before them that the
alignment may have left out) run the transfer. The call's match count is one
matrix product of one-hot residue rows rather than an (n, G, 128)
comparison, ~5× faster and exact, which also speeds up germline assignment
itself. On 50,000 HIV heavy chains at `ncpu=8` the step adds 2.6% (hmmer)
and 5.4% (nw) wall time; on OTS TCR, 2.2% and 2.8%.

Numbering moves on 3.1% of OTS TCR chains (every TRAV12-1, TRAV36/DV7 and
TRAV30 read, each changed residue matching its germline) and 0.02–0.3% of
antibody chains: IGHV2/IGHV4 reads whose residue at 9 had been put on 10,
and reads where somatic mutation moved the CDR2/FWR3 boundary off the
germline's (the standard IGHV3 gap at 73 restored, for one). On OAS heavy
reads trimmed at both ends and checked against the untrimmed read's
numbering, almost every domain it changes moves closer; about 2% move
further: reads that start inside a CDR1 carrying an indel against the
germline, numbered wrong either way.

### Germline assignment

When `assign_germline=True`, germline calling is batched across all domains
in a sequence batch at once (`_batch_germline_assignment`), rather than
called per-domain. This amortises the overhead of loading and searching the
germline BLAST-style database.

V and J identity is the share of the germline's residues the read matches,
counted over the IMGT positions from the read's first to its last numbered
residue. A full-length read spans every position, so this is identity over
the whole germline. A read that starts inside FWR1 or stops early is not
scored on positions it never covered, which would otherwise favour any
reference that is itself missing them. GENE-DB carries V references that
start inside FWR1 (IGKV2-40\*02 at IMGT 19, IGLV2-11\*03 at 9); they took
the call from the true gene on primer-truncated light chains. The default
`exclude_partial: 5prime` drops the ones IMGT flags as partial at the 5′
end (see [build-config.md](build-config.md#default-config)), and scoring
over the read's span covers references that start late without a flag,
as some V-QUEST and custom FASTA ones do.

### FWR1 fill

Reads amplified with FR1 primers start partway into FWR1. With
`fill_fwr1=True` (`--fill-fwr1`), a domain whose first residue sits at
IMGT 2–26 gets the missing residues from its V call, as `fwr1_fill_aa`.
A domain that starts later gets no fill. The filled residues are germline
residues, not observed ones, so numbering, regions and identities never
include them, and gracer does not splice them into any sequence: how to
combine them with the read, and which reads to keep, is the caller's
decision.

- Every allele tied for the V call votes at each missing position. The
  most common residue wins; an even split goes to the allele that sorts
  first. Positions where the tied alleles disagreed are listed in
  `fwr1_fill_ambiguous`. Those residues are less reliable: 69–92% correct
  on heavy chains for k ≥ 3, against about 99.5% for filled residues
  overall.
- An allele votes only from its own first residue on. A position no tied
  allele reaches is left out and counted in `fwr1_unfilled`.

**Accuracy against AbLang2.** Measured with
`benchmarks/qualitative/fwr1_fill_accuracy.py --ablang --n 1000` on 991
Jaffe 2022 heavy/light pairs (OAS 1287171; 5′ RACE, so FWR1 is sequenced).
Each chain was cut by k residues and restored, either by the germline fill
or by AbLang2 (`ablang2-paired`, restore mode, k positions masked).
The table shows the share of the k cut residues restored correctly; a
position or domain left unfilled counts as wrong.

| k | Heavy: AbLang2 | Heavy: gracer fill | Light: AbLang2 | Light: gracer fill |
|---|---|---|---|---|
| 3 | 99.97% | 99.73% | 100% | 100% |
| 9 | 99.50% | 99.38% | 99.89% | 99.82% |
| 15 | 99.60% | 99.53% | 99.83% | 99.83% |
| 24 | 99.72% | 99.62% | 99.86% | 65.47% |

- **Light chains:** the two methods are level up to k = 18. At k = 21 and
  24, 10% and 34% of cut light chains start past IMGT 26 and get no fill.
  The filled ones are about 99.8% correct.
- **Heavy chains:** AbLang2 is slightly ahead. Counting domains with all k
  residues right, it gets 94.1% against 91.6% at k = 24. The difference
  is mostly somatic mutation in FWR1, which a germline cannot carry and a
  language model can partly infer from the rest of the sequence.
- **Caveats that favour AbLang2:** it was told k, which the germline fill
  works out from the numbering. It was also trained on OAS paired data,
  which includes this dataset.
- **Versions:** measured 2026-10-07 on DB `0f1b6934…` (GENE-DB 2026-09-14,
  `exclude_partial: 5prime`). The heavy columns come from the build just
  before it, which has the same human heavy-chain references.

Use the germline fill when every inserted residue must trace back to a named
allele and release. For context-aware filling, run AbLang2 on gracer's output.

### Germline mutations

With `mutations=True` (`--mutations`), each domain lists where it differs
from its V and J calls, as `v_mutations` / `j_mutations` (`S35T,G58D` in
the `*_mutations_aa` columns). The comparison runs on the same 128 IMGT
states as germline scoring, so a position is listed only where both the
read and the germline hold a residue; query insertions with no germline
state and positions a truncated read never covered are not mutations, and
neither is an `X`. Each mutated state is then labelled in the domain's own
scheme through the residue that fills it. The list is against the first
allele of a tied call; a position where another tied allele carries the
query's residue is also listed in `*_mutations_ambiguous`.

These are amino-acid differences. They are what humanisation and
engineering ask about, but they are not an SHM model: SHM acts on
nucleotides, and a silent mutation leaves no trace here.

**Junction codons.** IgBLAST aligns the read to each germline and its
local alignment stops at the junction, so trimmed and N-added codons fall
outside it. gracer compares a fixed germline row instead, and whatever
residue occupies, say, IMGT 106 is compared with the V gene's residue
there, whether the V gene put it there or not. At the codons next to the
recombination junction, exonuclease trimming and N/P addition change
residues as somatic hypermutation does, and the two cannot be told apart
on amino acids. Those codons are therefore left out of the list and of
`v_aa_mismatch` / `j_aa_mismatch`, which count the listed positions:

- V: the gene's last complete codon (IMGT 106 of most IGHV). Light-chain
  V genes run past their rows' IMGT 108, so their CDR3 is kept (one of the
  302 human and mouse IGKV/IGLV alleles in the default database loses a
  position).
- J: the gene's first two complete codons, three on heavy, TRB and TRD
  chains, whose J side of the junction carries N2 addition and deeper
  trimming (IMGT 115–116 of IGHJ4, 116–117 of IGKJ1; none of IGHJ6, whose
  row starts six codons in).

Codons are counted on each allele's nucleotide germline (`V_nt`, `J_nt` in
`database.json`); an allele without one loses its last V residue, or first
two J residues, instead. Identity, and so the call, still scores every
position.

The cut-offs were measured on OAS repertoires: Jaffe 2022 10x naive and
memory (23.7k heavy, 14.5k kappa, 9.2k lambda) and Bernat 2019 bulk kappa
(19.3k). Reads with no V mismatch outside CDR3 show the junction artefact
alone, since SHM is all but absent from them. Their mismatch rate by
distance from the gene's recombining end, on the Jaffe reads (light-chain V
rows end three or more codons before it, and no human IGHJ row holds the
first J codon):

| Codon from the junction | V, heavy | J, heavy | J, kappa/lambda |
|---|---|---|---|
| 0 (adjacent) | 14.5% | — | 36.0% |
| 1 | 1.2% | 41.9% | 4.5% |
| 2 | 0.0% | 8.5% | 0.2% |
| 3 | 0.0% | 5.1% | 0.0% |

In heavily mutated reads (5+ V mismatches outside CDR3) the kept positions
mismatch at 7–32%, and IgBLAST, re-run on the same reads, places 96–100%
of light-chain V105–108 and 83% of heavy V105 mismatches inside its V
alignment as nucleotide mismatches, against 22% at heavy V106. The heavy J
codons 3–5 (IMGT 117 of IGHJ4) stay at 3.5–5% in unmutated reads, against
11–22% in mutated ones: they are kept, and a quarter to a third of
their mismatches in mutated reads are junctional.

### Python Pool parallelism

All three entry points size the worker pool from the input, using the same
rule: `_pool_width` gives one worker per 1,250 sequences on `hmmer` and per
2,500 on `nw`, capped at `ncpu`, where a width of 1 means "no pool, run
serially on the main process"
([pool.py](../gracer/runner/pool.py)). The divisors come from a measured sweep:
at 1,000 sequences a full pool was *slower* than serial and cost ~1 GB extra,
and at 5,000 the last six workers bought 0.10s for 599 MB. Full width is
reached at 12,500 sequences (`hmmer`) and 25,000 (`nw`).

`number()` has the unique count up front and applies the rule directly.
`stream()` and `annotate()` consume a lazy iterable and guarantee
O(`batch_size`) peak memory, so they do not learn the total by walking it —
but they can usually learn it without walking. `_count_input_sequences` returns
`len()` for an already-materialised list or tuple, and counts records in one
scan for an uncompressed FASTA/CSV/TSV/Parquet path, which is cheap next to
the run that follows. Either way the pool is sized once, exactly as
`number()` would size it, and spawned before the first batch rather than after
the cumulative gate below, so the first 2,000 (`hmmer`) or 4,000 (`nw`)
sequences no longer run on one core while the total is already known.

When the total is genuinely unknowable — a generator, or a gzipped file, where
counting would mean decompressing it twice — the streaming path falls back to
a cumulative gate: it accumulates unique sequences across batches and spawns on
the first batch that pushes the running total past
`_POOL_THRESHOLD_HMMER_STREAM` (2,500) or `_POOL_THRESHOLD_PROFILE_STREAM`
(5,000). The count is cumulative rather than per batch because the spawn is
paid once per call and amortises over every batch that follows. The `nw` gate
is the higher of the two because an `nw` worker costs more to start (it
JIT-loads the kernel). Its workers build their profile set in the initializer
(~5 ms each) rather than receiving it: passed as `initargs`, the ~230 KB
payload made spawn write each child's pipe until that child had imported numpy,
so ten children started one after another and blocked the parent ~1.6 s.

From that gate the pool *grows* rather than sitting at whatever width the
first batches suggested. `_GrowingPool` adds a second Pool alongside the first
instead of replacing it, so already-warm workers are never discarded, and
splits each batch across its segments in proportion to their width. Growth is
staged at doublings, so a long stream pays a handful of spawns rather than one
per batch.

Spawning at full width on the gate crossing, which is what the streaming path
used to do, put a cliff in the memory curve rather than a step — 12 MB at
2,000 `hmmer` sequences against 1,128 MB at 2,500, ten workers doing two
workers' work. Sizing from the input removes it: 236 MB at 2,500, rising to
1,070 MB at 10,000, with wall time unchanged at 50K and 100K.

Chunks are over-subscribed at 4× `ncpu` so dynamic work-stealing masks
per-chunk variance from long CDR3s.

Dispatch is pipelined. The streaming path queues batch *k+1* on the pool before
it collects batch *k*, so the parent's own per-batch work (reading and dedup,
`hmmer` pre-classification, unpickling results, and whatever the consumer does
with the yielded batch, such as `annotate()`'s spill) overlaps the workers'
compute instead of idling them between synchronous `map` calls. Batches are
still yielded in input order. `number()` does the same on `hmmer`: it
pre-classifies and queues one slice per worker in turn instead of classifying
all sequences before queueing any.

Garbage collection is tuned in two places. Pool workers load the germline
data in their initializer, `gc.freeze()` everything they hold at that point,
and raise the young-generation threshold to 10,000. Workers are gracer's own
processes, and their full collections had re-traversed the germline tables
and HMMs. Summed over the workers, collection time per 100K restricted
sequences fell from ~4.5 s to ~0.4–1.3 s. `number()` also pauses the
collector in the parent while it gathers pooled results. Unpickling 100K
results had triggered ~2.5 s of full collections, most of it after the
workers had finished. The serial path is left alone, because at `ncpu=1` it
does all the work in the caller's process.

---

## How `ncpu` scales with the `hmmer` backend

Fresh benchmark on the OAS heavy dataset, `backend="hmmer"`,
`species=["Homo sapiens"]`, `assign_germline=False`, default `batch_size`,
3 repeats, on the human HMMs the species restriction loads (`Homo_sapiens_{H,K,L}`):

| N sequences | `ncpu=1` (median) | `ncpu=10` (median) | speedup |
|---|---|---|---|
| 5,000 | 3.47s | 1.72s | **2.0×** |
| 50,000 | 35.64s | 9.15s | **3.9×** |

Two mechanisms drive the speedup:

1. **The pyhmmer dispatch flips with `ncpu`.** At `ncpu=1` with 3 HMMs,
   `3 < 1` is false so the scan falls to `hmmscan(cpus=1)`. At `ncpu=10`,
   `3 < 10` is true so it takes the target-parallel `hmmsearch(cpus=10)`
   branch. In the common single-species case, going from 1 → 10 cores also
   changes the underlying HMMER3 engine.
2. **The alignment Pool activates.** With 5k / 50k unique sequences and
   `_POOL_THRESHOLD_HMMER = 1_000`, the `_hmm_align_and_number_worker`
   pool spawns and parallelises alignment across processes on top of
   pyhmmer's C-thread parallelism.

Scaling is sub-linear (3.9× on 10 cores at 50k, not 10×) because dedup,
hit parsing, and the per-batch coordination path stay in the main process.
Raising `batch_size` further can help when unique-sequence density is high
per batch, at the cost of higher peak memory.

---

## Streaming: `stream`

`stream` is a generator that wraps the same pipeline but **yields
one `SequenceResult` at a time** as each batch completes, rather than
collecting all results before returning.

```python
for result in stream(sequences, scheme="imgt", ncpu=4):
    process(result)  # batch memory is released here
```

### Memory profile

| API | Peak memory |
|---|---|
| `number` | O(total input) — all results held in memory |
| `stream` | O(batch_size) — one batch in memory at a time |

At 100k sequences with default `batch_size=2,000`, `number` holds
all 100k results simultaneously, while `stream` holds at most
2,000 at any moment. If the caller discards results as they arrive (e.g.
writing to a file), peak RSS stays flat regardless of input size.

### Trade-offs vs `number`

| | `number` | `stream` |
|---|---|---|
| Input type | `list[str]` | Any `Iterable[str]` (list, generator, file) |
| Deduplication | Global across all input | Per-batch only |
| Peak memory | O(N) | O(batch_size) |
| Return type | `list[SequenceResult]` | `Iterator[SequenceResult]` |

The per-batch deduplication trade-off means that if the same sequence
appears in two different batches it is scanned twice. For typical repertoire
data (high diversity, clonal expansion within a batch) this has negligible
impact. For highly redundant datasets, `number` with global
deduplication will be faster.

### When to use `stream`

`stream` only saves memory if results are **discarded as they
arrive** — i.e. never fully accumulated. Collecting all results into a list
or DataFrame negates the benefit entirely, because the final collection is
O(N) regardless.

Use `stream` only when writing results incrementally to an external
sink without accumulating them in memory:

- Writing to a file row-by-row as each result arrives.
- Filtering or aggregating results on the fly and discarding originals.

In all other cases — including building a DataFrame, passing results to
`to_dataframe`, or any operation that requires all results at once —
use `number` instead. It has global deduplication and a simpler
`list` return type.
