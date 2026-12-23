# How GRACER Works

**Contents**

- [Pipeline overview](#pipeline-overview)
- [Concepts](#concepts)
- [Phase 1: Alignment scan](#phase-1-alignment-scan): [the HMM database](#the-hmm-database), [`hmmer`](#backend-hmmer-default), [restricting chain type and species](#restricting-chain-type-and-species), [deduplication](#deduplication), [long CDR3s](#long-cdr3s), [`nw`](#backend-nw), [chain-class pre-classification](#chain-class-pre-classification)
- [Phase 2: Numbering](#phase-2-numbering): [TRA or TRD](#tra-or-trd-decided-by-the-j), [germline-guided V layout](#germline-guided-v-layout), [germline assignment](#germline-assignment), [FWR1 fill](#fwr1-fill), [germline mutations](#germline-mutations)
- [Parallelism](#parallelism): [pool sizing](#pool-sizing), [workers](#workers), [dispatch](#dispatch), [worker failure](#worker-failure)
- [Streaming: `stream`](#streaming-stream)
- [Writing AIRR output: `annotate`](#writing-airr-output-annotate)

## Pipeline Overview

Every call to `number`, `stream` or `annotate` runs the same two-phase pipeline:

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
│  – germline-guided V layout         │
│  – apply scheme (IMGT, Kabat, …)    │
│  – optionally assign germlines      │
└─────────────┬───────────────────────┘
              │
              ▼
      SequenceResult objects
```

Both backends produce the same state vectors (IMGT state, match/insert/delete,
residue index), so Phase 2 does not depend on which one ran. The `igblastp` and
`igblastn` backends call NCBI IgBLAST instead and skip Phase 2 (see
[igblast.md](igblast.md)).

## Concepts

Three kinds of position run through the pipeline, and each belongs to one
stage:

- **IMGT state** (1–128): a column of the HMM's IMGT frame. Phase 1 emits one
  per aligned residue, as a match on that state or an insertion after it; a
  state the domain skips is a deletion. The state vector is the same 128 long
  for every chain and backend, and it is internal: no output shows it.
- **Scheme position** (`(111, "B")`, written `111B`): what Phase 2 assigns a
  residue under `--scheme`. It starts from the IMGT state and is then
  relabelled by the scheme's length rules, so an insertion state becomes an
  insertion code and a CDR's positions follow its length, not the path the
  aligner took. Even under IMGT, a CDR's scheme positions need not be its
  residues' IMGT states. `numbering`, `mutate`, `v_mutations_aa` and
  `v_numbering_start` all speak in scheme positions.
- **Output column** (`1`, `2`, …, `111A`, …): one per scheme position, named
  by its label and holding that position's residue, `-` for a gap or empty
  where the read did not reach ([output-format.md](output-format.md)).

---

## Phase 1: Alignment Scan

### The HMM database

`gracer db build` compiles one profile HMM per species and chain type
(`Homo_sapiens_H`, `Mus_musculus_K`, `Homo_sapiens_A`, …) with pyhmmer, from
the germlines the build config names (see [build-config.md](build-config.md)).
Each HMM models a V(D)J domain on the IMGT frame (128 match states for heavy
chains, 127 for light; the state vector is 128 long for both). It is trained
on every V joined to every J of its
species and chain, one allele per gene: the `*01` allele, or, where a set has
none (OGRDB's temporary labels such as `IGKV-YZJK` carry no number), the
lowest-numbered allele. Germline calls score every allele, not only these.

### Backend: `hmmer` (default)

The scan uses [pyhmmer](https://pyhmmer.readthedocs.io), an in-process binding
to the HMMER3 C library, so no external binaries are needed. It picks one of
two entry points from the size of the HMM set left after filtering:

- **`hmmsearch` (target-parallel)** when there are fewer HMMs than CPUs, the
  common case after `restrict`/`species` (one to a few HMMs). pyhmmer
  parallelises across sequences for each HMM.
- **`hmmscan` (query-parallel)** otherwise.

`Z` and `domZ` are pinned to the size of the profile set the user asked for, so
e-values do not depend on which entry point ran or how far the pre-classifier
narrowed the scan.

### Restricting chain type and species

`restrict` and `species` filter the HMM set **before** the scan:

- **Speed:** scan cost is linear in the number of HMMs, so `restrict={"H"}` on
  a seven-chain database makes the scan roughly seven times cheaper. It is the
  most useful performance flag when the chain type is known.
- **Classification:** a related species that was not asked for cannot win a
  hit, since its HMMs are never loaded.
- **Germline calls:** with `assign_germline=True`, `species` also limits the
  germlines that compete for V/J/D/C calls.
- **Errors:** a species or chain type the database does not hold raises
  before any sequence is read. Known ones that share no HMM (a species built
  without that chain) issue a `GracerWarning`, and every sequence gets no
  domains.

### Deduplication

`number` scans each distinct sequence once across the whole input and maps the
results back to every occurrence in input order. `stream` and `annotate`
deduplicate within each batch, which keeps their memory bounded.

### Long CDR3s

The germline HMMs model CDR3 as insertions at the V–J boundary (IMGT state
108). hmmbuild's I→I transition there is ~0.46, an expected ~1.9 inserted
residues, far below a typical CDR3 (median ~15 aa), so long junctions cost more
than the J alignment returns and the alignment drops FR4. At load time GRACER
raises that one transition to 0.93 (`_JUNCTION_II` in
[hmm.py](https://github.com/alchemab/gracer/blob/master/gracer/numbering/hmm.py)), an expected ~14 residues, so CDR3s up to
~40 aa align natively. It applies to IG chains only: TCR CDR3s are shorter, and
the same change shifts their CDR3/FWR4 boundary by one position.

### Backend: `nw`

`backend="nw"` replaces the HMMER scan with a semi-global profile
Needleman–Wunsch alignment built from the same HMMs, and is faster
([performance.md](performance.md)). Like `hmmer`, it returns every domain of a
multi-domain construct.

#### How it works

From each HMM's match emissions and transition probabilities:

1. **PSSM**: log2-odds per profile position and amino acid:

   ```text
   pssm[j, aa] = log2(match_emissions[j, aa] / background[aa])
   ```

2. **Position-specific gap costs** for opening and extending insertions and
   deletions. Transitions the HMM forbids get a cost of ~60 bits, which makes
   them effectively impossible:

   ```text
   ins_open[j] = -log2(P(M→I at j))
   ins_ext[j]  = -log2(P(I→I at j))
   del_open[j] = -log2(P(M→D at j))
   del_ext[j]  = -log2(P(D→D at j))
   ```

The DP is semi-global: the sequence may start and end anywhere in the profile,
internal gaps are charged. The profile with the highest score sets the chain
type. The kernel is compiled by numba (`@numba.njit(cache=True)`, cached to
disk after the first run, or compiled in every process when no cache directory
is writable; set `NUMBA_CACHE_DIR` to one that is) and keeps two rolling rows per score matrix with one
packed int8 traceback matrix. It releases the GIL, so the serial path splits
work across threads; pooled runs use processes like `hmmer`.

#### Multiple domains

The DP returns the single best domain. Each stretch it leaves unaligned that is
at least 70 residues long (`_MIN_SEGMENT_RESIDUES`) is aligned on its own, and
so on until no stretch yields a hit above `score_threshold`, so an scFv, a
tandem or a VH-VH construct returns every domain, ordered N to C. A stretch
must first score 25 on the ungapped pre-classifier score
(`_MIN_SEGMENT_UNGAPPED`): constant regions score at most ~20, V domains behind
a linker at least ~34, so a full-length chain's constant region does not cost
a second full alignment.

#### Score scale

NW scores are log2-odds without a null model, so they run 15–24 bits above
HMMER bit-scores for the same hit. The `nw` default `score_threshold` therefore
scales with query length (98 for a 110-residue V domain, ~95 for a 60-residue
fragment, ~105 for a chain with its constant region), matching `hmmer`'s flat
80. See [score_threshold_calibration.md](score_threshold_calibration.md).

### Chain-class pre-classification

Both backends narrow the HMM/profile set for each sequence before the full
alignment. Off-target HMMs are not cheap: a heavy chain passes the K/L HMMs'
filters and runs HMMER's full pipeline against them. The classifier is an
ungapped local score (the best gap-free diagonal, as in HMMER's SSV filter)
over the NW PSSMs, a few µs per profile.

- **Chain class.** The sequence is assigned to one bucket (`H`, `KL` or `TR`;
  `CHAIN_BUCKETS`) unless the top score is below 30 bits, the margin over the
  runner-up bucket is below 10 bits, or the sequence is longer than 170
  residues. Any of those means a scan against the full set, so a miss costs
  speed, not accuracy. The length gate protects multi-domain constructs: an
  ungapped score cannot tell a second domain from off-target similarity, and
  two V domains do not fit in 170 residues.
- **Species.** Within the bucket, only species scoring within 20 bits of the
  top (15 for shark VNAR) are scanned (`_PRECLASS_SPECIES_MARGIN`,
  `_PRECLASS_VNAR_MARGIN`), typically 2–6 of the profiles.

Both steps are skipped when `restrict` sits inside one bucket and one species
is loaded, since there is nothing to drop. `species=` remains the fast path: it
skips other species' HMMs outright and keeps germline competition to that
species.

---

## Phase 2: Numbering

A batch of state vectors is numbered by a scheme table in one pass of numpy
operations ([`numbering/schemes/engine.py`](https://github.com/alchemab/gracer/blob/master/gracer/numbering/schemes/engine.py)).
IMGT, Chothia, Kabat, Martin and AHo are declared as data in
[`numbering/schemes/tables.py`](https://github.com/alchemab/gracer/blob/master/gracer/numbering/schemes/tables.py), one
table per chain class (`SCHEMES[scheme][chain]`; Chothia, Kabat and Martin have
heavy and light tables and no TCR entries).

Before any scheme reads the batch, a **junction relayout**
([`numbering/schemes/junctions.py`](https://github.com/alchemab/gracer/blob/master/gracer/numbering/schemes/junctions.py))
moves an insertion the aligner left in the three framework states at a CDR
edge into the CDR. This happens where a mutated conserved residue (C104, say)
lets a CDR residue take its column, which pushes a surplus residue into the
framework. The CDR's length rule then places it. An insertion in FW1 before
C23 is read as an N terminus the aligner only partly placed, when the path
skipped at least as many states as it inserted. Its residues then shift onto
those skipped states. A path that ends inside a zone is left as aligned.

Every scheme is then the same two steps:

1. **State map.** The 128 IMGT states are split into regions, and each aligned
   residue is labelled `state + offset`. A state the scheme has no position
   for (Chothia heavy IMGT 31–34, for instance) makes its residue an insertion
   on the previous position.
2. **Length rules.** Some regions are relabelled from their length alone:
   - `Anchored`: fixed base positions, gapped in a stated order as the region
     shortens, with extra residues inserted on one anchor (Chothia H CDR3 on
     100, Kabat L CDR1 on 27, every AHo CDR).
   - `FromStart`: the same, counted from wherever the alignment starts (the
     FW1 rules), so an N-terminal truncation is not read as a deletion. A
     read that starts past the insertion site takes the labels a full read
     gives the same residues (Kabat H 6A 7 8 9, not 7 8 9 9A).
   - `Symmetric`: the IMGT CDRs, filled from both ends with insertions either
     side of the centre.

   A CDR3 rule only applies when the alignment saw the CDR whole; a domain
   that needs more than the 52 insertion codes at one anchor is declined.
   Any other `Anchored` region the alignment starts or stops inside is
   counted as if its unseen states were filled, except those most germline V
   genes of the chain leave empty (`USUAL_GAPS` in `tables.py`), and its
   residues take their share of those labels.

   Counting the seen part as the whole region would gap or shift the residues
   the read has. On full-length reads cut N-terminally at IMGT 20–60 and
   C-terminally at 40–104, that labels 21–60% wrongly under Chothia, Kabat,
   Martin or AHo, and this rule 0–12%; no read it gets wrong was right the
   other way. What it still gets wrong are CDRs whose unseen part differs from
   the usual layout, which a read cannot show.

### TRA or TRD: decided by the J

IMGT names some TRAV genes TRAVx/DVy (human TRAV14/DV4, TRAV23/DV6, TRAV29/DV5,
TRAV36/DV7, TRAV38-2/DV8; many mouse TRAV genes): they rearrange with TRDJ as
well as TRAJ. The build files them under both loci's germline references
(`_imgt.allele_loci`), so a δ chain using one gets a TRD V call, but builds them
into the TRA HMM only (`formatting._without_tra_v`). The V-J HMMs cannot tell
the two loci apart on such a read, since its V half fits both. So after the
first numbering pass, every TRA or TRD domain that reaches the J motif (IMGT
118) takes the locus whose J alleles fit its J region best (`germline.j_locus`;
the J gene sets are disjoint), whatever the HMM chose; a tie, or a read that
stops before the J, keeps the HMM's call. A `restrict` naming only one of the
two loci is kept as asked.

What it gets right, and where it cannot help:

- **Reads built from the human and mouse references** (every shared and
  unshared V with TRAJ or TRDJ, two J residues trimmed): hmmer calls all 1,429
  right; nw finds no domain in 3 mouse reads and calls the rest right. The HMM
  alone called 39 of the 40 shared-V δ reads TRA. These reads come from the
  database's own references, so they check the rule, not accuracy on real
  repertoires.
- **Reads that stop before the J** have no J to decide by, so the HMM's call
  stands: α for a shared-V read, as these genes mostly rearrange. With the
  shared genes in TRD's HMM too, 770 of 773 real human α chains on them (OTS
  paired data, cut before IMGT 117) were called δ, and so were 121 of about
  4,160 on other TRAV genes; with them in TRA's alone, none are.

### Germline-guided V layout

The HMMs are one consensus profile per species and chain, so they cannot place
a V gene's IMGT gaps where the rest of its locus has residues. A one-residue
framework deletion carries no column-specific signal, and the profile slides it
to wherever the emissions fit best (human TRAV12-1, TRAV36/DV7, TRAV30 and
TRBV6-8 on every read). The same profile labels a partly covered CDR (a read
starting inside CDR1) by length rules that do not know the germline's CDR
length.

The read's V allele settles both
([`numbering/germline_layout.py`](https://github.com/alchemab/gracer/blob/master/gracer/numbering/germline_layout.py), run
from `runner/domains.py` before the scheme numbers the domain):

- The read's conserved Cys 23, Trp 41 and Cys 104 are pinned to the allele's
  (where both carry them; Cys 104 is looked for within two columns), which
  splits the V region into segments.
- A segment with as many residues as the allele has filled columns there is
  laid onto them in order. One with up to six more or fewer gets one insertion
  or deletion, placed where the most residues stay identical to the allele, in
  a CDR rather than a framework when that is as good, leftmost otherwise, so
  both backends agree. The segment before the first anchor is laid backwards
  from it, so a truncated read is not read as a deletion.
- The new layout is kept only when it scores better than the aligner's:
  residues identical to the allele minus two per framework indel against it,
  with two more against the aligner's layout for a conserved anchor it put off
  its column. A framework indel must be paid for by two identical residues,
  since IMGT puts length variation in the CDRs; a real one puts a whole
  framework out of register and gains far more.
- Layouts that empty a CDR the allele has are not considered. Every allele
  tied for the best identity must give the same layout, some allele must be at
  least 75% identical, and at most four residues the aligner left out may be
  added.

The alleles are those tied for the best plain V identity (identity that
ignores read residues opposite a germline gap, unlike the reported one in
[Germline assignment](#germline-assignment)), for every domain whether
or not germlines are requested, so numbering does not depend on
`assign_germline` (`annotation.germline.v_layout_alleles`). Domains whose
filled IMGT states 1–104 already match their most identical allele over their
span are settled in numpy; only the rest run the transfer.

The layout does not follow the V call's score ([Germline
assignment](#germline-assignment)), so it can come from other alleles than
`v_call` names. That score is taken on the aligner's layout and charges a read
residue opposite a germline gap. So where the aligner misplaced a
gene-specific gap, the case the transfer exists for, it favours an allele
whose gaps match the mistake. Plain identity counts that residue against no
allele. Laying out by anything that charges it did worse:

- **By the V call's score**, on unmutated reads built from every human and
  mouse IG and TR V allele: 3–4 of 1,662 alleles were laid off their own
  germline's IMGT columns (mouse TRAV14D-3/DV8\*08 by 6 residues, called
  \*02), against 0–1 by plain identity.
- **By the V call's score**, on OAS heavy chains trimmed by 3–30 residues at
  both ends: 26–29 of 4,393 were numbered differently, 18 of them further from
  their untrimmed parent's numbering and 6–8 closer.
- **By the reported identity**, on 20,000 such trimmed chains: 80 moved
  further from their parent's numbering and 18 closer.

### Germline assignment

With `assign_germline=True`, V and J (and with `assign_d_gene` /
`assign_c_gene`, D and C) are called for a whole batch of domains at once
(`_batch_germline_assignment`), against IMGT-gapped germline matrices. A score
chooses the call; identity is what the call reports.

#### Choosing the call

- **V alleles** are ranked over the best-scoring stretch of IMGT 1–108 in the
  read's numbered row. A read residue scores +5 where it is the germline's;
  otherwise −1 for each nucleotide change from the germline's codon (from the
  database's nucleotide germlines) to the nearest codon of the read's residue.
  A germline without a nucleotide sequence counts from the nearest codon of
  its residue. A residue opposite a gap on either side scores −8. The stretch
  is the highest-summing run of consecutive positions, so badly fitting ends
  (a trimmed or mutated 3′ end, FR1 primer residues) drop out, as in a local
  alignment, without realigning.
- **Species.** With more than one species allowed, each V allele's score also
  gets its species' best J score: J alleles scored the same way, over the best
  stretch of IMGT 115–128. Within a species this adds a constant, so the V
  ranking there is unchanged; across species, the call names the species whose
  V and J together explain the read best. An allele with no V stretch above 0
  gets nothing from it. Each read is then scored again over its frameworks
  alone (V FR1–FR3 plus the best FR4, IMGT 118–128, of each species), and a
  species the call does not name takes it when it leads there by 18 or more.
  One species allowed, neither applies.
- **J alleles** are ranked by identity (below) over their stored rows, IMGT
  115–128, among the V call's species. The CDR3 residues each J contributes beyond them, back to IMGT 112
  (the `J_cdr3` section), enter only the tie-break; they are what tells apart
  genes that share FWR4 (IGHJ1, J4 and J5).
- **Ties** are broken by codons. For each tied allele, GRACER counts the
  fewest nucleotide changes that turn its germline codons into codons for the
  read's residues, over the positions every tied allele covers, and keeps the
  alleles with the fewest. A read residue opposite one allele's gap may come
  from N or D, so it counts against none. Alleles of different species are
  compared only within each species. A germline without a nucleotide sequence
  is compared on amino acids, by the fewest changes between any codons of its
  residue and the read's.
- **Nucleotide sequences** (`--nucleotide`) are scored on the read's own codons
  and bases instead of its residues: the V score on codons, J ranked base by
  base over IMGT 112–128 (CDR3 head included) in place of identity, and the
  tie-break on codons plus, for V, the bases past its last codon. Alleles that
  differ only in synonymous codons, or only inside CDR3, are told apart. See
  [nucleotide-input.md](nucleotide-input.md#germline-calls).
- **A germline whose protein is not one stretch of its nucleotides'
  translation** (GENE-DB's IGHV5-10-1\*02 has a one-base deletion its protein
  does not follow) takes the codons of its longest leading and trailing runs
  that are, each in its own frame. Unplaced, its residues counted every
  synonymous change as a match where other alleles' codons counted it. For
  the AIRR alignment fields, the one or two bases between the runs go in the
  empty column between them as IMGT gaps them (`gc.`), so a read codon there
  aligns against the bases the allele kept. Whole codons between the runs are
  insertions the build dropped from the row (mouse TRAV13D-3\*02's second P
  after IMGT 8); they are left out of the gapped germline too, and a read's
  codon there, numbered on an insertion code, shows as bases the germline
  lacks.

Codons, because somatic mutation changes bases: a residue one change from an
allele's codon is likelier to come from that allele than from one two changes
away. Human IGHV4-59\*01 and IGHV4-4\*08 differ only at IMGT 58, TAC (Y)
against ACC (T); a read with D there (GAC) is one change from TAC and two from
ACC, so it is called IGHV4-59. Human IGLJ2\*01 and IGLJ3\*02 differ only at
IMGT 116, GTG (V) against TGG (W): a read with M there (ATG) keeps IGLJ2\*01,
one with R keeps IGLJ3\*02, and one with L (one change from either) keeps both.
The −8 for a residue opposite a gap stops an allele whose germline ends early
winning by having nothing to mismatch.

The V score compares codons across species too, so it can separate a human and
an alpaca allele of identical protein; the tie-break does not.

Why J and the frameworks weigh in on the species: the V score counts every
residue alike, and a CDR-grafted therapeutic keeps a human framework and J
around donor CDRs. On V alone, pembrolizumab's light chain (human IGKV3-20
framework, mouse CDRs, CDR-L1 three residues longer) was called mouse IGKV3-12
with mouse IGKJ1 (83% identical) over a 100%-identical human IGKJ4; scored with
J it is human. J does not rescue every graft: IMGT 115–117 are CDR3, the
donor's too, and a graft's CDRs can outscore its human framework outright
(cabiralizumab's light chain, mouse CDR-L1 five residues longer than human
IGKV3-11's). Over the frameworks alone, such chains lead for human by a median
30 points. CDRs are still what tell close species apart: natural human reads
whose frameworks favour rhesus do so by at most 17, so the framework lead must
reach 18 before it overrides the full score. That threshold was set on natural
reads only, and confirmed on reads held out from it (`--offset 5000 --n 10000`:
5 of about 100,000 natural reads change species on `five`, net one more right,
none on `vertebrate`).

`benchmarks/qualitative/species_call_accuracy.py` measures the species of the
call with no restriction (% of called chains; repertoires on the held-out
reads):

| Database   | Set                              | 1.1.0 (identity) | 1.2.0 (V alone) | V + J | + frameworks |
|------------|----------------------------------|-----------------:|----------------:|------:|-------------:|
| five       | Thera-SAbDab humanised (738)     |             64.3 |            59.7 |  69.2 |         75.5 |
| five       | Thera-SAbDab genetically human   |             96.3 |            95.9 |  97.0 |         97.0 |
| five       | Thera-SAbDab chimeric (123)      |             87.8 |            87.8 |  88.6 |         86.2 |
| five       | GenAIRR human IGH (9,965)        |             94.9 |            95.6 |  97.8 |         97.8 |
| five       | GenAIRR human IGK (9,820)        |             94.6 |            95.3 |  96.3 |         96.3 |
| five       | OAS human heavy (9,985)          |             96.9 |            97.6 |  99.1 |         99.1 |
| five       | OAS human lambda (10,000)        |             98.8 |            98.8 |  99.9 |         99.9 |
| five       | Greiff mouse heavy (10,000)      |            100.0 |           100.0 | 100.0 |        100.0 |
| vertebrate | PLAbDab-nano camelid VHH (2,684) |             99.8 |            94.9 |  99.8 |         99.9 |
| vertebrate | Thera-SAbDab humanised           |             86.4 |            83.9 |  85.5 |         93.1 |
| vertebrate | Thera-SAbDab chimeric            |             91.1 |            91.9 |  91.9 |         88.6 |
| vertebrate | OAS human heavy                  |             99.8 |           100.0 | 100.0 |        100.0 |

`five` is human, mouse, rat, rabbit and rhesus macaque IG; `vertebrate` the
preset. 1.1.0 called V by identity. Humanised chains called mouse fall from 89
(V + J) to 39 on `five` and from 98 to 42 on `vertebrate`, below 1.1.0's 65
(plus 12 tied with rhesus) and 82. The chimeric chains lost (vadastuximab,
obiltoxaximab, mirzotamab, andecaliximab) have frameworks as close to human as
to mouse or closer, as engineered frameworks would, so a human call is
defensible there. Most remaining errors on `five` are human chains called
rhesus, whose germlines sit close enough to human's that V and J together cannot
always tell them apart. Restrict `species` when the species is known: with
one species allowed neither step runs. With several, they cost a second,
framework-only V scoring pass for the reads that could change species (a
read whose called allele comes within 18 of the best framework score any
germline could reach skips it, about half of natural reads) and two short J
passes: germline assignment took 3–7% longer with `hmmer` and 4–16% with
`nw` on 20,000 OAS heavy or kappa chains against `five` and `vertebrate`
(`benchmarks/performance/tools/bench_gracer_germline.py --species all`).

Each germline first gets an upper bound on its score from six column blocks,
and only those whose bound reaches the best exact score are scored exactly. The
result equals a full scan, and germline assignment runs as fast as it did on
identity alone.

Every allele left tied goes into the call:

- **Order:** comma-separated in allele-name order, with `*_call_species`
  giving each allele's species in the same order.
- **The first allele** is the reference for every single-value column: its
  mismatch count and mutation list are reported, and D and C are scored
  against its species.
- **A V call tied across species** has J scored in all of them. When the best
  J comes from one species, that species' V alleles move to the front of the
  call (name order within each species), so D and C follow the J's evidence
  rather than the alphabet. When J ties across those species too, both calls
  stay in name order and list every tie, the same allele name once per
  species.
- **The germline-guided V layout and FWR1 fill** do not pick one allele: they
  check or vote across every tied allele ([Germline-guided V
  layout](#germline-guided-v-layout), [FWR1 fill](#fwr1-fill)).
- **D calls** are the exception: alleles listed together score the same but
  can match stretches of different length, and the D columns describe the
  longest.

#### What identity reports

V and J identity (`v_aa_identity`, `j_aa_identity` and the top lists') is the
share of the germline's residues the read matches, over the IMGT positions
from the read's first to its last numbered residue. A truncated read is not
scored on positions it never covered, which would favour references that also
lack them. GENE-DB carries V references that start inside FWR1 (IGKV2-40\*02
at IMGT 19, IGLV2-11\*03 at 9); the default `exclude_partial: 5prime` drops
those IMGT flags as 5′-partial (see
[build-config.md](build-config.md#writing-a-build-config)), and scoring over
the read's span covers unflagged ones.

A read residue the germline has no residue for, between the germline's first
and last residue, counts as a non-match: one opposite a gap in the germline's
IMGT row, or one the aligner inserted. Otherwise a read whose CDR1 or CDR2 is
longer than its allele's would look more identical than one of the allele's
own length. Residues past the germline's ends (N or D next to the junction)
count for nothing.

Such residues are somatic insertions or sequencing errors. In 10x data (Jaffe
et al. 2022) no chain within 0.5% of its germline has one, against 1.9% of
memory B cell heavy chains. On 454 reads, about half are pairs of homopolymer
errors whose frameshifts cancel.

Since the score chooses the call, another allele can be more identical than
the one called.

#### Evidence

On simulated reads with known alleles (AIRRship; GenAIRR human and mouse IGH,
IGK and IGL), scored with 1/k credit for a call spanning k classes (germlines
of identical protein over the read's span count as one), against ranking by
identity:

- V allele accuracy rose 0.7–7.5 points on every set, most on mutated heavy
  chains: on AIRRship at 10–15% / >20% mutation, from 66% / 35% to 77% / 47%.
  Agreement with igblastn's calls on real human heavy, kappa and lambda and
  mouse heavy reads rose 0.9–7.1 points. No true V gene lost more than 0.9
  point but mouse IGHV1-18-13 on real reads (−15), where igblastn's own call
  ties three genes.
- J gene accuracy on AIRRship at 10–15% / >20% mutation rose from 71% / 44% to
  80% / 52%.
  - **CDR3 head in the tie-break**, rather than ranking on the stored rows
    alone: the average over heavy-chain J genes rose 1.6–6.4 points
    (simulated, and real reads against igblastn), and no gene fell more than
    0.1 point.
  - **Codon tie-break:** light-chain J allele accuracy rose 2.5–6.4 points on
    GenAIRR, and agreement with igblastn on real kappa and lambda 3.1–3.6. A
    call lists fewer alleles, so it holds the truth a little less often:
    81.9% of GenAIRR human lambda J calls against 87.3%, with 1.11 alleles per
    call instead of 1.45.
- Counting gaps and insertions in identity instead (GRACER 1.1.0 with that
  change alone) recovers 15–20% of the V gain on heavy chains, and none on
  light chains or J.

Both simulators mutate bases without selection, the model this score assumes;
the gains hold on real reads, where selection has acted. From
`benchmarks/qualitative/germline_call_accuracy.py`.

#### Not used

- **BLOSUM62** over the same stretch, as igblastp ranks: gained less on every
  set but simulated mouse IGL (0.2 point more), and lost up to 7.7 points on
  single V genes. It scores D closer to T than to Y, so it called the IGHV4-59
  read above IGHV4-4.
- **−2 per nucleotide change** instead of −1: the same calls to within 0.2
  points.
- **J ranked with its CDR3 head, by identity**: a head shortened by exonuclease
  trimming counts against its own gene, while N or D opposite a shorter head
  counts for nothing. Human IGHJ1 reads were called IGHJ4 (−17 to −19 points
  of IGHJ1 gene accuracy).
- **J ranked by BLOSUM62** over its best stretch: settles ties before the
  codons are read, and cost light-chain J up to 9 points on single genes.
- **A tie-break counting a junction codon's surviving bases**: helped light
  chains but cost heavy-chain J 0.3–1.7 points. BLOSUM62 or database order as
  the tie-break lost on some sets.

### FWR1 fill

Reads amplified with FR1 primers start partway into FWR1. With
`fill_fwr1=True` (`--fill-fwr1`), a domain whose first residue sits at IMGT
2–26 gets the missing residues from its V call, as `fwr1_fill_aa`. A domain
that starts later gets no fill. The filled residues are germline residues, not
observed ones: numbering, regions and identities never include them, and GRACER
does not splice them into any sequence.

- Every allele tied for the V call votes at each missing position; the most
  common residue wins, and an even split goes to the allele that sorts first.
  Positions where the tied alleles disagree are listed in
  `fwr1_fill_ambiguous` and are less reliable.
- An allele votes only from its own first residue on. A position no tied
  allele reaches is left out and counted in `fwr1_unfilled`.

On 991 heavy/light pairs with FWR1 sequenced, cut by k residues and restored
(`benchmarks/qualitative/fwr1_fill_accuracy.py`), ~99.5% of filled residues are
right. Up to k = 18 the fill is level with AbLang2 on light chains and slightly
behind it on heavy chains, where somatic mutation in FWR1 is something a
germline cannot carry; past that, light chains that start after IMGT 26 get no
fill. Use
the fill when every inserted residue must trace back to a named allele; for
context-aware filling, run AbLang2 on GRACER's output.

### Germline mutations

With `mutations=True` (`--mutations`), each domain lists where it differs from
its V and J calls, as `v_mutations` / `j_mutations` (`S35T,G58D` in the
`*_mutations_aa` columns). The comparison runs on the same 128 IMGT states as
germline scoring, so a position is listed only where both the read and the
germline hold a residue: query insertions, positions a truncated read never
covered and `X` are not mutations. Each mutated state is labelled in the
domain's own scheme. The list is against the first allele of a tied call; a
position where another tied allele carries the query's residue is also listed
in `*_mutations_ambiguous`. These are amino-acid differences, not an SHM model:
a silent mutation leaves no trace.

**Junction codons.** Exonuclease trimming and N/P addition change the codons
next to the recombination junction as somatic hypermutation does, and the two
cannot be told apart on amino acids. Those codons are left out of the list and
of `v_aa_mismatch` / `j_aa_mismatch`:

- V: the gene's last complete codon (IMGT 106 of most IGHV). Light-chain V
  genes run past their rows' IMGT 108, so their CDR3 is kept.
- J: the gene's first two complete codons, three on heavy, TRB and TRD chains,
  whose J side carries N2 addition and deeper trimming.

Codons are counted on each allele's nucleotide germline (`V_nt`, `J_nt` in
`database.json`). Identity, and so the call, still scores every position. The
cut-offs come from reads with no V mismatch outside CDR3, where SHM is all but
absent, so mismatches near the junction are junctional: past the excluded
codons they fall to ≤1.2% on V and light-chain J, and to ~5% on heavy J.

---

## Parallelism

### Pool sizing

`_pool_width` gives one worker per 1,250 sequences on `hmmer` and per 2,500 on
`nw`, capped at `ncpu`; a width of 1 means no pool, run serially
([pool.py](https://github.com/alchemab/gracer/blob/master/gracer/runner/pool.py)). Below that a pool costs more than it
saves: at 1,000 sequences a full pool was slower than serial. Full width is
reached at 12,500 sequences (`hmmer`) and 25,000 (`nw`).

- `number()` knows its unique count and applies the rule directly.
- `stream()` and `annotate()` learn the total without consuming the input when
  they can (`_count_input_sequences`: `len()` of a sized input, one scan of an
  uncompressed FASTA/CSV/TSV/Parquet file) and size the pool once, before the
  first batch.
- When the total cannot be known (a generator, a gzipped file), or the count
  falls short of what the stream delivers, they size from the running count of
  unique sequences instead: they spawn once it passes 2,500 (`hmmer`) or 5,000
  (`nw`), then grow the pool at doublings with `_GrowingPool`, which adds
  workers alongside the warm ones rather than replacing them.

### Workers

Workers are spawned (`spawn` start method on every platform) and import only
GRACER's own modules: the caller's main script is not re-run in them
(`_WorkerProcess`), so a caller's heavy imports cost nothing per worker, and a
script without a `__main__` guard still works. A worker costs ~41 MB on
`hmmer` and ~89 MB on `nw` (numba). It builds its HMMs or NW profiles in its
initializer, loads the germline data, then `gc.freeze()`s everything it holds
and raises the young-generation threshold, so collections do not re-traverse
the germline tables and HMMs.

Workers start with one BLAS thread each (`_single_threaded_blas`:
`OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS`,
`VECLIB_MAXIMUM_THREADS` and `BLIS_NUM_THREADS` set to 1 at launch, unless the
caller set them). The pool already runs one worker per core, and a BLAS starting
a thread per core in every worker oversubscribes them. On 50,000 sequences
through `annotate` with 10 workers:

| numpy's BLAS | `nw` uncapped | `nw` capped | `hmmer` uncapped | `hmmer` capped |
|---|---|---|---|---|
| OpenBLAS, pthreads (`pip`/`uv` on Linux; arm64 container) | 38.5 s | 2.9 s | 15.2 s | 3.2 s |
| OpenBLAS, OpenMP (conda-forge; macOS) | 73.3 s | 2.1 s | 13.4 s | 2.9 s |
| Accelerate (`pip`/`uv` on macOS) | 2.1 s | 2.1 s | 2.8 s | 2.8 s |

`number()` was about twice as slow uncapped on both OpenBLAS builds. The output
is byte-identical either way.

### Dispatch

Chunks are over-subscribed at 4× the pool width so dynamic scheduling evens
out per-chunk variance from long CDR3s. The streaming path queues batch *k+1*
before it collects batch *k*, so the parent's per-batch work (reading, dedup,
pre-classification, the consumer's handling of the yielded batch) overlaps the
workers' compute; batches are still yielded in input order. `number()` pauses
the parent's garbage collector while it gathers pooled results, since
unpickling them would otherwise trigger repeated full collections.

### Worker failure

`multiprocessing.Pool` replaces a dead worker without failing the task it
held, and replaces a worker whose initializer raises with another that raises,
so on its own a run whose worker was killed (most often by the out-of-memory
killer) or crashed would wait forever. Every pool GRACER spawns, numbering and
formatting alike, is a `_WatchedPool` ([pool.py](https://github.com/alchemab/gracer/blob/master/gracer/runner/pool.py)):
while it waits for results it checks every 0.5 s that each worker it has
started is still alive, and raises `WorkerError` with the worker's exit code or
signal on the first that is not. GRACER's workers never exit on their own, so
any exit while the pool runs counts, even an idle worker's.

---

## Streaming: `stream`

`stream` runs the same pipeline but yields one `SequenceResult` at a time as
each batch completes, instead of collecting every result first.

```python
for result in stream(sequences, scheme="imgt", ncpu=4):
    process(result)  # batch memory is released here
```

| | `number` | `stream` |
|---|---|---|
| Input | List, FASTA/CSV/TSV/Parquet path | The same, or any iterable (generator) |
| Deduplication | Global across the input | Per batch |
| Peak memory | O(N): every result held | O(`batch_size`): one batch at a time |
| Returns | `GracerResults` | Iterator of `SequenceResult` |

A sequence repeated across batches is aligned once per batch; for typical
repertoires this costs little, and for highly redundant input `number` is
faster. `stream` only saves memory if results are discarded as they arrive
(written to a file, filtered or aggregated on the fly). Collecting them into a
list or DataFrame is O(N) anyway; use `number` then. `annotate`, which writes
AIRR output from a path, streams internally.

---

## Writing AIRR output: `annotate`

`annotate` streams internally but does not go through `stream`. On the `hmmer`
and `nw` backends it drives the same streaming loop in a rows mode: each pool
worker builds the AIRR column batches for its chunk (`output.columns.Columns`)
rather than returning `SequenceResult`s for the parent to turn into rows.
[parallel_writer.py](https://github.com/alchemab/gracer/blob/master/gracer/output/parallel_writer.py) only merges the
batches' column bookkeeping and spills the compressed batches; once numbering
finishes, it terminates the numbering pool and formats the batches back in a
fresh pool of the same width. Formatting runs in a pool because, serial on the
main process, it was ~70% of CLI wall time; it gets a fresh pool because
formatting on the heap numbering had churned cost ~0.85 GB of peak on a
2M-sequence `nw` run.

Every other output (igblast, `airr_*_output`, `to_dataframe`) builds the same
batches on the main process; the file outputs go through the same writer, and
`to_dataframe` converts the batches directly, so there is one output path. Columns have one type for the whole run (`columns.META_SCHEMA`),
so a value prints the same whichever rows share its file chunk. Numbering
workers never import pyarrow (~11 MB footprint each); Arrow is used only for
Parquet and DataFrame output.
