# How GRACER Works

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

`restrict` and `species` filter the HMM set **before** the scan. Scan cost is
linear in the number of HMMs, so `restrict={"H"}` on a seven-chain database
makes the scan roughly seven times cheaper, and it is the most useful
performance flag when the chain type is known. `species` also prevents
classification against a related species that was not asked for, since its
HMMs are never loaded. A species or chain type the database does not hold
raises before any sequence is read. Known ones that share no HMM (a species
built without that chain) issue a `GracerWarning`, and every sequence gets no
domains. With `assign_germline=True`, `species` also limits the
germlines that compete for V/J/D/C calls.

### Deduplication

`number` scans each distinct sequence once across the whole input and maps the
results back to every occurrence in input order. `stream` and `annotate`
deduplicate within each batch, which keeps their memory bounded.

### Long CDR3s

The germline HMMs model CDR3 as insertions at the V–J boundary (IMGT state
108). hmmbuild's I→I transition there is ~0.46, an expected ~1.9 inserted
residues, far below a typical CDR3 (median ~15 aa), so long junctions cost more
than the J alignment returns and the alignment drops FR4. At load time gracer
raises that one transition to 0.93 (`_JUNCTION_II` in
[hmm.py](../gracer/numbering/hmm.py)), an expected ~14 residues, so CDR3s up to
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
disk after the first run) and keeps two rolling rows per score matrix with one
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
operations ([`numbering/schemes/engine.py`](../gracer/numbering/schemes/engine.py)).
IMGT, Chothia, Kabat, Martin and AHo are declared as data in
[`numbering/schemes/tables.py`](../gracer/numbering/schemes/tables.py), one
table per chain class (`SCHEMES[scheme][chain]`; Chothia, Kabat and Martin have
heavy and light tables and no TCR entries).

Before any scheme reads the batch, a **junction relayout**
([`numbering/schemes/junctions.py`](../gracer/numbering/schemes/junctions.py))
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
     FW1 rules), so an N-terminal truncation is not read as a deletion.
   - `Symmetric`: the IMGT CDRs, filled from both ends with insertions either
     side of the centre.

   A CDR3 rule only applies when the alignment saw the CDR whole; a domain
   that needs more than the 52 insertion codes at one anchor is declined.
   Any other `Anchored` region the alignment starts or stops inside is
   counted as if its unseen states were filled, except those most germline V
   genes of the chain leave empty (`USUAL_GAPS` in `tables.py`), and its
   residues take their share of those labels. Counting the part as the whole
   gapped or shifted the residues the read had: on full-length reads cut
   N-terminally at IMGT 20–60 and C-terminally at 40–104, 21–60% got a wrong
   label under Chothia, Kabat, Martin or AHo, against 0–12% now, and no read
   that was right went wrong. What remains is the CDRs
   whose unseen part differs from the usual layout, which a read cannot show.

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

On reads built from the human and mouse references (every shared and unshared
V with TRAJ or TRDJ, two J residues trimmed), hmmer calls all 1,429 right; nw
finds no domain in 3 mouse reads and calls the rest right. The HMM alone called
39 of the 40 shared-V δ reads TRA. Those reads come from the references the
database is built from, so they check the rule, not accuracy on real
repertoires. A read that stops before its J has no J to decide by, and the HMM
calls a shared-V read α, how these genes mostly rearrange. With the shared
genes in TRD's HMM too, 770 of 773 real human α chains on them (OTS paired
data, cut before IMGT 117) were called δ, and so were 121 of about 4,160 on
other TRAV genes; with them in TRA's alone, none are.

### Germline-guided V layout

The HMMs are one consensus profile per species and chain, so they cannot place
a V gene's IMGT gaps where the rest of its locus has residues. A one-residue
framework deletion carries no column-specific signal, and the profile slides it
to wherever the emissions fit best (human TRAV12-1, TRAV36/DV7, TRAV30 and
TRBV6-8 on every read). The same profile labels a partly covered CDR (a read
starting inside CDR1) by length rules that do not know the germline's CDR
length.

The read's V allele settles both
([`numbering/germline_layout.py`](../gracer/numbering/germline_layout.py), run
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

The alleles are those tied for the best V identity, for every domain whether
or not germlines are requested, so numbering does not depend on
`assign_germline` (`annotation.germline.v_layout_alleles`). Domains whose
filled IMGT states 1–104 already match their most identical allele over their
span are settled in numpy; only the rest run the transfer.

The layout does not follow the V call's score ([Germline
assignment](#germline-assignment)), so it can come from other alleles than
`v_call` names. That score is taken on the aligner's layout and charges a read
residue opposite a germline gap, so where the aligner misplaced a
gene-specific gap, the case the transfer exists for, it favours an allele
whose gaps match the mistake; identity counts that residue against no allele.
On unmutated reads built from every human and mouse IG and TR V allele, laying
out by the score put 3–4 of 1,662 alleles off their own germline's IMGT
columns (mouse TRAV14D-3/DV8\*08 by 6 residues, called \*02), and identity
0–1. On OAS heavy chains trimmed by 3–30 residues at both ends, laying out by
the score changed the numbering of 26–29 of 4,393 from identity's, 18 of them
away from the numbering of their untrimmed parent and 6–8 closer.

### Germline assignment

With `assign_germline=True`, V/J (and with `assign_d_gene` / `assign_c_gene`, D
and C) are called for a whole batch of domains at once
(`_batch_germline_assignment`), against IMGT-gapped germline matrices.

V and J identity is the share of the germline's residues the read matches,
counted over the IMGT positions from the read's first to its last numbered
residue. A full-length read spans every position, so this is identity over the
whole germline; a truncated read is not scored on positions it never covered,
which would otherwise favour references that also lack them. GENE-DB carries V
references that start inside FWR1 (IGKV2-40\*02 at IMGT 19, IGLV2-11\*03 at 9);
the default `exclude_partial: 5prime` drops those IMGT flags as 5′-partial (see
[build-config.md](build-config.md#writing-a-build-config)), and scoring over
the read's span covers unflagged ones.

The identity a call reports (`v_aa_identity`, `j_aa_identity` and the top
lists') also counts as non-matches the read's residues that the germline has
no residue for between its own first and last residue: one opposite a gap in
the germline's IMGT row, and one the aligner inserted between two of its
positions. Otherwise a read whose CDR1 or CDR2 is longer than its allele's
would look more identical than one of the same length: OAS IGHV3-21 reads with
IGHV3-21\*01's 8-residue CDR2 and a mutated S62 scored higher against
IGHV3-21\*08, whose CDR2 has 7, than against \*01. Residues past either end of
the germline (N or D next to the junction) still count for nothing. J is ranked
on this identity too; J rows have no gaps inside them, so only an insertion in
FWR4 changes a J identity. Calls, numbering, mismatch counts and the order of
the top lists do not change.

Such residues are somatic insertions, or sequencing errors. In 10x single-cell
repertoires (Jaffe et al. 2022, 4 donors) none of 176,000 chains within 0.5%
of their germline (IgBLAST's nucleotide identity) has one, and the share rises
with mutation, to 7.7% of heavy chains below 90%: 1.9% of memory B cell heavy
chains and 0.5% of light chains, against 0.2% and under 0.05% of naive-sorted
cells, all of them mutated. On 454 reads (OAS heavy, Bashford-Rogers et al.
2013) the share is 4.0%, and nearly half of those are a pair of homopolymer
errors whose frameshifts cancel, which IgBLAST aligns as two deletions.

The V layout above keeps the plain share, which charges no allele for such a
residue. Laying out by this identity instead moved the numbering of 98 of
20,000 OAS heavy chains trimmed 3–30 residues at each end: 80 away from their
untrimmed parent's and 18 closer.

Identity is what a call reports, not what chooses it.

- **V alleles** are ranked over the best-scoring stretch of IMGT 1–108 in the
  read's numbered row. A read residue scores +5 where it is the germline's.
  Otherwise it scores −1 for each nucleotide change from the germline's codon
  (from the database's nucleotide germlines) to the nearest codon of the
  read's residue; a germline without a nucleotide sequence counts from the
  nearest codon of its residue. A residue opposite a gap on either side scores
  −8, and the stretch is the highest-summing run of consecutive positions.
  Badly fitting ends (a trimmed or mutated 3′ end, FR1 primer residues) drop
  out, as in a local alignment, without realigning.
- **J alleles** are ranked by identity over their stored rows, IMGT 115–128.
  The CDR3 residues each J contributes beyond them, back to IMGT 112 (the
  `J_cdr3` section), enter only the codon tie-break below. They are what
  tells apart genes that share FWR4 (IGHJ1, J4 and J5). Scored by identity
  instead, a head shortened by exonuclease trimming counts against its own
  gene, while the N or D residues opposite a shorter head count for nothing:
  human IGHJ1 reads were called IGHJ4, and IGHJ1 gene accuracy fell 17–19
  points on simulated and real reads.

Identity alone favours an allele whose germline ends early. A read residue
opposite its gap counts for no allele, while it can mismatch any allele that
has a residue there. Identity also weighs every substitution alike, while
somatic mutation changes bases: a residue one change from an allele's codon is
likelier to come from that allele than from one two changes away. Human
IGHV4-59\*01 and IGHV4-4\*08 differ only at IMGT 58, TAC (Y) against ACC (T).
A read with D there (GAC) is one change from TAC and two from ACC, so it is
called IGHV4-59.

On reads with known alleles, scored with 1/k credit for a call spanning k
classes (germlines of identical protein over the read's span counted as one),
V allele accuracy on AIRRship human IGH at 10–15% / >20% mutation rose from
66% / 35% on identity to 77% / 47%, and J gene accuracy from 71% / 44% to 80% /
52%. Over all mutation, V allele accuracy rose by 0.7–7.5 points on every
simulated set (AIRRship; GenAIRR human and mouse IGH, IGK and IGL), and
agreement with igblastn's nucleotide calls on real human heavy, kappa and
lambda and mouse heavy reads by 0.9–7.1. No true V gene is called less
accurately than on identity by more than 0.9 point but mouse IGHV1-18-13 on
real reads (−15), where igblastn's own call ties three genes and gracer's
names one of them beside a gene outside its tie.

The score compares codons across species too, so it can separate a human and
an alpaca allele of identical protein; the codon tie-break below does not.
With no species restriction against the `vertebrate` preset, the V call named
a wrong species for 5.1% of PLAbDab-nano camelid VHHs (5.8% with BLOSUM62) and
0.08% of real human heavy chains (0.18%), and changed no species on real human
kappa and lambda or mouse heavy chains.

BLOSUM62 over the same stretch, which ranks as igblastp (blastp, BLOSUM62, gap
11/1) does, gained less on every set but simulated mouse IGL (0.2 point more).
It did better on AIRRship reads above 20% mutation (49% against 47%), but lost
up to 7.7 points on single V genes against identity. IGHV4-59 was one:
BLOSUM62 scores D closer to T than to Y, and called the read above IGHV4-4.
Scoring −2 per change instead of −1 gave the same calls to within 0.2 points.
Both simulators mutate bases without selection, which is the model this score
assumes, and igblastn, the reference on real reads, aligns bases; the gains
hold on real reads, where selection has acted.

Scoring every pair exactly would cost about 60 times the identity pass. So
each germline first gets an upper bound from six column blocks: a block's
full sum where a stretch crosses it, its positive part where a stretch ends
in it. The germline with the best bound is then scored exactly, and only
those whose bound reaches its score are scored too. Only the germlines a
call can name get their identity computed. The result equals the full scan,
and germline assignment runs as fast as it did on identity alone.

Alleles tied for the best score are then told apart by their codons, from the
database's nucleotide germlines. For each tied allele, gracer counts the
fewest nucleotide changes that turn its germline codons into codons for the
read's residues, summed over the read's positions that every tied allele
covers, and keeps the alleles with the fewest. A residue that matches no tied
allele is likelier to come from the one a single change away. A read residue
opposite one allele's gap may come from N or D, so it counts against none:
counting it would favour long J heads (IGHJ1 or IGHJ5 over IGHJ4). Human
IGLJ2\*01 and IGLJ3\*02, for example, differ only at IMGT 116: GTG (V) against
TGG (W). A read with M there (ATG) is one change from GTG and two from TGG, so
the call keeps IGLJ2\*01 and the alleles with its codon. A read with R keeps
IGLJ3\*02's group, and one with L (one change from either) keeps both. Alleles
of different species are compared only within each species: a V call tied
across species is still ordered by its J, as below. A germline without a
nucleotide sequence is compared on amino acids, by the fewest changes between
any codons of its residue and the read's.

On simulated reads with known alleles (1/k credit, as above), the tie-break
raised light-chain J allele accuracy by 2.5–6.4 points on GenAIRR human and
mouse IGK and IGL, and V allele accuracy by 0.1–1.3 points on every set (with
V ranked by BLOSUM62, as it then was). Agreement with igblastn's nucleotide
calls on real kappa and lambda reads rose by 3.1–3.6 points (J allele). With J
ranked on its stored rows and its head left to the tie-break, no true
heavy-chain J gene is called less accurately than by identity over the stored
rows alone (none by more than 0.1 point), and the average over J genes rises
by 1.6–6.4 points (AIRRship, GenAIRR human and mouse IGH, and real OAS and
mouse heavy reads against igblastn). A call keeps the true allele a little
less often, because it lists fewer: 81.9% of GenAIRR human lambda J calls hold
the truth, against 87.3% before, with 1.11 alleles per call instead of 1.45. A
tie-break that counts a junction codon's surviving bases instead (exonuclease
trimming keeps a J codon's 3′ bases) helped light chains but cost heavy-chain
J 0.3–1.7 points, and BLOSUM62 or database order lost on some sets. Ranking J
by BLOSUM62 over its best stretch settles ties before the codons are read, and
cost light-chain J up to 9 points on single genes.

Every allele left tied goes into the call, comma-separated
in allele-name order, and `*_call_species` gives each allele's species in the
same order. The first allele of the call is the reference for every
single-value column: its mismatch count and mutation list are reported, and J,
D and C are scored against its species. A V call tied across species has J
scored in all of them; when the best J comes from one species, that species'
V alleles move to the front of the call (name order within each species), so
D and C follow the J's evidence rather than the alphabet. When J ties across
those species too, both calls stay in name order and list every tie, the same
allele name once per species. The germline-guided V layout and FWR1
fill do not pick one allele: they check or vote across every tied allele
([Germline-guided V layout](#germline-guided-v-layout), [FWR1 fill](#fwr1-fill)).
D calls are the exception: alleles listed together score the same but can match
stretches of different length, and the D columns describe the longest.

### FWR1 fill

Reads amplified with FR1 primers start partway into FWR1. With
`fill_fwr1=True` (`--fill-fwr1`), a domain whose first residue sits at IMGT
2–26 gets the missing residues from its V call, as `fwr1_fill_aa`. A domain
that starts later gets no fill. The filled residues are germline residues, not
observed ones: numbering, regions and identities never include them, and gracer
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
context-aware filling, run AbLang2 on gracer's output.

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
([pool.py](../gracer/runner/pool.py)). Below that a pool costs more than it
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
gracer's own modules: the caller's main script is not re-run in them
(`_WorkerProcess`), so a caller's heavy imports cost nothing per worker, and a
script without a `__main__` guard still works. A worker costs ~41 MB on
`hmmer` and ~89 MB on `nw` (numba). It builds its HMMs or NW profiles in its
initializer, loads the germline data, then `gc.freeze()`s everything it holds
and raises the young-generation threshold, so collections do not re-traverse
the germline tables and HMMs.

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
so a run whose worker was killed (most often by the out-of-memory killer) or
crashed used to wait forever. Every pool gracer spawns, numbering and
formatting alike, is a `_WatchedPool` ([pool.py](../gracer/runner/pool.py)):
while it waits for results it checks every 0.5 s that each worker it has
started is still alive, and raises `WorkerError` with the worker's exit code or
signal on the first that is not. gracer's workers never exit on their own, so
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
[parallel_writer.py](../gracer/output/parallel_writer.py) only merges the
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
