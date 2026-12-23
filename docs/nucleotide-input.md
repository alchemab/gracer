# Nucleotide Input

`--nucleotide` (`nucleotide=True` in Python) numbers nucleotide sequences on the `hmmer` and `nw` backends. Each read is translated in its six frames, and the frame that scores best against the profiles is aligned and numbered as an amino-acid sequence. Everything the amino-acid route gives is available: every scheme and CDR definition, multi-domain constructs, V/J/D calls, mutations. No IgBLAST binaries are needed. Speed is under [Speed](#speed).

```bash
gracer annotate reads.fasta --nucleotide -a -r -o out.tsv
gracer annotate airr.tsv --nucleotide -a                 # AIRR table: reads from 'sequence'
```

```python
from gracer import number

results = number(reads, nucleotide=True, assign_germline=True)
results[0].frame  # 0-2 forward, 3-5 reverse complement
results[0].translation  # what the domains' start/end index
```

A TSV/CSV/Parquet input is read from AIRR's `sequence` column, as on `igblastn`, unless `--sequence-column` names another. `--backend igblastn` reads nucleotides already and ignores the flag; `igblastp` refuses it.

## What it does

1. **Translate.** Each read is translated in frames 0-2 (offsets 0-2 on the read) and 3-5 (the same on its reverse complement), whole codons only. A codon with an ambiguity code (`N`, `R`, `Y`, …) translates to `X`. A read with any character outside the IUPAC nucleotide codes (a gap, a digit, `*`) is not translated and comes out unannotated, with a warning. Reads are capped at 6,000 nt, not the 2,000-residue cap.
2. **Cut past J.** Each translation is cut 20 residues past its last J motif, `[WF][GA].G..[LVIF]` (IMGT 118-121, then FWR4's first hydrophobic residue at 124), unless the cut lowers the frame's score in step 3: then the frame goes on whole. This is skipped under `--assign-c-gene`, since C calls read the constant region. See [J-tail trim](#j-tail-trim).
3. **Choose the frame.** Each frame is scored with the pre-classifier's ungapped scorer ([how_it_works.md](how_it_works.md#chain-class-pre-classification)), best over the profiles the run aligns against. The best frame goes on, and only that one. A stop codon or `X` breaks an ungapped segment, so a wrong frame, full of stops, scores low. See [Frame choice](#frame-choice).
4. **Number.** The chosen frame's cut translation goes through the backend and Phase 2 unchanged.

Steps 1-3 run in the parent, as the `hmmer` pre-classifier does, one slice or batch at a time so the workers align the previous one meanwhile. The workers get each translation with its read and frame, and attach them to the results after Phase 2. Frames are not chosen in the workers: that is faster on `nw` (`number()` 1.97 against 2.44 s per 20k reads, before slicing) but slower on `hmmer` (`annotate()` 3.18 against 2.97 s), and loads numba (~44 MB) into every `hmmer` worker.

## Output

| Column | Value |
| --- | --- |
| `sequence` | The read, reverse-complemented when the frame is on the reverse strand |
| `rev_comp` | `T` for frames 3-5 |
| `sequence_aa` | The chosen frame's full translation, constant region included |
| `sequence_aa_start`, `sequence_aa_end` | The domain in `sequence_aa`, as for amino-acid input |
| `v_sequence_start`, `j_sequence_end` | The first nucleotide of the V alignment and the last of the J alignment in `sequence`, 1-based (see [AIRR alignment fields](#airr-alignment-fields)) |
| `junction`, `junction_length` | With `--regions`: the codons of `junction_aa` in `sequence`, and their count |
| `v_aa_identity`, … | Amino-acid, as on every protein backend |
| `v_identity`, `sequence_alignment`, CIGARs, `np1`, … | Nucleotide, with `--assign-germline`: see [AIRR alignment fields](#airr-alignment-fields) |

An unannotated read is echoed in `sequence`, unoriented. On the Python side, `SequenceResult.sequence` is the read as given, `frame` the frame, `translation` its translation and `rev_comp` whether it was reverse-complemented. The domains' `start`/`end` index `translation`.

## Germline calls

V and J alleles are ranked on the read's own codons and bases, not its residues:

- **V:** over its best stretch of IMGT 1–108, as for protein, but each column where the read has a codon without ambiguity codes scores that codon against the germline's: +5 where they are the same, −1 per base that differs, so a synonymous change counts too. Elsewhere the residue scores as on amino-acid input ([how_it_works.md](how_it_works.md#germline-assignment)).
- **J:** over its best stretch of bases across IMGT 112–128 (the stored row and the CDR3 head the J gene contributes), +1 per base that matches the germline and −2 per base that does not, instead of identity over 115–128. Base by base, because exonuclease trimming cuts inside codons: IGLJ2\*01 (`T GTG GTA TTC`) and IGLJ3\*02 (`T TGG GTG TTC`) on a read trimmed into IMGT 117 differ only in a base or two of a codon whose other bases are N additions, and a codon score drops the whole codon.
- **Ties** are told apart on the bases that differ from the read's codons. V alleles still tied also compare the up to 9 germline bases past their last codon (light-chain V genes run on into CDR3, and IGKV1-12\*01 and \*02 differ only there), as a run from the V's end that stops at the first difference, so N additions past a trimmed end do not count.

Reported identities stay amino-acid. Alleles that differ only in synonymous codons tie on amino acids: 43 groups of human IGHV alleles, 12 of IGKV and 13 of IGLV, and more over a read that covers only part of the gene.

`benchmarks/qualitative/germline_call_accuracy.py`, `hmmer`, against the simulated allele; level `allele_nt` merges only alleles with identical nucleotides over the read (1/k over the classes a call names):

| Set | | Translated reads | `--nucleotide` | `igblastn` |
| --- | --- | --- | --- | --- |
| AIRRship human IGH, 68,526 reads | V gene | 97.7 | 99.4 | 99.6 |
| | V allele_nt | 62.1 | 87.0 | 87.7 |
| | J gene | 87.0 | 96.8 | 96.8 |
| | J allele_nt | 51.3 | 88.2 | 88.3 |
| GenAIRR human IGH, ≤15% mutation | V allele_nt | 66.9 | 90.8 | 90.9 |
| | J allele_nt | 73.1 | 93.5 | 93.5 |
| GenAIRR human IGK, ≤15% | V allele_nt | 75.4 | 92.1 | 93.1 |
| | J allele_nt | 77.9 | 89.6 | 88.5 |
| GenAIRR human IGL, ≤15% | V allele_nt | 79.7 | 92.0 | 92.7 |
| | J allele_nt | 82.4 | 94.0 | 94.3 |

Up to 15% mutation, `--nucleotide` is within a point of `igblastn` on every GenAIRR set (human and mouse IGH, IGK, IGL), gene and allele, V and J. Above 15%, `hmmer` and `nw` find no domain on a growing share of simulated reads, most of all light chains (human IGL above 20%: 60% get a call, against 100% on `igblastn`). On real reads that loss barely shows: on the `real` mode's OAS human heavy, kappa and lambda and Greiff mouse heavy sets (20,000 reads each), `hmmer` calls V on 99.8–100%, and its `--nucleotide` calls agree with `igblastn`'s at `allele_nt` on 96.4% (heavy), 99.3% (kappa, lambda) and 99.4% (mouse) of V calls and 95.4–99.9% of J calls, against 53–97% from the translated reads.

On 20,000 full-length 10x reads (10 cores, `nucleotide_input_eval.py speed`, V and J calls), `hmmer --nucleotide` numbers, calls and aligns about 7,500 reads/s and `nw` 9,900, against 375 on `igblastn`. Ranking on codons and bases and writing the [alignment fields](#airr-alignment-fields) cost 15–18% on `hmmer` and 16–21% on `nw`, two alternating rounds against amino-acid ranking without them. Amino-acid input gives the same output as before.

## AIRR alignment fields

With `--assign-germline`, each domain's read is laid against its V and J calls' nucleotides and written as IgBLAST followed by Change-O's MakeDb would write it, so DefineClones and CreateGermlines read the file as they read MakeDb's ([changeo.md](changeo.md#3-clones-and-germlines)):

- `sequence_alignment` is IMGT-gapped over V (`.` for an empty IMGT position and before the read's first V base; `-` for a germline base the read lacks; a read base the germline lacks is left out), then the read as it is through J's end. `germline_alignment` is the gapped V germline, `N` for each N/P base, then the D and J germline bases.
- `v_germline_start` is 1 and `v_germline_end` the last V base in the gapped germline, as MakeDb sets them; D and J germline coordinates count the ungapped allele.
- CIGARs are ungapped, `=`/`X` per base, `S` for the read's bases before the alignment and `N` for the germline's. As in MakeDb's output (and the reverse of SAM's), `I` is a germline base the read lacks and `D` a read base the germline lacks.
- `v_identity`, `d_identity`, `j_identity` are nucleotide identities over each alignment, indels counted in its length.

Inside V and J the alignment is the numbering's, codon by codon. Its ends are extended base by base with IgBLAST's default scores: V's 5′ end and J's 3′ end to the germline's ends (igblastn's `-extend_align5end`, `-extend_align3end`); V's 3′ end and J's 5′ end into the junction as far as a run scoring +1 per matching base and −1 (V) or −2 (J) per other base first peaks. With `--assign-d-gene`, D is found as IgBLAST finds it: each 5-base word the region between V's and J's ends shares with a D allele (`-min_D_match`) is extended both ways without gaps as far as the score (+1, −2) peaks, and the best-scoring alleles are tied in `d_call`. It replaces the amino-acid D call on nucleotide input, and no `d2_call` is made.

Against IgBLAST 1.22.0 + MakeDb (Change-O 1.3.5) on 3,000 human reads (2,000 Jaffe 2022 10x heavy and light, 1,000 AIRRship heavy), one human IG database: where the two call the same first V and J allele (2,902 reads), every V start, junction and J end agreed; V end, J start and germline coordinates on 99.9%; `np1_length` 98.0%; `sequence_alignment` 98.5% and `v_cigar` 98.2%, the rest indels placed differently (above). On the 1,803 heavy chains whose first D allele agreed, D coordinates agreed on 99.4–99.8%. DefineClones (`--model ham --dist 0.1`) gave the same 2,477 clones on both files, and CreateGermlines (`-g dmask`) the same `germline_alignment_d_mask` on 99.8% of reads, failing none of gracer's 3,000 and one of MakeDb's.

### D calls

The nucleotide D call matches `igblastn`'s:

- **Against the simulated D** (`germline_call_accuracy.py airrship`, 61,552 reads with a D the database holds, 1/k over the genes a call names): 75.2 at no mutation, 61.2 at 10–15% and 37.2 above 20%, against `igblastn`'s 74.2, 61.3 and 38.3 and the amino-acid D call's 46.9, 24.1 and 7.4.
- **Against `igblastn` on real reads** (`d_call_agreement.py --nucleotide`, 20,000 each of a 10x sample, Rubelt 2016 naive MiSeq and an HIV-infected donor's bulk heavy chains): IgBLAST's gene is in the call on 99.6%, 91.1% and 98.8%, and on 94.3–100% where IgBLAST's D alignment is at least 12 nt with at most one mismatch; the amino-acid D call, 27.0–62.1% and 67.0–93.3%.
- **A short D alignment can name the wrong gene.** Every heavy chain carries a D, so a call on nearly every read is expected (`igblastn` calls one on 95–97% of real reads). But with the bases between V and J shuffled, a D is still called on 90–94% of reads (8–14% for the amino-acid call): a run of five matching bases against some D allele turns up by chance. On a short alignment, then, the gene named may be a chance hit rather than the read's own, most often where trimming has left little of the D. Where the D's identity matters, filter on `d_sequence_end - d_sequence_start`. The amino-acid D call ([D calls](python-api.md#d-calls)) makes fewer calls, not more correct ones.

## Frame choice

Only the best-scoring frame is aligned. It was checked against IgBLAST's frame, the one whose translation contains the OAS data units' `sequence_alignment_aa`, so this measures agreement with IgBLAST, not ground truth. (`v_sequence_start` cannot serve as the reference: IgBLAST's V alignment can start mid-codon.)

- **Human IG**, full-length 10x (Jaffe 2022), 5′-truncated MiSeq (Rubelt 2016) and 454 (Bashford-Rogers 2013) reads: the best frame was IgBLAST's on 7,493 of 7,494. IgBLAST's frame scored at least 33.5 (median 66); the best wrong frame 27.6 at the 99th percentile and 45.8 at most. On 6,000 held-out reads, numbering only the top frame gave the same output as aligning all six, on `hmmer` and `nw`.
- **Human TCR**, 35,622 paired alpha and beta reads (Wang 2024): IgBLAST's frame on every read, and `junction_aa` equal to the data's on every annotated one.
- **Mouse heavy chains**, 25,651 C57BL/6 reads (Greiff 2017): IgBLAST's frame on every read. The best wrong frame reached 38.5, closer than on human or TCR reads, but never won.

Aligning every frame within 10 of the best, and keeping the better alignment, changed 1 read in 13,500, and only from unannotated to annotated, so one frame per read is aligned.

## J-tail trim

A 10x or 5′ RACE read runs on into the constant region, whose Ig domains push HMMER past its filters: `hmmer` took 1.53 s on 1,000 heavy-chain translations against 0.65 s on their V–J part alone (one core). So each translation is cut 20 residues past its last match of `[WF][GA].G..[LVIF]`: the J motif at IMGT 118–121, then FWR4's hydrophobic residue at 124.

- **The last match**, so an scFv keeps its second domain.
- **Anchored on FWR4.** A missed cut costs time, but a cut inside the domain drops everything after it, so the motif must not match V genes. Over a vertebrate + TCR build (2,056 V and 381 J alleles, 14 species):

  | Motif | IG J | TR J | V alleles matched |
  | --- | --- | --- | --- |
  | `[WF]G.G` | | | 8 of 479 human alone (IGHV4-34 FR1 `QQWGAGLL`) |
  | `[WF]G.G[TS]` | 131/131 | 146/163 | 13: mouse IGHV2 and trout IGHV11/14 CDR2 `IWG.GS` |
  | `[WF][GA].G..[LVIF]` (used) | 131/131 | 162/163 | 0 |

  On mouse reads, `[WF]G.G[TS]` changed 86 of 25,652 against no cut, mostly IGHV2, losing the domain on 30 and changing the junction on 48; the motif used changed 9, none in its junction.
- **20 residues.** FWR4 ends ten past IMGT 118. A 14-residue tail truncated FWR4 on one of 6,000 reads, where a mutated J motif moved the cut; 20 and 30 changed nothing, and 20 is cheaper.
- **Kept only when it keeps the frame's score.** A read whose own J motif is mutated away (`FGGG` to `LGGG`) has its last match elsewhere: in the 5′ UTR, which cut the whole domain off and sent a wrong frame on, or in an FR3 that somatic mutation turned into a match (`FGSGTQF`), which cut CDR3 off. So each cut frame is also scored whole, and a cut that scores lower is dropped. A prefix that holds the best segment scores exactly the same, so no threshold is involved. On full-length 10x reads (Jaffe 1279049 with ERR220445, 180,960 reads), every cut of IgBLAST's frame scored the same as the whole frame but 12, and 9 of those lost 13–49 bits. Over ten other Jaffe 2022 samples (185,768 reads), this gave 37 reads a domain that had none, restored FWR4's end on one and CDR3 on another, and lost none, on `hmmer` and `nw` alike. It costs ~8% of the frame choice and ~2.5% of `number()` on `hmmer` (20,000 reads, 10 cores).

On 6,000 held-out human reads the trim lost no domain and moved none to a worse frame, and six 5′-truncated reads gained a domain; on the TCR reads it changed nothing. Most shark J genes lack the motif, so shark reads are seldom cut and pay the constant region's cost.

## Speed

Measured on a 10-core laptop: 20,000 full-length 10x reads (Jaffe 1279053, heavy and light, each with leader and CH1/CL start), V/J calls, every core, five alternating runs in one session (medians; spread 3–15%). The amino-acid baseline is the same reads as IgBLAST's V-J translation, so the gap is the cost of reading nucleotides.

| Backend | `number()`, reads | `number()`, amino acids | `annotate()`, reads | `annotate()`, amino acids |
| --- | --- | --- | --- | --- |
| `hmmer` | 7,500 reads/s | 15,800 seq/s | 6,000 reads/s | 12,500 seq/s |
| `nw` | 9,400 reads/s | 17,600 seq/s | 7,700 reads/s | 14,000 seq/s |

Against `igblastn`, on the same 20,000 reads and a database of human IG only (`benchmarks/qualitative/nucleotide_input_eval.py speed`, medians of three): `hmmer` 7,700 reads/s, `nw` 10,200, `igblastn` 660. `igblastn` there runs as fast as ten single-threaded `igblastn` processes started by hand. Its ~1,000 seq/s in [performance.md](performance.md) is for heavy chains without a leader or constant region. Most of the gap to the amino-acid baseline is the frame choice in the parent (~1 s per 20k reads with 10 threads: translation 0.2 s, trim 0.2 s, scoring the rest) and the longer sequences aligned (a 5' leader, ~20 residues past J). The nucleotide alignment fields and codon-level V/J/D calls add about 10% on `hmmer` and 15% on `nw` over calling the same reads on amino acids alone. One dataset and one machine: a 5'-truncated library has no leader or constant region to pay for, and a pool narrower than 10 workers makes the parent's share smaller.

## Limits

- **Frameshifts.** A read with an indel is numbered in one frame. One nucleotide deleted at IMGT 45, 110 or 122 of 2,000 clean full-length 10x heavy chains (Jaffe 1279053; `benchmarks/qualitative/nucleotide_input_eval.py frameshift`) gave:
  - in FR2 (IMGT 45): the junction is kept; 86.8% carry `stop_codon=T`, 13.2% look clean;
  - in CDR3 (IMGT 110, 1,805 reads): 81.2% lose the junction (`cdr3_partial`). 17.7% get a different junction with `productive=T`: past the deletion the out-of-frame J offers a W taken for IMGT 118. All but one of those have J identity under 0.7, which no intact read has (a cut-off read off these same reads), and 89% are flagged `fwr4_short`; filter on `j_aa_identity` where frameshifts are common;
  - in FR4 (IMGT 122): the junction is kept and every read is flagged `fwr4_short`.

  IgBLAST aligns nucleotides and reports such reads as non-productive. Use `igblastn` where frameshifts matter, e.g. on 454 data.
- **Indels as IMGT places them.** A CDR a codon shorter than its germline gets its gap where IMGT numbering puts it, mid-CDR, in `sequence_alignment` and the CIGARs; IgBLAST puts it wherever its alignment scores best, so the two can place the same indel a few codons apart. Mutations and `productive` stay amino-acid level.
- **A read whose FWR4 is mutated past the J motif** can be cut a few residues short of FWR4's end when the ungapped score does not reach that far: 7 of 25,652 mouse reads, none of 35,622 TCR or 6,000 human ones. It comes out `fwr4_short`, junction intact.
- **Shark reads are seldom cut**, as most shark J genes lack the motif (see [J-tail trim](#j-tail-trim)). That costs time, not correctness. No shark nucleotide reads were tested.
