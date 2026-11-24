# Nucleotide Input

`--nucleotide` (`nucleotide=True` in Python) numbers nucleotide reads on the `hmmer` and `nw` backends. Each read is translated in its six frames, and the frame that scores best against the profiles is aligned and numbered as an amino-acid sequence. Everything the amino-acid route gives is available: every scheme and CDR definition, multi-domain constructs, V/J/D calls, mutations. No IgBLAST binaries are needed. Speed is under [Speed](#speed).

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
2. **Cut past J.** Each translation is cut 20 residues past its last J motif, `[WF][GA].G..[LVIF]` (IMGT 118-121, then FWR4's first hydrophobic residue at 124). This is skipped under `--assign-c-gene`, since C calls read the constant region. See [J-tail trim](#j-tail-trim).
3. **Choose the frame.** Each frame is scored with the pre-classifier's ungapped scorer ([how_it_works.md](how_it_works.md#chain-class-pre-classification)), best over the profiles the run aligns against. The best frame goes on, and only that one. A stop codon or `X` breaks an ungapped segment, so a wrong frame, full of stops, scores low. See [Frame choice](#frame-choice).
4. **Number.** The chosen frame's cut translation goes through the backend and Phase 2 unchanged.

Steps 1-3 run in the parent, as the `hmmer` pre-classifier does, one slice or batch at a time so the workers align the previous one meanwhile. The workers get each translation with its read and frame, and attach them to the results after Phase 2. Choosing frames in the workers instead was measured and rejected: faster on `nw` (`number()` 1.97 against 2.44 s per 20k reads, before slicing), slower on `hmmer` (`annotate()` 3.18 against 2.97 s), and it loaded numba (~44 MB) into every `hmmer` worker.

## Output

| Column | Value |
| --- | --- |
| `sequence` | The read, reverse-complemented when the frame is on the reverse strand |
| `rev_comp` | `T` for frames 3-5 |
| `sequence_aa` | The chosen frame's full translation, constant region included |
| `sequence_aa_start`, `sequence_aa_end` | The domain in `sequence_aa`, as for amino-acid input |
| `v_sequence_start`, `j_sequence_end` | The domain's first and last nucleotide in `sequence`, 1-based. They span the whole codons of `sequence_aa_start` to `sequence_aa_end` |
| `junction`, `junction_length` | With `--regions`: the codons of `junction_aa` in `sequence`, and their count |
| `v_aa_identity`, … | Amino-acid, as on every protein backend; `v_identity` stays empty |

An unannotated read is echoed in `sequence`, unoriented. On the Python side, `SequenceResult.sequence` is the read as given, `frame` the frame, `translation` its translation and `rev_comp` whether it was reverse-complemented. The domains' `start`/`end` index `translation`.

## Frame choice

The reference frame below is the one whose translation contains IgBLAST's `sequence_alignment_aa`, from the OAS data units. Agreement therefore measures agreement with IgBLAST, not ground truth. `v_sequence_start` cannot serve as the reference: IgBLAST's V alignment can start mid-codon. Three kinds of library were used: full-length 10x reads (Jaffe 2022, heavy and light), 5'-truncated MiSeq reads (Rubelt 2016) and 454 reads (Bashford-Rogers).

- **Exploration** (7,494 reads with a reference: Jaffe 1279049, Rubelt SRR2905655 IGHG and IGHA, Bashford ERR220445). The best-scoring frame was IgBLAST's on 7,493. IgBLAST's frame scored at least 33.5 (median 66). The best wrong frame scored 19.9 at the 95th percentile, 27.6 at the 99th and 45.8 at most.
- **Top frame only, or a margin?** Aligning every frame within 10 of the best and keeping the higher-scoring alignment changed 1 read in 13,500 (exploration and held out together), against aligning all six frames. That read's two frames scored 2.2 apart, and the top one gave no domain, so it comes out unannotated rather than misnumbered. The margin kept more than one frame on that read alone, so it was dropped. One frame per read lets each read go through the backend once, with no per-read regrouping.
- **Held out** (6,000 reads: Jaffe 1279053, Rubelt SRR2905697 IGHG, ERR3004231 light). Top-frame output was identical to aligning all six frames, on `hmmer` and `nw`.
- **TCR** (35,622 OTS paired reads, alpha and beta, Wang 2024: the five `ots_paired` files; human TR germlines). The best-scoring frame was IgBLAST's on every read. IgBLAST's frame scored at least 33.1 (median 52); the best wrong frame at most 26.9. `hmmer` annotated all 35,622 and `nw` 35,620, every one in IgBLAST's frame, with `junction_aa` equal to OTS's on every annotated read. `nw`'s two misses score just under its threshold on IgBLAST's own translation too (TRAJ35 with an uncommon TRAV; `hmmer` 80-82 bits).
- **Mouse** (25,652 C57BL/6 heavy-chain reads, Greiff 2017 ERR1759628-36, 3,000 a unit; mouse germlines). The best-scoring frame was IgBLAST's on all 25,651 with a reference. The best wrong frame reached 38.5, closer than on human or TCR reads, but never won. `junction_aa` equalled OAS's on 96.1% (`hmmer`), against 95.5% for `hmmer` on IgBLAST's own V-J translation of the same reads. Where the two routes disagree, OAS sides with the nucleotide route 166 to 22: IgBLAST's translation often stops a few residues into J, leaving the amino-acid route no FWR4.

## J-tail trim

A 10x or 5' RACE read runs on into the constant region. CH1 and CL are Ig domains, so they push HMMER past its filters: with the frame known, `hmmer` on the full translations of 1,000 heavy-chain reads took 1.53 s, against 0.65 s on their V-J translations, one core. The cut removes most of that.

- **The last motif, not the first,** so an scFv keeps its second domain.
- **The motif.** A missed cut costs time; a wrong cut costs correctness. A match inside the domain is the last match only when the J's own motif has been mutated away, but then the cut drops everything after it. So the motif is anchored on FWR4 rather than kept short. Over a vertebrate + TCR build (2,056 V and 381 J alleles; 14 species):

  | Motif | IG J | TR J | V matched |
  | --- | --- | --- | --- |
  | `[WF]G.G` | | | 8 of 479 human alone (IGHV4-34 FR1 `QQWGAGLL`) |
  | `[WF]G.G[TS]` (first choice) | 131/131 | 146/163 | 13: mouse IGHV2 and trout IGHV11/14 CDR2 `IWG.GS` |
  | `[WF][GA].G..[LVIF]` (used) | 131/131 | 162/163 | 0 |

  `[TS]` missed the TCR Js with I or A at 122 (TRAJ56 `FGKGI`, TRDJ3 `FGTGI`) and TRGJ's `FAEGT`, hence `[GA]` and the free 122. Shark IGHJ mostly lack the motif either way (29-30 of 87), so shark reads are seldom cut and pay the constant region's cost. On reads, the anchored motif changed nothing on the 6,000 held-out human reads below (it cut 96.8% of them, `[WF]G.G[TS]` 94.2%). It changed 2 of 3,000 bactrian camel reads (SRR3544217, SRR3544219), both for the better: their J motif was mutated (`RGQG`, `CAQG`), and `[WF]G.G[TS]` cut at a `WGVGS`/`WGCGS` in the long CDR3, truncating FWR4 on one and giving the other a wrong junction (`CAWRFWG`; IgBLAST's and the anchored motif's is `CAWRFWGCGSWWDASSVHYC`).
- **20 residues.** FWR4 ends ten residues after IMGT 118. On the exploration set (6,000 reads), 14 truncated FWR4 on one read: its J motif was mutated (`WGQGIL`), so the cut fell after a `FGSGS` in CDR3. 20 and 30 changed nothing. 20 is the cheaper.
- **Held out** (6,000 human reads). No read lost a domain or moved to a worse frame. Six 5'-truncated reads gained a domain in IgBLAST's frame (2 on `hmmer`, 4 on `nw`). One `hmmer` numbering changed with the same span, residues, CDR1 string, calls and junction (bit-score 135.0 to 135.9): a 5'-truncated read starting inside CDR1 in a stretch unlike its V germline (`ITLCGG` for IGHV3-30's `SGFTF`), which IgBLAST leaves unaligned. Its ten CDR1 residues sit at 28-38 with a gap at 31 when cut, at 29-38 when not. That is HMMER's length model moving the path through an ambiguous stretch; neither placement can be checked against the germline there.

- **TCR and mouse reads** (as under [Frame choice](#frame-choice)). TCR: the motif cut 99.0% of reads (`[WF]G.G[TS]` 97.2%), and results were identical to cutting nothing. Mouse: `[WF]G.G[TS]` changed 86 reads against cutting nothing, 82 of them IGHV2 (7% of the 1,173 IGHV2 reads), losing the domain on 30 and changing the junction on 48: the CDR2 match the germline scan predicted. The anchored motif changed 9, none IGHV2, and none in its junction. Each had an FWR4 mutated past matching (`WGKRTTVTV`, `EGRGTVVTVSA`, `GGKGTLSTALA`), so the last match came earlier and the cut fell 1-7 residues short of FWR4's end; all nine come out `fwr4_short`. A 30-residue tail would keep them, at ~14% more `hmmer` time on every read, so the tail stays 20.

## Speed

Measured on a 10-core laptop: 20,000 full-length 10x reads (Jaffe 1279053, heavy and light, each with leader and CH1/CL start), V/J calls, every core, five alternating runs in one session (spread under 5%). The amino-acid baseline is the same reads as IgBLAST's V-J translation, so the gap is the cost of reading nucleotides.

| Backend | `number()`, reads | `number()`, amino acids | `annotate()`, reads | `annotate()`, amino acids |
| --- | --- | --- | --- | --- |
| `hmmer` | 7,800 reads/s | 15,400 seq/s | 7,000 reads/s | 12,000 seq/s |
| `nw` | 10,500 reads/s | 15,700 seq/s | 8,300 reads/s | 13,400 seq/s |

Against `igblastn`, on the same 20,000 reads and a human IG database (`benchmarks/qualitative/nucleotide_input_eval.py speed`, medians of three): `hmmer` 8,705 reads/s, `nw` 11,540, `igblastn` 403. `igblastn` there runs as fast as ten single-threaded `igblastn` processes started by hand. Its ~1,000 seq/s in [performance.md](performance.md) is for heavy chains without a leader or constant region. Most of the gap to the amino-acid baseline is the frame choice in the parent (~1 s per 20k reads with 10 threads: translation 0.2 s, trim 0.2 s, scoring the rest) and the longer sequences aligned (a 5' leader, ~20 residues past J). One dataset and one machine: a 5'-truncated library has no leader or constant region to pay for, and a pool narrower than 10 workers makes the parent's share smaller.

## Limits

- **Frameshifts.** A read with an indel is numbered in one frame. One nucleotide deleted at IMGT 45, 110 or 122 of 2,000 clean full-length 10x heavy chains (Jaffe 1279053; `benchmarks/qualitative/nucleotide_input_eval.py frameshift`) gave:
  - in FR2 (IMGT 45): the junction is kept; 86.8% carry `stop_codon=T`, 13.2% look clean;
  - in CDR3 (IMGT 110, 1,805 reads): 81.2% lose the junction (`cdr3_partial`). 17.7% get a different junction with `productive=T`: past the deletion the out-of-frame J offers a W taken for IMGT 118. All but one of those have J identity under 0.7, which no intact read has (a cut-off read off these same reads), and 89% are flagged `fwr4_short`; filter on `j_aa_identity` where frameshifts are common;
  - in FR4 (IMGT 122): the junction is kept and every read is flagged `fwr4_short`.

  IgBLAST aligns nucleotides and reports such reads as non-productive. Use `igblastn` where frameshifts matter, e.g. on 454 data.
- **No nucleotide alignment.** Identities, mutations and `productive` are amino-acid level. There is no `sequence_alignment` or CIGAR; `junction` is the junction residues' codons, not a germline alignment. Synonymous-only alleles are not told apart.
- **A read whose FWR4 is mutated past the J motif** can be cut a few residues short of FWR4's end: 9 of 25,652 mouse reads, none of 35,622 TCR or 6,000 human ones. It comes out `fwr4_short`, junction intact.
- **Shark reads are seldom cut**, as most shark J genes lack the motif (see [J-tail trim](#j-tail-trim)). That costs time, not correctness. No shark nucleotide reads were tested.
