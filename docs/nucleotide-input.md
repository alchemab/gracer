# Nucleotide Input

`--nucleotide` (`nucleotide=True` in Python) numbers nucleotide reads on the `hmmer` and `nw` backends. Each read is translated in its six frames, and the frame that scores best against the profiles is aligned and numbered as an amino-acid sequence. Everything the amino-acid route gives is available: every scheme and CDR definition, multi-domain constructs, V/J/D calls, mutations. No IgBLAST binaries are needed. Speed is under [Speed](#speed).

```bash
gracer annotate reads.fasta --nucleotide -a -r -o out.tsv
gracer annotate airr.tsv --nucleotide -c sequence -a      # AIRR table: the reads are in 'sequence'
```

```python
from gracer import number

results = number(reads, nucleotide=True, assign_germline=True)
results[0].frame  # 0-2 forward, 3-5 reverse complement
results[0].translation  # what the domains' start/end index
```

As with `igblastn`, a TSV/CSV/Parquet input is read from `sequence_aa` unless `--sequence-column` names another column. `--backend igblastn` reads nucleotides already and ignores the flag; `igblastp` refuses it.

## What it does

1. **Translate.** Each read is translated in frames 0-2 (offsets 0-2 on the read) and 3-5 (the same on its reverse complement), whole codons only. A codon with an ambiguity code (`N`, `R`, `Y`, …) translates to `X`. A read with any character outside the IUPAC nucleotide codes (a gap, a digit, `*`) is not translated and comes out unannotated, with a warning. Reads are capped at 6,000 nt, not the 2,000-residue cap.
2. **Cut past J.** Each translation is cut 20 residues past its last J motif, `[WF]G.G[TS]` (IMGT 118-122). This is skipped under `--assign-c-gene`, since C calls read the constant region. See [J-tail trim](#j-tail-trim).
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
| `v_aa_identity`, … | Amino-acid, as on every protein backend; `v_identity` stays empty |

An unannotated read is echoed in `sequence`, unoriented. On the Python side, `SequenceResult.sequence` is the read as given, `frame` the frame, `translation` its translation and `rev_comp` whether it was reverse-complemented. The domains' `start`/`end` index `translation`.

## Frame choice

The reference frame below is the one whose translation contains IgBLAST's `sequence_alignment_aa`, from the OAS data units. Agreement therefore measures agreement with IgBLAST, not ground truth. `v_sequence_start` cannot serve as the reference: IgBLAST's V alignment can start mid-codon. Three kinds of library were used: full-length 10x reads (Jaffe 2022, heavy and light), 5'-truncated MiSeq reads (Rubelt 2016) and 454 reads (Bashford-Rogers).

- **Exploration** (7,494 reads with a reference: Jaffe 1279049, Rubelt SRR2905655 IGHG and IGHA, Bashford ERR220445). The best-scoring frame was IgBLAST's on 7,493. IgBLAST's frame scored at least 33.5 (median 66). The best wrong frame scored 19.9 at the 95th percentile, 27.6 at the 99th and 45.8 at most.
- **Top frame only, or a margin?** Aligning every frame within 10 of the best and keeping the higher-scoring alignment changed 1 read in 13,500 (exploration and held out together), against aligning all six frames. That read's two frames scored 2.2 apart, and the top one gave no domain, so it comes out unannotated rather than misnumbered. The margin kept more than one frame on that read alone, so it was dropped. One frame per read lets each read go through the backend once, with no per-read regrouping.
- **Held out** (6,000 reads: Jaffe 1279053, Rubelt SRR2905697 IGHG, ERR3004231 light). Top-frame output was identical to aligning all six frames, on `hmmer` and `nw`.

## J-tail trim

A 10x or 5' RACE read runs on into the constant region. CH1 and CL are Ig domains, so they push HMMER past its filters: with the frame known, `hmmer` on the full translations of 1,000 heavy-chain reads took 1.53 s, against 0.65 s on their V-J translations, one core. The cut removes most of that.

- **The last motif, not the first,** so an scFv keeps its second domain.
- **The T/S.** The looser `[WF]G.G` matched 8 of 479 human IG V alleles, all IGHV4-34 (FR1 `QQWGAGLL`). On a read whose J motif was mutated, the cut fell in FR1 and a 158-bit domain vanished. `[WF]G.G[TS]` matches all 33 human IG J alleles and no V. TRBJ2-2 is `FGEGS`, hence the S.
- **20 residues.** FWR4 ends ten residues after IMGT 118. On the exploration set (6,000 reads), 14 truncated FWR4 on one read: its J motif was mutated (`WGQGIL`), so the cut fell after a `FGSGS` in CDR3. 20 and 30 changed nothing. 20 is the cheaper.
- **Held out** (6,000 reads). No read lost a domain or moved to a worse frame. Six 5'-truncated reads gained a domain in IgBLAST's frame (2 on `hmmer`, 4 on `nw`). One `hmmer` numbering changed with the same span and junction (bit-score 135 to 136).

## Speed

Measured on a 10-core laptop: 20,000 full-length 10x reads (Jaffe 1279053, heavy and light, each with leader and CH1/CL start), V/J calls, every core, five alternating runs in one session (spread under 5%). The amino-acid baseline is the same reads as IgBLAST's V-J translation, so the gap is the cost of reading nucleotides.

| Backend | `number()`, reads | `number()`, amino acids | `annotate()`, reads | `annotate()`, amino acids |
| --- | --- | --- | --- | --- |
| `hmmer` | 7,800 reads/s | 15,400 seq/s | 7,000 reads/s | 12,000 seq/s |
| `nw` | 10,500 reads/s | 15,700 seq/s | 8,300 reads/s | 13,400 seq/s |

`igblastn` runs at ~1,000 seq/s with germline calls ([performance.md](performance.md)); it was not re-measured on these reads. Most of the gap to the amino-acid baseline is the frame choice in the parent (~1 s per 20k reads with 10 threads: translation 0.2 s, trim 0.2 s, scoring the rest) and the longer sequences aligned (a 5' leader, ~20 residues past J). One dataset and one machine: a 5'-truncated library has no leader or constant region to pay for, and a pool narrower than 10 workers makes the parent's share smaller.

## Limits

- **Frameshifts.** A read with an indel is numbered in one frame. Simulated single-nucleotide deletions in ~2,000 in-frame reads per site gave:
  - in FR2 (IMGT 45): the downstream frame numbers as a 5'-truncated domain, with the right junction and J; 88% carry `stop_codon=T`, 12% look clean;
  - in CDR3 (IMGT 110): the V frame is kept and J is lost, so the junction is mostly empty (`cdr3_partial`); ~3.7% get a different junction, most with `productive=T`;
  - in FR4 (IMGT 122): the junction is intact and every read is flagged `fwr4_short`.

  IgBLAST aligns nucleotides and reports such reads as non-productive. Use `igblastn` where frameshifts matter, e.g. on 454 data.
- **No nucleotide alignment.** Identities, mutations and `productive` are amino-acid level. There is no `sequence_alignment`, CIGAR or nucleotide `junction`. Synonymous-only alleles are not told apart.
- **J motif checked on human IG only.** TCR and other species' J genes have not been checked against `[WF]G.G[TS]`. A J without the motif is not cut, which costs time, not correctness. A V carrying it would be cut inside the domain, as IGHV4-34 was with the looser motif.
