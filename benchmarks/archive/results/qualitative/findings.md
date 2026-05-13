# Qualitative Backend Comparison — Findings

**Dataset:** ERR220445_Heavy_Bulk.csv.gz (OAS, human PBMC, bulk unsorted B cells)  
**Sequences:** first 10,000 from `sequence_alignment_aa` column  
**Scheme:** IMGT, heavy chain only  
**Tools:** AirrNARCI-hmmer, AirrNARCI-nw, ANARCI, antpack, immunum

---

## 1. Dataset characteristics

~58% of sequences lack FWR1 and CDR1 — they start from FWR2 or later. This is a known artefact of bulk BCR amplicon sequencing where primers do not capture the full V region. All HMM-based tools (HMMER, ANARCI) correctly leave FWR1 empty for these; profile_nw and immunum partially force-fill FWR1 from whatever residues are available.

| Tool            | Numbered | FWR1 present | FWR4 present | V call | V call score |
|-----------------|----------|--------------|--------------|--------|--------------|
| AirrNARCI-hmmer | 9,954    | 5,787        | 9,458        | 9,954  | 9,954        |
| AirrNARCI-nw    | 9,980    | 5,810        | 9,953        | 9,980  | 9,980        |
| ANARCI          | 9,984    | 5,789        | 9,506        | 9,984  | 9,984        |
| antpack         | 5,134    | 5,134        | 5,134        | 5,134  | 5,134        |
| immunum         | 9,912    | 5,745        | 9,898        | 0      | 0            |

---

## 2. Which backend is biologically correct?

### Initial comparison (misleading)

Comparing AirrNARCI-hmmer vs AirrNARCI-nw on region annotations, using antpack and immunum as reference, showed profile_nw agreeing with antpack/immunum 37× more often than hmmer (2,365 vs 63 region comparisons). This appeared to favour NW strongly.

**This result was confounded by shared algorithmic bias.** antpack and immunum both use variants of semi-global alignment — the same family as profile_nw. Majority vote among tools that share a methodology is not ground truth.

### ANARCI comparison (more informative)

Using pre-computed ANARCI numbering from the OAS file as reference (independent gold standard; ANARCI is the field-standard tool and also HMM-based):

| Verdict | Count | % of region disagreements |
|---------|-------|--------------------------|
| HMMER agrees with ANARCI | 1,854 | 56.9% |
| Neither agrees with ANARCI | 997 | 30.6% |
| NW agrees with ANARCI | 404 | 12.4% |

HMMER agrees with ANARCI 4.6× more often than profile_nw. The dominant region is FWR1 (1,162 HMMER wins vs 1 NW win): HMMER and ANARCI both correctly leave FWR1 empty for N-terminally truncated sequences; NW stuffs residues in.

---

## 3. Sequencing artefact handling

Many OAS sequences have non-J artefact tails at the C-terminus — e.g. `...SPSPQ`, `...PGHRLL`, `...IGRPGAKGPRSRLL` — resulting from sequencing errors or read-through beyond the J region. Tools split into two groups in how they handle these:

**Strict (stop at HMM boundary):** AirrNARCI-hmmer, ANARCI, antpack  
**Permissive (consume artefact tail into FWR4):** AirrNARCI-nw, immunum

Quantification on the 10K sequences:

| Pattern | Count |
|---------|-------|
| NW assigns FWR4, HMMER correctly withholds | 496 |
| NW FWR4 >3 AA longer than HMMER (partial artefact absorption) | 647 |
| HMMER CDR3 <5 AA (truncated at artefact boundary), NW CDR3 normal-length | 52 |

Example artefact FWR4 values assigned by NW and immunum but not by HMMER or ANARCI:
`WAREPWSPSPQ`, `GAREPWSPSPQ`, `WGQGPRSPSP`, `PGHRLL`, `IGRPGAKGPRSRLL`

**Practical consequence:** HMMER's missing FWR4 or short CDR3 are reliable quality signals. Sequences with absent or very short FWR4/CDR3 can be filtered out confidently. NW and immunum make these artefact sequences look valid, silently contaminating downstream analysis.

---

## 4. antpack behaviour

antpack failed on 4,866/10,000 sequences (48.7%), all with the error `Unexpected AA at conserved position`. This is expected: antpack requires conserved residues at fixed IMGT positions (e.g. Cys23, Trp41). Sequences that start from FWR2 or later are missing these anchors and fail entirely.

When antpack does number a sequence it behaves like HMMER — strict, refusing to assign FWR4 to artefact tails. Of the 496 artefact sequences (where NW assigns FWR4 but HMMER withholds), antpack assigned FWR4 to only 52 (10.5%).

**antpack is therefore unsuitable for incomplete repertoire sequences** (amplicon data, partial assemblies). It is well-suited to curated full-length sequences such as therapeutics.

---

## 5. HMMER false negatives

30 sequences are numbered by ANARCI but not by AirrNARCI-hmmer. 24 of these have canonical FWR4 (`WGQGTLVTVSS`, `WGQGTTVTVSS`, etc.) and are saved in `hmmer_missed_fwr4.csv`. The CDR3 lengths are normal (median 14 AA, range 8–29) — CDR3 length is not the cause of failure.

AirrNARCI-hmmer never succeeds where ANARCI fails (0 such cases), confirming the gap is one-directional.

Two distinct root causes explain the 30 failures:

**1. Bitscore threshold too strict for N-terminally truncated sequences (~24 cases)**  
These sequences are missing FWR1 and often CDR1 — they start from FWR2 or later. The HMMER alignment has fewer positions to score against, so the total bitscore falls below AirrNARCI's acceptance threshold even though the aligned portion is genuine. ANARCI (also HMM-based) passes them, suggesting its threshold or HMM scoring is more tolerant of partial input. AirrNARCI's NW backend also recovers most of these (24/30) because profile alignment does not apply a hard bitscore cutoff.

**2. OGRDB vs IMGT GENE-DB coverage (~6 cases)**  
The remaining sequences fail with both AirrNARCI backends (HMMER and NW) but are numbered by ANARCI. These are cases where no OGRDB allele scores well enough against the sequence, but an IMGT GENE-DB allele does. The two databases have different allele sets and different germline sequence representations; a sequence well-covered in one may be marginal in the other.

The false-negative rate is ~0.3% of the dataset — small but worth noting for applications that need complete coverage. A NW fallback on HMMER-unnumbered sequences would recover the threshold-limited cases without introducing the artefact problem described in section 3.

---

## 6. immunum germline calls

immunum's basic `Annotator` API does not return V/J gene calls. A separate API or additional configuration would be needed for germline assignment.

---

## Summary

| Property | AirrNARCI-hmmer | AirrNARCI-nw | ANARCI | antpack | immunum |
|----------|----------------|--------------|--------|---------|---------|
| Handles N-terminal truncation | ✓ | ✓ | ✓ | ✗ | ✓ |
| Rejects C-terminal artefacts | ✓ | ✗ | mostly ✓ | ✓ | ✗ |
| Agreement with ANARCI | high | low | — | high (when runs) | low |
| V/J germline calls | ✓ | ✓ | ✓ | ✓ | ✗ |
| FWR4 false negative rate | ~5% | ~0.3% | ~5% | 0% (when runs) | ~0.1% |
| Suitable for raw repertoire data | ✓ | caution | ✓ | ✗ | caution |

**Bottom line:** For raw repertoire data, the HMMER backend is the more reliable choice. Its strictness acts as an implicit quality filter — artefact sequences surface as missing or short FWR4/CDR3 and can be removed. The ~0.3% false-negative rate has two causes: a bitscore threshold that is too strict for N-terminally truncated sequences (recoverable with a NW fallback), and OGRDB allele coverage gaps relative to IMGT GENE-DB. profile_nw's higher completion rate comes at the price of silently annotating artefacts as valid sequence.
