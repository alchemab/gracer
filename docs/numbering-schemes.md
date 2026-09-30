# Numbering Schemes

| Scheme | Chains | Notes |
| --- | --- | --- |
| IMGT | All (IG + TR) | 128 positions; structurally equivalent across all receptor types |
| Chothia | IG only | Insertions placed at CDRH1 per Chothia definition |
| Kabat | IG only | Classic Kabat insertion placement |
| Martin | IG only | Enhanced Chothia; framework insertion positions differ from Chothia |
| AHo | All (IG + TR) | 149 positions; insertion codes only for loops longer than AHo provides for |

## Long CDRs and insertion codes

A CDR longer than the scheme's positions takes insertion codes: `A`–`Z`, then
`AA`, `BB` … `ZZ`, so 52 per insertion site. The codes follow sequence order:
`100Z` is followed by `100AA`, not `100A` by `100AA`.

The limit that matters in practice is CDR3. Chothia, Kabat and Martin put
every CDR3 insertion on one position (H100, L95); AHo uses one position too, but
has more base positions. IMGT splits its insertions between 111 and 112. The
longest CDR3 each scheme can number, as an IMGT-defined CDR3 (IMGT 105–117,
the junction minus its two anchors), is:

| Scheme | Heavy | Light |
| --- | --- | --- |
| IMGT | 117 | 117 |
| AHo | 84 | 84 |
| Chothia / Kabat / Martin | 62 | 61 |

Most repertoires never get close. HIV bnAbs reach about 40, and bovine ultralong
CDR3s about 60–70, so some of those cross the Chothia/Kabat/Martin limit.

When a domain exceeds its scheme's limit, the scheme declines it. The domain is
left out of `SequenceResult.domains` and counted in
`SequenceResult.unnumbered_domains`. A sequence with no other domain is written
as an `annotated=F` row, with `top_score` kept. gracer prints a one-time notice
naming the scheme. Re-run with `-s imgt` to number these sequences.

No published scheme defines codes beyond single letters: Kabat's tables go up to
H100K. Continuing with `AA`–`ZZ` matches AntPack's Kabat and Martin numbering.
ANARCI declines these CDR3s instead; see
[ANARCI to GRACER](anarci-to-gracer.md#long-cdr3s-are-numbered-with-two-letter-insertion-codes).
IMGT itself writes its insertions as `111.1`, `112.1` …; gracer, like ANARCI and
AntPack, writes the same positions as `111A`, `112A` ….
