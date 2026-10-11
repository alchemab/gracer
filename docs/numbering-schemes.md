# Numbering Schemes

| Scheme | Chains | Notes |
| --- | --- | --- |
| IMGT | All (IG + TR) | 128 positions; structurally equivalent across all receptor types |
| Chothia | IG only | Insertions placed at CDRH1 per Chothia definition |
| Kabat | IG only | Classic Kabat insertion placement |
| Martin | IG only | Enhanced Chothia; framework insertion positions differ from Chothia |
| AHo | All (IG + TR) | 149 positions; insertion codes only for loops longer than AHo provides for |

## Region boundaries

A numbering scheme says where each residue sits; a CDR definition says which
positions count as CDR. The two are separate conventions, and any definition
can be paired with any numbering. gracer pairs them as below (inclusive
endpoints; defined in `gracer/annotation/regions.py`, `_REGION_DEFS`, and pinned
against their published sources by `tests/test_region_definitions.py`).

| Scheme | Chain | FWR1 | CDR1 | FWR2 | CDR2 | FWR3 | CDR3 | FWR4 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| IMGT | H / L | 1–26 | 27–38 | 39–55 | 56–65 | 66–104 | 105–117 | 118–128 |
| Chothia | H | 1–25 | 26–32 | 33–51 | 52–56 | 57–95 | 96–101 | 102–113 |
| Chothia | L | 1–25 | 26–32 | 33–49 | 50–52 | 53–90 | 91–96 | 97–109 |
| Chothia-legacy | H | 1–25 | 26–32 | 33–51 | 52–56 | 57–94 | 95–102 | 103–113 |
| Chothia-legacy | L | 1–23 | 24–34 | 35–49 | 50–56 | 57–88 | 89–97 | 98–109 |
| Kabat | H | 1–30 | 31–35 | 36–49 | 50–65 | 66–94 | 95–102 | 103–113 |
| Kabat | L | 1–23 | 24–34 | 35–49 | 50–56 | 57–88 | 89–97 | 98–107 |
| Martin | H | 1–25 | 26–35 | 36–49 | 50–58 | 59–94 | 95–102 | 103–113 |
| Martin | L | 1–23 | 24–34 | 35–49 | 50–56 | 57–88 | 89–97 | 98–109 |
| AHo | H / L | 1–25 | 26–42 | 43–57 | 58–77 | 78–106 | 107–138 | 139–149 |

Insertion positions (`31A`, `31B`, …) take the region of their base position,
so a Kabat CDRH1 with insertions at 35A–35C is wholly CDRH1, and a Chothia
CDRH3 with a 100A–100Z cluster is wholly CDRH3.

**Chothia.** The Chothia CDR definition has drifted across the literature:
Chothia & Lesk (1987), Al-Lazikani et al. (1997), the Martin/AbNum
implementation on bioinf.org.uk, and North, Lehmann & Dunbrack (2011) all
publish slightly different loop boundaries, and some pipelines apply
Chothia-like spans on IMGT numbering. `chothia` follows the definitions on
bioinf.org.uk/abs/info.html, which that page revised on 28 June 2021 to a
consensus across the Chothia papers: CDR-H1 26–32, CDR-H2 52–56, CDR-H3 96–101,
CDR-L1 26–32, CDR-L2 50–52, CDR-L3 91–96. The interpretation it superseded,
Al-Lazikani et al.'s structural loops for CDR-H1/H2 with the Kabat-coincident
spans for CDR-H3 and the whole light chain, is available as `chothia_legacy`,
because much existing tooling still outputs it (AbNumber 0.4.4 and
ANARCI-derived pipelines generally do; immunum 1.3.1 tracks the current
definition). `chothia_legacy` numbers identically to `chothia`; only the region
boundaries differ.

**Martin.** `martin` uses the AbM definitions (CDR-H1 26–35, CDR-H2 50–58,
CDR-H3 95–102, and the Kabat-coincident light chain), AbM being Martin's own
antibody-modelling package. bioinf.org.uk lists no Martin CDR definition, since
Martin is a numbering convention, so AbM is the pairing its author's tooling
implies. Martin and Chothia numbering differ only in where framework insertions
fall within FWR3.

**AHo.** No canonical CDR definition exists for AHo: AbNumber declines to
define one, and gracer, AntPack and immunum each choose differently. With the
definitions above, immunum's Chothia, Martin, Kabat and IMGT region strings
match gracer's.

**Why ANARCI's spans differ.** ANARCI outputs no region annotation. The
per-scheme CDR spans in its `schemes.py` are *renumbering* blocks, the ranges
over which insertions and deletions are placed, not region boundaries; ANARCI
renumbers Chothia CDRH3 over 93–102, where gracer's CDRH3 region is 96–101.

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
