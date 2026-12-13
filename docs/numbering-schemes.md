# Numbering Schemes

| Scheme | Chains | Notes |
| --- | --- | --- |
| IMGT | All (IG + TR) | 128 positions (129 on TRG J genes with a 12-residue FR4); structurally equivalent across all receptor types |
| Chothia | IG only | Insertions placed at CDRH1 per Chothia definition |
| Kabat | IG only | Classic Kabat insertion placement |
| Martin | IG only | Enhanced Chothia; framework insertion positions differ from Chothia |
| AHo | All (IG + TR) | 149 positions; insertion codes only for loops longer than AHo provides for |

There is no per-scheme HMM, and no scheme is converted from another's output. Every domain is aligned once, to IMGT-frame states. Each scheme, IMGT included, then labels that alignment with its own state map and length rules ([how it works](how_it_works.md#phase-2-numbering)).

## Region boundaries

A numbering scheme says where each residue sits; a CDR definition says which
positions count as CDR. The two are separate conventions, and any definition
can be paired with any numbering. By default GRACER pairs them as below
(inclusive endpoints); `--cdr-definition` picks another pairing.

| Scheme | Chain | FWR1 | CDR1 | FWR2 | CDR2 | FWR3 | CDR3 | FWR4 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| IMGT | H / L | 1–26 | 27–38 | 39–55 | 56–65 | 66–104 | 105–117 | 118–128 |
| IMGT | TRG | 1–26 | 27–38 | 39–55 | 56–65 | 66–104 | 105–117 | 118–129 |
| Chothia | H | 1–25 | 26–32 | 33–51 | 52–56 | 57–95 | 96–101 | 102–113 |
| Chothia | L | 1–25 | 26–32 | 33–49 | 50–52 | 53–90 | 91–96 | 97–108 |
| Chothia-legacy | H | 1–25 | 26–32 | 33–51 | 52–56 | 57–94 | 95–102 | 103–113 |
| Chothia-legacy | L | 1–23 | 24–34 | 35–49 | 50–56 | 57–88 | 89–97 | 98–108 |
| Kabat | H | 1–30 | 31–35 | 36–49 | 50–65 | 66–94 | 95–102 | 103–113 |
| Kabat | L | 1–23 | 24–34 | 35–49 | 50–56 | 57–88 | 89–97 | 98–107 |
| Martin | H | 1–25 | 26–35 | 36–49 | 50–58 | 59–94 | 95–102 | 103–113 |
| Martin | L | 1–23 | 24–34 | 35–49 | 50–56 | 57–88 | 89–97 | 98–108 |
| AHo | H / L | 1–25 | 26–42 | 43–57 | 58–77 | 78–106 | 107–138 | 139–149 |

Insertion positions (`31A`, `31B`, …) take the region of their base position,
so a Kabat CDRH1 with insertions at 35A–35C is wholly CDRH1, and a Chothia
CDRH3 with a 100A–100Z cluster is wholly CDRH3.

**IMGT 129.** FR4-IMGT runs from 118 to at most 129. The alignment stops at
128, so on TRG a filled 128 is followed by 129: the twelfth FR4 residue of
human TRGJP1/TRGJP2 (`FAEGTKLIVTSP`) and mouse TRGJ1–4. Human TRGJ1, TRGJ2
and TRGJP end at 127 and leave 128 empty. Other loci end at 128: their
11-residue J genes fill 128 too, so a filled 128 does not tell them apart from
the one 12-residue J (mouse TRAJ35), whose last residue goes unnumbered. AHo
stops at 149, IMGT 128's place, so it has no position for the residue.

**Chothia.** The Chothia CDR definition has drifted across the literature:
Chothia & Lesk (1987), Al-Lazikani et al. (1997), the Martin/AbNum
implementation on bioinf.org.uk, and North, Lehmann & Dunbrack (2011) all
publish slightly different loop boundaries, and some pipelines apply
Chothia-like spans on IMGT numbering. GRACER offers two, which number
identically and differ only in region boundaries:

- **`chothia`** follows bioinf.org.uk/abs/info.html as revised on 28 June 2021
  to a consensus across the Chothia papers: CDR-H1 26–32, CDR-H2 52–56,
  CDR-H3 96–101, CDR-L1 26–32, CDR-L2 50–52, CDR-L3 91–96. immunum 1.3.1
  tracks it.
- **`chothia_legacy`** is the interpretation that revision superseded:
  Al-Lazikani et al.'s structural loops for CDR-H1/H2, with the
  Kabat-coincident spans for CDR-H3 and the whole light chain. Much existing
  tooling still outputs it (AbNumber 0.4.4 and ANARCI-derived pipelines
  generally do).

**Martin.** `martin` uses the AbM definitions (CDR-H1 26–35, CDR-H2 50–58,
CDR-H3 95–102, and the Kabat-coincident light chain), AbM being Martin's own
antibody-modelling package. bioinf.org.uk lists no Martin CDR definition, since
Martin is a numbering convention, so AbM is the pairing its author's tooling
implies. Martin and Chothia numbering differ only in where framework insertions
fall within FWR3.

**AHo.** No canonical CDR definition exists for AHo: AbNumber declines to
define one, and GRACER, AntPack and immunum each choose differently. With the
definitions above, immunum's Chothia, Martin, Kabat and IMGT region strings
match GRACER's.

**Why ANARCI's spans differ.** ANARCI outputs no region annotation. The
per-scheme CDR spans in its `schemes.py` are *renumbering* blocks, the ranges
over which insertions and deletions are placed, not region boundaries; ANARCI
renumbers Chothia CDRH3 over 93–102, where GRACER's CDRH3 region is 96–101.

## Choosing the CDR definition separately (`--cdr-definition`)

`--cdr-definition` (`cdr_definition=` in the Python API) takes the regions from
a named definition while the numbering stays `--scheme`'s, for example Kabat
CDRs on IMGT numbering:

| Definition | Native numbering | Boundaries |
| --- | --- | --- |
| `imgt` | IMGT | the IMGT row above |
| `kabat` | Kabat | the Kabat rows above |
| `chothia` | Chothia | the Chothia rows above |
| `chothia_legacy` | Chothia | the Chothia-legacy rows above |
| `abm` | Martin | the Martin rows above |
| `contact` | Chothia | H: 1–29, 30–35, 36–46, 47–58, 59–92, 93–101, 102–113; L: 1–29, 30–36, 37–45, 46–55, 56–88, 89–96, 97–108 |
| `north` | IMGT | H: 1–23, 24–40, 41–54, 55–66, 67–104, 105–117, 118–128; L: the same but CDR2 55–69, FWR3 70–104 |

Contact (MacCallum, Martin & Thornton 1996) is the column of that name on
bioinf.org.uk/abs/info.html. It is only a definition: no scheme numbers with it.

North (North, Lehmann & Dunbrack 2011) bounds every CDR by a framework anchor
rather than by loop length. CDR1 and CDR3 start after the disulfide Cys and end
before the conserved Trp (CDR1) or the W/F of WGXG / FGXG (CDR3); CDR2 starts
opposite the end of CDR1, H2 ends before the conserved Tyr, and L2 runs three
residues longer. In Kabat numbering that is H23–H35B, H50–H58, H93–H102 and
L24–L34, L49–L56, L89–L97. As with the other non-IMGT definitions, North
covers antibody chains only, even though its numbering is IMGT's.

IMGT puts insertions only inside its CDRs, which these spans contain, so the
anchors are fixed IMGT positions whatever the loop length. On 9,234
therapeutic, OAS and VHH domains, the IMGT spans and the anchors read off Kabat
or Chothia numbering selected the same residues for every domain, and the loop
lengths fall in the paper's ranges (L1 10–17, L2 8).

A definition's boundaries are positions in its native numbering, and they do not
map to a fixed range in another scheme, because each scheme places a longer
loop's insertions somewhere else (Kabat CDR-H1 grows at 35A/B, Chothia's at
31A/B). So each domain is numbered a second time under the native scheme and
its regions are read from that numbering. The residues are the same; only
their labels differ. Where the native scheme is the output scheme (North on
IMGT, Contact on Chothia), no second pass runs.

Contact uses Chothia numbering, not Kabat. Kabat places the extra residues of
a long CDR-L1 at 27A–F, outside the published L30–L36, while Chothia places
them at 30A–F, inside it. On 9,234 therapeutic, OAS and VHH domains, Contact read
off Kabat numbering gave a different CDR-L1 for 36% of light chains.

What follows the definition: the `*_aa` region columns, and `v_region` /
`j_region` in the Python API. `junction_aa` does not: it is always the AIRR
junction, from the conserved Cys (IMGT 104) to the J motif's Trp/Phe (IMGT
118), read at those anchors' positions in each scheme. What stays with `--scheme`: the
position columns, D calls (scored against the scheme's CDR3), and the
position-valued fields (`complete_vdj`, `truncation_*`, `v_/j_numbering_*`).
TSV/CSV output does not record which definition was used.

Only IMGT defines CDRs for TCR and VNAR chains. Under any other definition, TCR
chains are skipped unless `--restrict-locus` asks for them (which is an error),
and a VNAR hit is left out (counted in `unnumbered_domains`, with a
`GracerWarning`), as under the non-IMGT schemes. A definition that is
the scheme's own (`-s martin --cdr-definition abm`) changes nothing.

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
| Chothia / Chothia-legacy / Kabat / Martin | 62 | 61 |

Most repertoires never get close. HIV bnAbs reach about 40, and bovine ultralong
CDR3s about 60–70, so some of those cross the Chothia/Kabat/Martin limit.

When a domain exceeds its scheme's limit, the scheme declines it. The domain is
left out of `SequenceResult.domains` and counted in
`SequenceResult.unnumbered_domains`. A sequence with no other domain is written
as an `annotated=F` row, with `top_score` kept, and a `GracerWarning` names the
scheme. Re-run with `-s imgt` to number these sequences.

Structure files hold one-letter insertion codes only, so `gracer renumber`
stops 26 residues sooner per insertion site, 52 under IMGT, which has two
(heavy CDR3s of 65 under IMGT, 58 under AHo, 36 under Chothia, Chothia-legacy,
Kabat and Martin). A longer one, or one the scheme declines, is an
error rather than a chain left in its old numbering, and nothing is written.

No published scheme defines codes beyond single letters: Kabat's tables go up to
H100K. Continuing with `AA`–`ZZ` matches AntPack's Kabat and Martin numbering.
ANARCI declines these CDR3s instead.
IMGT itself writes its insertions as `111.1`, `112.1` …; GRACER, like ANARCI and
AntPack, writes the same positions as `111A`, `112A` ….
