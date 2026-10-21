# ANARCI to GRACER

GRACER is derived from [ANARCI](https://github.com/oxpig/ANARCI). This page documents the improvements and changes made during the initial development of GRACER before the project moved to git. Module paths and flags below are as they were then; for the current ones see [cli-reference.md](cli-reference.md) and [how_it_works.md](how_it_works.md).

The final section, [Deliberate divergences from ANARCI](#deliberate-divergences-from-anarci), is different: it records cases where GRACER's numbering output intentionally differs from ANARCI's, and is maintained as new ones are found.

## Package and project structure

- Renamed package from `anarci` to `gracer`; CLI entry point changed from `ANARCI` to `gracer`
- Replaced `setup.py` + `distutils` with `pyproject.toml` (setuptools build backend)
- Python minimum version raised to 3.12; uses built-in `pathlib`, `dataclasses`, and PEP 604 union types
- All internal path handling migrated from `os.path` to `pathlib.Path`
- `lib/python/anarci/` → `gracer/` at project root
- Build pipeline moved into `gracer/build_pipeline/`
- HMM database written to `gracer/build_pipeline/hmms/` (was `dat/HMMs/`)
- Germline assignment logic extracted to `germline.py`; HMM search logic to `hmm.py`; output formatting to `output.py`

## CLI

- Replaced legacy shell script `bin/ANARCI` with a `typer`-based CLI (`gracer/cli.py`)
- Rich-formatted console output (colours, progress labels)
- Input accepts FASTA (`.fa`, `.fasta`, `.faa`, `.gz`), AIRR TSV, CSV, and Parquet files
- `--restrict-locus` (renamed from ANARCI's `--restrict`) accepts AIRR locus names (`IGH`, `IGK`, `IGL`, `TRA`, `TRB`, `TRG`, `TRD`) (ANARCI's single-letter shortcuts were later dropped)
- `--ncpu 0` (default) uses all available CPU cores
- Added `--numbering-only` flag to skip germline assignment and validation for maximum throughput (since inverted: germline assignment is now opt-in, via `--assign-germline`)
- `--hmmerpath` removed — HMMER binaries are no longer required at run-time

## HMM execution

- Replaced external `hmmscan` subprocess with `pyhmmer` (pure-Python HMMER3 bindings) — no system-level HMMER installation required for numbering or building
- `hmmbuild` / `hmmpress` replaced by `pyhmmer`

## Build pipeline

- Germline database building moved out of install time into an explicit `gracer db build` command
- Build is configured with a preset (`--preset antibody`) or a `build_config.yml` (`gracer db init-config` writes a template)
- Two germline sources supported and can be mixed per species:
  - **IMGT/GENE-DB** (default) — downloads snapshots from the [genedb-releases](https://github.com/JamieHeather/genedb-releases) GitHub archive; supports `version: YYYY-MM-DD` to pin a specific snapshot. Preserves the canonical IMGT allele nomenclature ANARCI used, so downstream tooling that expects IMGT names (IgBLAST, published pipelines) needs no changes when migrating.
  - **OGRDB** — downloads from the [Open Germline Receptor Database](https://ogrdb.airr-community.org) API; evidence-based curation; per-set integer versioning; strain-level filtering. Enable for species where OGRDB's stricter inclusion criteria or exact per-set pinning matter.
- OGRDB nucleotide sequences are translated to amino acid and IMGT-gapped (108-position V-region alignment) within the build pipeline
- Build pipeline scripts have no CLI interface; `cli.py` imports and calls them directly, passing an explicit `output_dir`/`work_dir` so no files are written to the installed package during the build
- Validation added: unknown species or unavailable OGRDB versions raise a clear error before any download begins
- `exclude_pseudogenes` and `exclude_partial` filters applied during the build; `exclude_pseudogenes` defaults to `true`, `exclude_partial` to `5prime` (see [build-config.md](build-config.md#default-config))
- HTTP requests to OGRDB and genedb-releases time out after 10 seconds
- **J gene `muscle` dependency removed** — `format_j_genes` previously invoked the `muscle` binary to produce a multiple sequence alignment used only to right-anchor sequences against a reference motif. Replaced with direct right-justification of the last 14 characters of each J gene sequence, which is equivalent because IMGT J-REGION sequences are already right-anchored at the conserved C-terminal end. The build pipeline now has no external binary dependencies.
- **J gene processing is species- and database-agnostic** — the old approach required *Mus musculus* IGHJ3\*01 to be present in the input; a human-only or OGRDB-only build would fail silently. The new approach works for any species combination and germline source.
- `gracer db export-lock` exports a lock file (`gracer-build.lock.yml`) capturing exact germline versions and SHA-256 hashes of the built database for reproducibility

## Germline assignment

- `germlines.py` (Python `repr` literal) replaced with `germlines.json`; loaded at runtime via `json.load`
- Species identifiers standardised to underscore-normalised Latin names (e.g. `Homo_sapiens`, `Mus_musculus`) — English common names (`human`, `mouse`, etc.) removed
- **No D genes in light chains** — D gene assignment is skipped for IGK and IGL; the light-chain CDR3 has no D-gene contribution and assigning one produced spurious results in ANARCI
- **Species filtering robustness** — adding a species not present in the database no longer silently falls back to all species; an unknown species raises a clear error before any download begins

## Output

- Numbered results written as AIRR-schema-conformant TSV — AA subset (replaces the custom text format); see [output-format.md](output-format.md#airr-conformance-note) for the scope
- Numbered sequences in the TSV output are already aligned; no post-processing step is needed
- Sequence and region columns use the `_aa` suffix (e.g. `sequence_aa`, `cdr1_aa`) for consistency with the AIRR schema
- FWR and CDR region columns (`fwr1_aa`–`fwr4_aa`, `cdr1_aa`–`cdr3_aa`) appended when `--regions` / `annotate_regions=True` is passed
- Results exposed as a `pandas.DataFrame` via `to_dataframe()`
- `airr_tsv_output()` public function for programmatic use

## Performance

- **Eliminated redundant `.decode()` calls in `_parse_hmmer_query`** — each HMMER hit name was decoded from bytes to `str` three or four times per hit. The name is now decoded once upfront and passed through the pipeline, removing tens of millions of superfluous conversions at scale.
- **Fixed O(n²) string concatenation in `validate_numbering`** — replaced `nseq += a.replace("-", "")` with `list.append` + `"".join`.

## Numbering schemes

- `schemes.py` refactored — the dispatch table replaces the previous if/elif chain

## Testing

- Test sequences read from FASTA files rather than inline string literals
- Test suite covers FASTA, CSV, and AIRR TSV input paths, as well as numbering-only and numbering-with-germline modes
- Dedicated tests for the build pipeline covering germline fetching, alignment formatting, and HMM construction

## Deliberate divergences from ANARCI

Cases where GRACER's numbering **output** intentionally differs from ANARCI's. Each
is a defect inherited with the port, corrected only where independent
implementations corroborate the corrected behaviour. Elsewhere GRACER matches
ANARCI, and `tests/test_other_schemes.py` pins that with output snapshots.

### Long CDR3s are numbered with two-letter insertion codes

ANARCI declines a domain whose CDR3 needs more insertions than its scheme has
single-letter codes for. That happens above 26 insertions on H100/L95 under
Chothia, Kabat and Martin (an IMGT CDR3 over 36 heavy / 35 light), and above 26
on AHo's CDR3 site (over 58). GRACER continues with `AA`–`ZZ`, as ANARCI's own
IMGT numbering already does, which raises the limits to 62 / 61 and 84. The
[limits table](numbering-schemes.md#long-cdrs-and-insertion-codes) has the rest.

Up to 26 insertions, the output is unchanged. Beyond that, ANARCI returns no
numbering, so there is nothing of ANARCI's to disagree with. The labels match
AntPack's Kabat and Martin numbering position for position. AntPack goes further,
with `AAA`–`ZZZ`. immunum instead continues through the ASCII characters after
`Z` (`100[`, `100\`, …, `100a`), which gracer does not copy.

When a CDR3 is too long even for the two-letter codes, GRACER leaves the domain
out rather than returning it with empty numbering. ANARCI returns `([], start,
end)` for it, and gracer used to write that as an `annotated=T` row with no
positions. It is now counted in `SequenceResult.unnumbered_domains`.

### Martin heavy: CDR2 renumbering is no longer discarded

`number_martin_heavy` computes its CDR2 renumbering, then throws it away when FW3
carries no insertions:

```python
# both implementations compute the renumbering first
_numbering[4] = _renumber_h_cdr2(_regions[4])
...
else:                              # FW3 has no insertions — the common case
    _numbering[4] = _regions[4]    # ANARCI: overwrites the value computed above
```

```python
else:                              # same branch in GRACER
    _numbering[5] = _regions[5]    # a no-op, so the renumbering survives
```

Index 5 (FW3) was evidently meant — `_numbering[5]` is already `_regions[5]` from
the initialisation, so the intended statement did nothing. The effect of the
overwrite is that a CDR2 whose raw alignment carries a spurious insertion plus a
compensating deletion is left as-is instead of being normalised:

| | CDR2 numbering, 8 residues (the canonical length) | reads as |
|---|---|---|
| ANARCI | `50=S 51=I 52=Y 52A=Y 53=S 55=G 56=S 57=T` | an insertion at 52A **and** a deletion at 54 |
| GRACER | `50=S 51=I 52=Y 53=Y 54=S 55=G 56=S 57=T` | eight consecutive positions, 50–57 |

Eight residues in an eight-slot region need neither an insertion nor a deletion, so
the raw alignment's pairing of the two is spurious and `_renumber_h_cdr2` exists to
remove it.

Grounds for treating this as an ANARCI defect and not a convention:

- `martin.py`'s own docstring specifies "CDRH2 — 52 (inc) 58 (exc) put insertions
  on 52". ANARCI's line puts them on 53.
- `chothia.py` and `kabat.py` keep their `_renumber_h_cdr2` result. Only Martin
  discards it, and only on this branch.
- anarcii, from the same authors as ANARCI, writes the branch as
  `regions[4] = regions[4]`. It mutates a single `regions` list, so that is a
  genuine no-op and its renumbering survives — the upstream lineage documents a
  no-op as the intent.
- On the 12 of 19,920 OAS heavy domains where the index changes the answer, no
  independent tool matches ANARCI on a single sequence:

  | tool | agrees with ANARCI | agrees with GRACER | neither |
  |---|---|---|---|
  | antpack | 0 | 8 | 4 |
  | immunum (>= 1.3.1) | 0 | 8 | 4 |
  | anarcii | 0 | 10 | 2 |

  "neither" is a whole-alignment disagreement, where the tool numbers different
  residues entirely and so bears on neither placement.

**Scope.** 12 of 19,920 heavy domains (0.06%). Region annotations (`cdr2_aa`,
`fwr3_aa`, …) are **unchanged** for 10 of the 12, because every relocated residue
stays inside `cdr2`'s 52–56 span; the 2 that shift are degenerate alignments, one
of which previously had an empty `cdr2`. Only consumers reading raw numbering
positions see a difference.

The ANARCI snapshots still pass, and for two independent reasons. None of the four
Martin-heavy therapeutic VHs in the suite reaches this branch at all — each has
FW3 of 38 residues, i.e. 3 insertions, so all four take the `if` arm. And even if
they did reach it, each already has a 9-residue CDR2 whose raw alignment matches
what `_renumber_h_cdr2` would produce, so the overwrite would be a no-op for them.
Therapeutic mAbs being doubly insulated like this is how the defect survived both
the port and the test suite. The branch is now covered by
`test_martin_heavy_cdr2_renumbering_survives_the_fw3_branch`, written explicitly
as a guard against matching ANARCI here.

### Duplicate numbering positions are no longer emitted

ANARCI can emit two residues under the same `(position, insertion_code)` key,
where a truncated FW3 runs to 93 and the Chothia/Kabat CDR3 annotation also starts
at 93. GRACER's `gap_missing` gives the second residue the first free insertion
code at that position instead, so keys stay unique. antpack never produces a
duplicate in 20,000 sequences and immunum's dict-shaped API cannot represent one;
ANARCI duplicates on 15 of 15 of the same sequences.

This matters because any dict-keyed consumer silently drops one of the two — in
GRACER the AIRR writer did, losing a residue from the written row while
`.numbering` and the region properties kept both.

**Scope.** ~0.08% of heavy domains (15 chothia, 15 kabat, 14 martin per 19,920).
No region annotation changes.

Since the FW3 offset below is now corrected, this guard fires zero times across
20,000 OAS heavy domains on all five schemes. It is kept as defence in depth: the
cost is +1.2% end-to-end on chothia and nothing on the default IMGT path, and the
failure mode it prevents is silent residue loss in written output rather than an
error.

### FW3 positions no longer shift when an alignment starts mid-region

`_number_regions` corrects `rels_list[region]` by one for each `"I"` state of that
region, applied as the state arrives — in the match branch, or in the deletion
branch when the alignment gaps it. HMMER emits states only from the alignment's
first state onward, so a state *before* the alignment begins arrives as neither
and its correction was silently lost, leaving every position in that region one
too high.

Demonstrated by truncating a full-length VH from the N-terminus one residue at a
time and tracking the same physical residue — the conserved pre-CDR3 Cys:

| truncation | 0–64 | **65** | 66–68 |
|---|---|---|---|
| ANARCI behaviour | 92 | **93** | 93 |
| GRACER | 92 | 92 | 92 |

k=65 is exactly the truncation that starts the alignment after Chothia FW3's
first `"I"` state (73). At k=64 state 73 arrives as a deletion and its correction
is applied; at k=65 HMMER's vector starts at state 74 and state 73 is absent.

GRACER pre-applies the corrections for `"I"` states preceding the alignment's
first state. Only the region the alignment starts in can be short, because
HMMER's span is contiguous and every later region is entered at its own start.

**Scope.** 14 of 19,920 heavy domains (0.07%) under chothia, kabat and martin;
IMGT and AHo unchanged. On the full numbering of those 14, GRACER went from
matching **no** reference tool to matching immunum 14/14 and anarcii 12/14;
ANARCI matches neither before nor after. Region annotations are unchanged for
chothia and martin; kabat shifts 7 domains, where the corrected leading residue
moves from position 66 to 65 and kabat's `cdr2` span reaches 65 (chothia's stops
at 56). 8 domains still number that Cys at 93 — correctly, since immunum agrees
with 93 on all 8.

This also removes the collisions at source, which is why the guard above is now
dormant.

### A partially aligned CDR is no longer relabelled as a short complete one

Every scheme places a CDR from its **length**, gapping or inserting around a fixed
anchor and holding both ends of the loop. That is right for a CDR the alignment saw
in full. It is wrong when the alignment started or stopped *inside* the CDR: the
length is then an artefact of where HMMER ran out, and relabelling asserts an extent
never observed — inventing interior gaps and pushing the surviving tail onto the
positions that abut FR4.

The commonest trigger is a bulk read whose CDR3 is complete but whose FR4 is a
translated library primer, so there is no FR4 for HMMER to align through:

```text
...AVYYC ARDETI VGTPNPFNWFDP VGPGNPGHRLL      # CDR3 ends on the canonical WFDP
```

`_number_regions` hands the scheme HMMER's own assignment, which is already correct:

| | 104 | 105 | 106 | 107 | 108 | 109 | 110 |
|---|---|---|---|---|---|---|---|
| `_regions[5]` from HMMER | C | A | R | D | E | T | I |

ANARCI then relabels it as a six-residue CDR3 — `105 A`, `106 R`, `107 D`, seven
gaps, `115 E`, `116 T`, `117 I`. GRACER keeps HMMER's assignment whenever the CDR is
not bounded by an aligned state on both sides (`cdr_is_bounded` in
[`schemes/_base.py`](../gracer/numbering/schemes/_base.py)). The test is
non-emptiness of the flanking regions, which holds even when the anchor residue
itself is a deletion, because HMMER's span is contiguous in state space.

The same rule fixes the mirror case at the other end: where the alignment *starts*
inside a CDR the correct anchoring is to the right, and HMMER's assignment gives
that too, so one rule covers both directions.

One exception completes a CDR3 the flank test would call open: a residue matched
to IMGT 117, the last CDR3 state in every scheme, fixes the C-terminal edge just as
a residue on 118 would. Reads with a frameshifted FR4 end this way, either through
the J-motif tail extension (`cdr3_tail`), which lays the motif's last residue on
117, or because the aligner itself ends on the J. Their CDR3 then takes the scheme's
own labels and numbers exactly as the same read with an intact FR4 would. Raw labels
had given it non-IMGT codes (`106A`, `110A`, `111A–E` in place of `111A … 112A`) and,
in Chothia/Kabat/Martin, put up to seven CDR3 residues on FR3 insertion codes
(`94A–94G`). On the 100K mixed OAS set this changes 874 hmmer and 467 nw heavy
domains. Region boundaries move only between FR3 and CDR3, with residue totals
unchanged, and no domain is declined in any scheme.

**Correctness.** Judged against a reference that is not another numbering tool: OAS
ships `cdr3_aa` from IgBLAST's nucleotide-level V(D)J alignment, which fixes the
CDR3 residue set and hence its length, and IMGT's gap rule then fixes each
residue's canonical position. On 5,971 OAS heavy domains (ERR220445):

| | before | after |
|---|---:|---:|
| CDR3 residues at the IMGT-canonical position | 98.57% | **99.09%** |
| Domains with the whole CDR3 correctly numbered | 94.93% | **97.49%** |
| Misplaced CDR3 residues | 1,258 | **801** (−36%) |

Per domain: 211 improved, 33 regressed. The regressions are CDR3s that are genuinely
short *and* unbounded, where the length-based guess happened to be right — a 6:1
trade, not a clean win. Second, independent check against IMGT's own 128-column
reference gapping on 298 human IGHV germlines, whose CDR3 is unbounded by
construction: the V-CDR3 tail (105–108) goes from **47.6%** to **93.8%** agreement,
with FR1/CDR1/FR2/CDR2 at 100% and FR3 at 99.98% throughout.

**Scope.** Numbering only: FWR/CDR region content and lengths are byte-identical on
every changed domain (1,298 across five schemes), and germline V/J/D calls, chain
type and bit score are unchanged. Affected domains per 5,972 OAS heavy: imgt 325,
chothia/kabat/martin 241, aho 250; light chains 0 of 5,999. **This does not recover
the dropped residues** — `cdr3` still reads `ARDETI` rather than
`ARDETIVGTPNPFNWFDP`. The truncation is an alignment-coverage problem; this change
only stops GRACER from also mislabelling the residues it did keep.

**Deliberately not applied to CDR1/CDR2 outside IMGT.** The defect is identical in
the Chothia/Kabat/Martin CDR1 and CDR2 helpers, but their CDR *blocks* are wider
than the regions `_REGION_DEFS` annotates — the Chothia CDR1 block spans 23–33
against a `cdr1` of 26–32 — so guarding them moves residues across region
boundaries (97–155 domains per 5,972), which needs its own ground truth before it
can be justified. AHo needs care for a second reason: its `region_string` contains
no `G`, so region index 6 is structurally always empty and an index-arithmetic
bounded test fires unconditionally on its CDR2.

### Schemes as tables: truncated reads and trailing gaps

The scheme code was rewritten as declarative tables (`numbering/schemes/tables.py`)
read by one interpreter, in place of ANARCI's five hand-written modules. The
tables reproduce ANARCI's rules, but not its slicing artefacts on reads that start
or stop inside a region. Differential run on 34,229 domains (OAS heavy, light,
paired, TCR, PLAbDab VHH/VNAR, a third of them randomly truncated; both
backends): residue placement is identical except below.

| change | domains | region strings |
|---|---:|---|
| IMGT: a CDR the alignment never reached is no longer padded with trailing `-` positions after the last residue, matching the other schemes | 2,184 | unchanged |
| AHo FW1, alignment starting at IMGT 9–10: the residue keeps its aligned label (ANARCI moved a residue aligned at 10 onto 8), or takes 10 when IMGT 10 is deleted, as a full-length VH's IMGT 9 does | 301 | unchanged |
| Chothia/Martin heavy CDR1 block holding a single residue (read starting at IMGT 38): labelled 33, its aligned position, not 23 | 96 per scheme | `fwr1`→`fwr2` (Chothia), `fwr1`→`cdr1` (Martin) |
| Chothia/Kabat/Martin heavy FW1, read starting after the insertion anchor: keeps its aligned labels, not an insertion invented before the read's start | 4 | unchanged |

Rules that only place insertions (heavy FW1, Martin heavy FW3) still relabel only
a region longer than its base positions, as ANARCI does; a region of exactly that
length keeps the aligner's indels.

### Chothia/Kabat/Martin light CDR2 of four residues takes 51–54

ANARCI relabels CDR-L2 only when it holds more than its four base positions. At
exactly four, an insertion the aligner paired with a deletion survives as `51A`
beside a gap at 52, though neither Chothia nor Kabat defines a light-chain 51A:
CDR-L2 indels go on 52. GRACER relabels the four residues to 51–54. On the
34,229-domain differential set this changes 49 light domains per scheme, all from
the `nw` backend (its CDR-L2 gap costs pair the indels where the HMM does not);
the residues stay in `cdr2`, so region strings are unchanged. Pinned by
`test_four_residue_light_cdr2_takes_51_to_54`.


### Unobserved positions are left out, not gapped

ANARCI numbers every position from 1: a read that starts inside FWR1 gets `-` at
each position before its first residue, the same mark a deletion gets. Nothing
pads past the last residue, so the two ends of a truncated read disagree, and a
deletion count per position counts N-terminal truncation as deletion.

GRACER's numbering now runs from the first numbered residue to the last; a
position skipped between them is a gap (`-`), and positions outside that stretch
have no entry. The writers follow the same rule: a position cell is the residue,
`-` for a gap inside the stretch (including an insertion column the domain does
not use, which Parquet used to leave null), and empty / null / NaN outside it
(TSV and CSV / Parquet / `to_pandas()`). `-` therefore always means a deletion.

On 7,886 OAS sequences (IMGT, `-d -r --fill-fwr1`, both backends) every changed
TSV cell is a `-` outside the row's stretch that became empty (5,807 rows), and
every changed Parquet cell is either such a `-` becoming null or an in-stretch
null becoming `-`; no metadata cell and no in-stretch residue moved. 963 of
3,000 numberings used to start with a gap. `fwr1_fill_aa` is unaffected: it
never entered the numbering. The ANARCI snapshots in `tests/` are compared after
dropping their leading and trailing padding.
