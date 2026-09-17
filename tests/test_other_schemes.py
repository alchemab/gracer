"""Regression tests: chothia/kabat/martin schemes and TCR IMGT numbering vs ANARCI snapshots."""

import json
from pathlib import Path

import pytest
from gracer import number

TESTS_DIR = Path(__file__).parent
ANARCI_OUTPUT_DIR = TESTS_DIR / "anarci_output"
SEQUENCES_DIR = TESTS_DIR / "test_sequences"


def _parse_fasta(path: Path) -> dict[str, str]:
    sequences: dict[str, str] = {}
    name, seq_parts = None, []
    for line in path.read_text().splitlines():
        if line.startswith(">"):
            if name is not None:
                sequences[name] = "".join(seq_parts)
            name, seq_parts = line[1:], []
        else:
            seq_parts.append(line.strip())
    if name is not None:
        sequences[name] = "".join(seq_parts)
    return sequences


def _load_reference_numbering(json_path: Path) -> list[list[tuple[tuple[int, str], str]]]:
    """Return list of domains; each domain is a list of ((pos, ins), aa) tuples."""
    data = json.loads(json_path.read_text())
    domains_raw = data[0][0]
    result = []
    for domain in domains_raw:
        numbering_raw, _start, _end = domain[0], domain[1], domain[2]
        numbering = [((pos, ins), aa) for (pos, ins), aa in numbering_raw]
        result.append(numbering)
    return result


@pytest.mark.parametrize("backend", ["hmmer", "nw"])
@pytest.mark.parametrize(
    "mab,chain,scheme",
    [
        ("adalimumab",   "vh", "chothia"),
        ("adalimumab",   "vl", "chothia"),
        ("evolocumab",   "vh", "chothia"),
        ("evolocumab",   "vl", "chothia"),
        ("lecanemab",    "vh", "chothia"),
        ("lecanemab",    "vl", "chothia"),
        ("pembrolizumab","vh", "chothia"),
        ("pembrolizumab","vl", "chothia"),
        ("adalimumab",   "vh", "kabat"),
        ("adalimumab",   "vl", "kabat"),
        ("evolocumab",   "vh", "kabat"),
        ("evolocumab",   "vl", "kabat"),
        ("lecanemab",    "vh", "kabat"),
        ("lecanemab",    "vl", "kabat"),
        ("pembrolizumab","vh", "kabat"),
        ("pembrolizumab","vl", "kabat"),
        ("adalimumab",   "vh", "martin"),
        ("adalimumab",   "vl", "martin"),
        ("evolocumab",   "vh", "martin"),
        ("evolocumab",   "vl", "martin"),
        ("lecanemab",    "vh", "martin"),
        ("lecanemab",    "vl", "martin"),
        ("pembrolizumab","vh", "martin"),
        ("pembrolizumab","vl", "martin"),
    ],
)
def test_numbering_matches_reference_other_schemes(mab, chain, scheme, backend):
    sequences = _parse_fasta(SEQUENCES_DIR / f"{mab}.fasta")
    seq = sequences[chain]

    results = number([seq], scheme=scheme, backend=backend)
    assert len(results) == 1

    reference_domains = _load_reference_numbering(
        ANARCI_OUTPUT_DIR / f"{mab}_{chain}_{scheme}_anarci_output.json"
    )

    assert len(results[0].domains) == len(reference_domains), (
        f"{mab} {chain} {scheme} backend={backend}: expected {len(reference_domains)} domain(s), "
        f"got {len(results[0].domains)}"
    )

    for domain_idx, (domain, ref_numbering) in enumerate(
        zip(results[0].domains, reference_domains)
    ):
        assert domain.numbering == ref_numbering, (
            f"{mab} {chain} {scheme} domain {domain_idx} backend={backend}: numbering mismatch"
        )


@pytest.mark.parametrize(
    "tcr_name,expected_chain_type",
    [
        ("tcr_alpha", "A"),
        ("tcr_beta",  "B"),
    ],
)
def test_tcr_chain_type_and_backend_consistency(tcr_name, expected_chain_type):
    """TCR alpha and beta chains must be classified correctly and produce consistent numbering
    across backends.  We do not compare against ANARCI reference because GRACER builds its
    TCR HMMs from IMGT/GENE-DB (not ANARCI's bundled profiles), so CDR3 gap placement may
    differ legitimately."""
    sequences = _parse_fasta(SEQUENCES_DIR / "tcr_1g4.fasta")
    seq = sequences[tcr_name]

    result_hmm = number([seq], scheme="imgt", backend="hmmer")
    result_nw = number([seq], scheme="imgt", backend="nw")

    for backend, result in [("hmmer", result_hmm), ("nw", result_nw)]:
        assert len(result[0].domains) == 1, (
            f"{tcr_name} backend={backend}: expected 1 domain, got {len(result[0].domains)}"
        )
        domain = result[0].domains[0]
        assert domain.chain_type == expected_chain_type, (
            f"{tcr_name} backend={backend}: expected chain_type={expected_chain_type!r}, "
            f"got {domain.chain_type!r}"
        )

    # Both backends must agree on numbering
    assert result_hmm[0].domains[0].numbering == result_nw[0].domains[0].numbering, (
        f"{tcr_name}: hmmer/nw numbering mismatch"
    )


# ── Martin heavy FW3 branch ───────────────────────────────────────────────────

# OAS heavy (ERR220445) with a 9-residue Martin CDR2 and no FW3 insertions —
# the branch where ANARCI 1.3 writes _numbering[4] (CDR2) instead of
# _numbering[5] (FW3), discarding the CDR2 renumbering. gracer corrects it.
_MARTIN_CDR2_NO_FW3_INSERTIONS = (
    "SETLSLTCTISGGTITNDRYYWGWIRQPPGKGLECIGSIYYSGSTYDNPSLKSRVTISVSSVTAADTAVYY"
    "CARHGMVGEWTYDYYGMDVWGQGTTVTVSS"
)


def test_martin_heavy_cdr2_renumbering_survives_the_fw3_branch():
    """Martin heavy must keep its _renumber_h_cdr2 result when FW3 carries no
    insertions.

    ANARCI 1.3 overwrites index 4 (CDR2) rather than index 5 (FW3) on this
    branch, so the CDR2 renumbering is thrown away and a 9-residue CDR2 comes
    back as 52/52A/53 with a gap at 54. gracer numbers it 52/53/54, which is
    what this module's own docstring specifies ("put insertions on 52" — the
    upstream result puts them on 53) and what antpack produces independently.
    Regression guard: the whole point is that we do NOT match ANARCI here.
    """
    from gracer import number

    res = number([_MARTIN_CDR2_NO_FW3_INSERTIONS], scheme="martin", ncpu=1,
                 backend="hmmer", restrict={"H"})
    assert len(res[0].domains) == 1
    cdr2 = [(p, c, a) for (p, c), a in res[0].domains[0].numbering
            if a != "-" and 50 <= p <= 58]
    assert cdr2 == [
        (50, " ", "S"), (51, " ", "I"), (52, " ", "Y"), (53, " ", "Y"),
        (54, " ", "S"), (55, " ", "G"), (56, " ", "S"), (57, " ", "T"),
        (58, " ", "Y"),
    ], cdr2
    # No gap inside the CDR2 window, which the discarded-renumbering path left.
    gaps = [(p, c) for (p, c), a in res[0].domains[0].numbering
            if a == "-" and 50 <= p <= 58]
    assert not gaps, f"unexpected CDR2 gap: {gaps}"


# ── Numbering keys must be unique ─────────────────────────────────────────────

# OAS heavy (ERR220445) whose FW3 is truncated and runs to IMGT 93, where the
# Chothia/Kabat CDR3 annotation also starts. Before the seam guard in
# gap_missing, both the conserved Cys and the first CDR3 residue were emitted
# as (93, " "), and the AIRR writer — which keys rows on the position — kept
# only the second, silently dropping a residue.
_FW3_CDR3_SEAM_COLLISION = (
    "GRFTISRDNSKNTLSLQMNSLTTEDTATYYCAREDYSEYTIDYWGQGTLVTVSS"
)


@pytest.mark.parametrize("scheme", ["chothia", "kabat", "martin"])
def test_fw3_cdr3_seam_does_not_collide(scheme):
    """The FW3/CDR3 seam no longer collides, because FW3 is numbered correctly.

    This sequence is truncated into FW3. Before the `_number_regions` offset fix
    its FW3 ran one position high, so the conserved Cys landed on 93 where the
    Chothia/Kabat CDR3 annotation also starts, and `gap_missing` had to give the
    second residue an insertion code to keep the keys unique. With FW3 numbered
    correctly the Cys sits at 92 and no repair is needed. immunum and anarcii
    both number this sequence the same way.
    """
    from gracer import number

    res = number([_FW3_CDR3_SEAM_COLLISION], scheme=scheme, ncpu=1,
                 backend="hmmer", restrict={"H"})
    pairs = list(res[0].domains[0].numbering)
    keys = [p for p, _ in pairs]
    assert len(keys) == len(set(keys)), \
        f"duplicate positions: {[k for k in keys if keys.count(k) > 1]}"
    window = [(p, c, a) for (p, c), a in pairs if 92 <= p <= 94 and a != "-"]
    assert window == [(92, " ", "C"), (93, " ", "A"), (94, " ", "R")], window


_TRUNCATION_VH = (
    "EVQLVESGGGLVQPGGSLRLSCAASGFTFSSYAMSWVRQAPGKGLEWVSAISGSGGSTYYADSVKG"
    "RFTISRDNSKNTLYLQMNSLRAEDTAVYYCAKDLGWSDYWGQGTLVTVSS"
)


@pytest.mark.parametrize("scheme", ["chothia", "kabat", "martin"])
def test_fw3_numbering_is_invariant_to_n_terminal_truncation(scheme):
    """Removing N-terminal residues must not shift FW3 positions.

    `_number_regions` applies a `rels_list[region] -= 1` correction for each "I"
    state of a region, as that state arrives as a match or a deletion. HMMER emits
    states only from the alignment's first onward, so an alignment starting after
    one of those states used to lose its correction and number the whole region
    one position high — for this sequence the conserved Cys moved 92 -> 93 at
    exactly the truncation that skips Chothia FW3's first "I" state (73).
    """
    from gracer import number

    def cys_position(seq):
        res = number([seq], scheme=scheme, ncpu=1, backend="hmmer", restrict={"H"})
        if not res[0].domains:
            return None
        return next(
            (p for p, a in res[0].domains[0].numbering
             if a == "C" and 85 <= p[0] <= 96),
            None,
        )

    full = cys_position(_TRUNCATION_VH)
    assert full == (92, " "), full
    seen = {}
    for k in range(60, 69):          # spans the state-73 boundary at k=65
        pos = cys_position(_TRUNCATION_VH[k:])
        if pos is not None:
            seen[k] = pos
    assert seen, "no truncation produced a numbered domain"
    assert set(seen.values()) == {(92, " ")}, seen


@pytest.mark.parametrize("scheme", ["imgt", "chothia", "kabat", "martin", "aho"])
def test_numbering_positions_are_unique(scheme):
    """No scheme may emit the same (position, insertion_code) twice — every
    dict-shaped consumer (AIRR rows, region extraction) keys on it."""
    from gracer import number

    seqs = [_FW3_CDR3_SEAM_COLLISION, _MARTIN_CDR2_NO_FW3_INSERTIONS]
    for r in number(seqs, scheme=scheme, ncpu=1, backend="hmmer", restrict={"H"}):
        for d in r.domains:
            keys = [p for p, _ in d.numbering]
            assert len(keys) == len(set(keys)), (scheme, sorted(
                k for k in set(keys) if keys.count(k) > 1))


def test_gap_missing_resolves_a_seam_collision_directly():
    """Unit-level: two regions whose seam positions collide."""
    from gracer.numbering.schemes._base import gap_missing

    regions = [[((92, " "), "Y"), ((93, " "), "C")],
               [((93, " "), "A"), ((94, " "), "R")]]
    out = gap_missing(regions)
    keys = [p for p, _ in out]
    assert len(keys) == len(set(keys)), out
    # gap_missing back-fills 1..91 as gaps; the residues are what matter here.
    residues = [(p, a) for p, a in out if a != "-"]
    assert [a for _p, a in residues] == ["Y", "C", "A", "R"], residues
    assert [p for p, _a in residues] == [(92, " "), (93, " "), (93, "A"), (94, " ")], residues


@pytest.mark.parametrize("scheme", ["chothia", "kabat", "martin"])
def test_seam_collision_loses_no_residue_in_airr_output(scheme, tmp_path):
    """The seam collision's actual damage was in the AIRR row, not the regions.

    extract_regions walks the numbering list, so it always saw both colliding
    residues and placed both in FWR3 — region strings were never affected. The
    AIRR writer builds each row as a dict keyed on the position, so the second
    residue overwrote the first and the row came out one residue short. All
    three views must now carry the same number of residues.
    """
    import csv
    from gracer import annotate, number

    d = number([_FW3_CDR3_SEAM_COLLISION], scheme=scheme, ncpu=1,
               backend="hmmer", restrict={"H"})[0].domains[0]
    n_numbering = sum(1 for _p, a in d.numbering if a != "-")
    regions = d._regions()
    n_regions = sum(len(regions.get(k) or "") for k in
                    ("fwr1", "cdr1", "fwr2", "cdr2", "fwr3", "cdr3", "fwr4"))

    out = tmp_path / f"{scheme}.tsv"
    annotate([_FW3_CDR3_SEAM_COLLISION], str(out), scheme=scheme, ncpu=1,
             backend="hmmer", restrict={"H"})
    with open(out) as fh:
        row = next(iter(csv.DictReader(fh, delimiter="\t")))
    n_row = sum(1 for k, v in row.items()
                if k and k[0].isdigit() and v not in ("", "-"))

    assert n_numbering == n_regions == n_row, (
        f"{scheme}: numbering={n_numbering} regions={n_regions} airr_row={n_row}"
    )


# A bulk read whose CDR3 is complete (it ends on the canonical `WFDP`) but whose
# FR4 is a translated library primer (`VGPGNPGHRLL`), so HMMER's alignment stops
# inside the CDR3. ~3.8% of OAS heavy domains look like this.
_UNBOUNDED_CDR3_READ = (
    "WVRQAPGQGLEWMGGIIPIFGTANYAQKFQGRVTITADKSTSTAYMELSSLRSEDTAVYYC"
    "ARDETIVGTPNPFNWFDPVGPGNPGHRLL"
)

# IGHV1-18*01 with IMGT's gaps removed. IMGT's own 128-column reference numbers
# the trailing C-A-R as 104-105-106; a V gene carries no J context, so its CDR3 is
# unbounded and the length-based relabelling used to push the R out to 117.
_V_GERMLINE = (
    "QVQLVQSGAEVKKPGASVKVSCKASGYTFTSYGISWVRQAPGQGLEWMGWISAYNGNTNYAQK"
    "LQGRVTMTTDTSTSTAYMELRSLRSDDTAVYYCAR"
)

# A complete read whose CDR3 is genuinely short: FR4 is present, so the scheme's
# gap pattern is the right answer and the guard must not fire.
_SHORT_COMPLETE_CDR3 = (
    "QVQLVQSGAEVKKPGASVKVSCKASGYTFTSYYMHWVRQAPGQGLEWMGIINPSGGSTSYAQK"
    "FQGRVTMTRDTSTSTVYMELSSLRSEDTAVYYCARDYWGQGTLVTVSS"
)

_ALL_SCHEMES = ["imgt", "chothia", "kabat", "martin", "aho"]


def _numbered(seq, scheme):
    res = number([seq], scheme=scheme, ncpu=1, backend="hmmer", restrict={"H"})
    assert res[0].domains, f"{scheme}: no numbered domain"
    return [(p, a) for p, a in res[0].domains[0].numbering if a != "-"]


@pytest.mark.parametrize("scheme", _ALL_SCHEMES)
def test_unbounded_cdr3_keeps_the_hmm_contiguous_numbering(scheme):
    """An alignment that stops inside the CDR3 must not be relabelled by length.

    The schemes place a CDR3 from its length, anchoring both ends — right for a
    complete short CDR3, wrong when the alignment simply ran out mid-loop, where it
    invents interior gaps and pushes the surviving tail onto the positions that
    abut FR4. HMMER's own assignment is contiguous and is what should survive.
    """
    numbering = _numbered(_UNBOUNDED_CDR3_READ, scheme)
    cys = max(i for i, (_p, aa) in enumerate(numbering) if aa == "C")
    tail = numbering[cys:]
    assert all(not p[1].strip() for p, _a in tail), tail
    positions = [p[0] for p, _a in tail]
    assert positions == list(range(positions[0], positions[0] + len(positions))), tail


@pytest.mark.parametrize("scheme", _ALL_SCHEMES)
def test_unbounded_cdr3_regions_keep_every_numbered_residue(scheme):
    """Relabelling moves positions only — region extraction must lose nothing."""
    from gracer.annotation.output import extract_regions

    res = number([_UNBOUNDED_CDR3_READ], scheme=scheme, ncpu=1,
                 backend="hmmer", restrict={"H"})
    domain = res[0].domains[0]
    regions = extract_regions(domain.numbering, scheme, "H")
    rebuilt = "".join(
        regions.get(k, "")
        for k in ("fwr1", "cdr1", "fwr2", "cdr2", "fwr3", "cdr3", "fwr4")
    )
    assert rebuilt == "".join(a for _p, a in domain.numbering if a != "-")


def test_complete_short_cdr3_still_gets_the_imgt_gap_pattern():
    """The guard must not fire when FR4 is present: a short CDR3 is still gapped."""
    got = [(p, a) for p, a in _numbered(_SHORT_COMPLETE_CDR3, "imgt")
           if 104 <= p[0] <= 118]
    assert got == [
        ((104, " "), "C"), ((105, " "), "A"), ((106, " "), "R"),
        ((116, " "), "D"), ((117, " "), "Y"), ((118, " "), "W"),
    ], got


def test_v_germline_cdr3_tail_matches_the_imgt_reference():
    """IMGT's own gapping of IGHV1-18*01 ends ...C(104) A(105) R(106)."""
    got = [(p, a) for p, a in _numbered(_V_GERMLINE, "imgt") if p[0] >= 104]
    assert got == [((104, " "), "C"), ((105, " "), "A"), ((106, " "), "R")], got
