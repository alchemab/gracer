"""Scheme branches that the therapeutic-antibody snapshots never reach.

The first group are real sequences, mined from the OAS repertoires and
TheraSAbDab under ``benchmarks/data`` for reaching a scheme branch nothing else
did, and pinned to ANARCI's numbering of them (the snapshots were generated
with ANARCI 1.3, which gracer agrees with on these). The rest drive the
same code with hand-built state vectors, for branches real data reaches too
rarely to mine; where a value is pinned, it was checked against ANARCI's own
function on the same input.
"""

import numpy as np
import pytest
from _data import load_snapshot

from gracer import number
from gracer.numbering import StateVector
from gracer.numbering.schemes import _base, junctions
from gracer.runner.notices import _cdr3_limit


def _number(sv, seq, scheme="imgt", chain=None):
    """One aligned domain numbered under ``scheme``'s table for ``chain``."""
    from gracer.numbering.schemes import SCHEMES, number

    return number(sv, seq, SCHEMES[scheme][chain])


# name -> (sequence, schemes pinned to ANARCI, leading residues ANARCI leaves unaligned)
EDGE_CASES = {
    # TheraSAbDab solitomab VH: an FW1 insertion (EVQLLEQSG), which Chothia,
    # Kabat and Martin renumber by their FW1 rule after the junction relayout
    # keeps it. IMGT is left out: it has no fixed FW1 insertion site, so the position
    # follows whichever HMM aligned it (ANARCI 3A, gracer 4A).
    "solitomab_vh": (
        "EVQLLEQSGAELVRPGTSVKISCKASGYAFTNYWLGWVKQRPGHGLEWIGDIFPGSGNIHYNEKFKGKATLTADKS"
        "SSTAYMQLSSLTFEDSAVYFCARLRNWDEPMDYWGQGTTVTVSS",
        ["chothia", "kabat", "martin", "aho"],
        0,
    ),
    # OAS ERR220445 heavy with insertions at the CDR/framework junctions, which
    # the junction relayout moves into the CDRs. ANARCI
    # leaves the leading ASREGT unaligned; every residue both number agrees.
    "err220445_vh_junctions": (
        "ASREGTSCKDVLGYTFHPLLTMHWVRQAPGQGLEWMGWLNPYSGDTNYAQKFQGRVTMTRDTSISTAYMHLTSVT"
        "AADTAVYFCASCGLRSFDWSWGQGTLVTVSS",
        ["imgt", "chothia", "kabat", "martin", "aho"],
        6,
    ),
    # OAS 1287171 lambda light: insertions in CDRL2 and in
    # Chothia light FW3 (placed on 68).
    "oas1287171_vl": (
        "QAVLTQPSSLSASPGASASLTCTLRSGINVGTYRIYWYQQKPGSPPQYLLRYKSDSDKQQGSGVPSRFSGSKDASA"
        "NAGILLISGLQSEDEADYYCMIWHSSAGWVFGGGTKLTVL",
        ["imgt", "chothia", "kabat", "martin", "aho"],
        0,
    ),
    # OAS SRR26157716 TCR alpha: AHo's alpha-specific CDR2 deletion order.
    "srr26157716_tra": (
        "AQSVSQHNHHVILSEAASLELGCNYSYGGTVNLFWYVQYPGQHLQLLLKYFSGDPLVKGIKGFEAEFIKSKFSFNL"
        "RKPSVQWSDTAEYFCAVNAWNAGNMLTFGGGTRLMVKP",
        ["imgt", "aho"],
        0,
    ),
}


@pytest.mark.parametrize("backend", ["hmmer", "nw"])
@pytest.mark.parametrize(
    "name,scheme",
    [(name, scheme) for name, (_s, schemes, _n) in EDGE_CASES.items() for scheme in schemes],
)
def test_edge_case_matches_anarci(name, scheme, backend):
    seq, _schemes, n_unaligned = EDGE_CASES[name]
    (reference,) = load_snapshot(name, scheme)
    domains = number([seq], scheme=scheme, backend=backend, ncpu=1)[0].domains
    assert len(domains) == 1
    got = list(domains[0].numbering)

    if n_unaligned:
        # gracer numbers residues ANARCI's HMM left out; they come before
        # ANARCI's first residue and are exactly the sequence's first n.
        k = [label for label, _aa in got].index(reference[0][0])
        assert [aa for _label, aa in got[:k] if aa != "-"] == list(seq[:n_unaligned])
        got = got[k:]
    assert got == reference


@pytest.mark.parametrize("name", ["solitomab_vh", "err220445_vh_junctions"])
def test_edge_cases_take_the_relayout_path(name, monkeypatch):
    """Guards the cases above against an HMM change that stops them reaching
    the junction relayout: each must carry an insertion in a zone, and the
    junction case must actually be rewritten."""
    calls = []
    real = junctions.relayout

    def spy(data, lens):
        out = real(data, lens)
        calls.append((data, out[0]))
        return out

    monkeypatch.setattr(junctions, "relayout", spy)
    number([EDGE_CASES[name][0]], scheme="chothia", ncpu=1)
    assert calls
    data, out = calls[0]
    assert junctions.needs_relayout(data)
    if name == "err220445_vh_junctions":
        assert not np.array_equal(out, data)


# ── The junction relayout on hand-built state vectors ─────────────────────────


def _matched_from(prefix: list, start: int) -> list:
    """*prefix* followed by match states start..128, sequence indices continuing."""
    sv = list(prefix)
    idx = sum(1 for _s, si in prefix if si is not None)
    for i in range(start, 129):
        sv.append(((i, "m"), idx))
        idx += 1
    return sv


def _relayout(pairs: list) -> list:
    return junctions.relayout_one(StateVector.from_pairs(pairs)).pairs()


class TestRelayoutFw1:
    """An FW1 insertion is only allowed while the N terminus has no unused
    deletions; otherwise it is read as a misalignment and the residues are
    shifted back onto the deleted positions."""

    def test_nterm_deletions_absorb_the_insertion(self):
        prefix = (
            [((i, "d"), None) for i in (1, 2, 3)]
            + [((i, "m"), i - 4) for i in range(4, 9)]
            + [((8, "i"), 5)]
        )
        sv = _matched_from(prefix, 9)
        # Matches ANARCI 1.3 on the same input.
        expected = [((3 + k, "m"), k) for k in range(6)] + sv[9:]
        assert _relayout(sv) == expected

    def test_insertion_kept_without_nterm_deletions(self):
        prefix = [((i, "m"), i - 1) for i in range(1, 9)] + [((8, "i"), 8)]
        sv = _matched_from(prefix, 9)
        assert _relayout(sv) == sv  # as ANARCI 1.3

    def test_buffer_without_match_states_is_left_as_aligned(self):
        """ANARCI 1.3 raises IndexError here (it indexes new_states[0] of an
        empty list); gracer keeps the alignment's placement instead."""
        prefix = [((i, "d"), None) for i in range(1, 23)] + [((22, "i"), 0)]
        sv = _matched_from(prefix, 23)
        assert _relayout(sv) == sv


def test_fw3_end_surplus_becomes_cdr3_insertions_not_repeated_105():
    # OAS mixed_100k seq39014 (hmmer): an extra residue before C104 and a read
    # that stops inside CDR3. The surplus used to become a second 105 match,
    # which the unbounded-CDR3 branch kept as a duplicate (105, " ") label.
    from gracer.numbering.schemes.engine import scheme_regions
    from gracer.numbering.schemes.tables import IMGT

    sv = (
        [((s, "m"), s - 100) for s in range(100, 104)]
        + [((104, "i"), 4), ((104, "m"), 5)]
        + [((s, "m"), s - 99) for s in range(105, 108)]
    )
    out = _relayout(sv)
    assert [state for state, _ in out][3:] == [
        (103, "m"),
        (104, "m"),
        (105, "m"),
        (106, "i"),
        (106, "m"),
        (107, "m"),
    ]
    regions, _, _ = scheme_regions(StateVector.from_pairs(out), "A" * 9, IMGT)
    assert regions is not None
    labels = [pos for region in regions for pos, aa in region if aa != "-"]
    assert len(labels) == len(set(labels)) == 9


# ── An insertion that opens the path ─────────────────────────────────────────


@pytest.mark.offline
@pytest.mark.parametrize("scheme", ["imgt", "chothia", "kabat", "martin", "aho"])
def test_leading_insertion_follows_the_state_before_it(scheme):
    """No match precedes the insertion, so it is labelled as one after the
    state before its own; it used to take position 1 (IMGT 1A and gap rows
    up to the next residue, Chothia/Kabat 252A once the label wrapped)."""
    got, _s, _e = _number(
        StateVector.from_pairs([((45, "i"), 0)] + [((s, "m"), s - 44) for s in (45, 46, 47)]),
        "ACDE",
        scheme,
        "H",
    )
    ref, _s, _e = _number(
        StateVector.from_pairs([((s, "m"), s - 44) for s in (44, 45, 46, 47)]), "ACDE", scheme, "H"
    )
    assert [p[0] for p, _ in got] == [p[0] for p, _ in ref]
    assert got[0][0][1] == "A"
    assert all(aa != "-" for _p, aa in got)


@pytest.mark.offline
def test_relayout_that_opens_a_path_with_an_insertion_numbers_it_in_place():
    # A hmmer domain starting on FW2 with a CDR1-zone insertion: the relayout
    # moves it onto 38 as an insertion, ahead of every match.
    sv = StateVector.from_pairs(
        [((38, "m"), 0), ((39, "i"), 1), ((39, "m"), 2), ((40, "m"), 3)]
        + [((s, "m"), s - 37) for s in range(41, 60)]
    )
    seq = "ACDEFGHIKLMNPQRSTVWYACDE"
    assert _relayout(sv.pairs())[0] == ((38, "i"), 0)
    numbering, _s, _e = _number(sv, seq, "imgt", "H")
    assert numbering[:3] == [((37, "A"), "A"), ((38, " "), "C"), ((39, " "), "D")]
    assert all(aa != "-" for _p, aa in numbering)


@pytest.mark.offline
@pytest.mark.parametrize("scheme", ["imgt", "chothia", "kabat", "martin", "aho"])
def test_leading_insertion_at_any_state_is_numbered_in_order(scheme):
    """A leading insertion at every state, under every chain's table: its
    label stays in range and before the residues after it, including at
    region starts, where its region is its own state's."""
    from gracer.numbering.schemes import SCHEMES, number_batch

    states = range(2, 126)
    svs = [
        StateVector.from_pairs([((s, "i"), 0)] + [((s + k, "m"), k + 1) for k in range(3)])
        for s in states
    ]
    for chain, table in SCHEMES[scheme].items():
        for s, (numbering, _s, _e) in zip(
            states, number_batch(svs, ["ACDE"] * len(svs), [table] * len(svs))
        ):
            labels = [p[0] for p, aa in numbering if aa != "-"]
            assert numbering[0][1] != "-", (chain, s)
            assert 1 <= labels[0] <= labels[1], (chain, s, numbering)


@pytest.mark.offline
@pytest.mark.parametrize(
    "scheme,chain,deleted",
    [("chothia", "H", (73,)), ("kabat", "H", (73,)), ("kabat", "K", (81, 82))],
)
def test_insertion_after_leading_deletions_is_labelled_as_on_the_full_path(scheme, chain, deleted):
    """A path that opens by deleting insertion-only states (in a region with
    no length rule) labels the insertion after them from the scheme state
    before them, as the same path with its earlier states matched does."""
    from gracer.numbering.schemes import SCHEMES, number

    def labels(prefix):
        sv, seq = [((s, "m"), k) for k, s in enumerate(prefix)], "A" * len(prefix)
        sv += [((s, "d"), None) for s in deleted]
        ins = deleted[-1] + 1
        sv += [((ins, "i"), len(seq))] + [
            ((s, "m"), len(seq) + 1 + k) for k, s in enumerate(range(ins, 129))
        ]
        numbering, _s, _e = number(
            StateVector.from_pairs(sv), seq + "Y" * (130 - ins), SCHEMES[scheme][chain]
        )
        return [p for p, aa in numbering if aa != "-"][len(prefix) :]

    assert labels(()) == labels(range(1, deleted[0]))


# ── FW1 insertion site before the read's first residue ────────────────────────


@pytest.mark.offline
@pytest.mark.parametrize("scheme", ["chothia", "kabat", "martin", "aho"])
def test_fw1_insertion_is_labelled_as_on_the_full_read_whatever_the_start(scheme):
    """A heavy chain filling IMGT 10, read from any state up to 10: each
    residue keeps the label the full read gives it. A read starting past the
    FW1 insertion site (Kabat/Chothia H6) used to keep the aligner's labels,
    putting the insertion on 9A and shifting the residues before it."""
    seq = "ACDEFGHIKLMNPQRSTVWY"

    def labels(first):
        sv = StateVector.from_pairs([((s, "m"), s - first) for s in range(first, 21)])
        numbering, _s, _e = _number(sv, seq[first - 1 :], scheme, "H")
        return [p for p, aa in numbering if aa != "-"]

    full = labels(1)
    for first in range(2, 11):
        assert labels(first) == full[first - 1 :], first


# ── Chothia light FW3 ─────────────────────────────────────────────────────────


def _light_state_vector(extra_deletions=(), matched=(), inserted_before=()):
    """Light-chain states: every Chothia 'X' column matched, the 'I' columns
    (empty in a typical light chain) and *extra_deletions* deleted; the 'I'
    columns in *matched* are matched too, and each state in *inserted_before*
    has one insertion before it (an aligner labels an insertion with the state
    after it)."""
    from gracer.numbering.schemes.tables import CHOTHIA_LIGHT

    i_cols = CHOTHIA_LIGHT.insertion_states - set(matched)
    sv, idx = [], 0
    for i in range(1, 129):
        if i in inserted_before:
            sv.append(((i, "i"), idx))
            idx += 1
        if i in i_cols or i in extra_deletions:
            sv.append(((i, "d"), None))
        else:
            sv.append(((i, "m"), idx))
            idx += 1
    return StateVector.from_pairs(sv), "".join("ACDEFGHIKLMNPQRSTVWY"[k % 20] for k in range(idx))


@pytest.mark.parametrize("deleted,gap_at_68", [((), False), ((74,), True)])
def test_chothia_light_fw3_first_deletion_goes_on_68(deleted, gap_at_68):
    """A 33-residue FW3 takes its one deletion at 68 wherever the alignment put
    it (IMGT 74 here). Matches ANARCI 1.3's number_chothia_light."""
    sv, seq = _light_state_vector(deleted)
    numbering, _s, _e = _number(sv, seq, "chothia", "K")
    fw3 = {p: a for p, a in numbering if 55 <= p[0] <= 88}
    assert (fw3[(68, " ")] == "-") is gap_at_68
    assert all(a != "-" for p, a in fw3.items() if p != (68, " "))


@pytest.mark.parametrize("scheme", ["chothia", "kabat", "martin"])
@pytest.mark.parametrize("chain", ["K", "L"])
def test_four_residue_light_cdr2_takes_51_to_54(scheme, chain):
    """An aligner insertion on IMGT 58 (no Chothia/Kabat position) paired with
    a deletion of 65 leaves CDR-L2 (50-54) at its five residues. They fill
    50-54, the four after L50 taking 51-54; the aligned labels would be 51, 51A
    and a gap at 52, and 51A is not a light-chain position in these schemes."""
    sv, seq = _light_state_vector(extra_deletions=(65,), matched=(58,))
    numbering, _s, _e = _number(sv, seq, scheme, chain)
    cdr2 = [(p, aa) for p, aa in numbering if 50 <= p[0] <= 55]
    assert [p for p, _ in cdr2 if p[0] in (51, 52, 53, 54)] == [
        (51, " "),
        (52, " "),
        (53, " "),
        (54, " "),
    ]
    assert all(aa != "-" for p, aa in cdr2 if p[0] in (51, 52, 53, 54))
    assert not any(p[1] != " " for p, _ in cdr2)


@pytest.mark.offline
@pytest.mark.parametrize("scheme", ["chothia", "kabat", "martin"])
@pytest.mark.parametrize("chain", ["K", "L"])
@pytest.mark.parametrize("before", [54, 55, 56, 57])
def test_light_cdr2_insertion_beside_l50_goes_on_52(scheme, chain, before):
    """An insertion beside L50 (IMGT 56) goes on 52, the CDR-L2 insertion site,
    never 50A, which none of these schemes defines. One after L50 (labelled
    57) used to stay in FW2 as 50A, the CDR-L2 rule starting at L51; one on the
    framework side (54-56) is moved there by the junction relayout, so it did
    too."""
    sv, seq = _light_state_vector(inserted_before=(before,))
    numbering, _s, _e = _number(sv, seq, scheme, chain)
    assert [p for p, aa in numbering if 48 <= p[0] <= 56 and aa != "-"] == [
        (48, " "),
        (49, " "),
        (50, " "),
        (51, " "),
        (52, " "),
        (52, "A"),
        (53, " "),
        (54, " "),
        (55, " "),
        (56, " "),
    ]


# ── Too many insertions: the scheme declines the domain ───────────────────────


def _insertions(n: int, at: int = 111):
    """Every state matched, with ``n`` insertions after state ``at`` (111: in
    the CDR3)."""
    sv, idx = [], 0
    for i in range(1, 129):
        sv.append(((i, "m"), idx))
        idx += 1
        if i == at:
            for _ in range(n):
                sv.append(((at, "i"), idx))
                idx += 1
    return StateVector.from_pairs(sv), "".join("ACDEFGHIKLMNPQRSTVWY"[k % 20] for k in range(idx))


# Every scheme has the 52 insertion codes A-Z, AA-ZZ per anchor. Chothia,
# Kabat and Martin put all CDR3 insertions on one anchor (H100, L95), so they
# stop at a CDR3 of 62 residues heavy / 61 light; ANARCI 1.3 stops at 36 / 35,
# having only the single letters there. AHo stops at 84 (ANARCI: 58). IMGT
# splits them over 111 and 112 and stops at 117, as ANARCI does. The CDR3 here
# is IMGT's (105-117), 13 residues plus the insertions.
@pytest.mark.parametrize("chain", ["H", "K"])
@pytest.mark.parametrize(
    "scheme,longest",
    [
        ("chothia", {"H": 62, "K": 61}),
        ("chothia_legacy", {"H": 62, "K": 61}),
        ("kabat", {"H": 62, "K": 61}),
        ("martin", {"H": 62, "K": 61}),
        ("aho", 84),
        ("imgt", 117),
    ],
)
def test_overlong_cdr3_is_declined_by_the_scheme(scheme, longest, chain):
    if isinstance(longest, dict):
        longest = longest[chain]
    sv, seq = _insertions(longest - 13)
    assert _number(sv, seq, scheme, chain)[0]

    sv, seq = _insertions(longest - 13 + 1)
    assert _number(sv, seq, scheme, chain)[0] == []
    if chain == "H":
        # The limit the run notices and renumber quote.
        assert _cdr3_limit(scheme) == longest


@pytest.mark.parametrize("scheme", ["imgt", "chothia", "kabat", "martin", "aho"])
def test_overlong_framework_insertion_declines_only_that_domain(scheme):
    """Framework insertion codes cannot wrap, so past ZZ the scheme declines
    the domain; the rest of the batch must still be numbered, not abort."""
    from gracer.numbering.schemes import SCHEMES, number_batch

    table = SCHEMES[scheme]["H"]
    bad, bad_seq = _insertions(60, at=80)
    good, good_seq = _insertions(0)
    got_bad, got_good = number_batch([bad, good], [bad_seq, good_seq], [table, table])
    assert list(got_bad[0]) == []
    assert list(got_good[0])


@pytest.mark.parametrize("chain,anchor,base", [("H", 100, 10), ("K", 95, 9)])
@pytest.mark.parametrize("scheme", ["chothia", "kabat", "martin"])
def test_cdr3_insertion_codes_continue_past_z_in_order(scheme, chain, anchor, base):
    """Past Z the anchor's codes run AA, BB, ... in sequence order. A string
    sort of the labels would put AA straight after A."""
    sv, seq = _insertions(40)  # a 53-residue CDR3
    numbering = _number(sv, seq, scheme, chain)[0]
    codes = [c for (p, c), a in numbering if p == anchor and c != " " and a != "-"]
    assert codes == _base.alphabet[: 53 - base]


def test_batch_recodes_a_repeated_label():
    # A repeated match state in a CDR3 the alignment stops inside keeps its
    # raw labels, so (110, " ") would appear twice. The batch must re-code the
    # repeat as gap_missing does, or the writer drops a residue; a domain
    # numbered alongside it must be unaffected.
    from gracer.numbering.schemes import SCHEMES, number_batch, number_imgt

    sv = StateVector.from_pairs([((s, "m"), s - 100) for s in range(100, 111)] + [((110, "m"), 11)])
    seq = "A" * 12
    plain = StateVector.from_pairs([((s, "m"), s - 100) for s in range(100, 112)])
    imgt = SCHEMES["imgt"]["H"]
    got, other = number_batch([sv, plain], [seq, seq], [imgt, imgt])
    labels = [pos for pos, aa in got[0] if aa != "-"]
    assert len(labels) == len(set(labels)) == 12
    assert list(other[0]) == number_imgt(plain, seq)[0]


def _fr4(states, seq, chain):
    sv = StateVector.from_pairs(
        [((s, "m"), i) for i, s in enumerate(states)] + [((128, "d"), None)] * (128 not in states)
    )
    numbering, _s, end = _number(sv, seq, "imgt", chain)
    return [(p[0], aa) for p, aa in numbering if aa != "-"][-2:], end


def test_imgt_trg_numbers_a_twelfth_fr4_residue_129():
    # Human TRGJP1 FR4 is FAEGTKLIVTSP (IMGT 118-129); the aligners stop at
    # 128, so the P after a filled 128 is 129. Only on TRG: a TRA J filling
    # 128 ends there, and the next residue starts TRAC.
    fr4 = "FAEGTKLIVTSP"
    states = list(range(118, 129))
    assert _fr4(states, fr4, "G") == ([(128, "S"), (129, "P")], 11)
    assert _fr4(states, fr4, "A") == ([(127, "T"), (128, "S")], 10)


def test_imgt_trg_with_128_empty_ends_at_127():
    # TRGJ1 FR4 is FGSGTTLVVT (118-127); the D after it starts TRGC.
    numbering, end = _fr4(list(range(118, 128)), "FGSGTTLVVTD", "G")
    assert numbering == [(126, "V"), (127, "T")] and end == 9


def test_imgt_trg_fwr4_holds_129_and_other_chains_end_at_128():
    from gracer.output.regions import _REGION_DEFS, _region_key, extract_regions

    numbering = [((118, " "), "F"), ((128, " "), "S"), ((129, " "), "P")]
    assert extract_regions(numbering, "imgt", "G")["fwr4"] == "FSP"
    # Elsewhere FWR4 ends at 128, which structure renumbering continues past.
    assert _REGION_DEFS[_region_key("imgt", "K")]["fwr4"] == (118, 128)


# A human TRGV9 + TRGJP1 chain from germline, with the start of TRGC, and a
# TRGJ1 chain (PDB 4LFH) whose FR4 ends at 127.
_TRGJP1 = (
    "AGHLEQPQISSTKTLSKTARLECVVSGITISATSVYWYRERPGEVIQFLVSISYDGTVRKESGIPSGKFEVDRIPETST"
    "STLTIHNVEKQDIATYYCALWEVRQKIFAEGTKLIVTSPDKQLDADVSPKPTIFLPSIAETKLQKAG"
)
_TRGJ1 = (
    "ETGSSNLEGGTKSVTRPTRSSAEITCDLTVINAFYIHWYLHQEGKAPQRLLYYDVSNSKDVLESGLSPGKYYTHTPRRWS"
    "WILILRNLIENDSGVYYCATWDRGNPKTHYYKKLFGSGTTLVVTDKQLDADVSPKPTIFLPSIAETKLQKAG"
)


@pytest.mark.parametrize("backend", ["hmmer", "nw"])
def test_trg_fr4_ends_where_its_j_does(backend):
    jp1, j1 = (
        r.domains[0]
        for r in number(
            [_TRGJP1, _TRGJ1], backend=backend, ncpu=1, species=["Homo sapiens"], restrict={"G"}
        )
    )
    assert (jp1.fwr4_aa, jp1.numbering[-1]) == ("FAEGTKLIVTSP", ((129, " "), "P"))
    assert (j1.fwr4_aa, j1.numbering[-1]) == ("FGSGTTLVVT", ((127, " "), "T"))
