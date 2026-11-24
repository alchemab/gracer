"""Derived DomainResult properties that land in every AIRR row or the Python
API: N/C-terminal truncation labels, complete_vdj, and the V/J region split."""

import dataclasses

import numpy as np
import pytest
from _data import VH, VL, corpus_sequence

from gracer import number
from gracer.output.regions import fwr4_last_position

# Pembrolizumab VH under IMGT:
#   fwr1 QVQLVQSGVEVKKPGASVKVSCKAS  cdr1 GYTFTNYY  fwr2 MYWVRQAPGQGLEWMGG
#   cdr2 INPSNGGT  fwr3 NFNEKFKNRVTLTTDSSTTTAYMELKSLQFDDTAVYYC
#   cdr3 ARRDYRFDMGFDY  fwr4 WGQGTTVTVSS
_FWR4 = VH.index("WGQG")
_FWR3_END = VH.index("YYCAR")
_CDR1 = VH.index("GYTFTNYY")


def _domain(seq: str):
    res = number([seq], ncpu=1, restrict={"H"})[0]
    assert len(res.domains) == 1, "truncated read was not numbered"
    return res.domains[0]


@pytest.mark.parametrize(
    "seq,cterm,complete,anchored",
    [
        pytest.param(VH, "none", True, True, id="full"),
        # complete_vdj needs the whole J (AIRR: through its last codon); the
        # junction only needs the Trp/Phe anchor.
        pytest.param(VH[: _FWR4 + 1], "fwr4_short", False, True, id="fwr4_one_residue"),
        pytest.param(VH[: _FWR4 + 6], "fwr4_short", False, True, id="fwr4_cut"),
        pytest.param(VH[: _FWR4 - 6], "cdr3_partial", False, False, id="ends_mid_cdr3"),
        pytest.param(VH[:_FWR3_END], "cdr3_missing", False, False, id="ends_in_fwr3"),
    ],
)
def test_truncation_cterm(seq, cterm, complete, anchored):
    d = _domain(seq)
    assert d.truncation_cterm == cterm
    assert d.truncation_nterm == "none"
    assert d.complete_vdj is complete
    # Without both anchors there is no junction, not a fragment of one, and
    # no telling whether V and J are in frame.
    assert (d.junction_aa is not None) is anchored
    assert d.productive is (True if anchored else None)
    assert d.stop_codon is False


@pytest.mark.parametrize(
    "seq,stop,productive",
    [
        # A read frameshifted in CDR3: out-of-frame residues with a stop
        # where the CDR3 and J should be.
        pytest.param(VH[:_FWR3_END] + "SVTRPGAREPW*SPSP", True, False, id="truncated_then_stop"),
        pytest.param(VH[:_FWR3_END] + "SVTRPGAREPWSPSP", False, None, id="truncated_no_stop"),
        # Past a whole domain the residues are no longer V(D)J.
        pytest.param(VH + "ASTKGP*", False, True, id="complete_then_stop"),
    ],
)
def test_stop_codon_after_the_domain(seq, stop, productive):
    d = _domain(seq)
    # The stop lies outside the numbered domain, so only _stop_after sees it.
    assert "*" not in seq[: d.end + 1]
    assert d.stop_codon is stop
    assert d.productive is productive


# The first residues of the lambda and TRB C regions, ending in a stop as a
# translated transcript does (kappa: test_complete_light_chain_is_complete).
_C_STARTS = {"L": "GQPKAAPS*", "B": "EDLNKVFPP*"}


@pytest.mark.parametrize(
    "tail", ["", "c", "*"], ids=["domain", "domain_then_c", "domain_then_stop"]
)
@pytest.mark.parametrize(
    "chain,scheme",
    [
        *(("L", scheme) for scheme in ("imgt", "kabat", "chothia", "martin", "aho")),
        ("B", "imgt"),
        ("B", "aho"),
    ],
)
def test_a_whole_short_j_chain_reaches_the_end_of_fwr4(chain, scheme, tail):
    # IGL and TRB J genes end at IMGT 127, as IGK's do. AHo's extend_to
    # position past it takes a C residue but never a stop.
    seq = {"L": _VL_LAMBDA, "B": corpus_sequence("tcr_1g4", "tcr_beta")}[chain]
    seq += _C_STARTS[chain] if tail == "c" else tail
    d = number([seq], ncpu=1, scheme=scheme, restrict={chain})[0].domains[0]
    assert d.truncation_cterm == "none"
    assert d.stop_codon is False
    assert d.productive is True


# A light chain's J germline ends at IMGT 127: its next residue, R in a kappa
# constant region, is not part of the V domain. Pembrolizumab VL is kappa and
# ends ...FGGGTKVEIK, on 127.
_SCHEMES = ["imgt", "kabat", "chothia", "martin", "aho"]


def _light(seq: str, scheme: str, **kwargs):
    res = number([seq], ncpu=1, scheme=scheme, restrict={"K"}, **kwargs)[0]
    assert len(res.domains) == 1
    return res.domains[0]


@pytest.mark.parametrize("assign_germline", [False, True])
@pytest.mark.parametrize("scheme", _SCHEMES)
@pytest.mark.parametrize(
    "tail",
    [
        pytest.param("", id="bare"),
        pytest.param("RTVAAPSVFIFPPS", id="constant_region"),
        pytest.param("*GSHHHHHH", id="stop_then_tag"),
    ],
)
def test_complete_light_chain_is_complete(scheme, tail, assign_germline):
    d = _light(VL + tail, scheme, assign_germline=assign_germline)
    assert d.truncation_cterm == "none"
    # A stop past a whole domain is not part of it.
    assert d.stop_codon is False
    assert d.productive is True


@pytest.mark.parametrize("scheme", _SCHEMES)
def test_light_chain_one_residue_short(scheme):
    d = _light(VL[:-1], scheme)
    assert d.truncation_cterm == "fwr4_short"
    assert d.productive is True


def test_aho_does_not_number_a_stop_past_the_domain():
    # AHo takes the residue after IMGT 127 as 149, but not a stop.
    d = _light(VL + "*GSHHHHHH", "aho")
    assert d.end == len(VL) - 1
    assert d.numbering[-1] == ((148, " "), "K")
    # A residue there is still numbered.
    assert _light(VL + "RTVAAP", "aho").numbering[-1] == ((149, " "), "R")


@pytest.mark.parametrize("tail", ["RTVAAP", "*GSHHHHHH"])
def test_aho_149_is_the_same_on_the_slow_numbering_path(monkeypatch, tail):
    """A domain with a repeated label or a two-letter code is numbered by
    gap_missing, not the compact packing; AHo's 149 must not depend on it."""
    from gracer.numbering.schemes import engine

    compact = _light(VL + tail, "aho")
    monkeypatch.setattr(engine, "_repeats_a_label", lambda dom, *_: np.unique(dom))
    slow = _light(VL + tail, "aho")
    assert list(slow.numbering) == list(compact.numbering)
    assert slow.end == compact.end


@pytest.mark.parametrize("backend", ["hmmer", "nw"])
def test_aho_149_does_not_take_the_next_domains_first_residue(backend):
    # Two VLs with no linker: the residue after the first is the second's
    # first, which it owns, so the first domain stops at 148.
    first, second = number([VL + VL], scheme="aho", ncpu=1, backend=backend)[0].domains
    assert first.end == len(VL) - 1 < second.start
    assert first.numbering[-1] == ((148, " "), "K")


def test_j_call_records_its_germline_end():
    k = _light(VL, "imgt", assign_germline=True)
    h = number([VH], ncpu=1, restrict={"H"}, assign_germline=True)[0].domains[0]
    assert k.germlines["j_imgt_end"] == 127
    assert h.germlines["j_imgt_end"] == 128


def test_without_a_j_call_the_species_usual_j_end_decides():
    k = _light(VL, "imgt")
    assert "j_imgt_end" not in k.germlines
    assert k._usual_j_end == 127
    # Heavy J genes end on 128: reaching 127 is one residue short. Where a
    # species' J genes mostly end on 127 (human TRG, a shark), a domain
    # reaching 127 is complete without a J call.
    h = _domain(VH[:-1])
    assert h._usual_j_end == 128 and h.truncation_cterm == "fwr4_short"
    assert dataclasses.replace(h, _usual_j_end=127).truncation_cterm == "none"


def test_usual_j_end_is_the_majority_end_and_the_earlier_on_a_tie(monkeypatch):
    from gracer.annotation import germline

    germline._ensure_loaded()
    full, short = "A" * 128, "A" * 127 + "-"
    monkeypatch.setitem(
        germline.all_germlines["J"],
        "Z",
        {"Mostly127": {"a": short, "b": short, "c": full}, "Tie": {"a": short, "b": full}},
    )
    monkeypatch.setattr(germline, "_j_end_cache", {})
    assert germline.usual_j_end("Z", "Mostly127") == 127
    assert germline.usual_j_end("Z", "Tie") == 127
    assert germline.usual_j_end("Z", "Absent") is None


@pytest.mark.offline
@pytest.mark.parametrize(
    "scheme,chain,j_end,expected",
    [
        ("imgt", "K", None, 127),
        ("imgt", "B", None, 127),
        ("imgt", "H", None, 128),
        ("imgt", "G", 127, 127),
        ("kabat", "L", None, 107),
        ("chothia", "H", None, 113),
        ("martin", "K", None, 107),
        ("aho", "L", None, 148),
        ("aho", "H", 127, 148),
    ],
)
def test_fwr4_last_position(scheme, chain, j_end, expected):
    assert fwr4_last_position(scheme, chain, j_end) == expected


@pytest.mark.parametrize(
    "seq,nterm",
    [
        pytest.param(VH[5:], "fwr1_short", id="fwr1_cut"),
        pytest.param(VH[_CDR1:], "fwr1_missing", id="starts_at_cdr1"),
        pytest.param(VH[_CDR1 + 4 :], "cdr1_partial", id="starts_mid_cdr1"),
        pytest.param(VH[VH.index("MYWVRQ") :], "cdr1_missing", id="starts_in_fwr2"),
    ],
)
def test_truncation_nterm(seq, nterm):
    d = _domain(seq)
    assert d.truncation_nterm == nterm
    assert d.truncation_cterm == "none"
    # complete_vdj needs FWR1 from its first position.
    assert d.complete_vdj is False


class TestFwr4MissingNeedsAnIntactCdr3:
    """fwr4_missing is decided on the numbering, so these strip positions from a
    real one rather than rely on where HMMER ends a read that stops exactly at
    the CDR3 boundary — that depends on which germline HMMs are loaded."""

    def _ending_at(self, last_pos: int):
        full = number([VH], ncpu=1, restrict={"H"})[0].domains[0]
        kept = [(p, a) for p, a in full.numbering if p[0] <= last_pos]
        return dataclasses.replace(full, numbering=kept)

    def test_complete_cdr3_without_fwr4(self):
        d = self._ending_at(117)
        assert d.truncation_cterm == "fwr4_missing"
        assert d.complete_vdj is False

    def test_three_cdr3_residues_is_partial_not_missing_fwr4(self):
        # Short stretches are anchored to both CDR3 ends, so a numbering that
        # reaches 117 with under four CDR3 residues is not an intact CDR3.
        full = number([VH], ncpu=1, restrict={"H"})[0].domains[0]
        kept = [(p, a) for p, a in full.numbering if p[0] < 105 or p[0] in (105, 116, 117)]
        d = dataclasses.replace(full, numbering=kept)
        assert d.truncation_cterm == "cdr3_partial"


class TestReadsCutBeforeFwr4:
    """A read that ends where FWR4 would start is numbered to its last residue:
    its CDR3 ends on the J motif, so nothing is left for the C-terminal flank."""

    @pytest.mark.parametrize("backend", ["hmmer", "nw"])
    def test_complete_cdr3_without_fwr4(self, backend):
        full = number([VH], ncpu=1, backend=backend, restrict={"H"})[0].domains[0]
        cut = VH[:_FWR4]
        d = number([cut], ncpu=1, backend=backend, restrict={"H"})[0].domains[0]
        assert d.end == len(cut) - 1
        assert d.cdr3_aa == full.cdr3_aa
        assert d.truncation_cterm == "fwr4_missing"

    def test_mid_cdr3_cut_stays_partial(self):
        # No J motif in the read, so nothing says where its CDR3 ends. hmmer
        # only: nw aligns this read to its end and puts the last residue on
        # 117, so it already reports fwr4_missing without any extension.
        cut = VH[: _FWR4 - 4]
        d = number([cut], ncpu=1, backend="hmmer", restrict={"H"})[0].domains[0]
        assert d.truncation_cterm == "cdr3_partial"


_VL_LAMBDA = (
    "QSALTQPASVSGSPGQSITISCTGTSSDVGGYNYVSWYQQHPGKAPKLMIYDVSNRPSGVSNRFSGSKSGNTASLTISGLQ"
    "AEDEADYYCSSYTSSSTLVFGGGTKLTVL"
)


class TestVJRegionSplit:
    """v_region / j_region hand each germline its own share of CDR3; d_region
    is what lies between them on a chain with D genes."""

    def _fwr1_to_fwr3(self, d) -> str:
        return d.fwr1_aa + d.cdr1_aa + d.fwr2_aa + d.cdr2_aa + d.fwr3_aa

    @pytest.mark.parametrize("seq", [VH, VL], ids=["heavy", "kappa"])
    def test_none_without_germlines(self, seq):
        # The CDR3 shares are unknown without calls: None, not a framework-only
        # string that would differ from the same property with calls.
        d = number([seq], ncpu=1)[0].domains[0]
        assert d.v_region is None
        assert d.j_region is None
        assert d.d_region is None

    @pytest.mark.parametrize("seq", [VH, VL, _VL_LAMBDA], ids=["heavy", "kappa", "lambda"])
    def test_splits_cdr3_between_v_and_j(self, seq):
        d = number([seq], ncpu=1, assign_germline=True)[0].domains[0]
        n_v = d.germlines["v_cdr3_residues"]
        n_j = d.germlines["j_cdr3_residues"]
        assert n_v > 0 and n_j > 0
        assert n_v + n_j <= len(d.cdr3_aa)
        assert d.v_region == self._fwr1_to_fwr3(d) + d.cdr3_aa[:n_v]
        assert d.j_region == d.cdr3_aa[-n_j:] + d.fwr4_aa

    def test_heavy_d_region_is_the_rest_of_cdr3(self):
        d = number([VH], ncpu=1, assign_germline=True)[0].domains[0]
        n_v = d.germlines["v_cdr3_residues"]
        n_j = d.germlines["j_cdr3_residues"]
        assert d.d_region == d.cdr3_aa[n_v : len(d.cdr3_aa) - n_j]
        domain = self._fwr1_to_fwr3(d) + d.cdr3_aa + d.fwr4_aa
        assert d.v_region + d.d_region + d.j_region == domain

    @pytest.mark.parametrize(
        "cdr3_mid, split",
        [("", ("AK", "", "Y")), ("G", ("AK", "G", "Y")), ("GSG", ("AK", "GSG", "Y"))],
    )
    def test_shares_are_what_the_germlines_explain(self, cdr3_mid, split):
        """IGHV3-23 (...CAK) and IGHJ4 (FDY...), the J's first two residues
        trimmed: J explains one CDR3 residue, not FDY's three. The shares were
        the germlines' lengths, so J claimed AKY and the parts overlapped."""
        import json

        from gracer.paths import GERMLINE_JSON

        with open(GERMLINE_JSON) as fh:
            db = json.load(fh)
        v = db["V"]["H"]["Homo sapiens"]["IGHV3-23*01"].replace("-", "")
        j = db["J"]["H"]["Homo sapiens"]["IGHJ4*02"][108:].replace("-", "")
        assert v.endswith("CAK") and j.startswith("FDYW")
        seq = v + cdr3_mid + j[2:]
        d = number([seq], ncpu=1, restrict={"H"}, assign_germline=True)[0].domains[0]
        assert d.v_call.startswith("IGHV3-23") and d.j_call.startswith("IGHJ4")
        assert d.cdr3_aa == "AK" + cdr3_mid + "Y"
        n_v, n_j = d.germlines["v_cdr3_residues"], d.germlines["j_cdr3_residues"]
        assert (d.cdr3_aa[:n_v], d.d_region, d.cdr3_aa[len(d.cdr3_aa) - n_j :]) == split
        assert d.v_region + d.d_region + d.j_region == seq[d.start : d.end + 1]

    @pytest.mark.parametrize("seq", [VL, _VL_LAMBDA], ids=["kappa", "lambda"])
    def test_light_has_no_d_region(self, seq):
        d = number([seq], ncpu=1, assign_germline=True)[0].domains[0]
        assert d.chain_type in ("K", "L")
        assert d.d_region is None

    @pytest.mark.parametrize(
        "scheme, cdr_definition",
        [("chothia", None), ("kabat", None), ("chothia", "contact"), ("imgt", "north")],
    )
    @pytest.mark.parametrize("seq", [VH, VL, _VL_LAMBDA], ids=["heavy", "kappa", "lambda"])
    def test_split_holds_under_every_cdr_definition(self, seq, scheme, cdr_definition):
        """The germline split is counted in IMGT, so it does not follow a
        definition whose FWR3 reaches into IMGT CDR3 (Chothia L89-90 are IMGT
        105-106) or stops short of it."""
        imgt = number([seq], ncpu=1, assign_germline=True)[0].domains[0]
        d = number(
            [seq], ncpu=1, assign_germline=True, scheme=scheme, cdr_definition=cdr_definition
        )[0].domains[0]
        assert (d.v_region, d.d_region, d.j_region) == (
            imgt.v_region,
            imgt.d_region,
            imgt.j_region,
        )


@pytest.mark.parametrize("scheme", ["imgt", "kabat"])
def test_numbering_looks_up_a_residue_by_its_scheme_position(scheme):
    numbering = number([VH], ncpu=1, scheme=scheme)[0].numbering
    for (pos, ins), aa in numbering:
        label = f"{pos}{ins.strip()}"
        assert numbering[label] == numbering[(pos, ins)] == numbering.get(label) == aa
        assert label in numbering and label.lower() in numbering
    assert numbering[0] == ((1, " "), "Q")  # an int still indexes the list
    assert numbering[0] in numbering
    assert "111ZZ" not in numbering and "foo" not in numbering
    assert numbering.get("111ZZ") is None and numbering.get("200", "x") == "x"
    with pytest.raises(KeyError):
        numbering["111ZZ"]


def test_numbering_lookup_reads_two_letter_insertion_codes():
    from gracer.numbering.compact import _CompactNumbering

    num = _CompactNumbering.from_pairs([((111, " "), "A"), ((111, "AA"), "C"), ((112, " "), "-")])
    assert (num["111"], num["111AA"], num[(111, "AA")], num["112"]) == ("A", "C", "C", "-")
    assert "111A" not in num


def _labels(pairs):
    return [f"{pos}{ins.strip()}" for (pos, ins), _aa in pairs]


def test_numbering_slices_by_scheme_labels_both_ends_included():
    imgt = number([VH], ncpu=1, scheme="imgt")[0].numbering
    cdr3 = imgt["105":"117"]
    assert "".join(aa for _, aa in cdr3 if aa != "-") == "ARRDYRFDMGFDY"
    assert _labels(cdr3)[0] == "105" and _labels(cdr3)[-1] == "117"
    labels = _labels(imgt)
    assert cdr3 == list(imgt)[labels.index("105") : labels.index("117") + 1]
    assert imgt[(27, " ") : "38"] == imgt["27":"38"]
    assert imgt[:"3"] == list(imgt)[:3] and imgt["127":] == list(imgt)[-2:]
    assert imgt[2:5] == list(imgt)[2:5]  # an int slice still slices the list
    assert imgt[np.int64(2) : np.int64(5)] == imgt[2:5] and imgt[np.int64(0)] == imgt[0]
    kabat = number([VH], ncpu=1, scheme="kabat")[0].numbering
    # The end label is the position itself: 82A-82C come before 83, not 82.
    assert _labels(kabat["81":"82"]) == ["81", "82"]
    assert _labels(kabat["81":"83"]) == ["81", "82", "82A", "82B", "82C", "83"]
    with pytest.raises(KeyError):
        kabat["35A":]
    with pytest.raises(TypeError):
        imgt[0:"38"]
    with pytest.raises(TypeError):
        imgt["1":"38":2]


def test_a_plain_label_past_the_domain_clamps_to_its_end():
    numbering = number([VH[10:-5]], ncpu=1, scheme="imgt")[0].numbering
    first, last = numbering[0][0][0], numbering[-1][0][0]
    assert first > 1 and last < 128
    assert numbering["1":"26"] == numbering[f"{first}" : "26"]
    assert numbering["100":"128"] == numbering["100" : f"{last}"]
    assert numbering["1":"1"] == [] and numbering["128":] == []


@pytest.mark.parametrize("scheme", ["imgt", "kabat"])
def test_sequence_index_finds_each_numbered_residue_in_the_input(scheme):
    seq = "GGGG" + VH  # a leader, so the index is not the numbering's
    res = number([seq], ncpu=1, scheme=scheme)[0]
    d = res.domains[0]
    for (pos, ins), aa in d.numbering:
        label = f"{pos}{ins.strip()}"
        i = d.sequence_index(label)
        assert (i is None) if aa == "-" else (seq[i] == aa)
    assert res.sequence_index("64") == d.sequence_index("64")
    if scheme == "imgt":  # CDR2 INPS--NGGT: 64 is the second G
        assert d.sequence_index("64") == seq.index("GGTNF") + 1
    with pytest.raises(KeyError):
        d.sequence_index("35Z")


def test_sequence_index_mutates_only_that_position():
    d = number([VH], ncpu=1, scheme="imgt")[0].domains[0]
    i = d.sequence_index("64")
    variant = number([VH[:i] + "A" + VH[i + 1 :]], ncpu=1, scheme="imgt")[0].numbering
    assert [(a, b) for a, b in zip(d.numbering, variant) if a != b] == [
        (((64, " "), "G"), ((64, " "), "A"))
    ]


def test_sequence_index_is_none_on_a_gap_and_a_keyerror_without_a_domain():
    d = number([VH], ncpu=1, scheme="imgt")[0].domains[0]
    assert d.numbering["60"] == "-" and d.sequence_index("60") is None
    with pytest.raises(KeyError):
        number(["AAAA"], ncpu=1)[0].sequence_index("64")


def test_mutate_substitutes_by_scheme_position():
    seq = "GGGG" + VH
    res = number([seq], ncpu=1, scheme="imgt")[0]
    variant = res.mutate({"64": "A", (27, " "): "W"})
    changed = [(k, a, b) for k, (a, b) in enumerate(zip(seq, variant)) if a != b]
    assert changed == [
        (res.domains[0].sequence_index("27"), seq[res.domains[0].sequence_index("27")], "W"),
        (res.domains[0].sequence_index("64"), "G", "A"),
    ]
    renumbered = number([variant], ncpu=1, scheme="imgt")[0].numbering
    assert (renumbered["27"], renumbered["64"]) == ("W", "A")
    assert res.mutate({}) == seq


@pytest.mark.parametrize(
    "mutations,domain,error",
    [
        pytest.param({"60": "A"}, 0, ValueError, id="gap"),
        pytest.param({"35Z": "A"}, 0, KeyError, id="unlisted"),
        pytest.param({"64": "AA"}, 0, ValueError, id="two_letters"),
        pytest.param({"64": "-"}, 0, ValueError, id="not_an_amino_acid"),
        pytest.param({"64": "A"}, 1, ValueError, id="no_such_domain"),
    ],
)
def test_mutate_refuses_what_is_not_a_substitution(mutations, domain, error):
    res = number([VH], ncpu=1, scheme="imgt")[0]
    with pytest.raises(error):
        res.mutate(mutations, domain=domain)
