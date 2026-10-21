"""Derived DomainResult properties that land in every AIRR row or the Python
API: N/C-terminal truncation labels, complete_vdj, and the V/J region split."""

import dataclasses

import pytest
from _data import VH, VL

from gracer import number

# Pembrolizumab VH under IMGT:
#   fwr1 QVQLVQSGVEVKKPGASVKVSCKAS  cdr1 GYTFTNYY  fwr2 MYWVRQAPGQGLEWMGG
#   cdr2 INPSNGGT  fwr3 NFNEKFKNRVTLTTDSSTTTAYMELKSLQFDDTAVYYC
#   cdr3 ARRDYRFDMGFDY  fwr4 WGQGTTVTVSS
_FWR4 = VH.index("WGQG")
_CDR1 = VH.index("GYTFTNYY")


def _domain(seq: str):
    res = number([seq], ncpu=1, restrict={"H"})[0]
    assert len(res.domains) == 1, "truncated read was not numbered"
    return res.domains[0]


@pytest.mark.parametrize(
    "seq,cterm,complete",
    [
        pytest.param(VH, "none", True, id="full"),
        pytest.param(VH[: _FWR4 + 6], "fwr4_short", True, id="fwr4_cut"),
        pytest.param(VH[: _FWR4 - 6], "cdr3_partial", False, id="ends_mid_cdr3"),
        pytest.param(VH[: VH.index("YYCAR")], "cdr3_missing", False, id="ends_in_fwr3"),
    ],
)
def test_truncation_cterm(seq, cterm, complete):
    d = _domain(seq)
    assert d.truncation_cterm == cterm
    assert d.truncation_nterm == "none"
    assert d.complete_vdj is complete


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
        cut = VH[: VH.index("WGQG")]
        d = number([cut], ncpu=1, backend=backend, restrict={"H"})[0].domains[0]
        assert d.end == len(cut) - 1
        assert d.cdr3_aa == full.cdr3_aa
        assert d.truncation_cterm == "fwr4_missing"

    def test_mid_cdr3_cut_stays_partial(self):
        # No J motif in the read, so nothing says where its CDR3 ends. hmmer
        # only: nw aligns this read to its end and puts the last residue on
        # 117, so it already reports fwr4_missing without any extension.
        cut = VH[: VH.index("WGQG") - 4]
        d = number([cut], ncpu=1, backend="hmmer", restrict={"H"})[0].domains[0]
        assert d.truncation_cterm == "cdr3_partial"


_VL_LAMBDA = (
    "QSALTQPASVSGSPGQSITISCTGTSSDVGGYNYVSWYQQHPGKAPKLMIYDVSNRPSGVSNRFSGSKSGNTASLTISGLQ"
    "AEDEADYYCSSYTSSSTLVFGGGTKLTVL"
)


class TestVJRegionSplit:
    """v_region / j_region: heavy chains split at CDR3 (it holds N/D additions);
    light chains hand each germline its own share of CDR3."""

    def _fwr1_to_fwr3(self, d) -> str:
        return d.fwr1_aa + d.cdr1_aa + d.fwr2_aa + d.cdr2_aa + d.fwr3_aa

    @pytest.mark.parametrize("assign_germline", [False, True])
    def test_heavy_excludes_cdr3(self, assign_germline):
        d = number([VH], ncpu=1, assign_germline=assign_germline)[0].domains[0]
        assert d.v_region == self._fwr1_to_fwr3(d)
        assert d.j_region == d.fwr4_aa

    def test_light_without_germlines_excludes_cdr3(self):
        d = number([VL], ncpu=1)[0].domains[0]
        assert d.chain_type in ("K", "L")
        assert d.v_region == self._fwr1_to_fwr3(d)
        assert d.j_region == d.fwr4_aa

    def test_light_with_germlines_splits_cdr3_between_v_and_j(self):
        d = number([VL], ncpu=1, assign_germline=True)[0].domains[0]
        n_v = d.germlines["v_cdr3_residues"]
        n_j = d.germlines["j_cdr3_residues"]
        assert n_v > 0 and n_j > 0
        assert n_v + n_j <= len(d.cdr3_aa)
        assert d.v_region == self._fwr1_to_fwr3(d) + d.cdr3_aa[:n_v]
        assert d.j_region == d.cdr3_aa[-n_j:] + d.fwr4_aa

    @pytest.mark.parametrize(
        "scheme, cdr_definition",
        [("chothia", None), ("kabat", None), ("chothia", "contact"), ("imgt", "north")],
    )
    @pytest.mark.parametrize("seq", [VL, _VL_LAMBDA], ids=["kappa", "lambda"])
    def test_light_split_holds_under_every_cdr_definition(self, seq, scheme, cdr_definition):
        """The germline split is counted in IMGT, so a definition whose FWR3
        reaches into IMGT CDR3 (Chothia L89-90 are IMGT 105-106) does not hand
        the V region those residues twice: V runs to whichever ends later, the
        definition's FWR3 or the V germline's share, and J likewise."""
        imgt = number([seq], ncpu=1, assign_germline=True)[0].domains[0]
        d = number(
            [seq], ncpu=1, assign_germline=True, scheme=scheme, cdr_definition=cdr_definition
        )[0].domains[0]
        assert d.v_region == max(self._fwr1_to_fwr3(d), imgt.v_region, key=len)
        assert d.j_region == max(d.fwr4_aa, imgt.j_region, key=len)
        domain = self._fwr1_to_fwr3(d) + d.cdr3_aa + d.fwr4_aa
        assert domain.startswith(d.v_region) and domain.endswith(d.j_region)

    def test_sequence_result_forwards_to_the_first_domain(self):
        res = number([VL], ncpu=1, assign_germline=True)[0]
        assert res.v_region == res.domains[0].v_region
        assert res.j_region == res.domains[0].j_region
