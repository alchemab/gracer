"""V/J identity is scored over the read's observed span: a
truncated read must not hand the call to a reference that is itself missing
the positions the read lacks."""

import numpy as np
import pytest
from _data import VH

from gracer import number
from gracer.annotation import germline
from gracer.annotation.germline import _best_germlines, _identities

# Human light chains whose cut reads were called IGLV2-11*03 / IGKV2-40*02,
# references that start at IMGT 9 and 19, before identity used the span.
_IGLV2_14 = (
    "QSALTQPASVSGSPGQSITISCTGTSSDVGGYNYVSWYQQHPGKAPKLMIYDVSNRPSGVSNRFSGSKSGNTAS"
    "LTISGLQAEDEADYYCSSYTSSSTLLYVFGTGTKVTVL"
)
_IGKV2_28 = (
    "DIVMTQSPLSLPVTPGEPASISCRSSQSLLHSNGYNYLDWYLQKPGQSPQLLIYLGSNRASGVPDRFSGSGSGTD"
    "FTLKISRVEAEDVGVYYCMQALQTPRTFGQGTKLEIK"
)


def _rows(*seqs: str) -> np.ndarray:
    return np.vstack([np.frombuffer(s.encode("ascii"), dtype=np.uint8) for s in seqs])


def test_reference_missing_the_unread_positions_gains_nothing():
    body = "QVQLVESGGGLVQPGGSLRLSCAAS" + "A" * 103
    full = body  # the read's own allele
    partial = "---" + body[3:10] + "W" + body[11:]  # starts at 4, one mismatch
    query = _rows("---" + body[3:])
    matrix = _rows(full, partial)
    nongap = (matrix != ord("-")).astype(np.float32)
    ident = _identities(query, matrix, nongap)
    ((hit, mismatch, row),) = _best_germlines(
        query, matrix, [("sp", "V1*01"), ("sp", "V2*01")], ident
    )
    assert (hit.gene, hit.identity, mismatch, row) == ("V1*01", 1.0, 0, 0)


@pytest.mark.parametrize("seq", [_IGLV2_14, _IGKV2_28], ids=["IGLV2-14", "IGKV2-28"])
@pytest.mark.parametrize("cut", [9, 15, 18])
def test_cut_light_chain_keeps_its_v_gene(seq, cut):
    full, trimmed = number([seq, seq[cut:]], ncpu=1, species=["Homo sapiens"], assign_germline=True)
    genes = [{a.split("*")[0] for a in r.v_call.split(",")} for r in (full, trimmed)]
    assert genes[0] & genes[1], (full.v_call, trimmed.v_call)


def test_full_length_identity_is_over_the_whole_germline():
    """A read spanning every IMGT position scores as before: matches over all
    of the called germline's residues."""
    res = number([VH], ncpu=1, restrict={"H"}, assign_germline=True)[0]
    d = res.domains[0]
    assert d.truncation_nterm == "none" and d.truncation_cterm == "none"
    hit = d.germlines["v_gene"]
    ref = germline.all_germlines["V"]["H"][hit.species][hit.gene]
    imgt = dict((pos, aa) for (pos, ins), aa in d.numbering if ins == " ")
    matches = sum(imgt.get(i + 1) == g for i, g in enumerate(ref) if g != "-")
    assert hit.identity == pytest.approx(matches / sum(g != "-" for g in ref))


@pytest.mark.parametrize("extra", [0, 2, 4])
def test_read_cut_before_the_j_has_no_j_call(extra):
    """No J residue in the span: every J scores 0, and argmax would otherwise
    name the first allele as the call."""
    cut = VH.index("YYCAR") + 3 + extra
    d = number([VH[:cut]], ncpu=1, assign_germline=True)[0].domains[0]
    assert d.germlines["v_gene"] is not None
    assert d.germlines["j_gene"] is None
    assert d.j_region is None
