"""Length rules on a region the alignment starts or stops inside.

A read cut inside a Chothia, Kabat, Martin or AHo length-ruled region used to
be relabelled as if the part it saw were the whole region, which gapped or
shifted the residues it had. The region is now counted with its unseen states
filled except the chain's usual gaps (``Scheme.usual_gaps``), so a read whose
unseen part is germline-like keeps the full read's labels.
"""

import numpy as np
import pytest

from gracer.numbering import DELETE, MATCH, StateVector
from gracer.numbering.schemes import SCHEMES, number_batch
from gracer.numbering.schemes.tables import USUAL_GAPS, FromStart

_RULED = ["chothia", "kabat", "martin", "aho"]
_CASES = [(scheme, chain) for scheme in _RULED for chain in SCHEMES[scheme]]


def _germline_like(chain: str) -> tuple[StateVector, str]:
    """A full-length domain filling every state but the chain's usual gaps,
    which are deletions, as on an aligner's path."""
    kind = [DELETE if s in USUAL_GAPS[chain] else MATCH for s in range(1, 129)]
    si = np.cumsum([k == MATCH for k in kind]) - 1
    si = np.where(np.array(kind) == MATCH, si, -1)
    data = np.array([list(range(1, 129)), kind, si], dtype=np.int32)
    return StateVector.from_data(data), "A" * int(si.max() + 1)


def _cut(sv: StateVector, side: str, p: int) -> StateVector:
    """``sv`` from state ``p`` on (N) or up to it (C), starting and ending on a
    residue as a read's path does."""
    keep = sv.state >= p if side == "N" else sv.state <= p
    data = sv.data[:, keep]
    residues = np.flatnonzero(data[2] >= 0)
    return StateVector.from_data(np.ascontiguousarray(data[:, residues[0] : residues[-1] + 1]))


def _labels(result) -> dict[int, tuple[int, str]]:
    numbering, start, _end = result
    real = [(pos, aa) for pos, aa in numbering if aa != "-"]
    return {start + k: pos for k, (pos, _) in enumerate(real)}


def _in_from_start_region(table, state: int) -> bool:
    firsts = [r.first_state for r in table.regions]
    r = max(i for i, f in enumerate(firsts) if f <= state)
    return isinstance(table.regions[r].rule, FromStart)


@pytest.mark.offline
@pytest.mark.parametrize("scheme,chain", _CASES, ids=[f"{s}-{c}" for s, c in _CASES])
def test_germline_like_read_cut_anywhere_keeps_its_labels(scheme, chain):
    table = SCHEMES[scheme][chain]
    sv, seq = _germline_like(chain)
    (full,) = number_batch([sv], [seq], [table])
    want = _labels(full)
    cuts = [("N", p) for p in range(2, 61)] + [("C", p) for p in range(30, 105)]
    cut_svs = [_cut(sv, side, p) for side, p in cuts]
    results = number_batch(cut_svs, [seq] * len(cuts), [table] * len(cuts))
    for (side, p), cut_sv, result in zip(cuts, cut_svs, results):
        if side == "N" and _in_from_start_region(table, int(cut_sv.state[0])):
            continue  # FW1 numbers from its first residue by design (FromStart)
        got = _labels(result)
        moved = {k: (want[k], v) for k, v in got.items() if want[k] != v}
        assert not moved, (side, p, moved)


def test_usual_gaps_are_the_states_most_germline_v_genes_leave_empty():
    from gracer.annotation import germline

    germline._ensure_loaded()
    for chain, by_species in germline.all_germlines["V"].items():
        if chain == "D":
            # TRD's set pools human and mouse TRDV genes (the TRAVx/DVy genes
            # it shares with TRA have TRA's layout); the test database's few
            # human TRDV alleles cannot recompute it.
            continue
        alleles = [s for genes in by_species.values() for s in genes.values()]
        filled = np.zeros(105)
        for s in alleles:
            filled[1 : min(len(s), 104) + 1] += [c != "-" for c in s[:104]]
        empty = {s for s in range(1, 105) if filled[s] < len(alleles) / 2}
        assert empty == USUAL_GAPS[chain], chain


def _residue_labels(domain, offset: int = 0) -> dict[int, tuple[int, str]]:
    """Each numbered residue's label, keyed by its index in the full sequence."""
    real = [pos for pos, aa in domain.numbering if aa != "-"]
    return {offset + domain.start + k: pos for k, pos in enumerate(real)}


@pytest.mark.parametrize("scheme", _RULED)
def test_read_starting_inside_cdr1_keeps_the_full_reads_labels(scheme):
    # Pembrolizumab VH cut inside its CDR1 (from IMGT 35; a cut before 35
    # lands next to the 31-34 gap, which the aligner closes up).
    from _data import VH

    from gracer import number

    imgt = _residue_labels(number([VH], scheme="imgt", ncpu=1)[0].domains[0])
    cut = min(k for k, (pos, _) in imgt.items() if pos >= 35)
    imgt_part = _residue_labels(number([VH[cut:]], scheme="imgt", ncpu=1)[0].domains[0], cut)
    assert all(imgt[k] == v for k, v in imgt_part.items())  # the alignment did not move

    want = _residue_labels(number([VH], scheme=scheme, ncpu=1)[0].domains[0])
    got = _residue_labels(number([VH[cut:]], scheme=scheme, ncpu=1)[0].domains[0], cut)
    assert {k: (want[k], v) for k, v in got.items() if want[k] != v} == {}
