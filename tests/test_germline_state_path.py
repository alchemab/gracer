"""Germline calls read the IMGT numbering, not the backend's state path.

Two species' HMMs can align the same CDR3 residues to different states (the
alpaca HMM put a human V's ``AR`` on states 105 and 107, the human HMM on 105
and 106). IMGT renumbers a CDR from its length, so the numbering came out the
same, but germline scoring read the raw states, and V calls changed with the
species of the winning HMM. Here a real alignment's CDR3 residues are moved
to other states and nothing downstream may change.
"""

from __future__ import annotations

import numpy as np
from _data import VH

from gracer.annotation.germline import _build_state_matrix, _DomainSpec
from gracer.numbering import DELETE, MATCH, StateVector
from gracer.numbering.hmm import run_hmmer
from gracer.runner.domains import number_sequences_from_alignment

# Pembrolizumab VH with a short CDR3 (ARDGFDY), so CDR3 has free states.
_START = VH.index("YYCAR") + len("YYC")
SEQ = VH[:_START] + "ARDGFDY" + VH[VH.index("WGQG") :]


def _repacked(sv: StateVector) -> StateVector:
    """``sv`` with its CDR3 residues (states 105-117) on other states: the
    first stays on 105, the rest move to the end of the loop."""
    state, kind, si = sv.state, sv.kind, sv.si
    in_cdr3 = (state >= 105) & (state <= 117)
    residues = si[in_cdr3 & (si >= 0)]
    k = len(residues)
    targets = [105, *range(118 - (k - 1), 118)]
    cdr3_state = np.arange(105, 118)
    cdr3_si = np.full(13, -1)
    cdr3_si[np.searchsorted(cdr3_state, targets)] = residues
    cdr3_kind = np.where(cdr3_si >= 0, MATCH, DELETE)
    first = int(np.argmax(in_cdr3))
    last = len(state) - int(np.argmax(in_cdr3[::-1]))
    return StateVector(
        np.concatenate([state[:first], cdr3_state, state[last:]]),
        np.concatenate([kind[:first], cdr3_kind, kind[last:]]),
        np.concatenate([si[:first], cdr3_si, si[last:]]),
    )


def test_calls_do_not_depend_on_the_cdr3_state_path():
    seqs = [("vh", SEQ)]
    (aln,) = run_hmmer(seqs, restrict={"H"})
    hits, (sv,), details, top = aln
    moved = _repacked(sv)
    # The two paths really do put different residues on the V's CDR3 states.
    raw = _build_state_matrix([_DomainSpec(s, SEQ, "H", "", "") for s in (sv, moved)])
    assert (raw[0, 104:117] != raw[1, 104:117]).any()

    (a,) = number_sequences_from_alignment(seqs, [aln], assign_germline=True)
    (b,) = number_sequences_from_alignment(
        seqs, [(hits, [moved], [dict(details[0])], top)], assign_germline=True
    )
    assert list(a.domains[0].numbering) == list(b.domains[0].numbering)
    assert a.domains[0].germlines == b.domains[0].germlines
    assert a.v_call
