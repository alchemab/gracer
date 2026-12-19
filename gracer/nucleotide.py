"""Nucleotide input for the hmmer and nw backends: each read is translated in
its six frames, and the frame whose translation scores best against the
profiles (ungapped, as the pre-classifier scores) is the one aligned and
numbered. Phase 1 and Phase 2 see an amino-acid sequence as for any other run;
the runner attaches the read and frame to each result afterwards
(:func:`attach_frames`), and the writer derives the nucleotide columns from
them.

Frames are 0-2 (forward, offset 0-2) and 3-5 (reverse complement, offset 0-2).
Numba-free: pool workers import it to attach frames. The scorer it calls
(profiles.best_ungapped_scores) imports numba only for a large batch.

How the frame rule, the J-tail trim and their constants were chosen:
docs/nucleotide-input.md.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Callable, Sequence

import numpy as np

from .numbering import MAX_NUCLEOTIDES

if TYPE_CHECKING:
    from .models import SequenceResult

# Standard genetic code, codon index = 16 * b1 + 4 * b2 + b3 over T, C, A, G.
_CODE = b"FFLLSSSSYY**CC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG"
_UNKNOWN = 4  # any base outside ACGT(U): its codon translates to X
_BASE = np.full(256, _UNKNOWN, dtype=np.uint8)
for _i, _b in enumerate(b"TCAG"):
    _BASE[_b] = _BASE[_b + 32] = _i
_BASE[ord("U")] = _BASE[ord("u")] = 0
# Every IUPAC code the input check accepts: an ambiguity code complements to
# the code of the complementary bases (R = A/G to Y = C/T); N, S and W are
# their own complements. U complements to A, so U reads come back as DNA.
_COMPLEMENT = bytes.maketrans(
    b"ACGTURYKMBVDHNSWacgturykmbvdhnsw", b"TGCAAYRMKVBHDNSWtgcaayrmkvbhdnsw"
)
# 5 x 5 x 5 table so an unknown base needs no masking: any codon with one is X.
_TABLE = np.full(125, ord("X"), dtype=np.uint8)
for _a in range(4):
    for _b2 in range(4):
        for _c in range(4):
            _TABLE[25 * _a + 5 * _b2 + _c] = _CODE[16 * _a + 4 * _b2 + _c]
# IUPAC nucleotide codes. A read with anything else (a gap, a stop, a digit) is
# not translated and comes out unannotated, as an amino-acid sequence with a
# character outside its alphabet does. Ambiguity codes translate to X.
_IUPAC = str.maketrans("", "", "ACGTUNRYSWKMBDHVacgtunryswkmbdhv")

N_FRAMES = 6


def reverse_complement(read: str) -> str:
    return read.encode("ascii", "replace").translate(_COMPLEMENT)[::-1].decode()


def translate(read: str, frame: int) -> str:
    """``read`` translated in ``frame`` (0-5), whole codons only."""
    raw = read.encode("ascii", "replace")
    if frame >= 3:
        raw = raw.translate(_COMPLEMENT)[::-1]
    offset = frame % 3
    n = (len(raw) - offset) // 3
    if n <= 0:
        return ""
    b = _BASE[np.frombuffer(raw, dtype=np.uint8)[offset : offset + 3 * n]].reshape(n, 3)
    idx = 25 * b[:, 0].astype(np.int16) + 5 * b[:, 1] + b[:, 2]
    return bytes(_TABLE[idx]).decode()


def _codons(buf: bytes) -> np.ndarray:
    """The amino acid of the codon starting at every position of ``buf``
    (its last two positions start none)."""
    b = _BASE[np.frombuffer(buf, dtype=np.uint8)].astype(np.int16)
    out: np.ndarray = _TABLE[25 * b[:-2] + 5 * b[1:-1] + b[2:]]
    return out


def translate_frames(reads: Sequence[str]) -> list[str]:
    """Every read in its six frames, read-major (read 0's frames 0-5, then
    read 1's), as :func:`translate` gives them. One numpy pass per strand over
    the whole batch rather than one per read and frame."""
    lengths = [len(r) for r in reads]
    fwd = "".join(reads).encode("ascii", "replace")
    total = len(fwd)
    aa = (_codons(fwd), _codons(fwd.translate(_COMPLEMENT)[::-1]))
    out: list[str] = []
    start = 0
    for n in lengths:
        # Read k sits at [start, start + n) forward, at [total - start - n,
        # total - start) reverse complemented. Its last codon starts at n - 3.
        for strand, s in ((0, start), (1, total - start - n)):
            for offset in range(3):
                if offset > n - 3:
                    out.append("")
                else:
                    out.append(aa[strand][s + offset : s + n - 2 : 3].tobytes().decode())
        start += n
    return out


def translatable(read: str) -> bool:
    """Whether ``read`` is translated at all: IUPAC codes only, and within
    :data:`numbering.MAX_NUCLEOTIDES`."""
    return len(read) <= MAX_NUCLEOTIDES and not read.translate(_IUPAC)


def nt_span(frame: int, aa_start: int, aa_end: int) -> tuple[int, int]:
    """0-based inclusive nucleotide span, in the oriented read (reverse
    complemented for frames 3-5), of residues ``aa_start``..``aa_end``."""
    offset = frame % 3
    return offset + 3 * aa_start, offset + 3 * aa_end + 2


#: The J motif (IMGT 118-121, W/F G/A x G, then FWR4's first hydrophobic
#: residue at 124) and how many residues to keep past its first one. The
#: anchor keeps V and CDR3 stretches from matching (mouse IGHV2's CDR2
#: IWGDGSTN, camel CDR3s' WGVGS). Chosen in docs/nucleotide-input.md#j-tail-trim.
_J_MOTIF = re.compile(r"[WF][GA].G..[LVIF]")
J_TAIL = 20


def trim_after_j(translation: str, tail: int | None = None) -> str:
    """``translation`` cut ``tail`` residues past its last J motif, or whole
    when it has none. The constant region past J (CH1/CL is an Ig domain)
    otherwise drives HMMER past its filters at ~2.4x the cost; the last motif,
    not the first, so an scFv keeps its second domain."""
    tail = J_TAIL if tail is None else tail
    last = None
    for last in _J_MOTIF.finditer(translation):
        pass
    return translation if last is None else translation[: last.start() + tail]


#: Per unique read: the read, and the frame chosen (None when it was not
#: translated).
FrameMeta = list[tuple[str, "int | None"]]
FrameChooser = Callable[[list[tuple[str, str]], int], tuple[list[tuple[str, str]], FrameMeta]]


def frame_chooser(
    species: list[str] | None,
    restrict: frozenset[str] | set[str],
    trim: bool,
) -> FrameChooser:
    """A function that takes a batch's ``(name, read)`` pairs and ``ncpu``,
    and returns the ``(name, translation)`` pairs to align, each in the frame
    scoring best against the profiles the run aligns against, and the
    :data:`FrameMeta` for :func:`attach_frames`. ``trim`` cuts each
    translation past its J (:func:`trim_after_j`), unless the cut lowers the
    frame's score; the run turns it off when it calls C genes, which read the
    tail.

    Only the best frame goes on. Keeping every frame within 10 of the best
    and aligning them all changed 1 read in 13,500 (two frames 2.2 apart; the
    best gave no domain): see docs/nucleotide-input.md#frame-choice.
    """
    from .numbering.profiles import _stack_pssms, best_ungapped_scores, get_filtered_profiles

    profiles = get_filtered_profiles(species, restrict)
    stacked = _stack_pssms(profiles) if profiles else None

    def choose(named: list[tuple[str, str]], ncpu: int) -> tuple[list[tuple[str, str]], FrameMeta]:
        ok = [translatable(read) for _, read in named]
        whole = translate_frames([read if k else "" for (_, read), k in zip(named, ok)])
        flat = [trim_after_j(t) for t in whole] if trim else whole
        if stacked is None or not flat:
            best = np.zeros(len(named), dtype=np.intp)
        else:
            scores = best_ungapped_scores(flat, *stacked, ncpu=ncpu)
            # A cut that lowers its frame's score cut into the domain (a
            # mutated J motif, a motif-like stretch upstream of V): keep that
            # frame whole. A prefix holding the best segment scores the same.
            shortened = [i for i, (c, w) in enumerate(zip(flat, whole)) if len(c) < len(w)]
            if shortened:
                full = best_ungapped_scores([whole[i] for i in shortened], *stacked, ncpu=ncpu)
                for i, s in zip(shortened, full):
                    if s > scores[i]:
                        flat[i], scores[i] = whole[i], s
            best = scores.reshape(len(named), N_FRAMES).argmax(axis=1)
        aa = [
            (name, flat[N_FRAMES * i + int(f)]) for i, ((name, _), f) in enumerate(zip(named, best))
        ]
        meta: FrameMeta = [
            (read, int(f) if k else None) for (_, read), f, k in zip(named, best, ok)
        ]
        return aa, meta

    return choose


def attach_frames(results: list[SequenceResult], meta: FrameMeta) -> None:
    """Make each result one of a read: ``sequence`` the read, ``frame`` the
    frame its domains were numbered in (their start/end index
    ``SequenceResult.translation``)."""
    for result, (read, frame) in zip(results, meta):
        result.sequence = read
        result.nucleotide = True
        result.frame = frame
