"""Number nucleotide reads by translating them and running the protein backends.

Exploratory prototype: every read is translated in its six frames, all six
go through :func:`gracer.number` unchanged, and each read keeps the frame whose
domains score highest. Phase 1 and Phase 2 are untouched.

Frames are 0-2 (forward, offset 0-2) and 3-5 (reverse complement, offset 0-2).
"""

from __future__ import annotations

import re
from typing import Any, Sequence

import numpy as np

from .models import SequenceResult

# Standard genetic code, codon index = 16 * b1 + 4 * b2 + b3 over T, C, A, G.
_CODE = b"FFLLSSSSYY**CC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG"
_UNKNOWN = 4  # any base outside ACGT(U): its codon translates to X
_BASE = np.full(256, _UNKNOWN, dtype=np.uint8)
for _i, _b in enumerate(b"TCAG"):
    _BASE[_b] = _BASE[_b + 32] = _i
_BASE[ord("U")] = _BASE[ord("u")] = 0
_COMPLEMENT = bytes.maketrans(b"ACGTUacgtu", b"TGCAAtgcaa")
# 5 x 5 x 5 table so an unknown base needs no masking: any codon with one is X.
_TABLE = np.full(125, ord("X"), dtype=np.uint8)
for _a in range(4):
    for _b2 in range(4):
        for _c in range(4):
            _TABLE[25 * _a + 5 * _b2 + _c] = _CODE[16 * _a + 4 * _b2 + _c]

N_FRAMES = 6
#: Frames whose ungapped score is this close to a read's best still get the
#: full alignment. On 7,494 OAS reads (Jaffe 10x, Rubelt MiSeq, Bashford 454)
#: IgBLAST's frame scored >= 33.5 and was the argmax but once (2.2 behind);
#: the best other frame's 99th percentile was 27.6. 10 kept 1.00 frames/read.
PRESELECT_MARGIN = 10.0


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


def nt_span(frame: int, aa_start: int, aa_end: int) -> tuple[int, int]:
    """0-based inclusive nucleotide span, in the oriented read (reverse
    complemented for frames 3-5), of residues ``aa_start``..``aa_end``."""
    offset = frame % 3
    return offset + 3 * aa_start, offset + 3 * aa_end + 2


#: The J motif (IMGT 118-122: W/F G x G, then FWR4's T/S) and how many residues
#: to keep past its first one. The T/S matters: IGHV4-34's FR1 carries WGAG
#: (then L), and on a read whose J motif is mutated, cutting there drops the
#: whole domain. Over the human IG germlines it matches every J and no V.
#: FWR4 ends ten residues after 118; 20 leaves room for the last motif to sit
#: in CDR3 (FGSGS) when the J's own is mutated (WGQGI). 14 truncated FWR4 on
#: 1 read in 6,000; 20 and 30 changed none, 20 being the cheaper.
_J_MOTIF = re.compile(r"[WF]G.G[TS]")
J_TAIL = 20


def trim_after_j(translation: str, tail: int | None = None) -> str:
    """``translation`` cut ``tail`` residues past its last J motif, or whole
    when it has none. The constant region past J (CH1/CL is an Ig domain)
    otherwise drives HMMER past its filters at ~2.5x the cost; the last motif,
    not the first, so an scFv keeps its second domain."""
    tail = J_TAIL if tail is None else tail
    last = None
    for last in _J_MOTIF.finditer(translation):
        pass
    return translation if last is None else translation[: last.start() + tail]


def frame_scores(translations: Sequence[str], ncpu: int = 1) -> np.ndarray:
    """Best ungapped score of each translation over every profile (the
    pre-classifier's scorer). A stop (``*``) or ``X`` breaks a segment, so a
    wrong frame, stop-ridden, scores low."""
    from ._parallel import map_chunks
    from .numbering.profile_nw import _ungapped_scores_batch
    from .numbering.profiles import _encode, _get_profiles, _stack_pssms

    pssms, lengths = _stack_pssms(_get_profiles())

    def chunk(part: list[str]) -> list[float]:
        encs = [_encode(t) for t in part]
        offsets = np.zeros(len(encs) + 1, dtype=np.int64)
        np.cumsum([len(e) for e in encs], out=offsets[1:])
        flat = np.concatenate(encs) if encs else np.empty(0, dtype=np.int32)
        return list(_ungapped_scores_batch(flat, offsets, pssms, lengths).max(axis=1))

    return np.array([s for part in map_chunks(chunk, list(translations), ncpu) for s in part])


def _score(result: SequenceResult) -> float:
    return sum(d.bitscore for d in result.domains) if result.domains else float("-inf")


def number_nucleotide(
    reads: Sequence[str],
    frames: Sequence[Sequence[int]] | None = None,
    trim: bool | None = None,
    preselect: float | None = PRESELECT_MARGIN,
    **number_kwargs: Any,
) -> tuple[list[SequenceResult], list[int | None]]:
    """Number each read in the frame whose domains score highest.

    ``frames`` gives the frames to try per read (default: all six). ``trim``
    cuts each translation past its last J motif (:func:`trim_after_j`);
    default on, except with ``assign_c_gene``, which reads the tail.
    ``preselect`` keeps only the frames whose ungapped score
    (:func:`frame_scores`) is within that margin of the read's best; None
    aligns every frame. Returns one result per read, numbered on that frame's
    translation, and the chosen frame (None when no frame gave a domain).
    """
    from .runner.core import number

    if trim is None:
        trim = not number_kwargs.get("assign_c_gene", False)
    tried = [list(range(N_FRAMES)) for _ in reads] if frames is None else [list(f) for f in frames]
    flat = [translate(read, f) for read, fs in zip(reads, tried) for f in fs]
    if trim:
        flat = [trim_after_j(t) for t in flat]
    if preselect is not None:
        scores = frame_scores(flat, ncpu=number_kwargs.get("ncpu") or 1)
        kept_tried, kept_flat, k = [], [], 0
        for fs in tried:
            s = scores[k : k + len(fs)]
            keep = [j for j in range(len(fs)) if s[j] >= s.max() - preselect]
            kept_tried.append([fs[j] for j in keep])
            kept_flat += [flat[k + j] for j in keep]
            k += len(fs)
        tried, flat = kept_tried, kept_flat
    results = number(flat, **number_kwargs)
    chosen: list[SequenceResult] = []
    chosen_frame: list[int | None] = []
    k = 0
    for fs in tried:
        group = [results[k + j] for j in range(len(fs))]
        k += len(fs)
        best = max(range(len(fs)), key=lambda j: _score(group[j]))
        chosen.append(group[best])
        chosen_frame.append(fs[best] if group[best].domains else None)
    return chosen, chosen_frame
