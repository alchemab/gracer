from Bio.Data import CodonTable

_bt = CodonTable.unambiguous_dna_by_id[1]
_CODON_TABLE = {**_bt.forward_table, **{c: "*" for c in _bt.stop_codons}}

_RC_TABLE = str.maketrans("ACGTacgt", "TGCAtgca")


def _codons(nt: str) -> list[str]:
    """Consecutive complete codons of *nt*; a trailing partial codon is dropped."""
    return [nt[i : i + 3] for i in range(0, len(nt) - 2, 3)]


def _ungapped(nt: str, frame: int) -> str:
    return nt[frame:].upper().replace("-", "").replace(".", "")


def _translate(nt: str, frame: int = 0) -> str:
    """Translate NT (gaps stripped), truncating at the first stop codon."""
    peptide = "".join(_CODON_TABLE.get(c, "X") for c in _codons(_ungapped(nt, frame)))
    return peptide.split("*", 1)[0]


def _translate_with_stops(nt: str, frame: int = 0) -> str:
    """Translate without truncating at stop codons; stop codons become 'X'."""
    peptide = "".join(_CODON_TABLE.get(c, "X") for c in _codons(_ungapped(nt, frame)))
    return peptide.replace("*", "X")


def _reverse_complement(nt: str) -> str:
    return nt.translate(_RC_TABLE)[::-1]


def _d_six_frame(allele: str, nt_seq: str) -> list[tuple[str, str]]:
    """Six-frame translation (3 forward + 3 reverse-complement) for a D-gene NT.

    Returns ``[(allele_with_suffix, aa_seq), ...]`` where suffix is ``_f1``..``_f3``
    for forward frames and ``_rf1``..``_rf3`` for reverse-complement frames.
    Frames yielding fewer than 3 residues are dropped.
    """
    rc_seq = _reverse_complement(nt_seq)
    results: list[tuple[str, str]] = []
    for strand_seq, suffix in ((nt_seq, "_f"), (rc_seq, "_rf")):
        for frame in range(3):
            aa_seq = _translate_with_stops(strand_seq, frame)
            if len(aa_seq) < 3:
                continue
            results.append((f"{allele}{suffix}{frame + 1}", aa_seq))
    return results


def _translate_gapped_nt(nt: str, frame: int = 0) -> str:
    """Translate IMGT-gapped NT to gapped AA, mapping '...' codons to '.'."""
    peptide = "".join(
        "." if "." in c else _CODON_TABLE.get(c, "X") for c in _codons(nt[frame:].upper())
    )
    return peptide.split("*", 1)[0]
