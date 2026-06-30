from Bio.Data import CodonTable

_bt = CodonTable.unambiguous_dna_by_id[1]
_CODON_TABLE = {**_bt.forward_table, **{c: "*" for c in _bt.stop_codons}}

_RC_TABLE = str.maketrans("ACGTacgt", "TGCAtgca")


def _translate(nt: str, frame: int = 0) -> str:
    nt = nt[frame:].upper().replace("-", "").replace(".", "")
    aa = []
    for i in range(0, len(nt) - 2, 3):
        codon = nt[i : i + 3]
        aa.append(_CODON_TABLE.get(codon, "X"))
    peptide = "".join(aa)
    if "*" in peptide:
        peptide = peptide[: peptide.index("*")]
    return peptide


def _translate_with_stops(nt: str, frame: int = 0) -> str:
    """Translate without truncating at stop codons; stop codons become 'X'."""
    nt = nt[frame:].upper().replace("-", "").replace(".", "")
    aa = []
    for i in range(0, len(nt) - 2, 3):
        codon = nt[i : i + 3]
        aa_char = _CODON_TABLE.get(codon, "X")
        aa.append("X" if aa_char == "*" else aa_char)
    return "".join(aa)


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
    nt = nt[frame:].upper()
    aa = []
    i = 0
    while i + 2 < len(nt):
        codon = nt[i : i + 3]
        if "." in codon:
            aa.append(".")
        else:
            aa.append(_CODON_TABLE.get(codon, "X"))
        i += 3
    result = "".join(aa)
    if "*" in result:
        result = result[: result.index("*")]
    return result
