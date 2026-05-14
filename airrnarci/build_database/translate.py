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
