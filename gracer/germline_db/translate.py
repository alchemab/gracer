from Bio.Data import CodonTable

from ._imgt import J_118_MOTIFS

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


# J-PHE/J-TRP, G, x, G: the FR4 motif starting at IMGT 118. FR4 runs 10 to 12
# residues, so a hit counts only that far from the end of the translated J
# (one either side, as in alignments.formatting._j_anchor).
_J_FR4_MOTIF = J_118_MOTIFS[0]


def _has_fr4_motif(peptide: str) -> bool:
    return any(9 <= len(peptide) - m.start() <= 13 for m in _J_FR4_MOTIF.finditer(peptide))


def _j_frame(nt: str, declared: int = 0) -> int:
    """Reading frame of a J gene: *declared*, unless the sequence says otherwise.

    The source's frame (GENE-DB codon_start, OGRDB j_codon_frame; frame 0 for
    custom FASTA and for V-QUEST, whose headers leave codon_start empty) wins
    whenever its translation carries the FR4 motif, and when no other frame
    does either (shark CGDG J genes, TRAJ35's CGSG). It loses only to the
    single other frame that does. Two sources need that:

    - V-QUEST Chondrichthyes: frame 0 was wrong for 19 IGHJ alleles
      (Heterodontus IGHJ1*01 read TPWTTGDKGPW for AMDYWGQGTMVTVTA; Raja
      IGHJ1*01 and IGHJ3*01 hit a stop after one residue).
    - GENE-DB 2026-05-11 gives human IGLJ2A*01 codon_start 1 where IGLJ2*01,
      the identical sequence, has 2; frame 0 reads CGIRRRDQADRP instead of
      VVFGGGTKLTVL.
    """
    if _has_fr4_motif(_translate(nt, declared)):
        return declared
    others = [f for f in range(3) if f != declared and _has_fr4_motif(_translate(nt, f))]
    return others[0] if len(others) == 1 else declared


def _j_leftover(nt: str, frame: int) -> str:
    """The nucleotides a J gene leaves after its last whole codon in *frame*:
    the start of the codon the J-C splice completes."""
    rest = _ungapped(nt, frame)
    return rest[len(rest) - len(rest) % 3 :]


def _c_translation(nt: str, j_leftover: str | None) -> str:
    """Translate a C gene whose sequence starts at the CH1 (or CL) exon.

    The J-C splice usually splits the first codon: OGRDB's human IGHC
    exons start ``CC|TCC ACC AAG`` (the codon's first nucleotide is the
    J's last), so frame 0 reads PPPRAH… for IgG1's ASTKGP…. The frame is
    the one with the longest stop-free translation, ties going to the one
    the J's splice phase implies, and the split codon is rebuilt from
    *j_leftover* (see _j_leftover) so the peptide starts with the residue
    right after the J, where a read's C tail does. Without a leftover that
    completes it, the split residue is left out.
    """
    phase = (3 - len(j_leftover)) % 3 if j_leftover is not None else 0
    frame = max(range(3), key=lambda f: (len(_translate(nt, f)), f == phase))
    peptide = _translate(nt, frame)
    if frame and j_leftover is not None and len(j_leftover) + frame == 3:
        split = _CODON_TABLE.get((j_leftover + nt[:frame]).upper(), "X")
        if split != "*":
            peptide = split + peptide
    return peptide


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
    """Translate IMGT-gapped NT to gapped AA, mapping '...' (or '---') codons to '.'."""
    peptide = "".join(
        "." if "." in c or "-" in c else _CODON_TABLE.get(c, "X")
        for c in _codons(nt[frame:].upper())
    )
    return peptide.split("*", 1)[0]
