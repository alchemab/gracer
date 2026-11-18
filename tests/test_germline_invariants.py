"""Structural checks on the built germline database.

Most numbering bugs that reached users came from the alignments the build
writes, not from the aligners: GENE-DB insertion-column gapping (regap.py), J
genes placed by length instead of the IMGT 118 motif, the mouse strain merge.
These tests read the database the session fixture built and check what IMGT
fixes for every allele, so a build change that shifts a column fails here
before it shows up as a CDR boundary one residue off.

The invariants are scoped to human and mouse. Shark VNAR and camelid V genes
legitimately break some of them (VNAR has no W41 in places; shark J genes
mostly lack the F/W-G-x-G motif), so a wider test build must not be asserted
against them unchanged.
"""

import json
import re

import pytest

from gracer.germline_db.translate import _translate
from gracer.paths import GERMLINE_JSON

_SPECIES = ("Homo sapiens", "Mus musculus")

# IMGT 118 to the end of the J: 127 on kappa, lambda and TRB, 128 elsewhere.
# Human TRG mixes both (TRGJ1/TRGJ2/TRGJP end at 127), so it has no entry.
_J_LAST_POSITION = {"H": 128, "K": 127, "L": 127, "A": 128, "B": 127, "D": 128}

# TRAJ35 carries J-CYS in place of J-PHE/J-TRP (IMGT lists it as such).
_J_118_EXCEPTIONS = {("A", "TRAJ35*01")}

# IMGT's gapped nucleotide sequence keeps this allele in frame across a 1-nt
# deletion, so the stored protein (translated from the gapped sequence) differs
# from a translation of the ungapped one after the deletion.
_NT_FRAMESHIFT_EXCEPTIONS = {("H", "IGHV5-10-1*02")}

# Mouse alleles with a framework insertion (after IMGT 8 in TRAV13-3, after 85
# in TRAV4-4/DV10, which TRD shares): the 128-column row has no position for
# it, so the stored protein is one residue short of the gene. A read keeps the
# residue, aligned as an insertion.
_FRAMEWORK_INSERTION_EXCEPTIONS = {
    ("A", "TRAV13D-3*02"),
    ("A", "TRAV13N-3*01"),
    ("A", "TRAV4-4/DV10*01"),
    ("D", "TRAV4-4/DV10*01"),
}

# J alleles IMGT records without their 3' end: anchored on their motif, they
# stop short of the chain's last J position (TRAJ45*02 ends FGKGTQLII).
_J_3PRIME_PARTIAL = {("A", "TRAJ45*02")}


@pytest.fixture(scope="module")
def database():
    with open(GERMLINE_JSON) as fh:
        return json.load(fh)


def _alleles(database, gene_type):
    """(chain, species, allele, gapped sequence) for every human/mouse allele."""
    for chain, by_species in database[gene_type].items():
        for species in _SPECIES:
            for allele, seq in by_species.get(species, {}).items():
                yield chain, species, allele, seq


def _at(seq: str, imgt_position: int) -> str:
    return seq[imgt_position - 1]


def test_database_covers_the_build_config(database):
    """The scoped invariants below would pass vacuously on an empty database."""
    for gene_type in ("V", "J"):
        assert {c for c, *_ in _alleles(database, gene_type)} >= {"H", "K", "L", "A", "B"}


def test_v_alleles_fill_the_128_column_window(database):
    bad = [(c, a, len(s)) for c, _, a, s in _alleles(database, "V") if len(s) != 128]
    assert not bad


def test_v_alleles_keep_the_conserved_anchors(database):
    """1st-CYS 23, CONSERVED-TRP 41 and 2nd-CYS 104 on every V allele."""
    bad = [
        (c, sp, a, _at(s, 23), _at(s, 41), _at(s, 104))
        for c, sp, a, s in _alleles(database, "V")
        if (_at(s, 23), _at(s, 41), _at(s, 104)) != ("C", "W", "C")
    ]
    assert not bad


@pytest.mark.parametrize("cdr, start, end", [("CDR1", 27, 38), ("CDR2", 56, 65)])
def test_v_cdr_gaps_sit_in_the_middle(database, cdr, start, end):
    """IMGT removes CDR1/CDR2 positions from the centre outward.

    A CDR of L residues fills (L+1)//2 columns from its start and the rest
    against its end, with one contiguous run of gaps between. Re-gapping that
    puts an insertion column in the wrong place breaks this.
    """
    bad = []
    for c, sp, a, s in _alleles(database, "V"):
        seg = s[start - 1 : end]
        residues = seg.replace("-", "")
        half = (len(residues) + 1) // 2
        expected = residues[:half] + "-" * (len(seg) - len(residues)) + residues[half:]
        if seg != expected:
            bad.append((c, sp, a, seg))
    assert not bad


def test_v_protein_matches_its_nucleotide_sequence(database):
    """The gapped protein is the stored nucleotide germline, translated."""
    bad = []
    for c, sp, a, s in _alleles(database, "V"):
        if (c, a) in _NT_FRAMESHIFT_EXCEPTIONS | _FRAMEWORK_INSERTION_EXCEPTIONS:
            continue
        nt = database["V_nt"].get(c, {}).get(sp, {}).get(a)
        if nt is None:
            continue
        if s.replace("-", "") not in _translate(nt):
            bad.append((c, sp, a))
    assert not bad


def test_j_alleles_anchor_118_on_the_phe_trp_motif(database):
    """J-PHE or J-TRP at 118 and the G of G-x-G at 121."""
    bad = [
        (c, sp, a, s[113:])
        for c, sp, a, s in _alleles(database, "J")
        if (c, a) not in _J_118_EXCEPTIONS and not (_at(s, 118) in "FW" and _at(s, 121) == "G")
    ]
    assert not bad


def test_j_alleles_are_one_block_ending_where_the_chain_ends(database):
    bad = []
    for c, sp, a, s in _alleles(database, "J"):
        if len(s) != 128 or not re.fullmatch(r"-*[A-Z*]+-*", s):
            bad.append((c, sp, a, s))
        elif (
            c in _J_LAST_POSITION
            and (c, a) not in _J_3PRIME_PARTIAL
            and len(s.rstrip("-")) != _J_LAST_POSITION[c]
        ):
            bad.append((c, sp, a, s[108:]))
    assert not bad


def test_j_protein_matches_its_nucleotide_sequence(database):
    bad = []
    for c, sp, a, s in _alleles(database, "J"):
        nt = database["J_nt"].get(c, {}).get(sp, {}).get(a)
        if nt is None:
            continue
        if not any(s.replace("-", "") in _translate(nt, f) for f in range(3)):
            bad.append((c, sp, a))
    assert not bad


# ── Golden alleles ────────────────────────────────────────────────────────────
#
# Exact gapped sequences for a few alleles per locus. The V genes agree with
# IMGT's own gapped germlines; the J genes are placed by the 118 motif. A diff
# here is a build change to review, not a test to regenerate.

_V_GOLDEN = [
    (
        "H",
        "IGHV1-18*01",
        "QVQLVQSGA-EVKKPGASVKVSCKASGYTF----TSYGISWVRQAPGQGLEWMGWISAY--NGNTNYAQKLQ-GRVTMTTDTSTSTAYMELRSLRSDDTAVYYCAR",
    ),
    (
        "H",
        "IGHV3-23*01",
        "EVQLLESGG-GLVQPGGSLRLSCAASGFTF----SSYAMSWVRQAPGKGLEWVSAISGS--GGSTYYADSVK-GRFTISRDNSKNTLYLQMNSLRAEDTAVYYCAK",
    ),
    (
        "H",
        "IGHV4-34*01",
        "QVQLQQWGA-GLLKPSETLSLTCAVYGGSF----SGYYWSWIRQPPGKGLEWIGEINHS---GSTNYNPSLK-SRVTISVDTSKNQFSLKLSSVTAADTAVYYCAR",
    ),
    (
        "K",
        "IGKV1-39*01",
        "DIQMTQSPSSLSASVGDRVTITCRASQSI------SSYLNWYQQKPGKAPKLLIYAA-------SSLQSGVP-SRFSGSG--SGTDFTLTISSLQPEDFATYYCQQSY",
    ),
    (
        "K",
        "IGKV3-20*01",
        "EIVLTQSPGTLSLSPGERATLSCRASQSVS-----SSYLAWYQQKPGQAPRLLIYGA-------SSRATGIP-DRFSGSG--SGTDFTLTISRLEPEDFAVYYCQQYG",
    ),
    (
        "L",
        "IGLV2-14*01",
        "QSALTQPAS-VSGSPGQSITISCTGTSSDVG---GYNYVSWYQQHPGKAPKLMIYEV-------SNRPSGVS-NRFSGSK--SGNTASLTISGLQAEDEADYYCSSYT",
    ),
    (
        "L",
        "IGLV1-40*01",
        "QSVLTQPPS-VSGAPGQRVTISCTGSSSNIG---AGYDVHWYQQLPGTAPKLLIYGN-------SNRPSGVP-DRFSGSK--SGTSASLAITGLQAEDEADYYCQSYD",
    ),
    (
        "A",
        "TRAV1-1*01",
        "GQSLEQ-PSEVTAVEGAIVQINCTYQTSG------FYGLSWYQQHDGGAPTFLSYNAL----DGLEET-----GRFSSFLSRSDSYGYLLLQELQMKDSASYFCAVR",
    ),
    (
        "A",
        "TRAV12-2*01",
        "QKEVEQNSGPLSVPEGAIASLNCTYSDRG------SQSFFWYRQYSGKSPELIMFIYS----NGDKED-----GRFTAQLNKASQYVSLLIRDSQPSDSATYLCAVN",
    ),
    (
        "B",
        "TRBV20-1*01",
        "GAVVSQHPSWVICKSGTSVKIECRSLDFQ------ATTMFWYRQFPKQSLMLMATSNEG---SKATYEQGVEKDKFLINHA-SLTLSTLTVTSAHPEDSSFYICSAR",
    ),
    (
        "B",
        "TRBV7-9*01",
        "DTGVSQNPRHKITKRGQNVTFRCDPISEH-------NRLYWYRQTLGQGPEFLTYFQN----EAQLEKSRLLSDRFSAERP-KGSFSTLEIQRTEQGDSAMYLCASSL",
    ),
]

# (chain, allele, IMGT 109-128, J_cdr3 head)
_J_GOLDEN = [
    ("H", "IGHJ4*02", "------FDYWGQGTLVTVSS", "YFDY"),
    ("H", "IGHJ6*01", "------MDVWGQGTTVTVSS", "YYYYYGMDV"),
    ("K", "IGKJ1*01", "-------WTFGQGTKVEIK-", "WT"),
    ("L", "IGLJ2*01", "-------VVFGGGTKLTVL-", None),
    ("A", "TRAJ35*01", "------VLHCGSGTQVIVLP", "IGFGNVLH"),
    ("A", "TRAJ16*01", "------KLLFARGTMLKVDL", None),
    ("B", "TRBJ2-7*01", "-----YEQYFGPGTRLTVT-", "SYEQY"),
]


@pytest.mark.parametrize("chain, allele, expected", _V_GOLDEN, ids=[g[1] for g in _V_GOLDEN])
def test_v_golden(database, chain, allele, expected):
    assert database["V"][chain]["Homo sapiens"][allele] == expected.ljust(128, "-")


@pytest.mark.parametrize("chain, allele, window, head", _J_GOLDEN, ids=[g[1] for g in _J_GOLDEN])
def test_j_golden(database, chain, allele, window, head):
    assert database["J"][chain]["Homo sapiens"][allele] == "-" * 108 + window
    if head is not None:
        assert database["J_cdr3"][chain]["Homo sapiens"][allele] == head


def test_hmms_without_database_json_is_an_error_not_skipped_germlines(tmp_path, monkeypatch):
    """With database.json gone but the HMMs there, germline assignment was
    skipped without a word."""
    import pytest

    from gracer.annotation import germline
    from gracer.exceptions import DatabaseError

    (tmp_path / "hmms").mkdir()
    (tmp_path / "hmms" / "germline.hmm").write_text("")
    monkeypatch.setattr(germline, "GERMLINE_JSON", tmp_path / "database.json")
    monkeypatch.setattr(germline, "HMM_DIR", tmp_path / "hmms")
    germline._forget_database()
    try:
        with pytest.raises(DatabaseError, match="database.json is missing"):
            germline._ensure_loaded()
    finally:
        monkeypatch.undo()
        germline._forget_database()
