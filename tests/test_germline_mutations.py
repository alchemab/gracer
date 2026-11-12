"""mutations: where a domain differs from its V and J calls, and the junction
codons that neither the list nor ``*_aa_mismatch`` counts."""

import csv

import numpy as np
import pytest

from gracer import annotate, number
from gracer.annotation import germline
from gracer.annotation.germline import GermlineHit, _junction_columns, _mutation_list
from gracer.numbering import StateVector

# IGHV3-23*01 + a CDR3 + IGHJ4: identical to its germlines outside the junction.
_VH = (
    "EVQLLESGGGLVQPGGSLRLSCAASGFTFSSYAMSWVRQAPGKGLEWVSAISGSGGSTYYADSVKGRFTISRDNSKNTLYLQMNSLRAEDTAVYYCAK"
    "DRGYSSGWYFDYWGQGTLVTVSS"
)
# IGKV1-39*01 + IGKJ1*01.
_VK = (
    "DIQMTQSPSSLSASVGDRVTITCRASQSISSYLNWYQQKPGKAPKLLIYAASSLQSGVPSRFSGSGSGTDFTLTISSLQPEDFATYYC"
    "QQSYSTPWTFGQGTKVEIK"
)
_HUMAN = ["Homo sapiens"]


def _domain(seq: str, scheme: str = "imgt"):
    (result,) = number([seq], ncpu=1, scheme=scheme, species=_HUMAN, mutations=True)
    return result.domains[0]


def _row(gene_type: str, chain: str, allele: str) -> tuple[str, str]:
    germline._ensure_loaded()
    nt = germline.all_germlines[f"{gene_type}_nt"][chain]["Homo sapiens"][allele]
    return germline.all_germlines[gene_type][chain]["Homo sapiens"][allele], nt


# ── The list ──────────────────────────────────────────────────────────────────


def test_germline_domain_has_no_mutations():
    d = _domain(_VH)
    assert "IGHV3-23*01" in d.v_call and "IGHJ4" in d.j_call
    assert (d.v_mutations, d.j_mutations, d.v_aa_mismatch, d.j_aa_mismatch) == ([], [], 0, 0)


@pytest.mark.parametrize(
    ("scheme", "expected"),
    [
        ("imgt", [("36", "S", "T"), ("100", "A", "G")]),
        ("kabat", [("31", "S", "T"), ("88", "A", "G")]),
    ],
)
def test_mutations_are_labelled_in_the_scheme(scheme, expected):
    # CDR1 S (Kabat H31, the first CDR1 residue) and FWR3 A (Kabat H88).
    seq = _VH.replace("FSSYAMS", "FSTYAMS").replace("RAEDTAV", "RAEDTGV")
    d = _domain(seq, scheme)
    assert d.v_mutations == expected
    assert d.v_aa_mismatch == 2


def test_x_is_not_a_mutation():
    d = _domain(_VH.replace("GGGLVQPGG", "GGGLXQPGG"))
    assert (d.v_mutations, d.v_aa_mismatch) == ([], 0)


@pytest.mark.offline
def test_state_matrix_keeps_residues_as_given():
    # io upper-cases input; a stop must reach the matrix as '*', not changed
    # by any further case folding (clearing bit 5 turned it into a newline).
    sv = StateVector.from_pairs([((i + 1, "m"), i) for i in range(4)])
    rows = germline._build_state_matrix([germline._DomainSpec(sv, "QV*X", "H", "")])
    assert rows[0][:4].tobytes() == b"QV*X"


def test_a_stop_in_v_is_a_mutation_to_star(tmp_path):
    seq = _VH.replace("FSSYAMS", "F*SYAMS")
    assert ("35", "S", "*") in _domain(seq).v_mutations
    out = tmp_path / "out.tsv"
    annotate([seq], str(out), ncpu=1, species=_HUMAN, mutations=True)
    assert len(out.read_text().splitlines()) == 2
    (row,) = csv.DictReader(open(out), delimiter="\t")
    assert "S35*" in row["v_mutations_aa"].split(",")


def test_not_requested_is_none():
    (result,) = number([_VH], ncpu=1, species=_HUMAN, assign_germline=True)
    assert result.v_mutations is None and result.j_mutations_ambiguous is None


def test_list_and_count_agree():
    variants = [
        _VH,
        _VH.replace("FSSYAMS", "FSTYAMS").replace("YFDYW", "YFDNW"),
        _VH.replace("YCAKD", "YCATD"),
        _VK,
        _VK.replace("YCQQS", "YCHQS").replace("TFGQG", "SFGQG"),
    ]
    for result in number(variants, ncpu=1, species=_HUMAN, mutations=True):
        d = result.domains[0]
        assert len(d.v_mutations) == d.v_aa_mismatch
        assert len(d.j_mutations) == d.j_aa_mismatch


# ── Junction codons ───────────────────────────────────────────────────────────


def test_last_v_codon_is_not_a_mutation():
    # IGHV3-23 ends ...YYCAK: K106 is its last full codon, where V 3' trimming
    # and N addition replace residues.
    d = _domain(_VH.replace("YCAKD", "YCATD"))
    assert "IGHV3-23*01" in d.v_call
    assert (d.v_mutations, d.v_aa_mismatch) == ([], 0)


def test_light_chain_v_cdr3_is_kept():
    # IGKV1-39 encodes QQSYSTP: Q105 is five codons from the V end.
    d = _domain(_VK.replace("YCQQS", "YCHQS"))
    assert d.v_mutations == [("105", "Q", "H")]


def test_heavy_j_junction_codons():
    # IGHJ4 reads (Y)FDYWGQG: F115 and D116 are its second and third codons,
    # Y117 its fourth.
    assert _domain(_VH.replace("YFDYW", "YFEYW")).j_mutations == []
    assert _domain(_VH.replace("YFDYW", "YFDNW")).j_mutations == [("117", "Y", "N")]


def test_light_j_junction_codons():
    # IGKJ1 reads WTFGQG: W116 and T117 are its first two codons.
    d = _domain(_VK.replace("TPWTFGQG", "TPWSFGQG"))
    assert "IGKJ1" in d.j_call
    assert (d.j_mutations, d.j_aa_mismatch) == ([], 0)


@pytest.mark.parametrize(
    ("gene_type", "chain", "allele", "imgt"),
    [
        ("V", "H", "IGHV3-23*01", [106]),
        ("V", "K", "IGKV1-39*01", []),  # the V gene runs past its row's IMGT 108
        ("J", "H", "IGHJ4*02", [115, 116]),
        ("J", "H", "IGHJ6*02", []),  # YYYYYG sit before the row's M115
        ("J", "K", "IGKJ1*01", [116, 117]),
    ],
)
def test_junction_columns(gene_type, chain, allele, imgt):
    row, nt = _row(gene_type, chain, allele)
    assert [c + 1 for c in _junction_columns(gene_type, chain, row, nt)] == imgt


def test_junction_columns_without_a_nucleotide_germline():
    row, _ = _row("V", "K", "IGKV1-39*01")
    assert [c + 1 for c in _junction_columns("V", "K", row, None)] == [108]
    row, _ = _row("J", "H", "IGHJ4*02")
    assert [c + 1 for c in _junction_columns("J", "H", row, None)] == [115, 116]


# ── Tied calls ────────────────────────────────────────────────────────────────


def test_ambiguous_lists_positions_a_tied_allele_carries():
    def arr(s: str) -> np.ndarray:
        return np.frombuffer(s.encode("ascii"), dtype=np.uint8)

    base = "A" * 128
    a = base
    b = base[:9] + "S" + base[10:]
    matrix = np.vstack([arr(a), arr(b)])
    query = arr(base[:9] + "S" + base[10:19] + "T" + base[20:])
    hit = GermlineHit("sp", "V1*01", 0.99, [("sp", "V1*01"), ("sp", "V2*01")])
    index = {("sp", "V1*01"): 0, ("sp", "V2*01"): 1}
    junction = np.zeros((2, 128), dtype=bool)
    muts, ambiguous = _mutation_list(query, matrix, 0, junction, hit, index)
    assert muts == [("10", "A", "S"), ("20", "A", "T")]
    assert ambiguous == ["10"]


def test_tied_call_names_mutations_and_row_follow_the_first_allele_by_name():
    """A cross-species tie where the table order and the name order disagree:
    the call, its species, the row returned and the mismatch count must all
    describe the first tied allele by name, as ``v_call`` lists it.

    sp_b's allele is full length with two mismatches (126/128); sp_a's covers
    half the positions with one (63/64). The identities are equal, the
    mismatch counts are not, so a pick by table order shows as mismatch 2."""
    from gracer.annotation.germline import _best_germlines, _identities

    def arr(s: str) -> np.ndarray:
        return np.frombuffer(s.encode("ascii"), dtype=np.uint8)

    query = "A" * 128
    full = "S" + "A" * 62 + "S" + "A" * 64  # two mismatches over 128 positions
    half = "S" + "A" * 63 + "-" * 64  # one mismatch over 64 positions
    matrix = np.vstack([arr(full), arr(half)])
    nongap = matrix != ord("-")
    names = [("sp_b", "V9*01"), ("sp_a", "V1*01")]
    ident = _identities(arr(query)[None], matrix, nongap)
    [(hit, mismatch, row)] = _best_germlines(arr(query)[None], matrix, names, ident)
    assert hit.tied == [("sp_a", "V1*01"), ("sp_b", "V9*01")]
    assert hit.identity == 126 / 128 == 63 / 64
    assert (hit.species, hit.gene) == ("sp_a", "V1*01")
    assert row == 1
    assert mismatch == 1


# ── Output columns ────────────────────────────────────────────────────────────


def test_annotate_writes_the_columns(tmp_path):
    seq = _VH.replace("FSSYAMS", "FSTYAMS").replace("YFDYW", "YFDNW")
    out = tmp_path / "out.tsv"
    annotate([seq, _VH], str(out), ncpu=1, species=_HUMAN, mutations=True)
    mutated, germline = csv.DictReader(open(out), delimiter="\t")
    assert mutated["v_mutations_aa"] == "S36T"
    assert mutated["j_mutations_aa"] == "Y117N"
    assert germline["v_mutations_aa"] == ""
    assert "v_mutations_ambiguous" in mutated

    plain = tmp_path / "plain.tsv"
    annotate([_VH], str(plain), ncpu=1, species=_HUMAN, assign_germline=True)
    header = open(plain).readline().split("\t")
    assert "v_mutations_aa" not in header
