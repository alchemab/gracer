"""top_germlines: each domain's best V and J genes, each named by its best
allele, with species and identities, ranked from the same scores the V and J
calls are made from."""

import csv

import numpy as np
import pytest

from gracer import annotate, number
from gracer.annotation import germline
from gracer.annotation.germline import _assign_j_genes, _top_germlines
from gracer.output.rows import _top_columns

# IGHV3-23*01 + a CDR3 + IGHJ4 (as in test_germline_mutations).
_VH = (
    "EVQLLESGGGLVQPGGSLRLSCAASGFTFSSYAMSWVRQAPGKGLEWVSAISGSGGSTYYADSVKGRFTISRDNSKNTLYLQMNSLRAEDTAVYYCAK"
    "DRGYSSGWYFDYWGQGTLVTVSS"
)
_HUMAN = ["Homo sapiens"]


# ── Ranking ───────────────────────────────────────────────────────────────────


def test_each_gene_appears_once_named_by_its_best_allele():
    names = [("sp", "V1*01"), ("sp", "V1*02"), ("sp", "V2*01"), ("sp", "V3*01")]
    ident = np.array([[0.90, 0.95, 0.93, 0.80]])
    assert _top_germlines(ident, names, 3) == [
        [("sp", "V1*02", 0.95), ("sp", "V2*01", 0.93), ("sp", "V3*01", 0.80)]
    ]


def test_tied_alleles_of_a_gene_are_named_by_the_first():
    names = [("sp", "V1*06"), ("sp", "V1*02"), ("sp", "V2*01")]
    ident = np.array([[0.9, 0.9, 0.8]])
    assert _top_germlines(ident, names, 5) == [[("sp", "V1*02", 0.9), ("sp", "V2*01", 0.8)]]


def test_equal_identities_across_genes_list_in_allele_name_order():
    names = [("sp", "V9*01"), ("sp", "V2*01"), ("sp", "V5*01")]
    ident = np.array([[0.9, 0.9, 0.9]])
    assert [a for _, a, _ in _top_germlines(ident, names, 2)[0]] == ["V2*01", "V5*01"]


def test_same_gene_name_in_two_species_is_two_entries():
    names = [("mouse", "IGHJ4*01"), ("human", "IGHJ4*02")]
    ident = np.array([[0.9, 0.9]])
    assert _top_germlines(ident, names, 5) == [
        [("mouse", "IGHJ4*01", 0.9), ("human", "IGHJ4*02", 0.9)]
    ]


def test_excluded_and_unscored_germlines_are_left_out():
    # A row with nothing above 0 gets None, as its call does, not [].
    names = [("sp", "V1*01"), ("other", "V2*01"), ("sp", "V3*01")]
    ident = np.array([[0.9, -1.0, 0.0], [0.0, -1.0, 0.0]])
    assert _top_germlines(ident, names, 5) == [[("sp", "V1*01", 0.9)], None]


def test_j_list_ranks_within_the_v_call_species(monkeypatch):
    def row(s: str) -> np.ndarray:
        return np.frombuffer(s.encode("ascii"), dtype=np.uint8)

    query = "-" * 117 + "WGQGTLVTVSS"
    human = "-" * 117 + "WGQGTLVTVSA"  # one mismatch
    mouse = "-" * 117 + "WGQGTLVTVSS"  # identical, but not the V call's species
    entry = germline._vj_matrix(
        "J", {"Homo sapiens": {"IGHJ4*01": human}, "Mus musculus": {"IGHJ4*01": mouse}}
    )
    # Built from the nucleotide germlines on first use; none here.
    entry["junction"] = np.zeros(entry["matrix"].shape, dtype=bool)
    entry["codon_states"] = germline._NO_CODON + entry["matrix"].astype(np.int16)
    monkeypatch.setitem(germline._germline_np, ("J", "H"), entry)
    monkeypatch.setattr(germline, "_species_mask_cache", {})
    monkeypatch.setattr(germline, "_encoding_cache", {})
    results: list = [{}]
    _assign_j_genes(row(query)[None, :], "H", {("Homo sapiens",): [(0, 0)]}, results, False, 5)
    assert results[0]["j_call_top"] == [("Homo sapiens", "IGHJ4*01", pytest.approx(10 / 11))]
    assert results[0]["j_gene"].call == "IGHJ4*01"


# ── Through number() ──────────────────────────────────────────────────────────


def test_lists_rank_distinct_genes_best_first():
    (result,) = number([_VH], ncpu=1, species=_HUMAN, top_germlines=4)
    d = result.domains[0]
    assert len(d.v_call_top) == 4
    assert 1 <= len(d.j_call_top) <= 4
    for top in (d.v_call_top, d.j_call_top):
        genes = [a.split("*")[0] for _, a, _ in top]
        assert len(set(genes)) == len(genes)


def test_lists_rank_by_the_call_score_and_report_identity():
    """The call score orders the list; each entry reports its identity, which
    need not fall along it."""
    names = [("sp", "V1*01"), ("sp", "V2*01"), ("sp", "V3*01")]
    score = np.array([[50, 70, 60]])
    ident = np.array([[0.95, 0.90, 0.92]])
    assert _top_germlines(score, names, 3, ident) == [
        [("sp", "V2*01", 0.90), ("sp", "V3*01", 0.92), ("sp", "V1*01", 0.95)]
    ]
    # Germlines the score leaves out (-1, not scored) are never listed.
    assert _top_germlines(np.array([[50, -1, 60]]), names, 3, ident) == [
        [("sp", "V3*01", 0.92), ("sp", "V1*01", 0.95)]
    ]


def test_each_list_starts_with_its_call():
    (result,) = number([_VH], ncpu=1, species=_HUMAN, top_germlines=20)
    d = result.domains[0]
    for call, species, identity, top in (
        (d.v_call, d.v_call_species, d.v_call_identity, d.v_call_top),
        (d.j_call, d.j_call_species, d.j_call_identity, d.j_call_top),
    ):
        first = species.split(",")[0]
        assert top[0] == (first, call.split(",")[0], identity)
        assert {sp for sp, _, _ in top} == {first}


def test_lists_are_none_unless_requested():
    (result,) = number([_VH], ncpu=1, species=_HUMAN, assign_germline=True)
    assert result.v_call_top is None and result.j_call_top is None


@pytest.mark.parametrize("bad", [-1, True, 2.0])
def test_bad_count_is_rejected(bad):
    with pytest.raises(ValueError, match="top_germlines"):
        number([_VH], ncpu=1, species=_HUMAN, top_germlines=bad)


# ── Output columns ────────────────────────────────────────────────────────────


def test_annotate_writes_parallel_columns(tmp_path):
    out = tmp_path / "out.tsv"
    annotate([_VH], str(out), ncpu=1, species=_HUMAN, top_germlines=3)
    (row,) = csv.DictReader(out.read_text().splitlines(), delimiter="\t")
    for column in ("v_call_top", "j_call_top"):
        names = row[column].split(",")
        species = row[f"{column}_species"].split(",")
        identities = row[f"{column}_identities"].split(",")
        assert len(names) == len(species) == len(identities) <= 3
        assert all(len(s.split(".")[1]) == 3 for s in identities)
    assert row["v_call_top"].split(",")[0] == row["v_call"].split(",")[0]
    assert row["j_call_top"].split(",")[0] == row["j_call"].split(",")[0]

    plain = tmp_path / "plain.tsv"
    annotate([_VH], str(plain), ncpu=1, species=_HUMAN, assign_germline=True)
    header = plain.read_text().splitlines()[0].split("\t")
    assert not any("_top" in c and c != "top_score" for c in header)


@pytest.mark.parametrize("top", [None, []])
def test_no_list_is_null_in_every_column(top):
    assert _top_columns("v_call_top", top) == dict.fromkeys(
        ("v_call_top", "v_call_top_species", "v_call_top_identities")
    )
