"""top_v_alleles / top_j_alleles and top_v_genes / top_j_genes: each domain's
best V and J alleles and genes, with species and identities, ranked from the
same scores the V and J calls are made from."""

import csv

import numpy as np
import pytest

from gracer import annotate, number
from gracer.annotation import germline
from gracer.annotation.germline import _assign_j_top, _top_alleles, _top_genes

# IGHV3-23*01 + a CDR3 + IGHJ4 (as in test_germline_mutations).
_VH = (
    "EVQLLESGGGLVQPGGSLRLSCAASGFTFSSYAMSWVRQAPGKGLEWVSAISGSGGSTYYADSVKGRFTISRDNSKNTLYLQMNSLRAEDTAVYYCAK"
    "DRGYSSGWYFDYWGQGTLVTVSS"
)
_HUMAN = ["Homo sapiens"]
_ALL_FOUR = {"top_v_alleles": 5, "top_j_alleles": 2, "top_v_genes": 4, "top_j_genes": 3}


# ── Ranking alleles ───────────────────────────────────────────────────────────


def test_alleles_are_ranked_individually():
    names = [("sp", "V1*01"), ("sp", "V1*02"), ("sp", "V2*01"), ("sp", "V3*01")]
    ident = np.array([[0.90, 0.95, 0.93, 0.80]])
    assert _top_alleles(ident, names, 3) == [
        [("sp", "V1*02", 0.95), ("sp", "V2*01", 0.93), ("sp", "V1*01", 0.90)]
    ]


def test_equal_allele_identities_list_in_allele_name_order():
    names = [("sp", "V9*01"), ("sp", "V2*02"), ("sp", "V2*01")]
    ident = np.array([[0.9, 0.9, 0.9]])
    assert [a for _, a, _ in _top_alleles(ident, names, 2)[0]] == ["V2*01", "V2*02"]


def test_same_allele_name_in_two_species_is_two_entries():
    names = [("human", "IGHJ4*01"), ("mouse", "IGHJ4*01")]
    ident = np.array([[0.9, 0.9]])
    assert _top_alleles(ident, names, 5) == [
        [("human", "IGHJ4*01", 0.9), ("mouse", "IGHJ4*01", 0.9)]
    ]


# ── Ranking genes ─────────────────────────────────────────────────────────────


def test_alleles_of_one_gene_count_once_at_their_best():
    names = [("sp", "V1*01"), ("sp", "V1*02"), ("sp", "V2*01"), ("sp", "V3*01")]
    ident = np.array([[0.90, 0.95, 0.93, 0.80]])
    assert _top_genes(ident, names, 3) == [
        [("sp", "V1", 0.95), ("sp", "V2", 0.93), ("sp", "V3", 0.80)]
    ]


def test_equal_gene_identities_list_in_gene_name_order():
    names = [("sp", "V9*01"), ("sp", "V2*01"), ("sp", "V5*01")]
    ident = np.array([[0.9, 0.9, 0.9]])
    assert [g for _, g, _ in _top_genes(ident, names, 2)[0]] == ["V2", "V5"]


def test_same_gene_name_in_two_species_is_two_entries():
    names = [("mouse", "IGHJ4*01"), ("human", "IGHJ4*02")]
    ident = np.array([[0.9, 0.9]])
    assert _top_genes(ident, names, 5) == [[("human", "IGHJ4", 0.9), ("mouse", "IGHJ4", 0.9)]]


@pytest.mark.parametrize("rank", [_top_alleles, _top_genes])
def test_excluded_and_unscored_germlines_are_left_out(rank):
    names = [("sp", "V1*01"), ("other", "V2*01"), ("sp", "V3*01")]
    ident = np.array([[0.9, -1.0, 0.0], [0.0, 0.0, 0.0]])
    top = rank(ident, names, 5)
    assert [[(sp, score) for sp, _, score in row] for row in top] == [[("sp", 0.9)], []]


def test_j_lists_are_not_held_to_the_v_call_species(monkeypatch):
    def row(s: str) -> np.ndarray:
        return np.frombuffer(s.encode("ascii"), dtype=np.uint8)

    query = "-" * 117 + "WGQGTLVTVSS"
    human = "-" * 117 + "WGQGTLVTVSA"  # one mismatch
    mouse = "-" * 117 + "WGQGTLVTVSS"  # identical
    matrix = np.vstack([row(human), row(mouse)])
    monkeypatch.setitem(
        germline._germline_np,
        ("J", "H"),
        {
            "names": [("Homo sapiens", "IGHJ4*01"), ("Mus musculus", "IGHJ4*01")],
            "matrix": matrix,
            "nongap": (matrix != ord("-")).astype(np.float32),
        },
    )
    monkeypatch.setattr(germline, "_species_mask_cache", {})
    monkeypatch.setattr(germline, "_encoding_cache", {})
    results: list = [{}]
    _assign_j_top(row(query)[None, :], [0], "H", ["Homo sapiens", "Mus musculus"], results, 2, 2)
    alleles, genes = results[0]["j_top_alleles"], results[0]["j_top_genes"]
    assert [(sp, a) for sp, a, _ in alleles] == [
        ("Mus musculus", "IGHJ4*01"),
        ("Homo sapiens", "IGHJ4*01"),
    ]
    assert [(sp, g) for sp, g, _ in genes] == [("Mus musculus", "IGHJ4"), ("Homo sapiens", "IGHJ4")]
    assert alleles[0][2] == genes[0][2] == 1.0
    assert alleles[1][2] == genes[1][2] == pytest.approx(10 / 11)

    # --restrict-species still applies.
    results = [{}]
    _assign_j_top(row(query)[None, :], [0], "H", ["Homo sapiens"], results, 2, 2)
    assert [sp for sp, _, _ in results[0]["j_top_alleles"]] == ["Homo sapiens"]
    assert [sp for sp, _, _ in results[0]["j_top_genes"]] == ["Homo sapiens"]


# ── Through number() ──────────────────────────────────────────────────────────


def test_each_count_is_separate():
    (result,) = number([_VH], ncpu=1, species=_HUMAN, **_ALL_FOUR)
    d = result.domains[0]
    lists = {
        "top_v_alleles": d.v_call_top,
        "top_j_alleles": d.j_call_top,
        "top_v_genes": d.v_gene_top,
        "top_j_genes": d.j_gene_top,
    }
    for option, top in lists.items():
        assert len(top) == _ALL_FOUR[option]
        scores = [s for _, _, s in top]
        assert scores == sorted(scores, reverse=True)
        assert len({name for _, name, _ in top}) == len(top)


def test_allele_list_starts_with_the_call():
    # The call's tied alleles, in the call's order, lead the list at its identity.
    (result,) = number([_VH], ncpu=1, species=_HUMAN, top_v_alleles=20, top_j_alleles=20)
    d = result.domains[0]
    for call, identity, top in (
        (d.v_call, d.v_call_identity, d.v_call_top),
        (d.j_call, d.j_call_identity, d.j_call_top),
    ):
        tied = call.split(",")
        assert [a for _, a, _ in top[: len(tied)]] == tied
        assert all(s == identity for _, _, s in top[: len(tied)])
        assert all(s < identity for _, _, s in top[len(tied) :])


def test_gene_list_agrees_with_the_allele_list():
    # Each gene sits at its best allele's identity, in the allele list's order.
    (result,) = number([_VH], ncpu=1, species=_HUMAN, top_v_alleles=500, top_v_genes=10)
    d = result.domains[0]
    best: dict[str, float] = {}
    for _, allele, score in d.v_call_top:
        best.setdefault(allele.split("*")[0], score)
    assert [(g, s) for _, g, s in d.v_gene_top] == sorted(
        best.items(), key=lambda gs: (-gs[1], gs[0])
    )[:10]
    assert d.v_gene_top[0][1] == d.v_call.split("*")[0]


def test_lists_are_none_unless_requested():
    (result,) = number([_VH], ncpu=1, species=_HUMAN, top_v_genes=2)
    assert len(result.v_gene_top) == 2
    assert result.v_call_top is None and result.j_call_top is None and result.j_gene_top is None
    (result,) = number([_VH], ncpu=1, species=_HUMAN, assign_germline=True)
    assert all(
        top is None
        for top in (result.v_call_top, result.j_call_top, result.v_gene_top, result.j_gene_top)
    )


@pytest.mark.parametrize("option", list(_ALL_FOUR))
def test_any_count_alone_assigns_germlines(option):
    (result,) = number([_VH], ncpu=1, species=_HUMAN, **{option: 1})
    assert "IGHV3-23*01" in result.v_call and "IGHJ4" in result.j_call


@pytest.mark.parametrize("option", list(_ALL_FOUR))
def test_negative_count_is_rejected(option):
    with pytest.raises(ValueError, match=option):
        number([_VH], ncpu=1, species=_HUMAN, **{option: -1})


# ── Output columns ────────────────────────────────────────────────────────────


def test_annotate_writes_parallel_columns(tmp_path):
    out = tmp_path / "out.tsv"
    annotate([("h", _VH)], str(out), ncpu=1, species=_HUMAN, **_ALL_FOUR)
    (row,) = csv.DictReader(out.read_text().splitlines(), delimiter="\t")
    for column, option in (
        ("v_call_top", "top_v_alleles"),
        ("j_call_top", "top_j_alleles"),
        ("v_gene_top", "top_v_genes"),
        ("j_gene_top", "top_j_genes"),
    ):
        names = row[column].split(",")
        species = row[f"{column}_species"].split(",")
        identities = row[f"{column}_identities"].split(",")
        assert len(names) == len(species) == len(identities) == _ALL_FOUR[option]
        assert all(len(s.split(".")[1]) == 3 for s in identities)
    assert row["v_call_top"].split(",")[0] == row["v_call"].split(",")[0]
    assert row["v_gene_top"].split(",")[0] == row["v_call"].split("*")[0]

    plain = tmp_path / "plain.tsv"
    annotate([("h", _VH)], str(plain), ncpu=1, species=_HUMAN, assign_germline=True)
    header = plain.read_text().splitlines()[0].split("\t")
    assert not any("_top" in c and c != "top_score" for c in header)
