"""fill_fwr1: the FWR1 residues a domain starting inside FWR1 is missing,
taken from its V call and kept out of everything observed."""

import csv

import numpy as np
import pytest
from _data import VH
from typer.testing import CliRunner

from gracer import annotate, number
from gracer.annotation import germline
from gracer.annotation.germline import GermlineHit, _fwr1_fill
from gracer.cli import app

_CDR1 = VH.index("GYTFTNYY")
_FILL_COLUMNS = {"fwr1_fill_aa", "fwr1_fill_ambiguous", "fwr1_unfilled"}


# ── Voting rules, on synthetic references ─────────────────────────────────────


def _ref(fwr1: str) -> str:
    """A 128-state V row whose first len(fwr1) positions are *fwr1*."""
    return fwr1 + "A" * (128 - len(fwr1))


def _query(first_pos: int) -> np.ndarray:
    """A 128-state query row observed from IMGT *first_pos* on."""
    row = "-" * (first_pos - 1) + "A" * (129 - first_pos)
    return np.frombuffer(row.encode("ascii"), dtype=np.uint8)


@pytest.fixture
def refs(monkeypatch):
    """Install *alleles* as the human heavy V references for one test."""

    def install(**alleles: str) -> GermlineHit:
        monkeypatch.setitem(
            germline.all_germlines,
            "V",
            {
                "H": {"Homo sapiens": {name: _ref(fwr1) for name, fwr1 in alleles.items()}},
            },
        )
        names = sorted(alleles)
        return GermlineHit("Homo sapiens", names[0], 1.0, [("Homo sapiens", n) for n in names])

    return install


def test_tied_alleles_vote_and_disagreements_are_flagged(refs):
    hit = refs(**{"V*01": "QVQ", "V*02": "EVQ", "V*03": "EVK"})
    # Position 1: E beats Q 2-1. Position 3: Q beats K 2-1. Both are flagged.
    assert _fwr1_fill(_query(4), hit, "H") == ("EVQ", "1,3", 0)


def test_even_vote_goes_to_the_allele_that_sorts_first(refs):
    hit = refs(**{"V*01": "QVQ", "V*02": "EVQ"})
    assert _fwr1_fill(_query(4), hit, "H") == ("QVQ", "1", 0)


def test_imgt_gap_has_nothing_to_fill(refs):
    hit = refs(**{"V*01": "QVQLVQSGA-EVK"})
    assert _fwr1_fill(_query(12), hit, "H") == ("QVQLVQSGAE", "", 0)


def test_partial_reference_votes_only_from_its_first_residue(refs):
    # V*02 starts at IMGT 3, as some unflagged GENE-DB references do.
    # V*01 fills 1-2 alone; at 3 the two disagree and V*01 sorts first.
    hit = refs(**{"V*01": "QVQL", "V*02": "--EL"})
    assert _fwr1_fill(_query(5), hit, "H") == ("QVQL", "3", 0)
    hit = refs(**{"V*02": "--EL"})
    assert _fwr1_fill(_query(5), hit, "H") == ("EL", "", 2)


def test_untied_call_uses_the_called_allele(refs):
    refs(**{"V*01": "QVQ", "V*02": "EVQ"})
    hit = GermlineHit("Homo sapiens", "V*02", 1.0, [])
    assert _fwr1_fill(_query(4), hit, "H") == ("EVQ", "", 0)


@pytest.mark.parametrize("first_pos,expected", [(1, ("", "", 0)), (27, None), (40, None)])
def test_fill_bounds(refs, first_pos, expected):
    hit = refs(**{"V*01": "QVQ"})
    assert _fwr1_fill(_query(first_pos), hit, "H") == expected


# ── Through number() ──────────────────────────────────────────────────────────


def _domain(seq: str, **kwargs):
    res = number([seq], ncpu=1, restrict={"H"}, **kwargs)[0]
    assert len(res.domains) == 1
    return res.domains[0]


@pytest.mark.parametrize("cut", [1, 5, 12, 20])
def test_fill_restores_a_cut_read(cut):
    d = _domain(VH[cut:], fill_fwr1=True)
    assert d.truncation_nterm == "fwr1_short"
    assert len(d.fwr1_fill_aa) == cut
    assert d.fwr1_unfilled == 0
    assert d.start == 0  # the fill goes right before the read's first residue


def test_fill_leaves_observed_results_alone():
    """Filled residues are germline, not observed: numbering, regions, calls
    and identities must be exactly what they are without the fill."""
    seq = VH[8:]
    plain = _domain(seq, assign_germline=True)
    filled = _domain(seq, fill_fwr1=True)
    assert filled.numbering == plain.numbering
    assert filled.fwr1_aa == plain.fwr1_aa == VH[8 : VH.index("GYTF")]
    for key in ("v_gene", "j_gene", "v_aa_mismatch", "j_aa_mismatch"):
        assert filled.germlines[key] == plain.germlines[key]
    assert plain.fwr1_fill_aa is None


def test_full_length_domain_gets_an_empty_fill():
    d = _domain(VH, fill_fwr1=True)
    assert (d.fwr1_fill_aa, d.fwr1_fill_ambiguous, d.fwr1_unfilled) == ("", "", 0)


def test_domain_starting_past_fwr1_is_not_filled():
    d = _domain(VH[_CDR1:], fill_fwr1=True)
    assert d.truncation_nterm == "fwr1_missing"
    assert (d.fwr1_fill_aa, d.fwr1_fill_ambiguous, d.fwr1_unfilled) == (None, None, None)


def test_fill_matches_across_backends():
    hmmer = _domain(VH[6:], fill_fwr1=True)
    nw = _domain(VH[6:], fill_fwr1=True, backend="nw")
    assert nw.fwr1_fill_aa == hmmer.fwr1_fill_aa


# ── Output columns ────────────────────────────────────────────────────────────


def _header(path) -> list[str]:
    with open(path, newline="") as fh:
        return next(csv.reader(fh, delimiter="\t"))


@pytest.mark.parametrize("fill", [False, True])
def test_fill_columns_only_when_requested(tmp_path, fill):
    out = tmp_path / "out.tsv"
    annotate([VH, VH[7:]], str(out), ncpu=1, assign_germline=True, fill_fwr1=fill)
    header = set(_header(out))
    assert (_FILL_COLUMNS <= header) is fill
    assert "domain_aa_filled" not in header  # only the fill is reported, never a spliced sequence
    if fill:
        with out.open(newline="") as fh:
            rows = list(csv.DictReader(fh, delimiter="\t"))
        assert (rows[0]["fwr1_fill_aa"], rows[0]["fwr1_unfilled"]) == ("", "0")
        assert len(rows[1]["fwr1_fill_aa"]) == 7


def test_cli_fill_flag(tmp_path):
    fasta = tmp_path / "in.fasta"
    fasta.write_text(f">cut\n{VH[4:]}\n")
    out = tmp_path / "out.tsv"
    result = CliRunner().invoke(
        app, ["annotate", str(fasta), "-o", str(out), "--fill-fwr1", "-p", "1"]
    )
    assert result.exit_code == 0, result.output
    with out.open(newline="") as fh:
        (row,) = csv.DictReader(fh, delimiter="\t")
    assert row["v_call"]  # implies --assign-germline
    assert len(row["fwr1_fill_aa"]) == 4 and row["sequence_aa_start"] == "1"
