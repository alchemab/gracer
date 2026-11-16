"""TRA and TRD share V genes (IMGT's TRAVx/DVy), so a read's locus is read off
its J. The test database carries human TRA and TRD, whose shared genes are
built into both loci's references; these reads join a shared V to a TRAJ or a
TRDJ."""

from __future__ import annotations

import json

import pytest

from gracer import number
from gracer.germline_db._imgt import allele_loci
from gracer.paths import GERMLINE_JSON


@pytest.mark.parametrize(
    "allele, loci",
    [
        ("TRAV14/DV4*01", [("A", "V"), ("D", "V")]),
        ("TRAV15-1/DV6-1*01", [("A", "V"), ("D", "V")]),
        ("TRAV12-1*01", [("A", "V")]),
        ("TRDV2*01", [("D", "V")]),
        ("TRAJ33*01", [("A", "J")]),
        ("XYZV1*01", []),
    ],
)
def test_allele_loci(allele, loci):
    assert allele_loci(allele) == loci


def test_genedb_files_a_shared_v_under_both_loci():
    from gracer.germline_db.sources.genedb import _classify_record

    header = "X|TRAV14/DV4*01|Homo sapiens|F|V-REGION|1..2|2 nt|1| | | | |2+0=2| | |"
    assert [c.chain for c in _classify_record(header, None)] == ["A", "D"]
    # A species restricted to TRA files it under TRA only.
    assert [c.chain for c in _classify_record(header, {"Homo sapiens": frozenset("A")})] == ["A"]


def test_makeblastdb_input_has_each_shared_allele_once(monkeypatch, tmp_path):
    import subprocess

    from gracer.germline_db.builder import igblast

    seen: list[str] = []

    def fake_run(cmd, **_kwargs):
        seen.append(open(cmd[cmd.index("-in") + 1]).read())
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(igblast._ncbi.subprocess, "run", fake_run)
    entries = [">hs_TRAV14/DV4*01\nAAA", ">hs_TRAV14/DV4*01\nAAA", ">hs_TRDV2*01\nCCC"]
    igblast._run_makeblastdb("/bin/makeblastdb", [(entries, "V")], tmp_path, "prot")
    assert seen == [">hs_TRAV14/DV4*01\nAAA\n>hs_TRDV2*01\nCCC\n"]


def _germlines():
    with open(GERMLINE_JSON) as fh:
        db = json.load(fh)

    def ungapped(gene_type, chain, allele, cols):
        return db[gene_type][chain]["Homo sapiens"][allele][cols].replace("-", "")

    return ungapped


@pytest.fixture(scope="module")
def reads():
    g = _germlines()
    v = g("V", "A", "TRAV14/DV4*01", slice(0, 106))
    return {
        "alpha": v + "GDS" + g("J", "A", "TRAJ33*01", slice(110, None)),
        "delta": v + "LGELTG" + g("J", "D", "TRDJ1*01", slice(110, None)),
    }


def test_shared_v_is_a_trd_v_reference():
    with open(GERMLINE_JSON) as fh:
        db = json.load(fh)
    assert "TRAV14/DV4*01" in db["V"]["A"]["Homo sapiens"]
    assert "TRAV14/DV4*01" in db["V"]["D"]["Homo sapiens"]


@pytest.mark.parametrize("backend", ["hmmer", "nw"])
def test_the_j_decides_the_locus_of_a_shared_v_read(reads, backend):
    alpha, delta = number(
        [reads["alpha"], reads["delta"]], backend=backend, ncpu=1, assign_germline=True
    )
    a, d = alpha.domains[0], delta.domains[0]
    assert (a.chain_type, d.chain_type) == ("A", "D")
    assert a.v_call.startswith("TRAV14/DV4") and a.j_call.startswith("TRAJ33")
    assert d.v_call.startswith("TRAV14/DV4") and d.j_call.startswith("TRDJ1")


def test_the_trd_hmm_leaves_out_the_shared_v_genes():
    from gracer.germline_db.alignments.formatting import _without_tra_v

    alleles = {("Homo sapiens", "TRAV14/DV4*01"): "A", ("Homo sapiens", "TRDV2*01"): "D"}
    assert list(_without_tra_v(alleles)) == [("Homo sapiens", "TRDV2*01")]


@pytest.mark.parametrize("backend", ["hmmer", "nw"])
def test_a_shared_v_read_without_its_j_is_alpha(backend):
    # Without a J the locus cannot be read off it; the shared genes mostly
    # rearrange as α, and a TRD HMM holding them called such reads δ.
    v = _germlines()("V", "A", "TRAV14/DV4*01", slice(0, 106))
    (r,) = number([v + "GDS"], backend=backend, ncpu=1)
    assert r.domains[0].chain_type == "A"


def test_a_restriction_to_one_locus_is_kept(reads):
    (delta,) = number([reads["delta"]], ncpu=1, restrict={"A"})
    assert delta.domains[0].chain_type == "A"


# The δ chain of PDB 1YPZ (mouse G8 γδ TCR), on the shared TRAV4-4/DV10.
G8_DELTA = (
    "GDQVEQSPSALSLHEGTDSALRCNFTTTMRSVQWFRQNSRGSLISLFYLASGTKENGRLKSAFDSKERR"
    "YSTLHIRDAQLEDSGTYFCAADTWHISEGYELGTDKLVFGQGTQVTVEPKSQPPAKPSVFIMKNGTNV"
    "ACLVKDFYPKEVTISLRSSKKIVEFDPAIVISPSGKYSAVKLGQYGDSNSVTCSVQHNSETVHSTDFEAA"
)


@pytest.mark.parametrize("backend", ["hmmer", "nw"])
def test_a_real_shared_v_delta_chain_is_delta(backend):
    (r,) = number(
        [G8_DELTA], backend=backend, ncpu=1, species=["Mus musculus"], assign_germline=True
    )
    d = r.domains[0]
    assert d.chain_type == "D"
    assert d.v_call.startswith("TRAV4-4/DV10") and d.j_call.startswith("TRDJ")
