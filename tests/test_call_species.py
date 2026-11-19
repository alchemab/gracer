"""``*_call_species`` names the species of every allele in ``*_call``."""

from __future__ import annotations

import json

import pytest
from _data import VH

from gracer import number
from gracer.annotation.germline import GermlineHit
from gracer.germline_db.builder.pipeline import _forget_loaded_database

HS, VP = "Homo sapiens", "Vicugna pacos"


def test_species_line_up_with_the_alleles_of_a_tie_across_species():
    hit = GermlineHit(HS, "IGHV3-23*01", 0.9, [(HS, "IGHV3-23*01"), (VP, "IGHV3S1*01")])
    assert hit.call == "IGHV3-23*01,IGHV3S1*01"
    assert hit.call_species == f"{HS},{VP}"


def test_one_species():
    tied = [(HS, "IGHV3-23*01"), (HS, "IGHV3-23*04")]
    assert GermlineHit(HS, "IGHV3-23*01", 0.9, tied).call_species == f"{HS},{HS}"
    assert GermlineHit(HS, "IGHV3-23*01", 0.9, []).call_species == HS


def test_the_first_allele_of_a_tie_stands_for_the_call():
    """Every single-value column refers to the first allele the call lists,
    whatever order the database holds the tied germlines in."""
    import numpy as np

    from gracer.annotation.germline import _best_germlines

    germline = np.frombuffer(b"Q" * 128, dtype=np.uint8)
    matrix = np.stack([germline, germline])
    names = [(VP, "IGHV3S1*01"), (HS, "IGHV3-23*01")]  # database order
    ((hit, mismatch, row),) = _best_germlines(matrix[:1], matrix, names, np.array([[1.0, 1.0]]))
    assert hit.call == "IGHV3-23*01,IGHV3S1*01"
    assert (hit.species, hit.gene, row) == (HS, "IGHV3-23*01", 1)
    assert hit.call_species == f"{HS},{VP}"


def test_reaches_the_result_and_the_table():
    results = number([VH], assign_germline=True)
    expected = ",".join(HS for _ in results[0].v_call.split(","))
    assert results[0].v_call_species == expected
    assert results.to_pandas()["v_call_species"].tolist() == [expected]


@pytest.fixture(autouse=True)
def _forget_after(monkeypatch):
    """Forget what a test loaded once its patches are undone, so the next test
    reads the real database. Forgetting, rather than restoring each cache by
    hand, cannot miss one."""
    yield
    monkeypatch.undo()
    _forget_loaded_database()


def _point_loader_at(monkeypatch, path):
    """Point the germline module at the database.json *path*, with everything
    loaded from the real one forgotten."""
    from gracer.annotation import germline

    monkeypatch.setattr(germline, "GERMLINE_JSON", path)
    # Its HMMs too: a database.json missing beside HMMs is a damaged database,
    # which raises, where one with neither is no database yet.
    monkeypatch.setattr(germline, "HMM_DIR", path.parent / "hmms")
    _forget_loaded_database()
    return germline


def _load_database(monkeypatch, tmp_path, edit):
    """Load a copy of the test database changed by ``edit``."""
    from gracer.paths import GERMLINE_JSON

    data = json.loads(GERMLINE_JSON.read_text())
    edit(data)
    path = tmp_path / "database.json"
    path.write_text(json.dumps(data))
    germline = _point_loader_at(monkeypatch, path)
    germline._ensure_loaded()
    return germline


def test_species_are_read_from_every_chain_not_only_heavy(monkeypatch, tmp_path):
    """A TCR-only build has no heavy V genes; loading it used to fail on the
    missing "H" key (and leave the module marked loaded, with no matrices)."""

    def drop_ig(data):
        for by_chain in data.values():
            for chain in "HKL":
                by_chain.pop(chain, None)

    germline = _load_database(monkeypatch, tmp_path, drop_ig)
    # The test database's mouse has TCR loci only.
    assert germline.all_species == [HS, "Mus musculus"]
    assert ("V", "B") in germline._germline_np


@pytest.mark.offline
def test_a_failed_load_is_retried_from_scratch(monkeypatch, tmp_path):
    """A load that failed part-way used to stay marked loaded, so the next
    call carried on with no V matrices and every V call silently missing."""
    path = tmp_path / "database.json"
    germline = _point_loader_at(monkeypatch, path)
    # Ragged V rows: the species list is filled before the matrix build fails.
    path.write_text(json.dumps({"V": {"H": {HS: {"A*01": "QV" + "-" * 126, "B*01": "QVQ"}}}}))
    for _ in range(2):
        with pytest.raises(ValueError):
            germline._ensure_loaded()
        assert not germline._loaded
        assert not germline.all_species
    path.write_text(json.dumps({"V": {"H": {HS: {"A*01": "QV" + "-" * 126}}}}))
    germline._ensure_loaded()
    assert germline.all_species == [HS]
    assert ("V", "H") in germline._germline_np


@pytest.mark.offline
def test_a_missing_database_is_retried(monkeypatch, tmp_path):
    germline = _point_loader_at(monkeypatch, tmp_path / "database.json")
    germline._ensure_loaded()
    assert not germline._loaded


@pytest.mark.offline
def test_a_corrupt_database_raises_every_time(monkeypatch, tmp_path):
    """Invalid JSON fails before the matrix build, so it never reaches the
    partial-load cleanup the test above covers."""
    path = tmp_path / "database.json"
    path.write_text("{not json")
    germline = _point_loader_at(monkeypatch, path)
    for _ in range(2):
        with pytest.raises(ValueError):
            germline._ensure_loaded()
    assert not germline._loaded


def test_no_j_call_when_the_v_species_has_no_j_genes(monkeypatch, tmp_path):
    """Every J allele masked used to hand back another species' allele at
    identity 0; with no J genes for the V species there is no J call."""
    from gracer.runner.domains import _imgt_state_vector

    numbered = number([VH], ncpu=1)[0].domains[0]
    spec = _spec_for(numbered, VH, _imgt_state_vector)

    def rename_j(data):
        for gene_type in ("J", "J_nt", "J_cdr3"):
            heavy = data[gene_type].get("H", {})
            if HS in heavy:
                heavy["Nobody"] = heavy.pop(HS)

    germline = _load_database(monkeypatch, tmp_path, rename_j)
    (got,) = germline._batch_germline_assignment([spec])
    assert got["v_gene"] is not None and got["j_gene"] is None


def test_no_v_call_when_no_allowed_species_has_v_genes_for_the_chain():
    from gracer.annotation.germline import _batch_germline_assignment
    from gracer.runner.domains import _imgt_state_vector

    d = number([VH], ncpu=1)[0].domains[0]
    (got,) = _batch_germline_assignment([_spec_for(d, VH, _imgt_state_vector)], ["Nobody"])
    assert got["v_gene"] is None and got["j_gene"] is None


def _spec_for(domain, seq, imgt_state_vector):
    from gracer.annotation.germline import _DomainSpec

    sv = imgt_state_vector(domain.numbering, domain.start, domain.end)
    return _DomainSpec(sv, seq, domain.chain_type, "")
