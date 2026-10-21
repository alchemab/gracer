"""``*_call_species`` names the species of every allele in ``*_call``."""

from __future__ import annotations

from _data import VH

from gracer import number
from gracer.annotation.germline import GermlineHit

HS, VP = "Homo sapiens", "Vicugna pacos"


def test_a_tie_across_species_lists_both_scored_species_first():
    hit = GermlineHit(VP, "IGHV3S1*01", 0.9, [(HS, "IGHV3-23*01"), (VP, "IGHV3S1*01")])
    assert hit.call == "IGHV3-23*01,IGHV3S1*01"
    assert hit.call_species == f"{VP},{HS}"


def test_one_species():
    tied = [(HS, "IGHV3-23*01"), (HS, "IGHV3-23*04")]
    assert GermlineHit(HS, "IGHV3-23*01", 0.9, tied).call_species == HS
    assert GermlineHit(HS, "IGHV3-23*01", 0.9, []).call_species == HS


def test_reaches_the_result_and_the_table():
    results = number([VH], assign_germline=True)
    assert results[0].v_call_species == HS
    assert results.to_pandas()["v_call_species"].tolist() == [HS]


def _load_database(monkeypatch, tmp_path, edit):
    """Point the germline module at a copy of the test database changed by
    ``edit``, with its loaded state reset (monkeypatch restores both)."""
    import json

    from gracer.annotation import germline
    from gracer.paths import GERMLINE_JSON

    data = json.loads(GERMLINE_JSON.read_text())
    edit(data)
    path = tmp_path / "database.json"
    path.write_text(json.dumps(data))
    monkeypatch.setattr(germline, "GERMLINE_JSON", path)
    monkeypatch.setattr(germline, "_loaded", False)
    for name, empty in (
        ("all_germlines", {}),
        ("all_species", []),
        ("_germline_np", {}),
        ("_dc_germlines_np", {}),
        ("_species_mask_cache", {}),
    ):
        monkeypatch.setattr(germline, name, empty)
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
    assert germline.all_species == [HS]
    assert ("V", "B") in germline._germline_np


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
    return _DomainSpec(sv, seq, domain.chain_type, domain.cdr3_aa or "", "", sp_hint=HS)
