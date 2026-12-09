"""``*_call_species`` names the species of every allele in ``*_call``."""

from __future__ import annotations

import json

import pytest
from _data import VH

from gracer import number
from gracer.annotation.germline import GermlineHit
from gracer.germline_db.builder.pipeline import _forget_loaded_database

HS, VP, MM = "Homo sapiens", "Vicugna pacos", "Mus musculus"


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


# A PLAbDab-nano VHH whose V ties alpaca IGHV3S1 with human IGHV3-7, codons
# included, and whose J is alpaca's. On V alone the call listed both species,
# human first by name; J's support for alpaca now settles the V call.
_ALPACA_J_VHH = (
    "LQESGGGSVQPGGSLRLSCATSGFTFDRSWMYWLRQPPGKQIEWVASVNWDASQINFVNSVKDRFAISRDNTKNTIW"
    "LQMNNLKPEDTALYYCAIDPDGETKGQGTQVT"
)


def test_j_settles_a_v_tie_across_species():
    """Each V allele is scored with its species' best J, so a V tie across
    species goes to the species whose J fits, and J is called there."""
    d = number([_ALPACA_J_VHH], ncpu=1, assign_germline=True)[0].domains[0]
    assert set(d.v_call_species.split(",")) == {VP}
    assert any(a.startswith("IGHV3S1*") for a in d.v_call.split(","))
    assert (d.j_call, d.j_call_species) == ("IGHJ6*01", VP)
    assert d.germlines["j_aa_mismatch"] == 2


def test_j_led_call_reports_its_first_alleles_identity():
    """When J moves the V call's lead to another species, the identity the
    call reports is the new lead's, the one v_call_top lists first. Three
    substitutions (W30P, K73S, T75P, from a seeded stress panel) leave alpaca
    IGHV3S1 tied with human IGHV3-7 but less identical to the read."""
    vhh = _ALPACA_J_VHH[:29] + "P" + _ALPACA_J_VHH[30:72] + "SNP" + _ALPACA_J_VHH[75:]
    d = number([vhh], ncpu=1, assign_germline=True, top_germlines=20)[0].domains[0]
    hit = d.germlines["v_gene"]
    assert hit.tied[0][0] == VP
    assert d.germlines["v_call_top"][0][:2] == hit.tied[0]
    assert hit.identity == d.germlines["v_call_top"][0][2]


# A CDR-grafted light chain (pembrolizumab): human IGKV3-20 framework and J,
# mouse CDRs, CDR-L1 three residues longer than IGKV3-20's. On V alone the
# donor's longer CDR1 named mouse IGKV3-12 and, J following, mouse IGKJ1 over a
# 100%-identical human IGKJ4.
_GRAFTED_VL = (
    "EIVLTQSPATLSLSPGERATLSCRASKGVSTSGYSYLHWYQQKPGQAPRLLIYLASYLESGVPARFSGSGSGTDFTLTIS"
    "SLEPEDFAVYYCQHSRDLPLTFGGGTKVEIK"
)


def test_a_cdr_graft_is_called_by_its_framework_and_j(monkeypatch, tmp_path):
    """With mouse IGKV3-12 and IGKJ1 added to the test database, V alone
    names the CDR donor; scored with each species' J, the call is human."""
    from gracer.runner.domains import _imgt_state_vector

    spec = _spec_for(number([_GRAFTED_VL], ncpu=1)[0].domains[0], _GRAFTED_VL, _imgt_state_vector)

    def add_mouse_igk(data):
        for gene_type, allele, row in (
            ("V", "IGKV3-12*01", _MOUSE_IGKV3_12),
            ("V_nt", "IGKV3-12*01", _MOUSE_IGKV3_12_NT),
            ("J", "IGKJ1*01", "-" * 115 + "WTFGGGTKLEIK-"),
            ("J_nt", "IGKJ1*01", "gtggacgttcggtggaggcaccaagctggaaatcaaac"),
            ("J_cdr3", "IGKJ1*01", "WT"),
        ):
            data[gene_type].setdefault("K", {}).setdefault(MM, {})[allele] = row

    germline = _load_database(monkeypatch, tmp_path, add_mouse_igk)
    (got,) = germline._batch_germline_assignment([spec])
    assert (got["v_gene"].species, got["v_gene"].gene) == (HS, "IGKV3-20*02")
    assert got["j_gene"].species == HS and got["j_gene"].gene.startswith("IGKJ4*")
    # The competition is real: on V alone, the donor wins.
    monkeypatch.setattr(germline, "_j_species_support", lambda *args: None)
    (got,) = germline._batch_germline_assignment([spec])
    assert (got["v_gene"].species, got["v_gene"].gene) == (MM, "IGKV3-12*01")


_MOUSE_IGKV3_12 = (
    "DIVLTQSPASLAVSLGQRATISCRASKSVST--SGYSYMHWYQQKPGQPPKLLIYLA-------SNLESGVP-ARFSGSG--"
    "SGTDFTLNIHPVEEEDAATYYCQHSR--------------------"
)
_MOUSE_IGKV3_12_NT = (
    "gacattgtgctgacacagtctcctgcttccttagctgtatctctggggcagagggccaccatctcatgcagggccagcaaaag"
    "tgtcagtacatctggctatagttatatgcactggtaccaacagaaaccaggacagccacccaaactcctcatctatcttgcat"
    "ccaacctagaatctggggtccctgccaggttcagtggcagtgggtctgggacagacttcaccctcaacatccatcctgtggagg"
    "aggaggatgctgcaacctattactgtcagcacagtagggagcttcctcc"
)


# A humanised light chain (cabiralizumab): human IGKV3-11 framework, mouse
# CDRs from IGKV3-4, whose CDR-L1 is five residues longer than IGKV3-11's. The
# CDRs, and J's CDR3 end, carry the full score to mouse even with J support;
# over the frameworks human leads by far more than _FRAMEWORK_MARGIN.
_HUMANISED_VL = (
    "EIVLTQSPATLSLSPGERATLSCKASQSVDYDGDNYMNWYQQKPGQAPRLLIYAASNLESGIPARFSGSGSGTDFTLTIS"
    "SLEPEDFAVYYCHLSNEDLSTFGGGTKVEIK"
)
_MOUSE_IGKV3_4 = (
    "DIVLTQSPASLAVSLGQRATISCKASQSVDY--DGDSYMNWYQQKPGQPPKLLIYAA-------SNLESGIP-ARFSGSG--"
    "SGTDFTLNIHPVEEEDAATYYCQQSN--------------------"
)
_MOUSE_IGKV3_4_NT = (
    "gacattgtgctgacccaatctccagcttctttggctgtgtctctagggcagagggccaccatctcctgcaaggccagccaaag"
    "tgttgattatgatggtgatagttatatgaactggtaccaacagaaaccaggacagccacccaaactcctcatctatgctgcat"
    "ccaatctagaatctgggatcccagccaggtttagtggcagtgggtctgggacagacttcaccctcaacatccatcctgtggagg"
    "aggaggatgctgcaacctattactgtcagcaaagtaatgaggatcctcc"
)


def test_a_framework_lead_takes_the_call_from_the_cdr_donor(monkeypatch, tmp_path):
    """With mouse IGKV3-4, IGKJ1 and IGKJ2 added, the full score with J
    support names the CDR donor; the human framework's lead overrides it."""
    from gracer.runner.domains import _imgt_state_vector

    domain = number([_HUMANISED_VL], ncpu=1)[0].domains[0]
    spec = _spec_for(domain, _HUMANISED_VL, _imgt_state_vector)

    def add_mouse_igk(data):
        for gene_type, allele, row in (
            ("V", "IGKV3-4*01", _MOUSE_IGKV3_4),
            ("V_nt", "IGKV3-4*01", _MOUSE_IGKV3_4_NT),
            ("J", "IGKJ1*01", "-" * 115 + "WTFGGGTKLEIK-"),
            ("J_nt", "IGKJ1*01", "gtggacgttcggtggaggcaccaagctggaaatcaaac"),
            ("J_cdr3", "IGKJ1*01", "WT"),
            ("J", "IGKJ2*01", "-" * 115 + "YTFGGGTKLEIK-"),
            ("J_nt", "IGKJ2*01", "tgtacacgttcggaggggggaccaagctggaaataaaac"),
            ("J_cdr3", "IGKJ2*01", "YT"),
        ):
            data[gene_type].setdefault("K", {}).setdefault(MM, {})[allele] = row

    germline = _load_database(monkeypatch, tmp_path, add_mouse_igk)
    (got,) = germline._batch_germline_assignment([spec])
    assert (got["v_gene"].species, got["v_gene"].gene) == (HS, "IGKV3-11*01")
    assert got["j_gene"].species == HS
    # Without the override, the donor's CDRs carry the call.
    monkeypatch.setattr(germline, "_FRAMEWORK_MARGIN", 10**6)
    (got,) = germline._batch_germline_assignment([spec])
    assert (got["v_gene"].species, got["v_gene"].gene) == (MM, "IGKV3-4*01")


def test_leading_species_redoes_the_first_allele_columns():
    import numpy as np

    from gracer.annotation.germline import _lead_with_species

    query = np.frombuffer(b"A" * 128, dtype=np.uint8)
    human = np.frombuffer(b"A" * 127 + b"C", dtype=np.uint8)
    alpaca = np.frombuffer(b"C" + b"A" * 127, dtype=np.uint8)
    germ = {
        "names": [(VP, "IGHV3S1*01"), (HS, "IGHV3-23*01")],
        "matrix": np.stack([alpaca, human]),
        "junction": np.zeros((2, 128), dtype=bool),
        "cdr3_len": np.array([2, 3]),
    }
    # Tied on the call score, but not in identity: the call reports its
    # first allele's.
    hit = GermlineHit(VP, "IGHV3S1*01", 0.99, [(VP, "IGHV3S1*01"), (HS, "IGHV3-23*01")])
    top = [(VP, "IGHV3S1*01", 0.99), (HS, "IGHV3-23*01", 0.95), (HS, "IGHV1-2*02", 0.8)]
    res = {"v_aa_mismatch": 1, "v_call_top": top}
    _lead_with_species(hit, HS, query, res, germ, mutations=True, identities=np.array([0.99, 0.95]))
    assert (hit.call, hit.call_species) == ("IGHV3-23*01,IGHV3S1*01", f"{HS},{VP}")
    assert hit.identity == 0.95 == res["v_call_top"][0][2]
    assert res["v_mutations"] == [("128", "C", "A")]
    assert res["v_aa_mismatch"] == 1 and res["v_cdr3_residues"] == 3
    assert [a for _, a, _ in res["v_call_top"]] == ["IGHV3-23*01", "IGHV3S1*01", "IGHV1-2*02"]


def test_leading_species_leads_a_top_list_it_fell_off():
    """More genes tie than the top list holds, and the J's species sorts after
    the cut: the call's first allele still leads the list, at its length."""
    import numpy as np

    from gracer.annotation.germline import _lead_with_species

    query = np.frombuffer(b"A" * 128, dtype=np.uint8)
    germ = {
        "names": [(HS, "IGHV3-30*03"), (HS, "IGHV3-33*01"), (VP, "IGHV3S57*01")],
        "matrix": np.stack([np.frombuffer(b"A" * 128, dtype=np.uint8)] * 3),
        "junction": np.zeros((3, 128), dtype=bool),
        "cdr3_len": np.array([2, 2, 2]),
    }
    tied = [(HS, "IGHV3-30*03"), (HS, "IGHV3-33*01"), (VP, "IGHV3S57*01")]
    hit = GermlineHit(HS, "IGHV3-30*03", 0.66, list(tied))
    top = [(HS, "IGHV3-30*03", 0.66), (HS, "IGHV3-33*01", 0.66)]
    res = {"v_aa_mismatch": 0, "v_call_top": top}
    _lead_with_species(
        hit, VP, query, res, germ, mutations=False, identities=np.array([0.66, 0.66, 0.65])
    )
    assert hit.call.startswith("IGHV3S57*01") and hit.identity == 0.65
    assert res["v_call_top"] == [(VP, "IGHV3S57*01", 0.65), (HS, "IGHV3-30*03", 0.66)]
