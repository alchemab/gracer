"""IgBLAST wrapper tests.

Covers two levels:
  * unit test of ``_airr_row_to_domain`` — the row parser used by
    ``run_igblastn``.  This is the specific spot where a stale
    ``v_gene[0][0]`` indexer would blow up on a ``GermlineHit`` dataclass.
  * end-to-end test of ``run_igblastp`` on real AA test sequences.  Skipped
    if the ``igblastp`` binary or the IgBLAST protein DB aren't present
    (e.g. ``makeblastdb`` wasn't available during ``gracer db build``).
"""
from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from gracer.annotation.igblast import (
    _airr_row_to_domain,
    _igblast_db_dir,
    run_igblastp,
)
from gracer.models import DomainResult

TESTS_DIR = Path(__file__).parent


def _minimal_airr_row() -> dict[str, str]:
    """Smallest AIRR TSV row that exercises ``_airr_row_to_domain`` end-to-end.

    Only the fields the parser actually reads are populated; everything else
    is left blank so the ``_str_field``/``_int_field`` fallbacks are also
    exercised.
    """
    return {
        "v_call": "Homo_sapiens_IGHV3-23*01",
        "v_identity": "98.5",
        "j_call": "Homo_sapiens_IGHJ4*02",
        "j_identity": "100.0",
        "d_call": "Homo_sapiens_IGHD3-10*01",
        "d_identity": "85.0",
        "locus": "IGH",
        "v_sequence_start": "1",
        "j_sequence_end": "120",
        "v_germline_start": "1",
        "v_germline_end": "296",
        "j_germline_start": "1",
        "j_germline_end": "48",
        "productive": "T",
        "complete_vdj": "T",
        "junction_aa": "CARYFDYW",
        "fwr1_aa": "EVQLVESGGGLVQPGGSLRLSCAAS",
        "cdr1_aa": "GFTFSSYA",
        "fwr2_aa": "MSWVRQAPGKGLEWVS",
        "cdr2_aa": "AISGSGGST",
        "fwr3_aa": "YYADSVKGRFTISRDNSKNTLYLQMNSLRAEDTAVYYC",
        "cdr3_aa": "ARYFDY",
        "fwr4_aa": "WGQGTLVTVSS",
        "v_sequence_alignment_aa": "EVQLVESGGGLVQPGGSLRLSCAASGFTFSSYAMS",
        "v_germline_alignment_aa": "EVQLVESGGGLVQPGGSLRLSCAASGFTFSSYWMS",
    }


def test_airr_row_to_domain_returns_domain_result():
    """Regression: v_gene.species access on a GermlineHit dataclass.

    Prior to the fix, this crashed with
    ``TypeError: 'GermlineHit' object is not subscriptable`` because the code
    still indexed as ``v_gene[0][0]``.
    """
    domain = _airr_row_to_domain(_minimal_airr_row(), "EVQLVESGGGLVQPGGSLRLSCAASGFTFSSYAMSWVRQ")
    assert isinstance(domain, DomainResult)
    assert domain.chain_type == "H"
    assert domain.species == "Homo_sapiens"
    assert domain.start == 0            # v_sequence_start=1 → 0-based
    assert domain.end == 119            # j_sequence_end=120 → 0-based
    assert domain.germlines["v_gene"].gene == "IGHV3-23*01"
    assert domain.germlines["v_gene"].species == "Homo sapiens"
    assert domain.germlines["j_gene"].gene == "IGHJ4*02"
    assert domain.germlines["_igblast_productive"] is True


def test_airr_row_to_domain_missing_v_call_returns_none():
    row = _minimal_airr_row()
    row["v_call"] = ""
    assert _airr_row_to_domain(row, "AAA") is None


def test_airr_row_to_domain_unknown_locus_defaults_to_heavy():
    row = _minimal_airr_row()
    row["locus"] = ""
    domain = _airr_row_to_domain(row, "AAA")
    assert domain is not None
    assert domain.chain_type == "H"


def _has_igblastp_ready() -> bool:
    if not shutil.which("igblastp"):
        return False
    db = _igblast_db_dir()
    return (db / "V.pin").exists() or (db / "V.pdb").exists()


@pytest.mark.skipif(not _has_igblastp_ready(), reason="igblastp binary or DB not available")
def test_run_igblastp_end_to_end():
    """End-to-end: real igblastp subprocess call, chunk-parallel wrapper.

    Uses the AA test sequences already bundled for ``test_run_gracer``.  We
    assert each input produces a ``SequenceResult`` in order and that at
    least the antibody sequences (not lysozyme) get a V gene call — this
    also exercises the ThreadPoolExecutor chunk fan-out with ncpu=2.
    """
    adalimumab = (TESTS_DIR / "test_sequences" / "adalimumab.fasta").read_text()
    seq = "".join(line for line in adalimumab.splitlines() if not line.startswith(">"))
    named = [(f"seq{i}", seq) for i in range(4)]      # 4 copies → 2 chunks of 2
    results = run_igblastp(named, species=["Homo sapiens"], ncpu=2)
    assert len(results) == len(named)
    with_v = [r for r in results if r.domains and r.domains[0].germlines.get("v_gene")]
    assert with_v, "igblastp returned no V gene calls on adalimumab VH"
    v_call = with_v[0].domains[0].germlines["v_gene"]
    assert v_call.gene.startswith("IGHV"), f"unexpected V gene: {v_call.gene!r}"
