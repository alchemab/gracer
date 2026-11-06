"""End-to-end IgBLAST tests: real ``igblastp`` / ``igblastn`` subprocesses
against the session's test database.

Not ``offline``: they need the BLAST databases that ``gracer db build`` writes
when ``makeblastdb`` is on PATH. Whether those exist is checked inside each
test, since the session fixture builds the database after collection. Without
IgBLAST the tests skip; with ``GRACER_REQUIRE_IGBLAST=1`` (set in CI's igblast
job) they fail instead, so a broken install cannot pass as a skip.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path

import pytest

from gracer.annotation.igblast import (
    _igblast_db_dir,
    _igblast_nt_db_dir,
    run_igblastn,
    run_igblastp,
)

TESTS_DIR = Path(__file__).parent


def _require(binary: str, db: Path, *index_files: str) -> None:
    """Skip, or fail under GRACER_REQUIRE_IGBLAST, unless *binary* and *db* exist."""
    missing = []
    if not shutil.which(binary):
        missing.append(f"{binary} not on PATH")
    if not any((db / name).exists() for name in index_files):
        missing.append(f"no BLAST database in {db}")
    if missing:
        reason = "; ".join(missing)
        if os.environ.get("GRACER_REQUIRE_IGBLAST") == "1":
            pytest.fail(f"GRACER_REQUIRE_IGBLAST=1 but {reason}")
        pytest.skip(reason)


@pytest.fixture
def igblastp_ready() -> None:
    _require("igblastp", _igblast_db_dir(), "V.pin", "V.pdb")


@pytest.fixture
def igblastn_ready() -> None:
    _require("igblastn", _igblast_nt_db_dir(), "V.nin", "V.ndb")


@pytest.mark.usefixtures("igblastp_ready")
def test_run_igblastp_end_to_end():
    """End-to-end: real igblastp subprocess call, chunk-parallel wrapper.

    Uses the AA test sequences already bundled for ``test_run_gracer``.  We
    assert each input produces a ``SequenceResult`` in order and that at
    least the antibody sequences (not lysozyme) get a V gene call — this
    also exercises the ThreadPoolExecutor chunk fan-out with ncpu=2.
    """
    adalimumab = (TESTS_DIR / "test_sequences" / "adalimumab.fasta").read_text()
    seq = "".join(line for line in adalimumab.splitlines() if not line.startswith(">"))
    named = [(f"seq{i}", seq) for i in range(4)]  # 4 copies → 2 chunks of 2
    results = run_igblastp(named, species=["Homo sapiens"], ncpu=2)
    assert len(results) == len(named)
    with_v = [r for r in results if r.domains and r.domains[0].germlines.get("v_gene")]
    assert with_v, "igblastp returned no V gene calls on adalimumab VH"
    v_call = with_v[0].domains[0].germlines["v_gene"]
    assert v_call.gene.startswith("IGHV"), f"unexpected V gene: {v_call.gene!r}"


@pytest.mark.usefixtures("igblastp_ready")
def test_run_igblastp_splits_cdr3_at_the_alignment_ends():
    """v_region runs to the end of IgBLAST's V alignment and j_region from the
    start of its J alignment; d_region is what lies between."""
    vh = (
        "EVQLVESGGGLVQPGGSLRLSCAASGFTFSSYAMSWVRQAPGKGLEWVSAISGSGGSTYYADSVKGRFTISRDNSKNTL"
        "YLQMNSLRAEDTAVYYCAKDRGYSSGWYFDYWGQGTLVTVSS"
    )
    [result] = run_igblastp([("vh", vh)], species=["Homo sapiens"])
    d = result.domains[0]
    assert d.v_region == vh[: vh.index("DRGY")]
    assert d.d_region == "DRGYSSGWY"
    assert d.j_region == "FDYWGQGTLVTVSS"


@pytest.mark.usefixtures("igblastn_ready")
def test_run_igblastn_reports_cdr3_and_junction():
    """End-to-end: a simulated human IGH read (AIRRship, IGHV1-18 / IGHJ5,
    7% SHM) comes back with the true CDR3, FWR4 and junction."""

    read = (
        "CAGGTTCAACTGGTGCAGTCTGGAGCTGAAGTGCAGAAGCCGGGGGCCTCAGCGAAAGTCTCCTGCAAG"
        "ACCTCTGGTGACACCTTTACCAGTTACGGTATCAGCTGGGTGCGACAGGCCCCTGGACAAGGGCTTGAG"
        "TGGATTGGATGGGTCAGCGCTTATAAGGGTAATTCAAACTATGCACAGAGGTTCCAGGGTAGAGTCACT"
        "ATGACCACAGACACATCCACGAACATAGCCGACATGGAGCTGACGCGCCTGACGTCTGACGACATGGCC"
        "GTATATTACTGTGCGAGGATGGTGATTGCTCGGCAGCACCTCTGGTTCGACTCCTGGGGCCAAGGAATC"
        "CTGGTCAGCGTCTCGTCAG"
    )
    [result] = run_igblastn([("read", read)], species=["Homo sapiens"])
    domain = result.domains[0]
    assert domain.cdr3_aa == "ARMVIARQHLWFDS"
    assert domain.germlines["_igblast_junction_aa"] == "CARMVIARQHLWFDSW"
    assert domain.fwr4_aa.startswith("WGQG")
    assert domain.rev_comp is False
    # V keeps the codons its alignment fully covers, J likewise; IgBLAST's
    # own v/j_sequence_alignment_aa end and start there too.
    assert domain.v_region.endswith("YYCA")
    assert domain.d_region == "RMVIARQHL"
    assert domain.j_region == "WFDS" + domain.fwr4_aa
    assert domain.v_region + domain.d_region + domain.j_region == domain.translation
    assert domain.translation == domain.fwr1_aa + "".join(
        getattr(domain, f"{r}_aa") for r in ("cdr1", "fwr2", "cdr2", "fwr3", "cdr3", "fwr4")
    )
