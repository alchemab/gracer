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
from _data import corpus_sequence

from gracer.annotation.igblast import (
    _igblast_db_dir,
    _igblast_nt_db_dir,
    run_igblastn,
    run_igblastp,
)

# Human IGHV3-23 / IGHJ4 VH.
_VH = (
    "EVQLVESGGGLVQPGGSLRLSCAASGFTFSSYAMSWVRQAPGKGLEWVSAISGSGGSTYYADSVKGRFTISRDNSKNTL"
    "YLQMNSLRAEDTAVYYCAKDRGYSSGWYFDYWGQGTLVTVSS"
)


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
    """End-to-end: real igblastp subprocess calls through the chunk-parallel
    wrapper (ncpu=2, so 4 inputs make 2 chunks of 2). Each input comes back in
    its own place: heavy and kappa alternate, so a result attached to the
    wrong input, within a chunk or across the two, gets the wrong locus. Four
    copies of one VH could not show that."""
    vh, vl = corpus_sequence("pembrolizumab", "vh"), corpus_sequence("pembrolizumab", "vl")
    named = [("h0", vh), ("l0", vl), ("h1", vh), ("l1", vl)]
    results = run_igblastp(named, species=["Homo sapiens"], ncpu=2)
    loci = [r.domains[0].germlines["v_gene"].gene[:4] if r.domains else None for r in results]
    assert loci == ["IGHV", "IGKV", "IGHV", "IGKV"]


@pytest.mark.usefixtures("igblastp_ready")
def test_run_igblastp_splits_cdr3_at_the_alignment_ends():
    """v_region runs to the end of IgBLAST's V alignment and j_region from the
    start of its J alignment; d_region is what lies between."""
    [result] = run_igblastp([("vh", _VH)], species=["Homo sapiens"])
    d = result.domains[0]
    assert d.v_region == _VH[: _VH.index("DRGY")]
    assert d.d_region == "DRGYSSGWY"
    assert d.j_region == "FDYWGQGTLVTVSS"


def _trb_read() -> str:
    """Human TRBV20-1*01 + N + TRBJ2-7*01 from the test database's own
    nucleotide germlines, J in frame with V."""
    import json

    from Bio.Seq import Seq

    from gracer import paths

    db = json.loads(paths.GERMLINE_JSON.read_text())
    v = db["V_nt"]["B"]["Homo sapiens"]["TRBV20-1*01"].upper()
    j = db["J_nt"]["B"]["Homo sapiens"]["TRBJ2-7*01"].upper()
    # TRBJ2-7's codons start one base in (c|TCC|TAC|GAG: SYEQY...).
    mid = "GGGACAGGG"
    mid += "G" * (-(len(v) + len(mid) + 1) % 3)
    read = v + mid + j
    assert "*" not in str(Seq(read[: len(read) // 3 * 3]).translate())
    return read


def _trd_read_on_a_shared_v() -> str:
    """Human TRAV14/DV4*01 (a V gene TRA and TRD share) + N + TRDJ1*01."""
    import json

    from Bio.Seq import Seq

    from gracer import paths

    db = json.loads(paths.GERMLINE_JSON.read_text())
    v = db["V_nt"]["D"]["Homo sapiens"]["TRAV14/DV4*01"].upper()
    j = db["J_nt"]["D"]["Homo sapiens"]["TRDJ1*01"].upper()
    # TRDJ1's codons start two bases in (ac|ACC|GAT|AAA: TDKLI...).
    mid = "GGGACAGGG"
    mid += "G" * (-(len(v) + len(mid) + 2) % 3)
    read = v + mid + j
    assert "*" not in str(Seq(read[: len(read) // 3 * 3]).translate())
    return read


@pytest.mark.usefixtures("igblastn_ready")
def test_run_igblastn_names_tra_or_trd_by_the_j():
    """IgBLAST names the locus from the V, TRA for a shared TRAVx/DVy gene;
    the TRDJ makes it a TRD read."""
    [result] = run_igblastn([("trd", _trd_read_on_a_shared_v())], species=["Homo sapiens"])
    domain = result.domains[0]
    assert domain.j_call.split(",")[0].startswith("TRDJ1")
    assert domain.chain_type == "D"
    # restrict sees the same chain.
    [kept] = run_igblastn([("trd", _trd_read_on_a_shared_v())], restrict={"D"})
    assert kept.domains and kept.domains[0].chain_type == "D"


@pytest.mark.usefixtures("igblastp_ready")
def test_run_igblastp_names_tra_or_trd_by_the_j():
    from Bio.Seq import Seq

    nt = _trd_read_on_a_shared_v()
    aa = str(Seq(nt[: len(nt) // 3 * 3]).translate())
    [result] = run_igblastp([("trd", aa)], species=["Homo sapiens"])
    domain = result.domains[0]
    assert domain.j_call.split(",")[0].startswith("TRDJ1")
    assert domain.chain_type == "D"


@pytest.mark.usefixtures("igblastn_ready")
def test_run_igblastn_takes_a_tcr_read_from_the_tcr_pass():
    """The Ig pass ties on a TCR read's V (both passes search one V database)
    and finds only IG J genes; the TCR pass's call is the one kept."""
    [result] = run_igblastn([("trb", _trb_read())], species=["Homo sapiens"])
    domain = result.domains[0]
    assert domain.chain_type == "B"
    assert domain.v_call.split(",")[0].startswith("TRBV20-1")
    assert domain.j_call.split(",")[0].startswith("TRBJ2-7")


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


@pytest.mark.usefixtures("igblastn_ready")
def test_run_igblastn_keeps_mismatched_end_codons():
    """IgBLAST's local alignments stop short of a mismatched first V codon or
    last J codons; extended to the germline ends, FR1 and FR4 keep them."""
    import json

    from gracer import paths

    db = json.loads(paths.GERMLINE_JSON.read_text())
    v = db["V_nt"]["H"]["Homo sapiens"]["IGHV3-23*01"].upper()
    j = db["J_nt"]["H"]["Homo sapiens"]["IGHJ4*02"].upper()
    phase = j.index("TGGGGC") % 3
    mid = "GGGACAGGG"
    mid += "G" * (-(len(v) + len(mid) + phase) % 3)
    read = v + mid + j
    end = len(read) - (len(read) - len(v) - len(mid) - phase) % 3
    assert read[:3] == "GAG" and read[end - 6 : end] == "TCCTCA"  # E ... S S
    read = "CAC" + read[3 : end - 6] + "GGACGT" + read[end:]  # H ... G R
    [result] = run_igblastn([("read", read)], species=["Homo sapiens"])
    domain = result.domains[0]
    assert domain.fwr1_aa.startswith("HVQL")
    assert domain.fwr4_aa == "WGQGTLVTVGR"


@pytest.mark.usefixtures("igblastn_ready")
def test_run_igblastn_regions_follow_the_species_own_gapping():
    """The build writes internal data covering every V the database holds,
    and with it every alpaca IGHV germline read (IgBLAST ships no alpaca
    annotation and runs as human) gets its own IMGT regions. Human annotation
    happens to place alpaca IGHV right too; the species it gets wrong, such
    as cow and sheep IGH, are not in the test database."""
    import json

    from Bio.Seq import Seq

    from gracer.germline_db.builder.igblast import _v_region_coordinates
    from gracer.paths import DB_DIR, GERMLINE_JSON, IGBLAST_NT_INTERNAL_DATA

    nt_db = _igblast_nt_db_dir()
    names = {line.split("\t")[0] for line in (nt_db / IGBLAST_NT_INTERNAL_DATA).open()}
    v_ids = {line[1:].split()[0] for line in (nt_db / "V.fasta").open() if line.startswith(">")}
    assert v_ids <= names

    j = next(
        s
        for r in (DB_DIR / "germlines/gracer/Vicugna_pacos/IGHJ.fasta").read_text().split(">")[1:]
        if "TGGGGC" in (s := "".join(r.split("\n")[1:]).upper())
    )
    phase = j.index("TGGGGC") % 3
    db = json.loads(GERMLINE_JSON.read_text())
    reads, expected = [], {}
    for allele, v in db["V_nt"]["H"]["Vicugna pacos"].items():
        v = v.upper()
        coords = _v_region_coordinates(db["V"]["H"]["Vicugna pacos"][allele], v)
        if coords is None or coords[-1]:
            continue
        mid = "GGGACAGGG" + "G" * (-(len(v) + 9 + phase) % 3)
        name = f"v{len(reads)}"
        reads.append((name, v + mid + j))
        expected[name] = [
            str(Seq(v[coords[k] - 1 : coords[k + 1]]).translate()) for k in range(0, 10, 2)
        ]
    assert len(reads) >= 5
    results = run_igblastn(reads, species=["Vicugna pacos"])
    regions = ("fwr1", "cdr1", "fwr2", "cdr2", "fwr3")
    got = {
        name: [getattr(r.domains[0], f"{reg}_aa") for reg in regions]
        for (name, _), r in zip(reads, results)
    }
    assert got == expected


@pytest.mark.usefixtures("igblastp_ready")
def test_run_igblastp_keeps_mismatched_end_residues():
    """The same on igblastp: -extend_align5end for V, and the J BLAST hit
    extended to the germline's last residue."""
    assert _VH.startswith("E") and _VH.endswith("SS")
    vh = "H" + _VH[1:-2] + "GR"
    [result] = run_igblastp([("vh", vh)], species=["Homo sapiens"])
    domain = result.domains[0]
    assert domain.fwr1_aa.startswith("HVQL")
    assert domain.fwr4_aa == "WGQGTLVTVGR"
    assert (domain.start, domain.end) == (0, len(vh) - 1)


@pytest.mark.usefixtures("igblastp_ready")
def test_species_j_alias_under_a_tmpdir_with_a_space(tmp_path, monkeypatch):
    """The alias recorded its seqid list's path, which BLAST splits at a
    space: under such a TMPDIR no alias was made, and igblastp took J from
    every species of the build despite --restrict-species."""
    import tempfile

    from gracer import _ncbi
    from gracer.annotation.igblast import _species_alias_db, _species_seqidlists

    _require("blastdb_aliastool", _igblast_db_dir(), "V.pin", "V.pdb")
    spaced = tmp_path / "t mp"
    spaced.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(spaced))
    db_dir = _igblast_db_dir()
    with _species_seqidlists(db_dir, ("J",), ["Homo sapiens"]) as lists:
        assert " " in str(lists["J"])
        alias = _species_alias_db(db_dir / "J", lists["J"])
        assert alias is not None
        done = _ncbi.run(
            [_ncbi.find_tool("blastdbcmd"), "-db", alias, "-entry", "all", "-outfmt", "%a"]
        )
        ids = done.stdout.split()
    assert ids and all(i.startswith("Homo_sapiens") for i in ids), ids[:5]


def test_a_segment_the_species_lacks_gets_no_call_not_anothers(tmp_path):
    """The species filter reads V only, so with no D (or J) germline of the
    species, its D or J came from another species. Real tools."""
    from gracer import _ncbi
    from gracer.annotation.igblast import _species_seqidlists

    _require("blastdb_aliastool", _igblast_nt_db_dir(), "V.nin", "V.ndb")
    db = tmp_path / "db"
    db.mkdir()
    (db / "V.fasta").write_text(">Felis_catus_IGHV1*01\nCAG\n>Homo_sapiens_IGHV1*01\nCAG\n")
    (db / "D.fasta").write_text(">Homo_sapiens_IGHD1*01\nGGT\n")
    with _species_seqidlists(db, ("V", "D"), ["Felis catus"]) as lists:
        assert lists["D"].name == "D_none.bsl" and lists["D"].is_file()
        assert lists["V"].stem == "V"
    assert _ncbi.find_tool("blastdb_aliastool")


def test_igblastp_skips_the_j_search_for_a_species_with_no_j(monkeypatch, tmp_path):
    import subprocess

    from gracer.annotation import igblast

    seen = []
    monkeypatch.setattr(igblast, "_check_available", lambda tool: "/usr/bin/" + tool)
    monkeypatch.setattr(
        igblast._ncbi,
        "run",
        lambda cmd, **_k: seen.append(cmd) or subprocess.CompletedProcess(cmd, 0, "", ""),
    )
    monkeypatch.setattr(igblast, "_every_query", lambda *_a: {})
    (tmp_path / "J.pdb").write_text("")
    for lists, searched in (({"J": tmp_path / "J_none.bsl"}, False), ({}, True)):
        seen.clear()
        igblast._run_igblastp_once(tmp_path / "q.faa", tmp_path, "Ig", "human", lists, None)
        assert ("-db" in seen[0]) is searched
