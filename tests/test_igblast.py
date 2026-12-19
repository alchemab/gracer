"""IgBLAST wrapper tests that need neither the binaries nor a database.

Unit tests of the parsing and build helpers, e.g. ``_airr_row_to_domain``, the
row parser used by ``run_igblastn`` (the spot where a stale ``v_gene[0][0]``
indexer would blow up on a ``GermlineHit`` dataclass). The tests that run real
``igblastp`` / ``igblastn`` are in ``test_igblast_end_to_end.py``.
"""

from __future__ import annotations

import math
import subprocess
from pathlib import Path

import pytest

from gracer.annotation.igblast import (
    _airr_row_to_domain,
    _igblastn_chain,
    _merge_ig_tcr,
    _organism,
    _tra_or_trd,
)
from gracer.models import DomainResult

# Neither the network nor the test database (see conftest.build_database).
pytestmark = pytest.mark.offline


def _minimal_airr_row() -> dict[str, str]:
    """Smallest AIRR TSV row that exercises ``_airr_row_to_domain`` end-to-end.

    Only the fields the parser actually reads are populated; the rest are
    absent, so the ``_str_field``/``_int_field`` fallbacks are also exercised.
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


@pytest.mark.parametrize(
    ("species", "organism"),
    [
        (None, "human"),
        (["Mus musculus"], "mouse"),
        # IgBLAST 1.22 ships no internal_data/pig and rejects -organism pig.
        (["Sus scrofa"], "human"),
        (["Sus scrofa", "Macaca mulatta"], "rhesus_monkey"),
    ],
)
def test_organism_is_one_igblast_ships_data_for(species, organism):
    assert _organism(species) == organism


@pytest.mark.parametrize("call", ["missing_tool", "igblastp_db", "igblastn_db"])
def test_igblast_errors_rebuild_from_the_installed_lockfile(call, monkeypatch, tmp_path):
    """The hint used to start with `gracer db export-lock`, which overwrites
    ./gracer-build.lock.yml without asking; every build installs the
    lockfile beside the database, so the hint builds from that."""
    from gracer.annotation import igblast
    from gracer.exceptions import GracerError
    from gracer.paths import DB_DIR

    # The tool check runs first, so only the missing-tool case may fail it.
    found = None if call == "missing_tool" else "/usr/bin/true"
    monkeypatch.setattr(igblast._ncbi, "find_tool", lambda tool: found)
    calls = {
        "missing_tool": lambda: igblast._check_available("igblastp"),
        "igblastp_db": lambda: igblast.run_igblastp([("s", "EVQL")], db_dir=tmp_path),
        "igblastn_db": lambda: igblast.run_igblastn([("s", "GAGGTG")], db_dir=tmp_path),
    }
    with pytest.raises(GracerError) as exc:
        calls[call]()
    message = str(exc.value)
    assert ("not found in PATH" in message) == (call == "missing_tool")
    assert "export-lock" not in message
    assert f"--build-config {DB_DIR / 'gracer-build.lock.yml'} --force" in message


def test_airr_row_to_domain_returns_domain_result():
    """Regression: v_gene.species access on a GermlineHit dataclass.

    Prior to the fix, this crashed with
    ``TypeError: 'GermlineHit' object is not subscriptable`` because the code
    still indexed as ``v_gene[0][0]``.
    """
    domain = _airr_row_to_domain(_minimal_airr_row())
    assert isinstance(domain, DomainResult)
    assert domain.chain_type == "H"
    assert domain.species == "Homo sapiens"
    assert domain.start == 0  # v_sequence_start=1 → 0-based
    assert domain.end == 119  # j_sequence_end=120 → 0-based
    assert domain.germlines["v_gene"].gene == "IGHV3-23*01"
    assert domain.germlines["v_gene"].species == "Homo sapiens"
    assert domain.germlines["j_gene"].gene == "IGHJ4*02"
    assert domain.germlines["_igblast_productive"] is True


def test_igblastn_alignments_pass_through():
    """igblastn's nucleotide junction, alignments and CIGARs come out under
    their AIRR names; the junction, like junction_aa, with the regions."""
    from gracer.annotation.igblast import _sequence_result
    from gracer.output.writers import to_dataframe

    passed = {
        "junction": "TGTGCGAGATACTTTGACTACTGG",
        "sequence_alignment": "GAGGTGCAG...",
        "germline_alignment": "GAGGTGCAA...",
        "v_cigar": "296M",
        "d_cigar": "10S8M",
        "j_cigar": "300S48M",
    }
    domain = _airr_row_to_domain({**_minimal_airr_row(), **passed})
    result = _sequence_result("ACGT" * 30, domain, nucleotide=True)
    row = to_dataframe([result], annotate_regions=True).iloc[0]
    for column, value in passed.items():
        assert row[column] == value
    assert row["junction_length"] == len(passed["junction"])
    assert "junction" not in to_dataframe([result])


def test_igblastn_coordinates_and_np_regions_pass_through():
    """The coordinates and N/P regions Change-O's DefineClones and
    CreateGermlines read come out as IgBLAST wrote them, as integers, and stay
    out of a row that has none, as on the other backends."""
    from gracer.annotation.igblast import _sequence_result
    from gracer.output.writers import to_dataframe

    passed = {
        "v_sequence_end": "296",
        "np1": "GGA",
        "np1_length": "3",
        "d_sequence_start": "300",
        "d_sequence_end": "307",
        "d_germline_start": "4",
        "d_germline_end": "11",
        "np2": "",
        "np2_length": "0",
        "j_sequence_start": "308",
    }
    domain = _airr_row_to_domain({**_minimal_airr_row(), **passed})
    df = to_dataframe([_sequence_result("ACGT" * 90, domain, nucleotide=True)])
    row = df.iloc[0]
    # An empty np2 (no N/P between D and J) leaves its column out, like any
    # column no row fills.
    assert row["np1"] == "GGA" and "np2" not in df.columns
    for column, value in passed.items():
        if column not in ("np1", "np2"):
            assert row[column] == int(value)
    columns = list(df.columns)
    assert columns.index("v_sequence_end") < columns.index("np1") < columns.index("d_call")
    assert columns.index("np2_length") < columns.index("j_call")

    bare = _sequence_result("ACGT" * 90, _airr_row_to_domain(_minimal_airr_row()), True)
    assert not {"np1", "np1_length", "d_sequence_start"} & set(to_dataframe([bare]).columns)


@pytest.mark.parametrize("v_call", ["", ","])
def test_airr_row_to_domain_missing_v_call_returns_none(v_call):
    row = _minimal_airr_row()
    row["v_call"] = v_call
    assert _airr_row_to_domain(row) is None


def test_airr_row_to_domain_unknown_locus_defaults_to_heavy():
    row = _minimal_airr_row()
    row["locus"] = ""
    domain = _airr_row_to_domain(row)
    assert domain is not None
    assert domain.chain_type == "H"


def test_igblastn_scores_come_from_the_v_alignment():
    row = _minimal_airr_row()
    row["v_score"] = "463.037"
    row["v_support"] = "3.809e-132"
    domain = _airr_row_to_domain(row)
    assert domain is not None
    assert domain.bitscore == domain.top_score == 463.037
    assert domain.evalue == 3.809e-132
    del row["v_score"], row["v_support"]
    domain = _airr_row_to_domain(row)
    assert domain is not None
    assert math.isnan(domain.bitscore) and math.isnan(domain.evalue)


def _reverse_complemented_row() -> dict[str, str]:
    """IgBLAST's AIRR row for a reverse-complemented read: ``sequence`` is the
    read as IgBLAST oriented it, and the coordinates index that, not the input."""
    row = _minimal_airr_row()
    row["sequence"] = "AC" + "GAGGTGCAG" * 13
    row["sequence_aa"] = "EVQLVESGGGLVQPGGSLRLSCAAS"
    row["rev_comp"] = "T"
    return row


def test_airr_row_to_domain_keeps_igblast_orientation_and_translation():
    domain = _airr_row_to_domain(_reverse_complemented_row())
    assert domain is not None
    assert domain.rev_comp is True
    assert domain.translation == "EVQLVESGGGLVQPGGSLRLSCAAS"
    assert domain.germlines["_igblast_sequence"] == "AC" + "GAGGTGCAG" * 13


def test_igblastn_rows_put_nucleotides_in_sequence_and_translation_in_sequence_aa():
    """The AIRR ``sequence_aa`` column holds IgBLAST's translation, so it can be
    fed straight to the hmmer/nw backends; the read goes in ``sequence``."""
    import pandas as pd

    from gracer.annotation.igblast import _sequence_result
    from gracer.output.writers import to_dataframe

    read = "CTGCACCTC" * 13 + "GT"
    hit = _sequence_result(read, _airr_row_to_domain(_reverse_complemented_row()), True)
    miss = _sequence_result("ACGTACGT", None, nucleotide=True)
    df = to_dataframe([hit, miss], seq_ids=["hit", "miss"])
    assert list(df.columns[:4]) == ["sequence_id", "sequence", "sequence_aa", "rev_comp"]
    assert df.loc[0, "sequence"] == "AC" + "GAGGTGCAG" * 13
    assert df.loc[0, "sequence_aa"] == "EVQLVESGGGLVQPGGSLRLSCAAS"
    assert bool(df.loc[0, "rev_comp"]) is True
    assert df.loc[1, "sequence"] == "ACGTACGT"
    assert pd.isna(df.loc[1, "sequence_aa"])


def test_igblastn_coordinates_split_into_read_and_translation():
    """``sequence_aa_start``/``_end`` index ``sequence_aa`` on every backend;
    on igblastn the read's coordinates go out as AIRR's ``v_sequence_start``
    and ``j_sequence_end``. The translation starts at the V start, so the
    domain is its first (j_end - v_start + 1) // 3 residues, capped at its
    length."""
    from gracer.annotation.igblast import _sequence_result
    from gracer.output.writers import to_dataframe

    row = _reverse_complemented_row()
    row["v_sequence_start"], row["j_sequence_end"] = "3", "119"  # 39 codons
    long_row = dict(row, sequence_aa="E" * 45)
    read = "CTGCACCTC" * 13 + "GT"
    df = to_dataframe(
        [
            _sequence_result(read, _airr_row_to_domain(long_row), True),
            _sequence_result(read, _airr_row_to_domain(row), True),
        ],
        seq_ids=["long", "short"],
    )
    assert df["sequence_aa_start"].tolist() == [1, 1]
    assert df["sequence_aa_end"].tolist() == [39, 25]  # 25: the translation's length
    assert df["v_sequence_start"].tolist() == [3, 3]
    assert df["j_sequence_end"].tolist() == [119, 119]


def test_amino_acid_rows_have_no_nucleotide_columns():
    from gracer.annotation.igblast import _sequence_result
    from gracer.output.writers import to_dataframe

    df = to_dataframe([_sequence_result("EVQLVESGG", None)], seq_ids=["aa"])
    assert "sequence" not in df.columns and "rev_comp" not in df.columns
    assert "v_sequence_start" not in df.columns and "j_sequence_end" not in df.columns
    assert df.loc[0, "sequence_aa"] == "EVQLVESGG"


# ── igblastn J auxiliary file ─────────────────────────────────────────────────


# Each row is the allele's GENE-DB nucleotide and stored IMGT-gapped J, and
# the row IgBLAST 1.22 itself ships for it (optional_file/human_gl.aux and
# mouse_gl.aux): first coding frame, chain type, CDR3 end, leftover bases.
@pytest.mark.parametrize(
    "allele, chain, nt, gapped, expected",
    [
        # The stored IMGT 118 is the W of WGQG.
        (
            "IGHJ1*01",
            "H",
            "gctgaatacttccagcactggggccagggcaccctggtcaccgtctcctcag",
            "-" * 114 + "FQHWGQGTLVTVSS",
            "0\tJH\t17\t1",
        ),
        # FR4 a residue short (ends at IMGT 127): the F of FGSG.
        (
            "TRGJ1*01",
            "G",
            "gaattattataagaaactctttggcagtggaacaacactggttgtcacag",
            "-" * 114 + "KKLFGSGTTLVVT-",
            "1\tJG\t18\t1",
        ),
        # FR4 a residue long, the non-canonical FAEG.
        (
            "TRGJP1*01",
            "G",
            "ataccactggttggttcaagatatttgctgaagggactaagctcatagtaacttcacctg",
            "-" * 114 + "FKIFAEGTKLIVTS",
            "2\tJG\t22\t1",
        ),
        # The stored C at 118 is the anchor of CGSG.
        (
            "TRAJ35*01",
            "A",
            "gataggctttgggaatgtgctgcattgcgggtccggcactcaagtgattgttttaccac",
            "-" * 114 + "VLHCGSGTQVIVLP",
            "1\tJA\t24\t1",
        ),
        # In J_nt but not J (a pseudogene, frame 2 has a stop before WGQG): the
        # motif alone places it.
        ("IGHJ3*02", "H", "cctggtttggttagtggggccaagggactctggtcactgtctctgcag", "", "2\tJH\t13\t1"),
    ],
)
def test_j_aux_line_matches_igblast(allele, chain, nt, gapped, expected):
    from gracer.germline_db.builder.igblast import _j_aux_line

    assert _j_aux_line(allele, chain, nt, gapped) == f"{allele}\t{expected}"


def test_build_nt_writes_j_rows_to_the_auxiliary_file(monkeypatch, tmp_path):
    """igblastn reads -auxiliary_data as the J-gene file. Writing V-region CDR
    coordinates there (as builds once did) left IgBLAST unable to place the end
    of CDR3, so every igblastn read came back with no CDR3, FWR4 or junction."""
    import json

    from gracer.germline_db.builder import igblast as builder

    db = {
        "V_nt": {"H": {"Homo sapiens": {"IGHV3-23*01": "gaggtgcagctg"}}},
        "J_nt": {
            "H": {
                "Homo sapiens": {"IGHJ1*01": "gctgaatacttccagcactggggccagggcaccctggtcaccgtctcctcag"}
            }
        },
        "J": {"H": {"Homo sapiens": {"IGHJ1*01": "-" * 114 + "FQHWGQGTLVTVSS"}}},
        "V": {"H": {"Homo sapiens": {"IGHV3-23*01": "-" * 128}}},
    }
    db_json = tmp_path / "database.json"
    db_json.write_text(json.dumps(db))
    monkeypatch.setattr(builder._ncbi, "find_tool", lambda name: "/bin/makeblastdb")
    monkeypatch.setattr(builder, "_run_makeblastdb", lambda *a, **k: None)

    builder.build_nt(db_json, tmp_path / "igblast_nt")

    aux = (tmp_path / "igblast_nt" / "auxiliary.txt").read_text().splitlines()
    assert aux == ["Homo_sapiens_IGHJ1*01\t0\tJH\t17\t1"]


def _v(empty: tuple[int, ...] = (), extra_after: int | None = None) -> tuple[str, str]:
    """A V as database.json holds it: IMGT-gapped amino acids (Ala at each
    filled position, Cys at 104, '-' at each position in *empty*) and its
    nucleotides, with one more codon (Lys), which the gapping leaves out,
    after IMGT position *extra_after*."""
    aa, nt = [], []
    for k in range(1, 105):
        if k in empty:
            aa.append("-")
            continue
        aa.append("C" if k == 104 else "A")
        nt.append("TGT" if k == 104 else "GCT")
        if k == extra_after:
            nt.append("AAA")
    return "".join(aa) + "----", "".join(nt)


def test_v_region_coordinates_lay_the_gapping_on_the_codons():
    """FWR1-FWR3 as IgBLAST's internal data gives them: 1-based starts and
    stops in the V's nucleotides, then the coding frame's 0-based start. An
    empty IMGT position shortens its region; a codon the gapping leaves out
    stays in the region it sits in."""
    from gracer.germline_db.builder.igblast import _v_region_coordinates

    full = (1, 78, 79, 114, 115, 165, 166, 195, 196, 312, 0)
    assert _v_region_coordinates(*_v()) == full
    # CDR1 positions 31-34 empty, as in most V genes.
    assert _v_region_coordinates(*_v(empty=(31, 32, 33, 34))) == (
        1, 78, 79, 102, 103, 153, 154, 183, 184, 300, 0,
    )  # fmt: skip
    # A residue in an insertion column the build's repair dropped from CDR2.
    assert _v_region_coordinates(*_v(extra_after=60)) == (
        1, 78, 79, 114, 115, 165, 166, 198, 199, 315, 0,
    )  # fmt: skip
    # One base before the first codon: the frame starts at the second.
    aa, nt = _v()
    assert _v_region_coordinates(aa, "G" + nt) == (1, 79, 80, 115, 116, 166, 167, 196, 197, 313, 1)
    # No Cys 104, a region with no residue, or residues that are not the V's
    # codons: no annotation.
    assert _v_region_coordinates(*_v(empty=(104,))) is None
    assert _v_region_coordinates(*_v(empty=tuple(range(56, 66)))) is None
    assert _v_region_coordinates(aa, "CCC" * 104) is None


def test_v_region_coordinates_nt_places_a_frameshift_only_on_the_imgt_frame():
    """A V whose IMGT gapping holds a base missing within a codon (human
    IGHV5-10-1*02) can only be placed codon by codon from its gapped
    nucleotides; a gapping whose codon 104 is not Cys is off the IMGT frame
    (a V left in its source's gapping) and is not used."""
    from gracer.germline_db.builder.igblast import _v_region_coordinates_nt

    codons = ["GCT"] * 103 + ["TGT"]
    codons[86] = "GC."  # IMGT 87: one base missing
    assert _v_region_coordinates_nt("".join(codons)) == (
        1, 78, 79, 114, 115, 165, 166, 195, 196, 311, 0,
    )  # fmt: skip
    codons[103] = "CTG"
    assert _v_region_coordinates_nt("".join(codons)) is None
    # A region with no base (CDR2, IMGT 56-65) has nothing to annotate.
    codons = ["GCT"] * 103 + ["TGT"]
    codons[55:65] = ["..."] * 10
    assert _v_region_coordinates_nt("".join(codons)) is None


def test_v_internal_data_names_each_v_once(tmp_path):
    """A TRAVx/DVy V is in TRA's and TRD's sets with one id, and the V
    database holds it once: it gets one line, as TRA's. A V database.json
    holds no gapped amino acids for is reported, not guessed."""
    from gracer.germline_db.builder.igblast import _v_internal_data

    aa, nt = _v()
    db = {
        "V_nt": {
            "A": {"Mus musculus": {"TRAV4-4/DV10*01": nt, "TRAV1*01": nt}},
            "D": {"Mus musculus": {"TRAV4-4/DV10*01": nt}},
        },
        "V": {
            "A": {"Mus musculus": {"TRAV4-4/DV10*01": aa}},
            "D": {"Mus musculus": {"TRAV4-4/DV10*01": aa}},
        },
    }
    v_fasta = tmp_path / "V.fasta"
    v_fasta.write_text(f">Mus_musculus_TRAV4-4/DV10*01\n{nt}\n>Mus_musculus_TRAV1*01\n{nt}\n")
    lines, missing = _v_internal_data(db, v_fasta)
    assert lines == [
        "Mus_musculus_TRAV4-4/DV10*01\t1\t78\t79\t114\t115\t165\t166\t195\t196\t312\tVA\t0"
    ]
    assert missing == ["Mus_musculus_TRAV1*01"]


def test_build_nt_writes_v_internal_data_only_when_every_v_has_it(monkeypatch, tmp_path):
    """igblastn loses a V hit's J, regions and junction when its allele is
    missing from -custom_internal_data, so the file is written only when it
    covers every V in the database, named as the database names them; a
    frameshifted V is placed from the installed gapped nucleotides."""
    import json
    import shutil

    from gracer.germline_db.builder import igblast as builder

    aa, nt = _v(empty=(31, 32, 33, 34))
    codons = ["GCT"] * 103 + ["TGT"]
    codons[86] = "GC."
    shifted = "".join(codons)
    db = {
        "V_nt": {"H": {"Lama glama": {"IGHV1*01": nt, "IGHV2*01": shifted.replace(".", "")}}},
        "V": {"H": {"Lama glama": {"IGHV1*01": aa, "IGHV2*01": _v(empty=(87,))[0]}}},
    }
    db_json = tmp_path / "database.json"
    db_json.write_text(json.dumps(db))
    germlines = tmp_path / "germlines" / "gracer"
    (germlines / "Lama_glama").mkdir(parents=True)
    (germlines / "Lama_glama" / "IGHV.fasta").write_text(
        f">GENEDB|IGHV2*01|Lama glama|F|\n{shifted.lower()}\n"
    )

    def makeblastdb(_tool, groups, out_dir, _dbtype):
        for entries, name in groups:
            if entries:
                (out_dir / f"{name}.fasta").write_text("\n".join(entries) + "\n")

    monkeypatch.setattr(builder._ncbi, "find_tool", lambda name: "/bin/makeblastdb")
    monkeypatch.setattr(builder, "_run_makeblastdb", makeblastdb)
    out = tmp_path / "igblast_nt"
    builder.build_nt(db_json, out, germlines)
    assert (out / "internal_data.ndm.imgt").read_text().splitlines() == [
        "Lama_glama_IGHV1*01\t1\t78\t79\t102\t103\t153\t154\t183\t184\t300\tVH\t0",
        "Lama_glama_IGHV2*01\t1\t78\t79\t114\t115\t165\t166\t195\t196\t311\tVH\t0",
    ]

    # Without the gapped nucleotides the frameshifted V has no annotation:
    # no file, and the build says why.
    reports: list[str] = []
    monkeypatch.setattr(builder, "_report", reports.append)
    shutil.rmtree(out)
    builder.build_nt(db_json, out)
    assert not (out / "internal_data.ndm.imgt").exists()
    assert "Lama_glama_IGHV2*01" in reports[0]


def test_makeblastdb_input_fasta_is_installed_beside_its_database(monkeypatch, tmp_path):
    """_species_seqidlists reads V.fasta and J.fasta from the installed
    database directory to restrict a search to the requested species; it
    skips a missing one without a word, so a lost FASTA would quietly search
    every species."""
    from gracer.germline_db.builder import igblast as builder

    def makeblastdb(cmd, **_kw):
        out = Path(cmd[cmd.index("-out") + 1])
        out.with_suffix(".pin").write_text("")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(builder._ncbi.subprocess, "run", makeblastdb)
    out = tmp_path / "igblast"
    out.mkdir()
    builder._run_makeblastdb(
        "/bin/makeblastdb",
        [([">Homo_sapiens_V1\nQV"], "V"), ([">Homo_sapiens_J1\nWG"], "J")],
        out,
        "prot",
    )
    assert sorted(p.name for p in out.iterdir()) == ["J.fasta", "J.pin", "V.fasta", "V.pin"]


def test_build_nt_says_the_germlines_have_no_nucleotides(monkeypatch, tmp_path):
    """A database from protein-only sources (custom amino-acid FASTA) has no
    nucleotide germlines. Advice to rebuild it with --force would give the
    same database again."""
    import json

    from gracer.germline_db.builder import igblast as builder

    db_json = tmp_path / "database.json"
    db_json.write_text(json.dumps({"V": {"H": {"Homo sapiens": {"IGHV3-23*01": "-" * 128}}}}))
    monkeypatch.setattr(builder._ncbi, "find_tool", lambda name: "/bin/makeblastdb")

    with pytest.raises(RuntimeError, match="no nucleotide germlines") as excinfo:
        builder.build_nt(db_json, tmp_path / "igblast_nt")
    assert "--force" not in str(excinfo.value)
    assert not (tmp_path / "igblast_nt").exists()


def test_igblastp_productive_is_unknown_not_false():
    """igblastp sees no reading frame: productive is null, so it cannot
    contradict stop_codon (F) in the AIRR row."""
    from gracer.annotation.igblast import _Hit, _query_result_to_domain, _QueryResult

    seq = "EVQLVESGGGLVQPGGSLRLSCAAS"
    v = _Hit(
        "V", "Homo_sapiens_IGHV3-23*01", 100.0, 1, len(seq), 1, len(seq), seq, seq, 1e-10, 50.0
    )
    domain = _query_result_to_domain(seq, _QueryResult(v_hits=[v]))
    assert domain is not None
    assert domain.productive is None
    assert domain.stop_codon is False


_VH_REGIONS = {
    "fwr1": "EVQLVESGGGLVQPGGSLRLSCAAS",
    "cdr1": "GFTFSSYA",
    "fwr2": "MSWVRQAPGKGLEWVS",
    "cdr2": "AISGSGGST",
    "fwr3": "YYADSVKGRFTISRDNSKNTLYLQMNSLRAEDTAVYYC",
}
_VH_V = "".join(_VH_REGIONS.values()) + "AR"
_VH_J = "YFDYWGQGTLVTVSS"


def _igblastp_query(cdr3_mid: str = "", tail: str = "", n_trim: int = 0, j: str = _VH_J):
    """igblastp's parsed output for a human VH (IGHV3-23 / IGHJ4): the V
    aligned through CDR3's first two residues, *cdr3_mid*, then *j* aligned
    to the J (no J hit when empty), then *tail*; *n_trim* residues are cut
    from the N-terminus. Returns the query sequence and its _QueryResult."""
    from gracer.annotation.igblast import _Hit, _QueryResult

    seq = (_VH_V + cdr3_mid + j + tail)[n_trim:]
    coords, pos = {}, 1 - n_trim
    for name, region in _VH_REGIONS.items():
        coords[name] = (max(pos, 1), pos + len(region) - 1)
        pos += len(region)
    coords["cdr3"] = (pos, pos + 1)

    def hit(hit_type, sseqid, qstart, query, germline, sstart=1):
        return _Hit(
            hit_type=hit_type,
            sseqid=sseqid,
            pident=100.0,
            qstart=qstart,
            qend=qstart + len(query) - 1,
            sstart=sstart,
            send=sstart + len(germline) - 1,
            qseq=query,
            sseq=germline,
            evalue=1e-10,
            bitscore=50.0,
        )

    v_hit = hit("V", "Homo_sapiens_IGHV3-23*01", 1, _VH_V[n_trim:], _VH_V[n_trim:], 1 + n_trim)
    j_start = len(_VH_V) + len(cdr3_mid) + 1 - n_trim
    j_hits = [hit("N/A", "Homo_sapiens_IGHJ4*02", j_start, j, _VH_J[: len(j)])] if j else []
    return seq, _QueryResult(region_coords=coords, v_hits=[v_hit], j_hits=j_hits)


def _v_ends_at_cys(seq, qr, before=0):
    """*seq* and *qr* with the V alignment stopped at Cys 104 (*before*
    residues earlier), as when the residues after it are mutated or N-added:
    IgBLAST then reports no CDR3, and FWR3 ends with the alignment, though
    the J alignment still ends the domain."""
    from dataclasses import replace

    n = 2 + before
    v = qr.v_hits[0]
    v = replace(v, qend=v.qend - n, send=v.send - n, qseq=v.qseq[:-n], sseq=v.sseq[:-n])
    coords = {name: c for name, c in qr.region_coords.items() if name != "cdr3"}
    coords["fwr3"] = (coords["fwr3"][0], v.qend)
    return seq, replace(qr, region_coords=coords, v_hits=[v])


def _with_tag(seq, qr, tag="MGSSHHHHHH"):
    """*seq* and *qr* with *tag* in front of the query and every query
    coordinate shifted past it."""
    from dataclasses import replace

    n = len(tag)

    def shift(h):
        return replace(h, qstart=h.qstart + n, qend=h.qend + n)

    coords = {name: (f + n, t + n) for name, (f, t) in qr.region_coords.items()}
    return tag + seq, replace(
        qr,
        region_coords=coords,
        v_hits=[shift(h) for h in qr.v_hits],
        j_hits=[shift(h) for h in qr.j_hits],
    )


def test_igblastp_calls_drop_the_species_prefix():
    """The BLAST subject ids carry the species key; the calls, and the AIRR
    columns written from them, hold the allele alone."""
    from gracer.annotation.igblast import _query_result_to_domain, _sequence_result
    from gracer.output.rows import _domain_meta_row

    seq, qr = _igblastp_query()
    d = _query_result_to_domain(seq, qr)
    assert d is not None
    assert (d.v_call, d.j_call) == ("IGHV3-23*01", "IGHJ4*02")
    assert d.v_call_species == "Homo sapiens"
    # hmm_species carries the label on every backend, as hmmer and nw write
    # it, not the database key with underscores.
    assert d.species == "Homo sapiens"
    row = _domain_meta_row(_sequence_result(seq, d), "q", d, 0, None, annotate_regions=False)
    assert (row["v_call"], row["j_call"]) == ("IGHV3-23*01", "IGHJ4*02")


def test_igblastp_regions_end_with_the_j_alignment():
    """FWR4 ends where the J alignment does (CDR3 where the V's does, with no
    J hit), so a tag or a second domain after it is not taken into the
    regions or the v/d/j_region columns built from them."""
    from gracer.annotation.igblast import _query_result_to_domain

    seq, qr = _igblastp_query(tail="GSHHHHHH")
    d = _query_result_to_domain(seq, qr)
    assert d is not None
    assert d.fwr4_aa == "WGQGTLVTVSS"
    assert d.j_region == "YFDYWGQGTLVTVSS"
    assert d.v_region + d.d_region + d.j_region == seq[d.start : d.end + 1]

    d = _query_result_to_domain(*_igblastp_query(j="", tail="YFDYGGGGSDIQMTQ"))
    assert d is not None
    assert d.cdr3_aa == "AR"


def test_igblastp_fwr4_runs_to_the_j_germlines_end():
    """A J hit that stops short of its germline's last residues (a mismatched
    end) is extended over them, so FWR4 and the domain keep them; a tag past
    the germline's end stays out, and a query that ends first is not overrun."""
    from dataclasses import replace

    from gracer.annotation.igblast import _query_result_to_domain

    seq, qr = _igblastp_query(j="YFDYWGQGTLVTV", tail="GRGSHHHHHH")
    j = replace(qr.j_hits[0], slen=len(_VH_J))
    d = _query_result_to_domain(seq, replace(qr, j_hits=[j]))
    assert d is not None
    assert d.fwr4_aa == "WGQGTLVTVGR"
    assert seq[d.start : d.end + 1].endswith("TVGR")
    assert d.germlines["_igblast_j_germline_end"] == len(_VH_J)

    seq, qr = _igblastp_query(j="YFDYWGQGTLVTV", tail="G")
    d = _query_result_to_domain(seq, replace(qr, j_hits=[replace(qr.j_hits[0], slen=15)]))
    assert d is not None
    assert d.fwr4_aa == "WGQGTLVTVG" and d.end == len(seq) - 1


def test_igblastp_junction_runs_anchor_to_anchor():
    """junction_aa runs from Cys 104 to the J motif's Trp/Phe 118, as on the
    numbered backends; without the motif there is no junction, not a CDR3
    fragment."""
    from gracer.annotation.igblast import _query_result_to_domain

    d = _query_result_to_domain(*_igblastp_query())
    assert d is not None
    assert d.junction_aa == "CARYFDYW"
    # The J alignment stops at the W, before the motif W-G-x-G is complete.
    d = _query_result_to_domain(*_igblastp_query(j="YFDYW"))
    assert d is not None
    assert d.junction_aa is None


def test_igblast_domains_report_stop_codons():
    """stop_codon reads the domain's residues on igblastp and IgBLAST's own
    stop_codon field on igblastn; a stop makes the domain unproductive."""
    from gracer.annotation.igblast import _query_result_to_domain

    d = _query_result_to_domain(*_igblastp_query(cdr3_mid="G*"))
    assert d is not None
    assert d.stop_codon is True and d.productive is False
    # Past the J alignment, so outside the domain.
    d = _query_result_to_domain(*_igblastp_query(tail="GS*"))
    assert d is not None
    assert d.stop_codon is False and d.productive is None
    # Past a domain that stops before FWR4, it is in what should have been
    # the rest of the V(D)J, as on a read frameshifted before J.
    d = _query_result_to_domain(*_igblastp_query(j="", tail="GGDY*WGQGTLVTVSS"))
    assert d is not None
    assert d.stop_codon is True and d.productive is False
    # With the V alignment ending before Cys 104, the regions stop at FWR3.
    d = _query_result_to_domain(*_v_ends_at_cys(*_igblastp_query(cdr3_mid="G*"), before=1))
    assert d is not None
    assert d.stop_codon is True and d.productive is False

    row = _minimal_airr_row()
    assert _airr_row_to_domain(row).stop_codon is False
    row["stop_codon"] = "T"
    assert _airr_row_to_domain(row).stop_codon is True


def test_igblast_contains_x_and_complete_vdj_follow_the_domain():
    """contains_x looks at the domain's residues only, not a tag or constant
    region after it; igblastp's complete_vdj needs the read to start at
    FWR1 and reach FWR4 at the J motif, as on the numbered backends."""
    from gracer.annotation.igblast import _query_result_to_domain

    def domain(**kwargs):
        d = _query_result_to_domain(*_igblastp_query(**kwargs))
        assert d is not None
        return d

    assert domain(tail="GGX").contains_x is False
    assert domain(cdr3_mid="X").contains_x is True
    d = _query_result_to_domain(*_v_ends_at_cys(*_igblastp_query(cdr3_mid="X"), before=1))
    assert d is not None and d.contains_x is True
    assert domain().complete_vdj is True
    assert domain(n_trim=9).complete_vdj is False
    # A tag in front is not FWR1: it can't stand in for missing residues,
    # nor stop a whole FWR1 behind it counting as complete.
    d = _query_result_to_domain(*_with_tag(*_igblastp_query(n_trim=9)))
    assert d is not None and d.complete_vdj is False
    d = _query_result_to_domain(*_with_tag(*_igblastp_query()))
    assert d is not None and d.complete_vdj is True
    # BLAST may trim a mismatched first residue or two from the V alignment;
    # the read still has them, so FWR1 is whole.
    from dataclasses import replace

    seq, qr = _igblastp_query()
    for trim, complete in ((2, True), (3, False)):
        v = qr.v_hits[0]
        v = replace(v, qstart=1 + trim, sstart=1 + trim, qseq=v.qseq[trim:], sseq=v.sseq[trim:])
        d = _query_result_to_domain(seq, replace(qr, v_hits=[v]))
        assert d is not None and d.complete_vdj is complete
    assert domain(j="YFDYW").complete_vdj is False
    # A V alignment that stops at Cys 104 gets no CDR3 from IgBLAST; CDR3
    # starts after the Cys, so the domain is whole, with its junction.
    d = _query_result_to_domain(*_v_ends_at_cys(*_igblastp_query()))
    assert d is not None
    assert (d.fwr3_aa[-1], d.cdr3_aa, d.fwr4_aa) == ("C", "ARYFDY", "WGQGTLVTVSS")
    assert d.junction_aa == "CARYFDYW" and d.complete_vdj is True
    # One that stops before it leaves no Cys to anchor CDR3: the regions stop
    # at FWR3, so the domain has no FWR4 region, though its J alignment
    # passes the motif.
    d = _query_result_to_domain(*_v_ends_at_cys(*_igblastp_query(), before=1))
    assert d is not None
    assert d.cdr3_aa == d.fwr4_aa == "" and d.complete_vdj is False

    row = _minimal_airr_row()
    regions = ("fwr1", "cdr1", "fwr2", "cdr2", "fwr3", "cdr3", "fwr4")
    row["sequence_aa"] = "".join(row[f"{r}_aa"] for r in regions) + "ASTKGPX"
    assert _airr_row_to_domain(row).contains_x is False
    row["cdr3_aa"] = "ARXFDY"
    assert _airr_row_to_domain(row).contains_x is True


@pytest.mark.parametrize(
    "sseqid, expected",
    [
        ("Homo_sapiens_IGHV1-2*02", ("Homo sapiens", "IGHV1-2*02")),
        ("Mus_musculus_castaneus_IGKJ1*01", ("Mus musculus castaneus", "IGKJ1*01")),
        ("Chondrichthyes_IGHV1*01", ("Chondrichthyes", "IGHV1*01")),
        ("Homo_sapiens_TRBV6-8*01", ("Homo sapiens", "TRBV6-8*01")),
    ],
)
def test_species_keys_of_any_length_parse(sseqid, expected):
    from gracer.annotation.igblast import _parse_species_gene

    assert _parse_species_gene(sseqid) == expected


@pytest.mark.parametrize(
    "j_germline, fwr4",
    [("YFDYWGQGTLVTVSS", "WGQG"), ("NTGKLIFGQGTTLQVKP", "FGQG"), ("SSGYFAEGSRLTVL", "FAEG")],
)
def test_fwr4_starts_at_the_j_gapping_motif(j_germline, fwr4):
    """igblastp places FWR4 with the motifs J gapping uses, so a J with no
    W/F-G-x-G (TRGJP1 FAEG) is not taken as FWR4 from its first residue."""
    from gracer.annotation.igblast import _fwr4_start_in_query, _Hit

    hit = _Hit("J", "Homo_sapiens_X", 100.0, 10, 0, 1, 0, j_germline, j_germline, 1e-5, 30.0)
    assert _fwr4_start_in_query(hit) == 10 + j_germline.index(fwr4)


# ── Species-restricted germline search ───────────────────────────────────────


def _germline_dir(tmp_path: Path) -> Path:
    (tmp_path / "V.fasta").write_text(
        ">Homo_sapiens_IGHV1-2*02\nQVQL\n>Mus_musculus_IGHV1-2*01\nEVQL\n"
        ">Mus_musculus_castaneus_IGHV1-1*01\nEVKL\n>Homo_sapiens_TRAV1-1*01\nGQSL\n"
    )
    (tmp_path / "J.fasta").write_text(">Vicugna_pacos_IGHJ4*01\nYFDY\n")
    return tmp_path


class TestSpeciesSeqidLists:
    """IgBLAST searched every species of the build and filtered afterwards:
    slower, a lost V call when another species' allele won, and D/J calls from
    any species. The search is now limited to the requested species' ids."""

    def _lists(self, monkeypatch, db_dir, segments, species):
        from gracer.annotation import igblast

        # Text lists, so the test reads them whether or not BLAST+ is installed.
        monkeypatch.setattr(igblast._ncbi, "find_tool", lambda _name: None)
        with igblast._species_seqidlists(db_dir, segments, species) as lists:
            return {seg: p.read_text().split() for seg, p in lists.items()}

    def test_lists_only_the_requested_species(self, tmp_path, monkeypatch):
        lists = self._lists(monkeypatch, _germline_dir(tmp_path), ("V", "J"), ["Homo sapiens"])
        assert lists == {"V": ["Homo_sapiens_IGHV1-2*02", "Homo_sapiens_TRAV1-1*01"]}

    def test_species_match_is_exact(self, tmp_path, monkeypatch):
        lists = self._lists(monkeypatch, _germline_dir(tmp_path), ("V",), ["Mus musculus"])
        assert lists == {"V": ["Mus_musculus_IGHV1-2*01"]}

    def test_no_species_means_no_restriction(self, tmp_path, monkeypatch):
        assert self._lists(monkeypatch, _germline_dir(tmp_path), ("V", "J"), None) == {}

    def test_runners_pass_the_lists_to_igblast(self, tmp_path, monkeypatch):
        from gracer.annotation import igblast

        commands: list[list[str]] = []

        class Done:
            returncode, stdout, stderr = 0, "", ""

        monkeypatch.setattr(igblast._ncbi, "find_tool", lambda name: f"/bin/{name}")
        monkeypatch.setattr(
            igblast._ncbi.subprocess, "run", lambda cmd, **_: commands.append(cmd) or Done()
        )
        # No queries, so the empty output the fake returns is complete.
        for name in ("J.pin", "D.nin", "V.nin", "q.faa", "q.fna"):
            (tmp_path / name).write_text("")
        lists = {seg: tmp_path / f"{seg}.bsl" for seg in ("V", "D", "J")}
        igblast._run_igblastp_once(
            tmp_path / "q.faa", tmp_path, "Ig", "human", lists, tmp_path / "J_species"
        )
        igblast._run_igblastn_once(tmp_path / "q.fna", tmp_path, "Ig", "human", lists)
        protein, nucleotide = commands
        assert protein[protein.index("-germline_db_V_seqidlist") + 1] == str(lists["V"])
        assert protein[protein.index("-db") + 1] == str(tmp_path / "J_species")
        for seg in ("V", "D", "J"):
            flag = f"-germline_db_{seg}_seqidlist"
            assert nucleotide[nucleotide.index(flag) + 1] == str(lists[seg])


def test_igblastn_without_d_genes_stands_the_j_database_in(monkeypatch, tmp_path):
    # Without -germline_db_D igblastn looks for human_gl_D and exits.
    from gracer.annotation import igblast

    seen: list[list[str]] = []

    def fake_run(cmd, **_kwargs):
        seen.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(igblast._ncbi, "find_tool", lambda _name: "/bin/igblastn")
    monkeypatch.setattr(igblast._ncbi.subprocess, "run", fake_run)
    query = tmp_path / "q.fa"
    query.write_text("")  # no queries, so the fake's empty output is complete
    igblast._run_igblastn_once(query, tmp_path, "Ig", "human")
    cmd = seen[0]
    assert cmd[cmd.index("-germline_db_D") + 1] == str(tmp_path / "J")
    assert cmd[cmd.index("-num_alignments_D") + 1] == "0"


def test_igblastn_passes_the_databases_internal_data(monkeypatch, tmp_path):
    """The build's V region annotation goes to igblastn when the database
    has it; an older database without it runs as before."""
    from gracer.annotation import igblast

    seen: list[list[str]] = []

    def fake_run(cmd, **_kwargs):
        seen.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(igblast._ncbi, "find_tool", lambda _name: "/bin/igblastn")
    monkeypatch.setattr(igblast._ncbi.subprocess, "run", fake_run)
    query = tmp_path / "q.fa"
    query.write_text("")
    igblast._run_igblastn_once(query, tmp_path, "Ig", "human")
    assert "-custom_internal_data" not in seen[-1]

    (tmp_path / "internal_data.ndm.imgt").write_text("")
    igblast._run_igblastn_once(query, tmp_path, "Ig", "human")
    cmd = seen[-1]
    assert cmd[cmd.index("-custom_internal_data") + 1] == str(tmp_path / "internal_data.ndm.imgt")


@pytest.mark.parametrize("tool", ["igblastp", "igblastn"])
def test_a_query_missing_from_the_output_fails_the_run(tool, monkeypatch, tmp_path):
    # A worker thread that throws drops its batch and the tool still exits 0.
    from gracer.annotation import igblast
    from gracer.exceptions import GracerError

    def crashed(cmd, **_kwargs):
        return subprocess.CompletedProcess(
            cmd, 0, "", "CEXCEPTION: Attempt to access NULL pointer."
        )

    monkeypatch.setattr(igblast._ncbi, "find_tool", lambda name: f"/bin/{name}")
    monkeypatch.setattr(igblast._ncbi.subprocess, "run", crashed)
    query = tmp_path / "q.fa"
    query.write_text(">q\nACGT\n")
    run = igblast._run_igblastp_once if tool == "igblastp" else igblast._run_igblastn_once
    with pytest.raises(GracerError, match=rf"{tool} reported 0 of 1 queries:\n.*NULL pointer"):
        run(query, tmp_path, "Ig", "human")


def test_an_id_too_long_for_makeblastdb_is_left_out_not_the_database(tmp_path):
    """makeblastdb refuses an id over 50 characters, and the whole database
    with it: one long custom FASTA species label failed every IgBLAST
    database of the build. The real tool, since the limit is its."""
    import os

    from gracer import _ncbi
    from gracer.exceptions import GracerWarning
    from gracer.germline_db.builder import igblast as builder

    makeblastdb = _ncbi.find_tool("makeblastdb")
    if makeblastdb is None:
        if os.environ.get("GRACER_REQUIRE_IGBLAST") == "1":
            pytest.fail("GRACER_REQUIRE_IGBLAST=1 but makeblastdb is not on PATH")
        pytest.skip("makeblastdb not on PATH")
    long_id = "Mus_musculus_humanised_heavy_and_light_IGKV2-7-2*01"
    entries = [
        f">{long_id}\nDIVMTQSPLSLPVTPGEPASISC",
        ">Homo_sapiens_IGKV1-5*01\nDIQMTQSPSTLSASVGDRVTITC",
    ]
    with pytest.warns(GracerWarning, match=r"left 1 V allele\(s\) out.*humanised"):
        builder._run_makeblastdb(makeblastdb, [(entries, "V")], tmp_path, "prot")
    assert (tmp_path / "V.pin").exists() or (tmp_path / "V.pdb").exists()
    assert long_id not in (tmp_path / "V.fasta").read_text()


def test_makeblastdb_builds_under_a_tmpdir_with_a_space(tmp_path, monkeypatch):
    """BLAST+ 2.16.0's makeblastdb fails ("Database memory map file error")
    in a directory whose path has a space, so such a TMPDIR cost the build
    its IgBLAST databases. The real tool, since the failure is its."""
    import os
    import tempfile

    from gracer import _ncbi
    from gracer.germline_db.builder import igblast as builder

    makeblastdb = _ncbi.find_tool("makeblastdb")
    if makeblastdb is None:
        if os.environ.get("GRACER_REQUIRE_IGBLAST") == "1":
            pytest.fail("GRACER_REQUIRE_IGBLAST=1 but makeblastdb is not on PATH")
        pytest.skip("makeblastdb not on PATH")
    spaced = tmp_path / "t mp"
    spaced.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(spaced))
    out = tmp_path / "out"
    out.mkdir()
    builder._run_makeblastdb(
        makeblastdb, [([">Homo_sapiens_IGKV1-5*01\nDIQMTQSPSTLSASVGDRVTITC"], "V")], out, "prot"
    )
    assert (out / "V.pdb").exists()


def test_ids_differing_only_in_case_keep_the_database(tmp_path):
    """makeblastdb reads ids regardless of case, so two such ids failed the
    whole database. The real tool, since the rule is its."""
    import os

    from gracer import _ncbi
    from gracer.exceptions import GracerWarning
    from gracer.germline_db.builder import igblast as builder

    makeblastdb = _ncbi.find_tool("makeblastdb")
    if makeblastdb is None:
        if os.environ.get("GRACER_REQUIRE_IGBLAST") == "1":
            pytest.fail("GRACER_REQUIRE_IGBLAST=1 but makeblastdb is not on PATH")
        pytest.skip("makeblastdb not on PATH")
    entries = [">Homo_sapiens_IGHV1-2*02\nQVQLVQSGAEV", ">Homo_sapiens_IGHv1-2*02\nQVQLVQSGAEA"]
    with pytest.warns(GracerWarning, match=r"left 1 V allele\(s\) out.*IGHv1-2\*02"):
        builder._run_makeblastdb(makeblastdb, [(entries, "V")], tmp_path, "prot")
    assert (tmp_path / "V.pdb").exists()


class TestMissingDatabaseHints:
    """The hints named a lockfile that might not exist, and asked for
    makeblastdb even when it was on PATH or could not help."""

    @pytest.fixture
    def db(self, tmp_path, monkeypatch):
        from gracer.annotation import igblast

        monkeypatch.setattr(igblast, "DB_DIR", tmp_path)
        monkeypatch.setattr(igblast, "GERMLINE_JSON", tmp_path / "database.json")
        (tmp_path / "database.json").write_text('{"V": {}, "V_nt": {}}')
        return tmp_path

    def test_no_lockfile_is_not_named(self, db, monkeypatch):
        from gracer.annotation import igblast

        monkeypatch.setattr(igblast._ncbi, "find_tool", lambda _t: None)
        hint = igblast._missing_db_hint(nucleotide=False)
        assert "gracer-build.lock.yml" not in hint and "--preset antibody --force" in hint
        (db / "gracer-build.lock.yml").write_text("{}")
        assert "gracer-build.lock.yml" in igblast._missing_db_hint(nucleotide=False)

    def test_makeblastdb_on_path_is_not_asked_for(self, db, monkeypatch):
        from gracer.annotation import igblast

        monkeypatch.setattr(igblast._ncbi, "find_tool", lambda _t: "/usr/bin/makeblastdb")
        hint = igblast._missing_db_hint(nucleotide=False)
        assert "is on PATH" in hint and "Put makeblastdb" not in hint

    def test_protein_only_germlines_point_to_igblastp(self, db, monkeypatch):
        from gracer.annotation import igblast

        (db / "database.json").write_text('{"V": {}}')
        monkeypatch.setattr(igblast._ncbi, "find_tool", lambda _t: None)
        assert "--backend igblastp" in igblast._missing_db_hint(nucleotide=True)


class TestPassesFollowTheDatabase:
    """The Ig and TCR passes each ran whenever restrict allowed them, so an
    antibody-only database paid for a TCR pass that could find nothing:
    igblastn on 20k 10x reads took 79.6 s against 44.5 s for the Ig pass."""

    V = (
        ">Homo_sapiens_IGHV1-18*01\nCAG\n"
        ">Mus_musculus_TRAV14/DV4*01\nCAG\n"
        ">Vicugna_pacos_IGHV3S1*01\nCAG\n"
    )

    def test_db_chains(self, tmp_path):
        import os

        from gracer.annotation import igblast

        assert igblast._db_chains(tmp_path, None) is None
        (tmp_path / "V.fasta").write_text(self.V)
        assert igblast._db_chains(tmp_path, None) == {"H", "A"}
        assert igblast._db_chains(tmp_path, ["Mus musculus"]) == {"A"}
        assert igblast._db_chains(tmp_path, ["Vicugna pacos"]) == {"H"}
        # A rebuilt database is read again, not served from the cache.
        (tmp_path / "V.fasta").write_text(">Homo_sapiens_TRBV2*01\nCAG\n")
        st = (tmp_path / "V.fasta").stat()
        os.utime(tmp_path / "V.fasta", ns=(st.st_atime_ns, st.st_mtime_ns + 10**9))
        assert igblast._db_chains(tmp_path, None) == {"B"}

    @pytest.mark.parametrize(
        ("available", "restrict", "passes"),
        [
            (None, None, ["Ig", "TCR"]),
            (frozenset({"H", "K", "L"}), None, ["Ig"]),
            (frozenset({"A", "B"}), None, ["TCR"]),
            (frozenset({"H", "A"}), frozenset({"A"}), ["TCR"]),
            (frozenset({"H"}), frozenset({"B"}), []),
        ],
    )
    def test_fan_out_runs_only_what_can_hit(self, available, restrict, passes):
        from gracer.annotation import igblast

        ran = []

        def run_once(fasta, seqtype):
            ran.append(seqtype)
            return {}

        igblast._fan_out([("0", "QVQLVQSG")], 1, ".faa", restrict, run_once, available=available)
        assert ran == passes


# ── Ig / TCR pass merge ──────────────────────────────────────────────────────


def _row(v: str, identity: str = "100", j: str = "") -> dict[str, str]:
    return {"v_call": f"Homo_sapiens_{v}", "v_identity": identity, "j_call": j}


def _merge(ig, tcr):
    return _merge_ig_tcr(
        ig,
        tcr,
        has_v=lambda r: bool(r["v_call"]),
        v_identity=lambda r: float(r["v_identity"]),
        v_gene=lambda r: r["v_call"].split(",")[0].removeprefix("Homo_sapiens_"),
    )


def test_each_pass_keeps_only_its_own_receptors_v_genes():
    """Both passes search one V database, so a TCR read ties on V in the Ig
    pass, whose J came from IG genes alone: the TCR pass must win it."""
    ig = {
        "tcr": _row("TRBV20-1*01", j="Homo_sapiens_IGKJ2*01"),
        "ig": _row("IGHV3-23*01", j="Homo_sapiens_IGHJ4*02"),
    }
    tcr = {
        "tcr": _row("TRBV20-1*01", j="Homo_sapiens_TRBJ2-7*01"),
        "ig": _row("IGHV3-23*01", j=""),
    }
    merged = _merge(ig, tcr)
    assert merged["tcr"] is tcr["tcr"]
    assert merged["ig"] is ig["ig"]


def test_genes_outside_imgt_naming_keep_the_identity_rule():
    """A custom FASTA's names say nothing of the receptor: higher V identity
    wins, Ig on a tie, as before."""
    ig = {"a": _row("myV1"), "b": _row("myV1", "90")}
    tcr = {"a": _row("myV1"), "b": _row("myV2", "95")}
    merged = _merge(ig, tcr)
    assert merged["a"] is ig["a"]
    assert merged["b"] is tcr["b"]


# ── TRA / TRD from the J ─────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("chain", "j_gene", "expected"),
    [
        ("A", "TRDJ1*01", "D"),  # a shared TRAVx/DVy V, IgBLAST said TRA
        ("D", "TRAJ47*01", "A"),
        ("A", "TRAJ47*01", "A"),
        ("A", "", "A"),  # no J call: the V's locus stands
        ("B", "TRDJ1*01", "B"),  # only TRA and TRD share V genes
        ("H", "IGHJ4*02", "H"),
    ],
)
def test_tra_or_trd_follows_the_j(chain, j_gene, expected):
    assert _tra_or_trd(chain, j_gene) == expected


def test_igblastn_chain_reads_the_j_call():
    row = {"locus": "TRA", "j_call": "Homo_sapiens_TRDJ1*01,Homo_sapiens_TRDJ1*02"}
    assert _igblastn_chain(row) == "D"
    assert _igblastn_chain({"locus": "TRA", "j_call": ""}) == "A"
    assert _igblastn_chain({"locus": "", "j_call": ""}) == ""
