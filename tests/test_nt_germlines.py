"""Nucleotide germlines installed for other tools (germline_db/alignments/nt_germlines.py)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from gracer.germline_db.alignments import nt_germlines
from gracer.germline_db.alignments.nt_germlines import gap_like
from gracer.germline_db.translate import _translate_gapped_nt
from gracer.loci import LOCUS_TO_CHAIN

# One codon per residue, so a test can spell nucleotides from amino acids.
_CODON = {"Q": "cag", "V": "gtg", "C": "tgt", "S": "agc", "G": "ggc", "A": "gcc", "K": "aag"}


def _nt(aa: str) -> str:
    """*aa* in nucleotides, each '.' an empty codon, as IMGT gaps them."""
    return "".join("..." if a == "." else _CODON[a] for a in aa)


def _ungap(nt: str) -> str:
    return nt.replace(".", "")


@pytest.mark.offline
class TestGapLike:
    def test_moves_codons_to_the_amino_acid_gapping(self):
        # The source gaps an extra column at 3 (an insertion column, as IMGT
        # files carry for a species where another allele fills it).
        source = _nt("QV.QVCS..GA")
        aa = "QVQV.CSGA"
        gapped = gap_like(source, aa)
        assert gapped == _nt(aa)
        assert _translate_gapped_nt(gapped) == aa
        assert _ungap(gapped) == _ungap(source)

    def test_an_ungapped_source(self):
        assert gap_like(_nt("QVCS"), "Q.VCS") == _nt("Q.VCS")

    def test_codons_that_do_not_encode_the_residues(self):
        # An allele that filled an insertion column the repair dropped: its
        # residue has no column, so the codons run out of step.
        assert gap_like(_nt("QVKCS"), "QV.CS") is None

    def test_more_residues_than_codons(self):
        assert gap_like(_nt("QV"), "QVC") is None

    def test_a_leading_partial_codon_takes_the_column_before(self):
        # A 5'-partial V: IMGT pads its first, incomplete codon with gaps.
        source = "....g" + "g" + _nt("QVCS")
        gapped = gap_like(source, "...QV.CS")
        assert gapped == "......" + ".gg" + _nt("QV.CS")
        assert _ungap(gapped) == _ungap(source)

    def test_a_partial_codon_with_no_free_column(self):
        assert gap_like("..g" + _nt("QVCS"), "QVCS") is None

    def test_nucleotides_past_the_last_column_follow_it(self):
        # IMGT 108 cuts the amino acids; the V's last codons and its trailing
        # partial codon still belong to it.
        source = _nt("QVCS") + "gccag"
        gapped = gap_like(source, ".QVC")
        assert gapped == "..." + _nt("QVC") + _CODON["S"] + "gccag"

    def test_dashes_read_as_gaps(self):
        assert gap_like(_nt("QV.C").replace(".", "-"), "Q.VC") == _nt("Q.VC")


@pytest.mark.offline
class TestWrite:
    @staticmethod
    def _write(tmp_path: Path, v_nt: str, v_aa: str) -> dict[str, str]:
        header = "GENEDB|IGHV1-1*01|Homo sapiens|F|V-REGION|||||||||||"
        j_header = "GENEDB|IGHJ1*01|Homo sapiens|F|J-REGION|||||||||||"
        key, j_key = ("Homo_sapiens", "IGHV1-1*01"), ("Homo_sapiens", "IGHJ1*01")
        nt_germlines.write(
            tmp_path,
            {
                ("Homo_sapiens", "H", "V"): {key: (header, v_nt)},
                ("Homo_sapiens", "H", "J"): {j_key: (j_header, "tggggc")},
            },
            {("Homo_sapiens", "H"): {("Homo sapiens", "IGHV1-1*01"): v_aa}},
            {
                "V": {("Homo_sapiens", "H"): {key: _ungap(v_nt)}},
                "J": {("Homo_sapiens", "H"): {j_key: "tggggc"}},
            },
        )
        out = {}
        for tree in nt_germlines.TREES:
            for path in sorted((tmp_path / tree / "Homo_sapiens").glob("*.fasta")):
                out[f"{tree}/{path.name}"] = path.read_text()
        return out

    def test_trees_keep_the_source_and_gracer_gapping(self, tmp_path):
        out = self._write(tmp_path, _nt("QV.QVCS"), "QVQV.CS")
        header = ">GENEDB|IGHV1-1*01|Homo sapiens|F|V-REGION|||||||||||\n"
        assert out["source/IGHV.fasta"] == header + _nt("QV.QVCS") + "\n"
        assert out["gracer/IGHV.fasta"] == header + _nt("QVQV.CS") + "\n"
        assert out["source/IGHJ.fasta"] == out["gracer/IGHJ.fasta"]
        assert out["gracer/IGHJ.fasta"].endswith("\ntggggc\n")

    def test_a_v_whose_codons_do_not_fit_keeps_its_source_gapping(self, tmp_path):
        out = self._write(tmp_path, _nt("QVK.CS"), "QV..CS")
        assert out["gracer/IGHV.fasta"] == out["source/IGHV.fasta"]
        assert _nt("QVK.CS") in out["gracer/IGHV.fasta"]

    def test_an_ungapped_v_gets_gracer_gapping_in_both(self, tmp_path):
        out = self._write(tmp_path, _nt("QVCS"), "QV.CS")
        assert out["source/IGHV.fasta"] == out["gracer/IGHV.fasta"]
        assert _nt("QV.CS") in out["source/IGHV.fasta"]

    def test_an_ungapped_v_with_no_gapping_is_left_out(self, tmp_path):
        out = self._write(tmp_path, _nt("QVKCS"), "QV.CS")
        assert "source/IGHV.fasta" not in out and "gracer/IGHV.fasta" not in out
        assert "source/IGHJ.fasta" in out


def _records(path: Path) -> dict[str, str]:
    """{allele: sequence} of a germlines/ FASTA file."""
    lines = path.read_text().splitlines()
    return {h[1:].split("|")[1]: s for h, s in zip(lines[::2], lines[1::2])}


class TestInstalledDatabase:
    """The germlines/ trees of the session's test database."""

    @pytest.fixture(scope="class")
    def db(self):
        from gracer.paths import DB_DIR, GERMLINE_JSON

        return DB_DIR / "germlines", json.loads(Path(GERMLINE_JSON).read_text())

    def _files(self, root: Path):
        for path in sorted(root.glob("*/*/*.fasta")):
            label = path.parent.name.replace("_", " ")
            yield path, path.parent.parent.name, label, LOCUS_TO_CHAIN[path.stem[:3]], path.stem[3]

    def test_every_allele_ungaps_to_database_json(self, db):
        root, database = db
        seen = {tree: 0 for tree in nt_germlines.TREES}
        for path, tree, label, chain, gene in self._files(root):
            reference = database[f"{gene}_nt"][chain][label]
            records = _records(path)
            # The alleles database.json holds, each once, no other.
            assert records.keys() == reference.keys(), path
            for allele, seq in records.items():
                assert _ungap(seq).lower() == reference[allele].lower(), (path, allele)
            seen[tree] += len(records)
        assert seen["source"] == seen["gracer"] > 0

    def test_gracer_v_gapping_is_database_json(self, db):
        root, database = db
        mismatched = []
        total = 0
        for path, tree, label, chain, gene in self._files(root):
            if tree != "gracer" or gene != "V":
                continue
            for allele, seq in _records(path).items():
                total += 1
                # A TRAVx/DVy V is gapped as in TRA, its first chain, in both files.
                first = "A" if allele in database["V"].get("A", {}).get(label, {}) else chain
                aa = _translate_gapped_nt(seq)[:108].ljust(108, ".")
                if aa != database["V"][first][label][allele][:108].replace("-", "."):
                    mismatched.append(allele)
        # The mouse TRAV/DV alleles that fill an insertion column the repair
        # drops (regap.py) keep IMGT's gapping.
        assert total > 1000 and len(mismatched) <= 5, mismatched

    def test_an_allele_has_one_gapping_in_its_species(self, db):
        # Change-O reads every file in the directory and keeps one record per
        # allele name, so a TRAVx/DVy V in TRAV and TRDV must agree.
        root, _ = db
        for species_dir in sorted(root.glob("*/*")):
            by_allele: dict[str, set[str]] = {}
            for path in species_dir.glob("*V.fasta"):
                for allele, seq in _records(path).items():
                    by_allele.setdefault(allele, set()).add(seq)
            assert all(len(seqs) == 1 for seqs in by_allele.values()), species_dir

    def test_trees_differ_only_where_the_build_regapped(self, db):
        root, _ = db
        differ = set()
        for path, tree, *_ in self._files(root):
            if (
                tree == "gracer"
                and path.read_text() != (root / "source" / path.parent.name / path.name).read_text()
            ):
                differ.add(f"{path.parent.name}/{path.name}")
        # Mouse TRA has insertion columns dropped; mouse TRD is re-gapped.
        assert differ == {"Mus_musculus/TRAV.fasta", "Mus_musculus/TRDV.fasta"}
