"""Tests for gracer.structure.renumber and ``gracer renumber``.

The fixtures in tests/test_structures/ are unmodified RCSB entries:

- 1FVC.cif.gz: humanised 4D5 Fv, two copies (chains A/C light, B/D heavy).
- 1MEL.pdb.gz: camel VHH (A, B) with lysozyme (L, M), in PDB format.
- 1X9Q.cif.gz: 4m5.3 scFv, VL-linker-VH in one chain A.
- 1AO7.cif.gz: A6 TCR (D alpha, E beta) with HLA-A2 (A, B) and Tax peptide (C).
- 1FH5.cif.gz: Fab whose CDR-H3 residues 97-105 have no density and are
  missing from the deposited sequence too.
- 5IES.cif.gz: VRC01c-HuGL2 Fab (H, L) with eOD-GT8 (G), Kabat-numbered; light
  residues 27A-27H (CDR-L1) have no density but are listed in the deposited
  sequence.
- 1HZH.pdb.gz: intact IgG1 b12 (heavy H, K; light L, M) with N-glycans (A, B),
  in PDB format: interchain disulfides, glycan LINKs, CONECT, CISPEP, HELIX,
  SHEET, REMARK 465 for a heavy-chain constant-region gap, REMARK 500.
- 1AQK.cif.gz: human anti-tetanus-toxoid Fab (L lambda, H), whose light and
  heavy chains both start with pyroglutamate (PCA, a HETATM).
- 1IEH.cif.gz: NMR ensemble of a single-domain VH (chain A), 10 models.
- 3C08.pdb.gz: matuzumab Fab (L, H), in PDB format; REMARK 465 lists
  unobserved CDR1 residues in both chains (L 26-27, H 26-31).
"""

import gzip
import io
import os
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest
from Bio.PDB import MMCIFParser, PDBParser
from Bio.PDB.Atom import Atom
from Bio.PDB.MMCIF2Dict import MMCIF2Dict
from Bio.PDB.Residue import Residue
from typer.testing import CliRunner

from gracer.cli import app
from gracer.exceptions import GracerError, GracerWarning, SchemeError
from gracer.models import DomainResult, SequenceResult
from gracer.numbering.schemes import SCHEMES
from gracer.structure import DOMAIN_OFFSET, renumber
from gracer.structure.core import _check_numberable
from gracer.structure.deposited import _deposited, _gap, _Missing, _one_letter
from gracer.structure.files import _carry_records, _read

STRUCTURES = Path(__file__).parent / "test_structures"
FV = STRUCTURES / "1FVC.cif.gz"
VHH = STRUCTURES / "1MEL.pdb.gz"
SCFV = STRUCTURES / "1X9Q.cif.gz"
TCR = STRUCTURES / "1AO7.cif.gz"
GAPPED = STRUCTURES / "1FH5.cif.gz"
LISTED_GAP = STRUCTURES / "5IES.cif.gz"
IGG = STRUCTURES / "1HZH.pdb.gz"
PYROGLU = STRUCTURES / "1AQK.cif.gz"
NMR = STRUCTURES / "1IEH.cif.gz"
MATUZUMAB = STRUCTURES / "3C08.pdb.gz"

runner = CliRunner()


def _protein(chain):
    return [r for r in chain if r.id[0] == " "]


def _at(chain, number, icode=" "):
    """Residue name at ``number`` + ``icode`` in a protein chain."""
    return chain[(" ", number, icode)].get_resname()


@pytest.fixture(scope="module")
def fv_chothia():
    return renumber(FV, scheme="chothia")


@pytest.fixture(scope="module")
def scfv_imgt():
    return renumber(SCFV)


class TestSchemeAnchors:
    """Conserved residues land on the scheme's published positions."""

    def test_chothia_fv(self, fv_chothia):
        model = fv_chothia.structure[0]
        for heavy in ("B", "D"):
            h = model[heavy]
            assert (_at(h, 22), _at(h, 36), _at(h, 92), _at(h, 103)) == ("CYS", "TRP", "CYS", "TRP")
        for light in ("A", "C"):
            lc = model[light]
            assert (_at(lc, 23), _at(lc, 35), _at(lc, 88), _at(lc, 98)) == (
                "CYS",
                "TRP",
                "CYS",
                "PHE",
            )

    def test_imgt_vhh_from_pdb_format(self):
        result = renumber(VHH)
        h = result.structure[0]["A"]
        assert (_at(h, 23), _at(h, 104), _at(h, 118)) == ("CYS", "CYS", "TRP")

    def test_imgt_tcr(self):
        result = renumber(TCR)
        model = result.structure[0]
        for cid in ("D", "E"):
            assert (_at(model[cid], 23), _at(model[cid], 104)) == ("CYS", "CYS")
        assert {r.locus for r in result.residues if r.domain is not None} == {"TRA", "TRB"}

    def test_first_model_need_not_have_id_zero(self, tmp_path):
        # A Structure built in Biopython can number its models from anywhere.
        structure = _read(FV)
        model = structure.child_list[0]
        structure.detach_child(model.id)
        model.id = model.serial_num = 7
        structure.add(model)
        result = renumber(structure)
        assert [(r.new_resseq, r.new_icode) for r in result.residues] == [
            (r.new_resseq, r.new_icode) for r in renumber(FV).residues
        ]
        result.save(tmp_path / "out.pdb")  # checks the PDB format's limits


class TestUnnumberedResidues:
    def test_chains_without_a_domain_are_untouched(self):
        original = _read(TCR)[0]
        result = renumber(TCR)
        for cid in ("A", "B", "C"):
            before = [r.id for r in original[cid]]
            assert [r.id for r in result.structure[0][cid]] == before
            assert not result.chains[cid].domains
        assert {r.chain for r in result.residues} == {"D", "E"}

    def test_tail_continues_past_the_scheme_end(self, fv_chothia):
        light = fv_chothia.structure[0]["A"]
        domain = fv_chothia.chains["A"].domains[0]
        tail = _protein(light)[domain.end + 1 :]
        assert tail, "1FVC light chains run past the V domain"
        # Chothia light ends at 108 (IMGT 128) in gracer's region table.
        assert [r.id[1] for r in tail] == list(range(109, 109 + len(tail)))

    def test_scheme_name_is_case_insensitive(self, fv_chothia):
        """'Chothia' missed the region table, so the tail after a domain
        numbered on from its last residue rather than past the scheme end."""
        upper = renumber(FV, scheme="Chothia")
        assert upper.scheme == "chothia"
        assert upper.residues == fv_chothia.residues

    def test_leading_residue_counts_down_to_zero(self, scfv_imgt):
        chain = scfv_imgt.structure[0]["A"]
        # Residues 1-13 (a tag) have no density but are in the deposited
        # sequence; the first observed one, 14, sits just before the VL.
        assert scfv_imgt.chains["A"].domains[0].start == 14
        assert _protein(chain)[0].id[1:] == (0, " ")

    def test_second_domain_is_offset(self, scfv_imgt):
        chain = scfv_imgt.structure[0]["A"]
        result = scfv_imgt.chains["A"]
        assert [d.chain_type for d in result.domains] == ["K", "H"]
        assert (_at(chain, 23), _at(chain, 104)) == ("CYS", "CYS")
        assert (_at(chain, DOMAIN_OFFSET + 23), _at(chain, DOMAIN_OFFSET + 104)) == ("CYS", "CYS")
        # The linker continues the first domain's numbering past IMGT 128;
        # residues 125-148 have no density, so the observed rest of it, 149-152,
        # reads 151-154 (VL 126-128, then linker 129-150 unobserved).
        linker = [
            r.new_resseq for r in scfv_imgt.residues if r.domain is None and r.resname != "HOH"
        ]
        assert [n for n in linker if 128 < n < DOMAIN_OFFSET] == [151, 152, 153, 154]
        ids = [r.id[1:] for r in _protein(chain)]
        assert len(ids) == len(set(ids))

    def test_nw_numbers_both_domains(self):
        result = renumber(SCFV, backend="nw")
        assert len(result.chains["A"].domains) == 2
        assert max(r.new_resseq for r in result.residues) > DOMAIN_OFFSET

    def test_colliding_hetero_residue_moves(self):
        structure = _read(FV)
        water = Residue(("W", 1, " "), "HOH", " ")
        water.add(Atom("O", (0.0, 0.0, 0.0), 0.0, 1.0, " ", "O", 1, "O"))
        structure[0]["A"].add(water)
        result = renumber(structure)
        light = result.structure[0]["A"]
        protein = {r.id[1:] for r in _protein(light)}
        # A water moves only when a protein residue took its number (here the
        # injected one at 1, and the entry's own waters inside IMGT 114-128);
        # moved waters go past every number in the chain.
        rows = [r for r in result.residues if r.resname == "HOH" and r.chain == "A"]
        assert (1, " ") in {(r.old_resseq, r.old_icode) for r in rows}
        assert all((r.old_resseq, r.old_icode) in protein for r in rows)
        assert min(r.new_resseq for r in rows) > max(n for n, _ in protein)
        ids = [r.id[1:] for r in light]
        assert len(ids) == len(set(ids))
        # The structure passed in is copied, not renumbered.
        assert water.id == ("W", 1, " ")


class TestMissingDensity:
    def test_break_inside_cdr_h3_is_reported(self):
        # 1FH5's deposited sequence lacks the residues too, so it cannot hold
        # the break: the count comes from the residue numbers.
        with pytest.warns(GracerWarning) as caught:
            result = renumber(GAPPED, scheme="chothia")
        notices = [str(w.message) for w in caught]
        assert any("chain H: the full sequence" in n for n in notices)
        assert any("1 chain break inside a domain" in n for n in notices)
        assert [
            (b.chain, b.domain, b.before, b.after, b.missing, b.missing_from)
            for b in result.chain_breaks
        ] == [("H", 0, (96, " "), (106, " "), 9, "numbering")]
        heavy = result.structure[0]["H"]
        assert (_at(heavy, 92), _at(heavy, 103)) == ("CYS", "TRP")

    def test_complete_chains_report_no_breaks(self, fv_chothia):
        assert fv_chothia.chain_breaks == []

    @pytest.mark.parametrize("scheme, k30", [("imgt", (36, " ")), ("chothia", (30, "F"))])
    def test_listed_missing_residues_keep_their_places(self, scheme, k30):
        # Light Lys30 follows the eight unobserved CDR-L1 residues. Numbered from
        # the observed residues alone it moves up the CDR (IMGT 28, Chothia 28).
        result = renumber(LISTED_GAP, scheme=scheme)
        light = result.structure[0]["L"]
        assert _at(light, *k30) == "LYS"
        assert result.chain_breaks == []
        old = {(r.old_resseq, r.old_icode.strip()) for r in result.residues if r.chain == "L"}
        assert (27, "A") not in old

    def test_insertion_codes_leave_only_the_distance_to_count_by(self):
        """5IES is Kabat-numbered: its eight unobserved CDR-L1 residues are
        27A-27H, so the jump from 27 to 30 says nothing; the CA atoms 15.8 A
        apart need at least 4."""
        structure = _read(LISTED_GAP)
        structure.header["missing_residues"] = []
        structure.header["seqres"] = {}
        with pytest.warns(
            GracerWarning, match=r"L 27-30 \(4, fewest the distance allows\).*energy-minimised"
        ):
            result = renumber(structure)
        assert [
            (b.chain, b.before, b.after, b.missing, b.missing_from) for b in result.chain_breaks
        ] == [("L", (27, " "), (30, " "), 4, "distance")]

    @staticmethod
    def _numbers(result):
        return {
            (m.chain, m.old_resseq, m.old_icode): (m.new_resseq, m.new_icode)
            for m in result.residues
            if m.domain is not None
        }

    @staticmethod
    def _keep(tmp_path, keep):
        with gzip.open(MATUZUMAB, "rt") as fh:
            lines = [ln for ln in fh if keep(ln)]
        path = tmp_path / "3c08.pdb"
        path.write_text("".join(lines))
        return path

    def test_unlisted_break_is_counted_from_the_residue_numbers(self, tmp_path):
        """3C08 with only its ATOM records. Numbered from the observed residues
        alone, His H32 took IMGT 27, leaving the gap between it and Trp H33,
        to which it is bonded; the jumps H 25-32 and L 25-28 count the
        missing residues."""
        path = self._keep(tmp_path, lambda ln: ln.startswith(("ATOM", "TER", "END")))
        with pytest.warns(GracerWarning, match="2 chain breaks") as caught:
            result = renumber(path)
        # Both counts come from the numbers, so no strained-bond hint.
        assert not any("energy-minimised" in str(w.message) for w in caught)
        assert [
            (b.chain, b.before, b.after, b.missing, b.missing_from) for b in result.chain_breaks
        ] == [
            ("L", (25, " "), (28, " "), 2, "numbering"),
            ("H", (25, " "), (32, " "), 6, "numbering"),
        ]
        assert _at(result.structure[0]["H"], 37) == "HIS"
        assert self._numbers(result) == self._numbers(renumber(MATUZUMAB))

    def test_mmcif_sequence_places_unlisted_missing_residues(self):
        """With 5IES's missing residues unlisted, _pdbx_poly_seq_scheme's
        sequence still places the eight in CDR-L1 (27A-27H)."""
        structure = _read(LISTED_GAP)
        structure.header["missing_residues"] = []
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            result = renumber(structure)
        assert result.chain_breaks == []
        assert self._numbers(result) == self._numbers(renumber(LISTED_GAP))

    def test_seqres_places_unlisted_missing_residues(self, tmp_path):
        path = self._keep(tmp_path, lambda ln: not ln.startswith("REMARK 465"))
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            result = renumber(path)
        assert result.chain_breaks == []
        assert self._numbers(result) == self._numbers(renumber(MATUZUMAB))
        assert result.chains["H"].sequence == renumber(MATUZUMAB).chains["H"].sequence

    def test_seqres_of_another_chain_is_ignored(self, tmp_path):
        def swap(ln):
            return ln[:11] + {"H": "L", "L": "H"}.get(ln[11], ln[11]) + ln[12:]

        path = self._keep(tmp_path, lambda ln: not ln.startswith("REMARK 465"))
        path.write_text("".join(swap(ln) if ln.startswith("SEQRES") else ln for ln in path.open()))
        with pytest.warns(GracerWarning) as caught:
            result = renumber(path)
        notices = [str(w.message) for w in caught]
        assert sorted(n[:7] for n in notices if "so it was not used" in n) == ["chain H", "chain L"]
        assert any("2 chain breaks" in n for n in notices)
        assert {b.chain for b in result.chain_breaks} == {"H", "L"}
        assert _at(result.structure[0]["H"], 37) == "HIS"

    def test_imgt_numbered_file_places_its_missing_residues_from_seqres(self, tmp_path):
        """An IMGT-numbered file's numbers do not increase along the chain
        (CDR3 runs 111A, 112A, 112), so REMARK 465 cannot place its missing
        residues; SEQRES can, and renumbering it changes nothing."""
        path = tmp_path / "imgt.pdb"
        with pytest.warns(GracerWarning):  # REMARK 500/800 are dropped
            renumber(MATUZUMAB).save(path)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            result = renumber(path)
        assert result.chain_breaks == []
        assert all(k[1:] == v for k, v in self._numbers(result).items())

    def test_gap_without_a_full_backbone(self):
        """A model with CA atoms only (coarse-grained) is judged by CA-CA
        distance; one without CA atoms gets no minimum; one without backbone
        atoms has no break to find."""

        def residue(n, **atoms):
            r = Residue((" ", n, " "), "GLY", " ")
            for name, xyz in atoms.items():
                r.add(Atom(name, np.array(xyz, "f"), 0.0, 1.0, " ", name, n, name[0]))
            return r

        ca = residue(1, CA=(0, 0, 0))
        assert _gap(ca, residue(2, CA=(3.8, 0, 0))) is None
        assert _gap(ca, residue(2, CA=(11.0, 0, 0))) == (11.0, 2)
        assert _gap(residue(1, CB=(0, 0, 0)), residue(2, CB=(9.0, 0, 0))) is None
        assert _gap(residue(1, C=(0, 0, 0)), residue(2, N=(3.0, 0, 0))) == (3.0, 0)

    def test_out_of_order_numbering_keeps_the_observed_residues(self):
        # IMGT-numbered files run 112A, 112 in CDR3: residue numbers cannot
        # place a missing residue, so none is added.
        residues = [
            Residue((" ", n, i), "GLY", " ") for n, i in [(111, " "), (112, "A"), (112, " ")]
        ]
        missing = [
            {"model": None, "res_name": "ALA", "chain": "H", "ssseq": 113, "insertion": None}
        ]
        assert _deposited("H", residues, missing) == residues
        ordered = residues[:1] + residues[2:]
        assert [type(x) for x in _deposited("H", ordered, missing)] == [Residue, Residue, _Missing]


class TestWriting:
    @pytest.mark.parametrize("name", ["out.pdb", "out.cif", "out.cif.gz", "out.pdb.gz"])
    def test_round_trip(self, fv_chothia, tmp_path, name):
        path = tmp_path / name
        fv_chothia.save(path)
        reread = _read(path)[0]
        expected = [(r.new_resseq, r.new_icode) for r in fv_chothia.residues if r.chain == "B"]
        assert [r.id[1:] for r in _protein(reread["B"])] == expected
        # Insertion codes survive (Chothia H52A, H82A-C on 4D5).
        assert ("B", 82, "C") in {("B", *r.id[1:]) for r in reread["B"]}

    def test_stream_needs_a_format(self, fv_chothia):
        with pytest.raises(GracerError, match="fmt"):
            fv_chothia.save(io.StringIO())
        buf = io.StringIO()
        fv_chothia.save(buf, fmt="pdb")
        assert buf.getvalue().startswith("CRYST1")
        assert "\nATOM  " in buf.getvalue()

    @pytest.mark.parametrize("source", [FV, VHH])
    @pytest.mark.parametrize("name", ["out.pdb", "out.cif"])
    @pytest.mark.filterwarnings("ignore::gracer.exceptions.GracerWarning")  # 1MEL's REMARK 500
    def test_unit_cell_is_kept(self, source, name, tmp_path):
        result = renumber(source)
        path = tmp_path / name
        result.save(path)
        reread = _read(path)
        assert reread.header["cell"] == result.structure.header["cell"]
        assert reread.header["cell"]["space_group"] in ("P 1 21 1", "P 21 21 21")
        if name.endswith(".cif"):
            assert MMCIF2Dict(str(path))["_cell.length_a"]

    def test_pdb_refuses_long_chain_ids(self, fv_chothia, tmp_path):
        structure = fv_chothia.structure.copy()
        structure[0]["A"].id = "AA"
        result = type(fv_chothia)(structure, "chothia", {}, [], [])
        with pytest.raises(GracerError, match="mmCIF"):
            result.save(tmp_path / "x.pdb")
        result.save(tmp_path / "x.cif")

    def test_mapping_tsv(self, fv_chothia, tmp_path):
        path = tmp_path / "map.tsv"
        fv_chothia.save_mapping(path)
        lines = path.read_text().splitlines()
        assert lines[0] == "chain\tresname\told_number\tnew_number\tdomain\tlocus"
        assert len(lines) == len(fv_chothia.residues) + 1
        assert "B\tTRP\t" in path.read_text()
        assert any(line.split("\t")[3] == "82C" for line in lines[1:])


@pytest.fixture(scope="module")
def igg():
    """1HZH renumbered and written as PDB: (result, input text, output text,
    the output's first model)."""
    result = renumber(IGG)
    buf = io.StringIO()
    with pytest.warns(GracerWarning, match=r"REMARK 500 \(122 lines\)"):
        result.save(buf, fmt="pdb")
    text = buf.getvalue()
    source = gzip.open(IGG, "rt").read()
    model = PDBParser(QUIET=True).get_structure("x", io.StringIO(text))[0]
    return result, source, text, model


class TestPdbRecords:
    """A PDB written as PDB keeps the records PDBIO drops, with the residues
    they name renumbered. Checked against the written file's geometry, so a
    record pointing at the wrong residue fails."""

    @staticmethod
    def _lines(text, record):
        return [ln.ljust(80) for ln in text.splitlines() if ln[:6].rstrip() == record]

    @staticmethod
    def _residue(model, chain, number, icode):
        return next(r for r in model[chain] if r.id[1] == int(number) and r.id[2] == (icode or " "))

    def test_ssbonds_join_bonded_cysteines(self, igg):
        result, source, text, model = igg
        lines = self._lines(text, "SSBOND")
        assert len(lines) == len(self._lines(source, "SSBOND")) == 15
        for ln in lines:
            a = self._residue(model, ln[15], ln[17:21], ln[21])
            b = self._residue(model, ln[29], ln[31:35], ln[35])
            assert a.get_resname() == b.get_resname() == "CYS"
            assert a["SG"] - b["SG"] == pytest.approx(float(ln[73:78]), abs=0.01)
        # The heavy chains are renumbered, so the records changed.
        assert lines != self._lines(source, "SSBOND")

    def test_links_match_their_distance(self, igg):
        _, source, text, model = igg
        lines = self._lines(text, "LINK")
        assert len(lines) == len(self._lines(source, "LINK")) == 16
        for ln in lines:
            a = self._residue(model, ln[21], ln[22:26], ln[26])[ln[12:16].strip()]
            b = self._residue(model, ln[51], ln[52:56], ln[56])[ln[42:46].strip()]
            assert a - b == pytest.approx(float(ln[73:78]), abs=0.01)

    def test_conect_joins_bonded_atoms(self, igg):
        _, source, text, model = igg
        atoms = {a.serial_number: a for a in model.get_atoms()}
        lines = self._lines(text, "CONECT")
        assert lines == self._lines(source, "CONECT")
        for ln in lines:
            for col in range(11, 31, 5):
                if ln[col : col + 5].strip():
                    assert atoms[int(ln[6:11])] - atoms[int(ln[col : col + 5])] < 2.1

    @pytest.mark.parametrize(
        "record, fields",
        [
            ("HELIX", [(15, 19, 21), (27, 31, 33)]),
            ("SHEET", [(17, 21, 22), (28, 32, 33)]),
            ("CISPEP", [(11, 15, 17), (25, 29, 31)]),
            ("HET", [(7, 12, 13)]),
        ],
    )
    def test_named_residues_carry_the_named_residue(self, igg, record, fields):
        _, source, text, model = igg
        lines = self._lines(text, record)
        assert lines and len(lines) == len(self._lines(source, record))
        for ln in lines:
            for name, chain, lo in fields:
                residue = self._residue(model, ln[chain], ln[lo : lo + 4], ln[lo + 4])
                assert residue.get_resname() == ln[name : name + 3].strip()

    def test_missing_residues_sit_in_their_gap(self, igg):
        """K 130-136 have no density (the file skips from 127 to 137); their
        new numbers fill the gap between the renumbered K 127 and K 137."""
        result, _, text, _ = igg
        listed = [
            int(ln[21:26])
            for ln in self._lines(text, "REMARK")
            if ln.startswith("REMARK 465") and ln[19] == "K" and ln[21:26].strip().isdigit()
        ]
        new = {(m.old_resseq, m.old_icode): m.new_resseq for m in result.residues if m.chain == "K"}
        assert new[(127, " ")] != 127  # the tail moved, so the gap did too
        gap = list(range(new[(127, " ")] + 1, new[(137, " ")]))
        assert len(gap) == 7 and [n for n in listed if n in gap] == gap

    def test_other_records_are_unchanged(self, igg):
        _, source, text, _ = igg
        for record in ("HEADER", "TITLE", "COMPND", "SOURCE", "SEQRES", "JRNL", "CRYST1"):
            assert self._lines(text, record) == self._lines(source, record)
        remark350 = [ln for ln in source.splitlines() if ln.startswith("REMARK 350")]
        assert remark350 and all(ln + "\n" in text for ln in remark350)
        assert "REMARK 500" not in text and "MASTER" not in text
        assert text.endswith("END\n")

    def test_atom_serials_are_kept_and_unique(self, igg):
        _, source, text, _ = igg
        serials = [ln[6:11] for ln in text.splitlines() if ln.startswith(("ATOM", "HETATM"))]
        assert sorted(serials) == sorted(
            ln[6:11] for ln in source.splitlines() if ln.startswith(("ATOM", "HETATM"))
        )
        ters = {ln[6:11] for ln in text.splitlines() if ln.startswith("TER")}
        assert not ters & set(serials)

    def test_mmcif_output_of_a_pdb_does_not_carry_them(self, igg):
        result, _, _, _ = igg
        buf = io.StringIO()
        result.save(buf, fmt="cif")
        assert "SSBOND" not in buf.getvalue() and "_struct_conn" not in buf.getvalue()

    def test_a_residue_without_a_new_number_drops_its_record(self):
        renamed = {("H", 22, " "): (23, " ")}
        records = [
            "SSBOND   1 CYS H   22    CYS H   92                          1555   1555  2.04\n",
            "SSBOND   2 CYS H   22    CYS L   92                          1555   1555  2.04\n",
        ]
        head, _, dropped = _carry_records(records, renamed)
        # H 92 is in a renumbered chain but has no new number; L is untouched.
        assert dropped == {"SSBOND": 1}
        assert head == [
            "SSBOND   2 CYS H   23    CYS L   92                          1555   1555  2.04\n"
        ]

    def test_remark3_keeps_statistics_drops_residue_ranges(self):
        renamed = {("H", 1, " "): (1, " ")}
        records = [
            "REMARK   3   R VALUE            (WORKING SET) : 0.230\n",
            "REMARK   3    RESIDUE RANGE :   H     1        H   107\n",
            "REMARK   3    SELECTION: CHAIN H AND RESID 1:107\n",
        ]
        head, _, dropped = _carry_records(records, renamed)
        assert head == records[:1]
        assert dropped == {"REMARK 3": 2}

    def test_nothing_renumbered_keeps_every_record(self):
        records = ["REMARK 500 GEOMETRY\n", "SSBOND   1 CYS H   22    CYS H   92\n"]
        head, _, dropped = _carry_records(records, {})
        assert head == records and not dropped


class TestForcefieldNames:
    """Modelling and MD tools write protonation and bonding states as residue
    names (AMBER HIE, CYX; CHARMM HSE). Biopython dropped most from the chain,
    which shifted every number after them, and read HSE as serine."""

    @staticmethod
    def _rename(tmp_path, mapping):
        text = gzip.open(IGG, "rt").read()
        lines = [
            ln[:17] + mapping[ln[17:20]] + ln[20:]
            if ln.startswith(("ATOM", "HETATM", "TER")) and ln[17:20] in mapping
            else ln
            for ln in text.splitlines(keepends=True)
        ]
        path = tmp_path / "renamed.pdb"
        path.write_text("".join(lines))
        return renumber(path)

    @staticmethod
    def _numbers(result):
        return {
            (m.chain, m.old_resseq, m.old_icode): (m.new_resseq, m.new_icode)
            for m in result.residues
        }

    @pytest.mark.filterwarnings("ignore::gracer.exceptions.GracerWarning")
    @pytest.mark.parametrize(
        "mapping",
        [
            {"HIS": "HIE", "CYS": "CYX", "ASP": "ASH", "LYS": "LYN"},  # AMBER
            {"HIS": "HSE", "GLU": "GLH"},  # names the PDB gives other residues
            {"HIS": "HZZ"},  # a name no table knows: X, but in place
        ],
        ids=["amber", "pdb-collisions", "unknown"],
    )
    def test_numbers_as_the_standard_names(self, igg, tmp_path, mapping):
        reference = igg[0]
        result = self._rename(tmp_path, mapping)
        assert self._numbers(result) == self._numbers(reference)
        for chain, ref in reference.chains.items():
            expected, got = ref.sequence, result.chains[chain].sequence
            if "HZZ" in mapping.values():
                # Observed HIS read as X; a missing one (REMARK 465) stays H.
                assert len(got) == len(expected), chain
                assert all(g == e or (e, g) == ("H", "X") for g, e in zip(got, expected)), chain
                assert "X" in got
            else:
                assert got == expected, chain

    def test_letters(self):
        assert [_one_letter(n) for n in ("HIE", "HSE", "HISD", "CYX", "GLH", "ASH")] == list(
            "HHHCED"
        )
        assert _one_letter("MSE") == "M"  # Biopython's table still applies
        assert _one_letter("XYZ") == "X"

    def test_ligands_stay_out_of_the_chain(self, igg):
        """The backbone test does not pull in HETATM ligands (1HZH's glycans)."""
        result = igg[0]
        assert {"A", "B"}.isdisjoint(result.chains)


class TestDepositedOddities:
    """What deposited files hold that a chain's ATOM records alone do not:
    modified residues as HETATM, NMR ensembles, residues with two names."""

    def test_pyroglutamate_numbers_as_the_first_residue(self):
        # A PCA left out of the sequence, but counted when ids are written
        # back, shifts the whole chain by one.
        result = renumber(PYROGLU)
        model = result.structure[0]
        for cid, locus, j_motif in (("L", "IGL", "PHE"), ("H", "IGH", "TRP")):
            chain = model[cid]
            assert result.chains[cid].sequence[0] == "Q"
            assert chain[("H_PCA", 1, " ")].get_resname() == "PCA"
            assert (_at(chain, 23), _at(chain, 104), _at(chain, 118)) == ("CYS", "CYS", j_motif)
            first = next(m for m in result.residues if m.chain == cid)
            assert (first.resname, first.new_resseq, first.domain, first.locus) == (
                "PCA",
                1,
                0,
                locus,
            )
        buf = io.StringIO()
        result.save(buf, fmt="pdb")
        assert any(
            ln.startswith("HETATM")
            and ln[17:20] == "PCA"
            and ln[21] == "H"
            and ln[22:27] == "   1 "
            for ln in buf.getvalue().splitlines()
        )

    def test_nmr_ensemble_keeps_the_first_model(self):
        original = _read(NMR)
        assert len(original) == 10
        result = renumber(original)
        assert len(original) == 10  # the input Structure is copied, not modified
        assert len(result.structure) == 1
        chain = result.structure[0]["A"]
        assert (_at(chain, 23), _at(chain, 104), _at(chain, 118)) == ("CYS", "CYS", "TRP")
        first = [r.id for r in original.child_list[0]["A"]]
        assert [(m.old_resseq, m.old_icode) for m in result.residues] == [x[1:] for x in first]
        buf = io.StringIO()
        result.save(buf, fmt="pdb")
        text = buf.getvalue()
        assert "MODEL" not in text
        atoms = sum(ln.startswith(("ATOM", "HETATM")) for ln in text.splitlines())
        assert atoms == len(list(original.child_list[0].get_atoms()))

    @staticmethod
    def _microheterogeneous(tmp_path, number=52, alt="ASP"):
        """1MEL with chain A residue ``number`` deposited as two residues at
        one position (altloc A as itself, B as ``alt``), as crystallography
        writes microheterogeneity; Biopython reads a DisorderedResidue."""
        out, extra, serial = [], [], 90000
        for ln in gzip.open(VHH, "rt").read().splitlines(keepends=True):
            ours = ln.startswith("ATOM") and ln[21] == "A" and int(ln[22:26]) == number
            if extra and not ours:
                out.extend(extra)
                extra = []
            if ours:
                out.append(ln[:16] + "A" + ln[17:54] + "  0.60" + ln[60:])
                if ln[12:16].strip() in ("N", "CA", "C", "O", "CB"):
                    extra.append(f"{ln[:6]}{serial:5d}{ln[11:16]}B{alt}{ln[20:54]}  0.40{ln[60:]}")
                    serial += 1
                continue
            out.append(ln)
        path = tmp_path / "microheterogeneous.pdb"
        path.write_text("".join(out))
        return path

    @pytest.mark.filterwarnings("ignore::gracer.exceptions.GracerWarning")
    def test_microheterogeneous_residue_moves_with_both_names(self, tmp_path):
        path = self._microheterogeneous(tmp_path)
        assert _read(path)[0]["A"][52].disordered_get_id_list() == ["ASN", "ASP"]
        result = renumber(path)

        def numbers(r):
            return {(m.chain, m.old_resseq, m.old_icode): m.new_resseq for m in r.residues}

        assert numbers(result) == numbers(renumber(VHH))
        new = numbers(result)[("A", 52, " ")]
        residue = result.structure[0]["A"][new]
        assert [residue.child_dict[n].id for n in ("ASN", "ASP")] == [(" ", new, " ")] * 2
        out = tmp_path / "out.pdb"
        result.save(out)
        written = {
            (ln[16], ln[17:20])
            for ln in out.read_text().splitlines()
            if ln.startswith("ATOM") and ln[21] == "A" and int(ln[22:26]) == new
        }
        assert written == {("A", "ASN"), ("B", "ASP")}
        assert PDBParser(QUIET=True).get_structure("x", out)[0]["A"][new].is_disordered() == 2


class TestErrors:
    @staticmethod
    def _domain(numbering):
        return DomainResult(
            numbering=numbering,
            start=0,
            end=len(numbering) - 1,
            chain_type="H",
            species="Homo sapiens",
            scheme="imgt",
            evalue=0.0,
            bitscore=100.0,
            top_score=100.0,
        )

    def test_two_letter_insertion_code_is_refused(self):
        residues = [Residue((" ", i + 1, " "), "GLY", " ") for i in range(2)]
        domain = self._domain([((110, " "), "G"), ((111, "AA"), "G")])
        result = SequenceResult("GG", [domain], 100.0, [])
        with pytest.raises(SchemeError, match=r"chain H residue 2 \(GLY\) numbers as 111AA"):
            _check_numberable(["H"], [result], {"H": residues}, "imgt")

    def test_domain_the_scheme_dropped_is_refused(self):
        # Partial renumbering would look complete; nothing is renumbered instead.
        result = SequenceResult("G" * 120, [], 100.0, [], unnumbered_domains=1)
        with pytest.raises(SchemeError, match="could not number.*the imgt scheme covers 65"):
            _check_numberable(["H"], [result], {"H": []}, "kabat")

    @pytest.mark.offline
    @pytest.mark.parametrize("scheme", sorted(SCHEMES))
    def test_dropped_domain_names_the_one_letter_limit(self, scheme):
        """Every scheme has a limit (chothia_legacy used to say 'None'), and
        the VNAR note is left out under imgt, which numbers VNARs."""
        limits = {"imgt": 65, "aho": 58, "chothia": 36, "chothia_legacy": 36}
        result = SequenceResult("G" * 120, [], 100.0, [], unnumbered_domains=1)
        with pytest.raises(SchemeError, match=f"up to {limits.get(scheme, 36)} residues") as err:
            _check_numberable(["H"], [result], {"H": []}, scheme)
        assert ("VNAR" in str(err.value)) == (scheme != "imgt")

    def test_igblast_backend_is_refused(self):
        with pytest.raises(GracerError, match="numbering backend"):
            renumber(FV, backend="igblastp")

    def test_unknown_extension(self, tmp_path):
        path = tmp_path / "x.txt"
        path.write_text("")
        with pytest.raises(GracerError, match="format"):
            renumber(path)

    @pytest.mark.offline
    def test_incomplete_mmcif_is_an_error_message(self, tmp_path):
        """Biopython raises a bare KeyError for an mmCIF without atoms."""
        path = tmp_path / "x.cif"
        path.write_text("data_x\n_cell.length_a 1\n")
        with pytest.raises(GracerError, match="not a readable cif file"):
            renumber(path)
        result = runner.invoke(app, ["renumber", str(path)])
        assert result.exit_code == 1
        assert "not a readable cif file" in result.output

    @pytest.mark.offline
    def test_corrupt_gzip_is_an_error_message(self, tmp_path):
        """A corrupt deflate stream raises zlib.error, which is not an
        OSError, unlike a bad gzip header or a truncated file."""
        data = bytearray(FV.read_bytes())
        for i in range(20, 60):
            data[i] ^= 0xFF
        path = tmp_path / "x.cif.gz"
        path.write_bytes(bytes(data))
        with pytest.raises(GracerError, match="not a readable cif file"):
            renumber(path)
        result = runner.invoke(app, ["renumber", str(path)])
        assert result.exit_code == 1
        assert isinstance(result.exception, SystemExit)
        assert "not a readable cif file" in result.output


class TestCli:
    def test_writes_structure_and_map(self, tmp_path):
        out, mapping = tmp_path / "out.pdb", tmp_path / "map.tsv"
        result = runner.invoke(
            app, ["renumber", str(FV), "-s", "chothia", "-o", str(out), "-m", str(mapping)]
        )
        assert result.exit_code == 0, result.output
        heavy = PDBParser(QUIET=True).get_structure("x", out)[0]["B"]
        assert _at(heavy, 92) == "CYS"
        assert mapping.read_text().startswith("chain\t")

    def test_stdout_keeps_the_input_format(self):
        result = runner.invoke(app, ["renumber", str(SCFV)])
        assert result.exit_code == 0, result.output
        assert result.stdout.startswith("data_")
        parsed = MMCIFParser(QUIET=True).get_structure("x", io.StringIO(result.stdout))
        assert _at(parsed[0]["A"], DOMAIN_OFFSET + 104) == "CYS"

    def test_warns_on_missing_density(self, tmp_path):
        result = runner.invoke(app, ["renumber", str(GAPPED), "-o", str(tmp_path / "o.cif")])
        assert result.exit_code == 0, result.output
        assert "1 chain break inside a domain" in result.stderr

    def test_bad_output_extension(self, tmp_path):
        result = runner.invoke(app, ["renumber", str(FV), "-o", str(tmp_path / "o.txt")])
        assert result.exit_code == 1
        assert "format" in result.output

    @pytest.mark.offline
    def test_internal_error_keeps_its_traceback(self, monkeypatch):
        def broken(*args, **kwargs):
            raise AttributeError("'NoneType' object has no attribute 'id'")

        monkeypatch.setattr("gracer.structure.renumber", broken)
        result = runner.invoke(app, ["renumber", str(FV)])
        assert result.exit_code == 1
        assert isinstance(result.exception, AttributeError)


@pytest.mark.parametrize("suffix", [".cif", ".cif.gz"])
def test_structure_text_is_read_as_utf8_whatever_the_locale(tmp_path, suffix):
    """Read with the locale's codec, a UTF-8 'Á' became mojibake under an
    ISO-8859-1 locale (and raised UnicodeDecodeError on cp1250)."""
    path = tmp_path / f"x{suffix}"
    data = "data_x\n_struct.title 'Ángstrom'\n".encode()
    path.write_bytes(gzip.compress(data) if suffix.endswith(".gz") else data)
    code = (
        "import sys; from gracer.structure.files import _open\n"
        "with _open(sys.argv[1], 'rt') as fh: print(fh.read().encode('unicode_escape').decode())"
    )
    env = dict(os.environ, LC_ALL="en_US.ISO8859-1", PYTHONUTF8="0")
    out = subprocess.run(
        [sys.executable, "-c", code, str(path)], env=env, capture_output=True, text=True, check=True
    ).stdout
    assert "\\xc1ngstrom" in out
