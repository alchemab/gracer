"""Re-gapping V germlines that sit outside the IMGT frame (germline_db/alignments/regap.py)."""

from __future__ import annotations

import pytest

from gracer.germline_db.alignments import regap

# Neither the network nor the test database (see conftest.build_database).
pytestmark = pytest.mark.offline

# IGHV1-2*02 as IMGT gaps it (columns 1-108, '.' = gap): FR1 gap at 10, CDR1
# gaps at 31-34, CDR2 gaps at 60-61, FR3 gap at 73.
_IGHV1_2 = "QVQLVQSGA.EVKKPGASVKVSCKASGYTF....TGYYMHWVRQAPGQGLEWMGWINPN..SGGTNYAQKFQ.GRVTMTRDTSISTAYMELSRLRSDDTAVYYCAR.."
assert len(_IGHV1_2) == 108


def _insertion_columns(seq: str, after: tuple[int, ...]) -> str:
    """Add an all-gap column after each IMGT position in *after*, as IMGT's
    files do for a species where some other allele has an insertion there."""
    out = []
    for i, c in enumerate(seq, start=1):
        out.append(c)
        if i in after:
            out.append(".")
    return "".join(out)


class TestInFrame:
    def test_imgt_gapped_heavy_is_in_frame(self):
        assert regap._in_frame(_IGHV1_2, "H")

    def test_insertion_columns_move_the_cysteines(self):
        # Macaque IGHV in GENE-DB: extra columns at 16 and 28.
        assert not regap._in_frame(_insertion_columns(_IGHV1_2, (15, 27)), "H")

    def test_framework_gap_outside_imgt_positions(self):
        # OGRDB macaque lambda: the FWR1 deletion at 20 instead of 10.
        moved = _IGHV1_2[:9] + "V" + _IGHV1_2[10:19] + "." + _IGHV1_2[20:]
        assert not regap._in_frame(moved, "L")

    def test_leading_gaps_of_a_5prime_partial_allele_are_ignored(self):
        assert regap._in_frame("..." + _IGHV1_2[3:], "H")

    def test_tcr_is_judged_by_the_cysteines_only(self):
        moved = _IGHV1_2[:9] + "V" + _IGHV1_2[10:19] + "." + _IGHV1_2[20:]
        assert regap._in_frame(moved, "A")


class TestNeedsRegap:
    def test_majority_out_of_frame(self):
        genes = {("Sp", f"a{i}"): _insertion_columns(_IGHV1_2, (15, 27)) for i in range(3)}
        genes[("Sp", "ok")] = _IGHV1_2
        assert regap.needs_regap("Macaca_mulatta", "H", genes)

    def test_minority_out_of_frame_keeps_imgt_gapping(self):
        genes = {("Sp", f"a{i}"): _IGHV1_2 for i in range(3)}
        genes[("Sp", "odd")] = _insertion_columns(_IGHV1_2, (15, 27))
        assert not regap.needs_regap("Homo_sapiens", "H", genes)

    def test_vnar_is_left_alone(self):
        genes = {("Sp", "a"): _insertion_columns(_IGHV1_2, (15, 27))}
        assert not regap.needs_regap("Ginglymostoma_cirratum", "H", genes)


class TestDropInsertionColumns:
    def test_rare_framework_columns_are_dropped(self):
        # Mouse TRAV in GENE-DB: columns at 9 and 86 that one or two alleles fill.
        genes = {("Sp", f"a{i}"): _insertion_columns(_IGHV1_2, (8, 84)) for i in range(20)}
        for column, residue in ((8, "P"), (85, "R")):
            filled = list(_insertion_columns(_IGHV1_2, (8, 84)))
            filled[column] = residue
            genes[("Sp", f"ins{column}")] = "".join(filled)
        out, positions = regap._drop_insertion_columns(genes, "H")
        assert positions == [9, 86]
        # The alleles that filled a column lose that residue.
        assert set(out.values()) == {_IGHV1_2}

    def test_cdr_columns_are_not_insertion_columns(self):
        # A rarely filled CDR1 column is IMGT's own, and dropping only it
        # would not restore the frame.
        genes = {("Sp", f"a{i}"): _insertion_columns(_IGHV1_2, (35,)) for i in range(20)}
        filled = list(genes[("Sp", "a0")])
        filled[35] = "S"
        genes[("Sp", "a0")] = "".join(filled)
        assert regap._drop_insertion_columns(genes, "H") is None

    def test_sets_left_out_of_frame_go_to_the_seed(self):
        # Macaque IGHV: the column at 28 is filled too often to be dropped.
        genes = {("Sp", f"a{i}"): _insertion_columns(_IGHV1_2, (15, 27)) for i in range(20)}
        filled = list(genes[("Sp", "a0")])
        filled[15] = "S"
        genes[("Sp", "a0")] = "".join(filled)
        for i in range(5):
            filled = list(genes[("Sp", f"a{i + 1}")])
            filled[28] = "G"
            genes[("Sp", f"a{i + 1}")] = "".join(filled)
        assert regap._drop_insertion_columns(genes, "H") is None


class TestRegap:
    def test_round_trip_restores_imgt_gapping(self):
        seeds = regap._load_seeds()
        ungapped = _IGHV1_2.replace(".", "")
        assert regap.regap_sequences([ungapped], seeds["H"]) == [_IGHV1_2]

    def test_first_residue_pinned_to_imgt_1(self):
        # Rabbit IGHV1S28*01: the seed's local alignment starts at the Ser on
        # IMGT 3 and left the Gln on IMGT 1 out; IMGT gaps 2.
        seeds = regap._load_seeds()
        gapped = (
            "Q.SLEESRG.GLIKPGGTLTLTCTASGFTI....SSYDMSWVRQAPGKELEWIGYISYG..."
            "GSAYYASWAK.SRSTITRNTNENTVTLKMTSLTAADTATYFCAR.."
        )
        ungapped = gapped.replace(".", "")
        assert regap.regap_sequences([ungapped], seeds["H"], [True]) == [gapped]
        # A V that may be 5'-partial is not pinned.
        assert regap.regap_sequences([ungapped], seeds["H"], [False]) == [".." + gapped[2:]]

    def test_short_ig_fr1_leaves_imgt_10_empty(self):
        # Grass carp IGHV9-105*01 FR1 as IMGT gaps it: nine residues before
        # IMGT 11, so 10 is empty. The seed's emissions alone put the gap at
        # 3 (L on human L4); IMGT's IG FR1 gap is 10.
        seeds = regap._load_seeds()
        gapped = (
            "VVLTQSEQS.VVVSPGGSHKLTCACSGFSV....SGTAMHWVRQAPGKGLEWIIYYYSD..."
            "SYKSSAQSVQ.GRFTASKDSS..NFYLHMNQLKTEDTAVYYCARE."
        )
        ungapped = gapped.replace(".", "")
        assert regap.regap_sequences([ungapped], seeds["H"], [True]) == [gapped]

    def test_overlong_fr1_inserts_one_residue_and_keeps_the_first(self):
        # Salmo salar IGHV15-124*01 has 11 residues before IMGT 11, one more
        # than columns 1-10 hold: one is an insertion (no column), not the
        # leading Gly, and no column is left empty to make room for a gap.
        seeds = regap._load_seeds()
        ungapped = (
            "GQTMESIPSSPLQKKPGETLNLSCRGTGYTFTSYGMNWIRQPTGKPLEWMGWINTNTGAAGYAKTLE"
            "GRIELTKDSSVSMTHLKLSGLKAEDSAVYYCARW"
        )
        (gapped,) = regap.regap_sequences([ungapped], seeds["H"], [True])
        assert gapped is not None
        assert gapped[:12] == "GQTMESIPSSLQ"

    def test_regap_nonconforming_pins_alleles_imgt_starts_at_1(self):
        # IMGT's own gapping fills column 1, so the first residue is IMGT 1;
        # one starting with a gap may be 5'-partial and is left to the seed.
        rabbit = (
            "Q.SLEESRG.GLIKPGGTLTLTCTASGFTI....SSYDMSWVRQAPGKELEWIGYISYG..."
            "GSAYYASWAK.SRSTITRNTNENTVTLKMTSLTAADTATYFCAR.."
        )
        shifted = _insertion_columns(rabbit, (15, 27))
        all_v = {
            ("Oryctolagus_cuniculus", "H"): {
                ("Oryctolagus_cuniculus", "a"): shifted,
                ("Oryctolagus_cuniculus", "b"): "." + shifted[1:],
            }
        }
        out, _, _ = regap.regap_nonconforming(all_v)
        genes = out[("Oryctolagus_cuniculus", "H")]
        assert genes[("Oryctolagus_cuniculus", "a")] == rabbit
        assert genes[("Oryctolagus_cuniculus", "b")] == ".." + rabbit[2:]

    def test_regap_nonconforming_reports_and_marks_the_set(self):
        shifted = _insertion_columns(_IGHV1_2, (15, 27))
        all_v = {
            ("Macaca_mulatta", "H"): {("Macaca_mulatta", "IGHV1-2*02"): shifted},
            ("Homo_sapiens", "H"): {("Homo_sapiens", "IGHV1-2*02"): _IGHV1_2},
        }
        out, regapped, report = regap.regap_nonconforming(all_v)
        assert regapped == {("Macaca_mulatta", "H")}
        assert out[("Macaca_mulatta", "H")][("Macaca_mulatta", "IGHV1-2*02")] == _IGHV1_2
        assert out[("Homo_sapiens", "H")] is all_v[("Homo_sapiens", "H")]
        assert report == ["Macaca_mulatta H: re-gapped 1 of 1 V alleles"]

    def test_trav_dv_in_trd_takes_tra_gapping_and_leaves_trd_genes_alone(self):
        # Mouse TRD in GENE-DB: most of its V genes are TRAVx/DVy, carrying
        # TRA's insertion columns. Judged with them, the whole set was
        # re-gapped, moving the gaps of TRD genes IMGT had in frame.
        sp = "Mus_musculus"
        shifted = _insertion_columns(_IGHV1_2, (8, 84))
        tra = {(sp, f"TRAV{i}*01"): shifted for i in range(20)}
        for column, residue in ((8, "P"), (85, "R")):
            filled = list(shifted)
            filled[column] = residue
            tra[(sp, f"TRAV-ins{column}*01")] = "".join(filled)
        shared = {(sp, f"TRAV{i}/DV{i}*01"): shifted for i in range(3)}
        tra.update(shared)
        trd_own = {(sp, "TRDV1*01"): _IGHV1_2}
        all_v = {(sp, "D"): {**shared, **trd_own}, (sp, "A"): tra}
        out, regapped, report = regap.regap_nonconforming(all_v)
        assert regapped == {(sp, "A"), (sp, "D")}
        for key in shared:
            assert out[(sp, "D")][key] == out[(sp, "A")][key] == _IGHV1_2
        assert out[(sp, "D")][(sp, "TRDV1*01")] == _IGHV1_2
        assert list(out[(sp, "D")]) == list(all_v[(sp, "D")])
        assert report == [
            f"{sp} A: dropped insertion columns at 9, 86",
            f"{sp} D: 3 TRAVx/DVy V alleles take TRA's repaired gapping",
        ]

    def test_a_trd_allele_named_like_a_tra_one_but_different_is_its_own(self):
        sp = "Mus_musculus"
        shifted = _insertion_columns(_IGHV1_2, (8, 84))
        all_v = {
            (sp, "A"): {(sp, f"TRAV{i}/DV{i}*01"): shifted for i in range(3)},
            (sp, "D"): {(sp, "TRAV0/DV0*01"): _IGHV1_2},
        }
        out, regapped, _ = regap.regap_nonconforming(all_v)
        assert out[(sp, "D")] is all_v[(sp, "D")]
        assert (sp, "D") not in regapped

    @staticmethod
    def _mouse_tra(sp: str) -> tuple[dict[tuple[str, str], str], dict[tuple[str, str], str]]:
        """A TRA set with insertion columns at 9 and 86, and the TRAVx/DVy
        genes it shares with TRD."""
        shifted = _insertion_columns(_IGHV1_2, (8, 84))
        tra = {(sp, f"TRAV{i}*01"): shifted for i in range(20)}
        for column, residue in ((8, "P"), (85, "R")):
            filled = list(shifted)
            filled[column] = residue
            tra[(sp, f"TRAV-ins{column}*01")] = "".join(filled)
        shared = {(sp, f"TRAV{i}/DV{i}*01"): shifted for i in range(3)}
        tra.update(shared)
        return tra, shared

    def test_trd_without_tra_takes_tra_gapping_from_the_context(self):
        # A TRD-only build has no TRA set: the shared genes alone have no
        # residue in column 9, so they were re-gapped with TRD's own genes,
        # which moved those.
        sp = "Mus_musculus"
        tra, shared = self._mouse_tra(sp)
        all_v = {(sp, "D"): {**shared, (sp, "TRDV1*01"): _IGHV1_2}}
        out, regapped, report = regap.regap_nonconforming(all_v, {(sp, "A"): tra})
        assert set(out) == {(sp, "D")}
        assert regapped == {(sp, "D")}
        assert all(seq == _IGHV1_2 for seq in out[(sp, "D")].values())
        assert report == [f"{sp} D: 3 TRAVx/DVy V alleles take TRA's repaired gapping"]
        # Without the context, as before.
        out, _, _ = regap.regap_nonconforming(all_v)
        assert out[(sp, "D")][(sp, "TRDV1*01")] != _IGHV1_2

    @pytest.mark.parametrize("with_tra", [True, False])
    def test_trd_genes_gapped_with_tra_columns_lose_them(self, with_tra):
        # IMGT/V-QUEST gaps mouse TRDV with TRA's insertion columns, all
        # empty there, so the fill-share test finds none to drop.
        sp = "Mus_musculus"
        tra, shared = self._mouse_tra(sp)
        own = {(sp, f"TRDV{i}*01"): _insertion_columns(_IGHV1_2, (8, 84)) for i in range(2)}
        all_v = {(sp, "D"): {**shared, **own}}
        if with_tra:
            all_v[(sp, "A")] = tra
        out, _, report = regap.regap_nonconforming(all_v, None if with_tra else {(sp, "A"): tra})
        assert all(seq == _IGHV1_2 for seq in out[(sp, "D")].values())
        assert f"{sp} D: dropped TRA's insertion columns at 9, 86" in report

    def test_trd_genes_filling_a_tra_column_are_not_cut_by_it(self):
        sp = "Mus_musculus"
        tra, _ = self._mouse_tra(sp)
        filled = list(_insertion_columns(_IGHV1_2, (8, 84)))
        filled[8] = "P"
        own = {(sp, f"TRDV{i}*01"): "".join(filled) for i in range(2)}
        out, _, report = regap.regap_nonconforming({(sp, "D"): own}, {(sp, "A"): tra})
        assert not any("TRA's insertion columns" in line for line in report)
        assert all("P" in seq for seq in out[(sp, "D")].values())

    def test_a_chain_without_a_seed_keeps_its_gapping(self, monkeypatch):
        monkeypatch.setattr(regap, "_load_seeds", lambda: {})
        shifted = {("Macaca_mulatta", "IGHV1-2*02"): _insertion_columns(_IGHV1_2, (15, 27))}
        all_v = {("Macaca_mulatta", "H"): shifted}
        out, regapped, report = regap.regap_nonconforming(all_v)
        assert out == all_v
        assert not regapped
        assert report == ["Macaca_mulatta H: out of IMGT frame, no seed HMM for this chain"]

    def test_seed_file_covers_every_chain(self):
        assert set(regap._load_seeds()) == {"H", "K", "L", "A", "B", "G", "D"}
