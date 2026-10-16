"""D- and C-gene calling.

The test database is built from IMGT/GENE-DB, which carries V/J/D only, so C
references are injected into the loaded germline tables here, through the same
``_c_length_groups`` builder the loader uses. Everything runs at ``ncpu=1``:
spawned pool workers load their own tables and would not see the injection.
"""

import pytest
from _data import VH

import gracer.runner.notices as notices
from gracer import number
from gracer.annotation import germline

# Human IGHG1 and IGHM CH1 domains (UniProt P01857 / P01871).
IGHG1_CH1 = (
    "ASTKGPSVFPLAPSSKSTSGGTAALGCLVKDYFPEPVTVSWNSGALTSGVHTFPAVLQSSGLYSLSSVVTVPS"
    "SSLGTQTYICNVNHKPSNTKVDKKV"
)
IGHM_CH1 = (
    "GSASAPTLFPLVSCENSPSDTSSVAVGCLAQDFLPDSITFSWKYKNNSDISSTRGFPSVLRGGKYAATSQVLL"
    "PSEEVLQGTDEHVVCKVQHPNGNKEKNVPLP"
)


@pytest.fixture
def human_c_references(monkeypatch):
    """IGHG1/IGHM CH1 references for Homo sapiens heavy chains."""
    germline._ensure_loaded()
    monkeypatch.setitem(
        germline._dc_germlines_np,
        ("C", "H", "Homo sapiens"),
        germline._c_length_groups({"IGHG1*01": IGHG1_CH1, "IGHM*01": IGHM_CH1}),
    )


@pytest.fixture
def c_warning_armed(monkeypatch):
    """Reset the once-per-process flag so each test sees the first call."""
    monkeypatch.setattr(notices, "_no_c_genes_notified", False)


class TestCGeneCall:
    def test_ch1_tail_is_called(self, human_c_references):
        dom = number([VH + IGHG1_CH1], ncpu=1, assign_c_gene=True)[0].domains[0]
        assert dom.fwr4_aa == "WGQGTTVTVSS", "the V domain must end where the tail starts"
        assert dom.c_call == "IGHG1*01"
        assert dom.c_call_identity == 1.0
        assert dom.c_aa_mismatch == 0
        assert dom.c_call_species == "Homo sapiens"
        assert dom.germlines["c_region_seq"] == IGHG1_CH1

    def test_mutated_tail_reports_mismatches(self, human_c_references):
        tail = "G" + IGHG1_CH1[1:20] + "W" + IGHG1_CH1[21:]
        dom = number([VH + tail], ncpu=1, assign_c_gene=True)[0].domains[0]
        assert dom.c_call == "IGHG1*01"
        assert dom.c_aa_mismatch == 2
        assert dom.c_call_identity == pytest.approx(1 - 2 / len(IGHG1_CH1))

    def test_short_tail_is_not_called(self, human_c_references):
        # Fewer than 20 residues past FWR4 is too little to tell isotypes apart.
        dom = number([VH + IGHG1_CH1[:15]], ncpu=1, assign_c_gene=True)[0].domains[0]
        assert dom.c_call is None

    def test_flag_off_skips_c(self, human_c_references):
        dom = number([VH + IGHG1_CH1], ncpu=1, assign_germline=True)[0].domains[0]
        assert dom.c_call is None


class TestNoCReferencesWarning:
    def test_warns_once_when_the_database_has_no_c_genes(self, capfd, c_warning_armed):
        assert not germline.has_c_references(), "test DB unexpectedly carries C genes"
        number([VH], ncpu=1, assign_c_gene=True)
        err = capfd.readouterr().err
        assert "no C-gene references" in err
        assert "OGRDB" in err and "C-REGION" in err

        number([VH], ncpu=1, assign_c_gene=True)
        assert "no C-gene references" not in capfd.readouterr().err

    def test_names_the_species_filter(self, capfd, c_warning_armed):
        number([VH], ncpu=1, assign_c_gene=True, species=["Homo sapiens"])
        assert "for species ['Homo sapiens']" in capfd.readouterr().err

    def test_stream_and_annotate_warn_too(self, capfd, c_warning_armed, monkeypatch, tmp_path):
        from gracer import annotate, stream

        list(stream([VH], ncpu=1, assign_c_gene=True))
        assert "no C-gene references" in capfd.readouterr().err

        monkeypatch.setattr(notices, "_no_c_genes_notified", False)
        annotate([VH], str(tmp_path / "out.tsv"), ncpu=1, assign_c_gene=True)
        assert "no C-gene references" in capfd.readouterr().err

    def test_silent_without_the_flag(self, capfd, c_warning_armed):
        number([VH], ncpu=1, assign_germline=True, assign_d_gene=True)
        assert "no C-gene references" not in capfd.readouterr().err

    def test_silent_when_references_exist(self, capfd, c_warning_armed, human_c_references):
        number([VH], ncpu=1, assign_c_gene=True)
        assert "no C-gene references" not in capfd.readouterr().err

    def test_references_for_another_species_still_warn(
        self,
        capfd,
        c_warning_armed,
        human_c_references,
    ):
        assert germline.has_c_references(["Homo sapiens"])
        assert not germline.has_c_references(["Mus musculus"])
        notices._maybe_warn_no_c_genes(True, ["Mus musculus"])
        assert "for species ['Mus musculus']" in capfd.readouterr().err


def _forward_translations(allele: str) -> list[str]:
    germline._ensure_loaded()
    human_d = germline.all_germlines["D"]["H"]["Homo sapiens"]
    return [seq for key, seq in human_d.items() if key.startswith(allele + "_f")]


def _vh_with_cdr3_body(body: str) -> str:
    """Pembrolizumab VH with everything between CAR and WGQG replaced."""
    start = VH.index("YYCAR") + len("YYCAR")
    return VH[:start] + body + VH[VH.index("WGQG") :]


class TestDGeneCall:
    """D1/D2 calling: where each D sits, which alleles tie, and when none is called."""

    # Exact forward-frame translations of human IGHD genes.
    D_A = "GYSSGWY"  # IGHD6-19*01, frame 1
    D_B = "YYYDSSGYYY"  # IGHD3-22*01, frame 2
    # Planted CDR3s end in N + IGHJ4's FDY. A D ending in Y right before FDY
    # would lose that Y to IGHJ4, whose CDR3 head is YFDY.
    J = "GFDY"

    def _number(self, body: str):
        return number([_vh_with_cdr3_body(body)], ncpu=1, assign_d_gene=True)[0].domains[0]

    def test_two_planted_d_segments_are_reported_5_prime_first(self):
        dom = self._number("R" + self.D_B + "GG" + self.D_A + self.J)
        assert dom.germlines["d_region_seq"] == self.D_B
        assert dom.germlines["d2_region_seq"] == self.D_A
        assert dom.d_call_identity == dom.d2_call_identity == 1.0
        assert dom.d_aa_mismatch == dom.d2_aa_mismatch == 0
        assert (dom.d_frame, dom.d2_frame) == (2, 1)

        swapped = self._number("R" + self.D_A + "GG" + self.D_B + self.J)
        assert swapped.germlines["d_region_seq"] == self.D_A
        assert swapped.germlines["d2_region_seq"] == self.D_B

    def test_tie_lists_hold_only_alleles_matching_their_own_window(self):
        # Issue 02: d_call used to list IGHD3-22 too, whose match is the D2 window.
        dom = self._number("R" + self.D_B + "GG" + self.D_A + self.J)
        assert dom.d_call == "IGHD3-22*01,IGHD3-22*02"
        assert dom.d2_call == "IGHD6-19*01"
        for call, window in ((dom.d_call, self.D_B), (dom.d2_call, self.D_A)):
            for allele in call.split(","):
                assert any(window in t for t in _forward_translations(allele)), allele

    def test_full_length_d_beats_a_short_fragment(self):
        # Issue 03: D1 used to be TSCYT, a reverse-frame 5-mer inside the IGHD2-2 match.
        dom = self._number("R" + "YYYGSGSYYN" + "GG" + "GYCSSTSCYT" + self.J)
        assert dom.germlines["d_region_seq"] == "YYYGSGSYYN"
        assert dom.d_call.startswith("IGHD3-10*01")
        assert dom.germlines["d2_region_seq"] == "GYCSSTSCYT"
        assert "IGHD2-2*02" in dom.d2_call.split(",")
        assert dom.d_frame > 0 and dom.d2_frame > 0

    def test_single_d_segment_reports_no_d2(self):
        dom = self._number("R" + self.D_B + self.J)
        assert dom.germlines["d_region_seq"] == self.D_B
        assert dom.d2_call is None

    def test_trimmed_d_is_reported_over_the_matching_stretch_only(self):
        # IGHD3-22 frame 2 with three residues trimmed from each end.
        dom = self._number("RGP" + self.D_B[3:-3] + "P" + self.J)
        assert dom.germlines["d_region_seq"] == self.D_B[3:-3]
        assert dom.d_call_identity == 1.0

    def test_inverted_d_is_called_in_its_reverse_frame(self):
        dom = self._number("R" + "SSSYHHYNI" + self.J)  # IGHD2-15*01, reverse-complement frame 3
        assert dom.d_call == "IGHD2-15*01"
        assert dom.d_frame == -3
        assert dom.germlines["d_region_seq"] == "SSSYHHYNI"

    def test_inverted_d_needs_two_residues_more_than_forward(self):
        # Four exact residues call a forward D (score 4); an inverted one needs
        # six, since _D_INVERTED_PENALTY costs it 2 (5 - 2 is under the bar).
        assert self._number("RGP" + "SYHHY" + "P" + self.J).d_call is None
        assert self._number("RGP" + "SYHHYN" + "P" + self.J).d_frame == -3

    def test_j_encoded_residues_are_not_called_d(self):
        # IGHJ6 contributes YYYYYGMDV to the CDR3; IGHD3 frames are Y-rich too.
        dom = number(
            [_vh_with_cdr3_body("RGGS" + "YYYYYGMDV")],
            ncpu=1,
            assign_d_gene=True,
        )[0].domains[0]
        assert dom.j_call.startswith("IGHJ6")
        assert dom.d_call is None

    def test_no_d_without_enough_evidence(self):
        # Pembrolizumab's own CDR3 has no D stretch scoring >= 4.
        dom = number([VH], ncpu=1, assign_d_gene=True)[0].domains[0]
        assert dom.d_call is None and dom.d2_call is None

    def test_trb_uses_its_lower_threshold(self):
        d1, d2 = germline._score_d_genes(
            "ASSLGTGGSYEQY",
            "B",
            "Homo sapiens",
            v_tail="ASS",
            j_head="SYEQY",
        )
        assert d1 is not None and d1.allele == "TRBD1*01" and d1.window == "GTGG"
        assert d2 is None

    def test_light_chains_get_no_d(self):
        from _data import VL

        dom = number([VL], ncpu=1, assign_d_gene=True)[0].domains[0]
        assert dom.d_call is None and dom.d2_call is None


class TestGermlineEnds:
    def test_one_mutation_does_not_end_the_j_stretch(self):
        assert germline._germline_explained("ARGGSYFDY", "YFDY", from_end=True) == 4
        assert germline._germline_explained("ARGGSYFDH", "YFDY", from_end=True) == 4

    def test_n_additions_end_the_v_stretch(self):
        assert germline._germline_explained("ARGGSYFDY", "AR", from_end=False) == 2
        assert germline._germline_explained("PRGGSYFDY", "AR", from_end=False) == 0

    def test_full_j_head_comes_from_the_j_cdr3_section(self):
        germline._ensure_loaded()
        v = germline.GermlineHit("Homo sapiens", "IGHV3-23*01", 1.0, [])
        j = germline.GermlineHit("Homo sapiens", "IGHJ6*02", 1.0, [])
        assert germline._cdr3_germline_ends("H", v, j) == ("AK", "YYYYYGMDV")

    def test_older_databases_fall_back_to_the_truncated_j(self, monkeypatch):
        germline._ensure_loaded()
        monkeypatch.delitem(germline.all_germlines, "J_cdr3")
        v = germline.GermlineHit("Homo sapiens", "IGHV3-23*01", 1.0, [])
        j = germline.GermlineHit("Homo sapiens", "IGHJ6*02", 1.0, [])
        assert germline._cdr3_germline_ends("H", v, j) == ("AK", "MDV")

    def test_j_cdr3_heads_stop_at_fr4(self):
        from gracer.germline_db.alignments.formatting import j_cdr3_heads

        heads = j_cdr3_heads(
            {
                ("Homo_sapiens", "H"): {("Homo_sapiens", "IGHJ6*02"): "YYYYYGMDVWGQGTTVTVSS"},
                ("Homo_sapiens", "K"): {("Homo_sapiens", "IGKJ1*01"): "WTFGQGTKVEIK"},
            }
        )
        assert heads[("Homo_sapiens", "H")][("Homo_sapiens", "IGHJ6*02")] == "YYYYYGMDV"
        assert heads[("Homo_sapiens", "K")][("Homo_sapiens", "IGKJ1*01")] == "WT"

    @pytest.mark.parametrize(
        "chain, allele, j, window, head",
        [
            # FR4 the usual length: placed exactly as the length rule always did.
            ("H", "IGHJ6*02", "YYYYYGMDVWGQGTTVTVSS", "......MDVWGQGTTVTVSS", "YYYYYGMDV"),
            ("K", "IGKJ1*01", "WTFGQGTKVEIK", ".......WTFGQGTKVEIK", "WT"),
            # The short-FR4 chains keep four residues before 118 (IMGT 114–117).
            ("B", "TRBJ1-1*01", "NTEAFFGQGTRLTVV", ".....TEAFFGQGTRLTVV", "NTEAF"),
            # FR4 a residue short: the F of FGSG is IMGT 118 and 128 stays empty
            # (the length rule put L at 118 and shifted every TRG chain's CDR3 end).
            ("G", "TRGJ1*01", "YYKKLFGSGTTLVVT", "......KKLFGSGTTLVVT.", "YYKKL"),
            ("H", "IGHJ5*01", "QFEYWGQGTLVTVS", "......FEYWGQGTLVTVS.", "QFEY"),
            # FR4 a residue long, non-canonical FAEG: the F, not the A after it.
            ("G", "TRGJP1*01", "KIFAEGTKLIVTSP", ".......KIFAEGTKLIVTS", "KI"),
            # No J-PHE/J-TRP (shark J genes): 118 is the residue before G-x-G, so
            # Orectolobus KGAG lines up with its IGHJ2's WGAG (the length rule put
            # E at 118), and Ginglymostoma's C118 is unchanged.
            ("H", "IGHJ5*01", "YEKGAGTVLTVK", ".......YEKGAGTVLTVK.", "YE"),
            ("H", "IGHJ41*01", "ACGDGTAVTVNP", "........ACGDGTAVTVNP", "A"),
            # No motif at all (Orectolobus IGHJ4): the length rule.
            ("H", "IGHJ4*01", "ERPGTALTVK", "..........ERPGTALTVK", ""),
        ],
    )
    def test_j_window_anchors_on_the_imgt_118_motif(self, chain, allele, j, window, head):
        from gracer.germline_db.alignments.formatting import format_j_genes, j_cdr3_heads

        key = ("Homo_sapiens", allele)
        aligned = {("Homo_sapiens", chain): {key: j}}
        assert format_j_genes(aligned)[("Homo_sapiens", chain)][key] == window
        assert j_cdr3_heads(aligned)[("Homo_sapiens", chain)][key] == head
