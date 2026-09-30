"""D- and C-gene calling.

The test database is built from IMGT/GENE-DB, which carries V/J/D only, so C
references are injected into the loaded germline tables here, through the same
``_c_length_groups`` builder the loader uses. Everything runs at ``ncpu=1``:
spawned pool workers load their own tables and would not see the injection.
"""
import pytest

import gracer.runner as runner
from gracer import number
from gracer.annotation import germline

from _data import VH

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
    monkeypatch.setattr(runner, "_no_c_genes_notified", False)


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

        monkeypatch.setattr(runner, "_no_c_genes_notified", False)
        annotate([VH], str(tmp_path / "out.tsv"), ncpu=1, assign_c_gene=True)
        assert "no C-gene references" in capfd.readouterr().err

    def test_silent_without_the_flag(self, capfd, c_warning_armed):
        number([VH], ncpu=1, assign_germline=True, assign_d_gene=True)
        assert "no C-gene references" not in capfd.readouterr().err

    def test_silent_when_references_exist(self, capfd, c_warning_armed, human_c_references):
        number([VH], ncpu=1, assign_c_gene=True)
        assert "no C-gene references" not in capfd.readouterr().err

    def test_references_for_another_species_still_warn(
        self, capfd, c_warning_armed, human_c_references,
    ):
        assert germline.has_c_references(["Homo sapiens"])
        assert not germline.has_c_references(["Mus musculus"])
        runner._maybe_warn_no_c_genes(True, ["Mus musculus"])
        assert "for species ['Mus musculus']" in capfd.readouterr().err


class TestSecondDGene:
    """D-D fusions: a second D segment in the CDR3 flanks is reported as d2."""

    # Exact translations of two human IGHD genes, in frame, joined by a linker.
    D_A = "GYSSGWY"       # IGHD6-19*01, frame 2
    D_B = "YYYDSSGYYY"    # IGHD3-22*01, frame 1

    def _vh_with_cdr3_body(self, body: str) -> str:
        start = VH.index("YYCAR") + len("YYCAR")
        return VH[:start] + body + VH[VH.index("WGQG"):]

    def test_two_planted_d_segments_are_both_reported(self):
        seq = self._vh_with_cdr3_body("R" + self.D_B + "GG" + self.D_A + "FDY")
        dom = number([seq], ncpu=1, assign_d_gene=True)[0].domains[0]
        assert dom.d_call and dom.d2_call
        assert dom.d_call_identity == dom.d2_call_identity == 1.0
        assert {dom.germlines["d_region_seq"], dom.germlines["d2_region_seq"]} == {self.D_A, self.D_B}
        assert dom.d_frame is not None and dom.d2_frame is not None
        assert dom.d_aa_mismatch == dom.d2_aa_mismatch == 0

    def test_single_d_segment_reports_no_d2(self):
        seq = self._vh_with_cdr3_body("R" + self.D_B + "FDY")
        dom = number([seq], ncpu=1, assign_d_gene=True)[0].domains[0]
        assert dom.germlines["d_region_seq"] == self.D_B
        assert dom.d2_call is None

    def test_light_chains_get_no_d(self):
        from _data import VL

        dom = number([VL], ncpu=1, assign_d_gene=True)[0].domains[0]
        assert dom.d_call is None and dom.d2_call is None
