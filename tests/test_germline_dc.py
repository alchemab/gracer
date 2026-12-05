"""D- and C-gene calling.

The test database is built from IMGT/GENE-DB, whose C genes are their first
exon only. Most tests here inject their own C references into the loaded
germline tables instead, through the same ``_c_length_groups`` builder the
loader uses, so they do not depend on a GENE-DB release. Everything runs at
``ncpu=1``: spawned pool workers load their own tables and would not see the
injection.
"""

import pytest
from _data import SCFV, VH, VL

import gracer.runner.notices as notices
from gracer import GracerWarning, number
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
# Human IGKC (UniProt P01834).
IGKC = (
    "RTVAAPSVFIFPPSDEQLKSGTASVVCLLNNFYPREAKVQWKVDNALQSGNSQESVTEQDSKDSTYSLSSTLTLSKADYEKHK"
    "VYACEVTHQGLSSPVTKSFNRGEC"
)


@pytest.fixture
def c_references(monkeypatch):
    """Install *alleles* as the Homo sapiens C references for *chain*."""

    def install(chain: str, alleles: dict[str, str]) -> None:
        germline._ensure_loaded()
        monkeypatch.setitem(
            germline._dc_germlines_np,
            ("C", chain, "Homo sapiens"),
            germline._c_length_groups(alleles),
        )

    return install


@pytest.fixture
def no_c_references(monkeypatch):
    """Drop every C reference the test database carries."""
    germline._ensure_loaded()
    for key in [k for k in germline._dc_germlines_np if k[0] == "C"]:
        monkeypatch.delitem(germline._dc_germlines_np, key)


@pytest.fixture
def human_c_references(c_references):
    """IGHG1/IGHM CH1 references for Homo sapiens heavy chains."""
    c_references("H", {"IGHG1*01": IGHG1_CH1, "IGHM*01": IGHM_CH1})


class TestCGeneCall:
    def test_ch1_tail_is_called(self, human_c_references):
        dom = number([VH + IGHG1_CH1], ncpu=1, assign_c_gene=True)[0].domains[0]
        assert dom.fwr4_aa == "WGQGTTVTVSS", "the V domain must end where the tail starts"
        assert dom.c_call == "IGHG1*01"
        assert dom.c_call_identity == 1.0
        assert dom.c_aa_mismatch == 0
        assert dom.c_call_species == "Homo sapiens"
        assert dom.germlines["c_region_seq"] == IGHG1_CH1

    @pytest.mark.parametrize("scheme", ["imgt", "aho"])
    def test_light_chain_c_region_starts_after_the_imgt_domain(self, c_references, scheme):
        # AHo numbers the first residue past a kappa domain (its 149), but the
        # C region still starts at that residue.
        c_references("K", {"IGKC*01": IGKC})
        dom = number([VL + IGKC], ncpu=1, scheme=scheme, assign_c_gene=True)[0].domains[0]
        assert dom.c_call == "IGKC*01"
        assert dom.c_call_identity == 1.0
        assert dom.germlines["c_region_seq"] == IGKC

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

    def test_scfv_linker_and_second_domain_are_not_a_c_region(self, human_c_references):
        (result,) = number([SCFV], ncpu=1, assign_c_gene=True)
        assert [d.chain_type for d in result.domains] == ["H", "K"]
        assert result.domains[0].c_call is None
        assert "c_region_seq" not in result.domains[0].germlines

    def test_c_region_ends_at_the_next_domain(self, human_c_references):
        (result,) = number([VH + IGHG1_CH1[:40] + VL], ncpu=1, assign_c_gene=True)
        dom = result.domains[0]
        assert len(result.domains) == 2
        assert dom.c_call == "IGHG1*01"
        assert dom.c_call_identity == 1.0
        assert dom.germlines["c_region_seq"] == IGHG1_CH1[:40]

    def test_an_unrelated_tail_gets_no_c_call(self, c_references):
        # IGHM against IGHG1 alone: about one residue in eight matches by chance.
        c_references("H", {"IGHG1*01": IGHG1_CH1})
        dom = number([VH + IGHM_CH1], ncpu=1, assign_c_gene=True)[0].domains[0]
        assert dom.c_call is None

    @pytest.mark.offline
    def test_identity_below_the_floor_is_no_call(self, c_references):
        c_references("H", {"C*01": "A" * 20})
        floor = int(20 * germline._C_MIN_IDENTITY)
        below = "A" * (floor - 1) + "G" * (21 - floor)
        at = "A" * floor + "G" * (20 - floor)
        assert germline._score_c_gene(below, "H", "Homo sapiens") == (None, 0.0, "", [])
        assert germline._score_c_gene(at, "H", "Homo sapiens")[:2] == (
            "C*01",
            germline._C_MIN_IDENTITY,
        )

    @pytest.mark.offline
    def test_igg_tail_is_not_called_ige_when_igg_is_missing(self, c_references):
        # IgG and IgE CH1 share 10 of their first 20 residues (ASTxxPSVFPL...),
        # so an IgG read against references without IgG scores 0.5 on IGHE.
        c_references("H", {"IGHE*02": "ASTQSPSVFPLTRCCKNIPS"})
        assert germline._score_c_gene(IGHG1_CH1[:20], "H", "Homo sapiens") == (None, 0.0, "", [])


class TestGenedbCGenes:
    """The C genes a GENE-DB build carries (the first exon of each), called
    with nothing injected."""

    def test_heavy_chain_ch1(self):
        dom = number([VH + IGHG1_CH1], ncpu=1, assign_c_gene=True)[0].domains[0]
        # IGHG1 alleles that differ only past CH1 tie.
        assert {a.split("*")[0] for a in dom.c_call.split(",")} == {"IGHG1"}
        assert dom.c_call_identity == 1.0
        assert set(dom.c_call_species.split(",")) == {"Homo sapiens"}

    def test_kappa_c_region(self):
        dom = number([VL + IGKC], ncpu=1, assign_c_gene=True)[0].domains[0]
        assert dom.c_call.startswith("IGKC*")
        assert dom.c_call_identity == 1.0

    # IGHG4A is a second IgG4 gene whose CH1 protein is IGHG4's.
    ISOTYPES = {
        "IGHM": {"IGHM"},
        "IGHD": {"IGHD"},
        "IGHG1": {"IGHG1"},
        "IGHG2": {"IGHG2"},
        "IGHG3": {"IGHG3"},
        "IGHG4": {"IGHG4", "IGHG4A"},
        "IGHA1": {"IGHA1"},
        "IGHA2": {"IGHA2"},
        "IGHE": {"IGHE"},
    }

    @pytest.mark.parametrize("gene", sorted(ISOTYPES))
    def test_the_first_exon_tells_every_isotype_and_igg_subclass_apart(self, gene):
        # A whole CH1 calls its own isotype, every allele of it; a shorter tail
        # may tie (IgG2 and IgG4 share their first 74 residues).
        germline._ensure_loaded()
        refs = germline.all_germlines["C"]["H"]["Homo sapiens"]
        alleles = [a for a in refs if a.split("*")[0] == gene]
        assert alleles
        for allele in alleles:
            tail = refs[allele].replace("-", "")
            if len(tail) < 20:  # a 3'-partial reference too short to call
                continue
            _, identity, _, tied = germline._score_c_gene(tail, "H", "Homo sapiens")
            assert identity == 1.0
            assert {a.split("*")[0] for _, a in tied} <= self.ISOTYPES[gene], allele

    def test_a_tail_past_the_first_exon_is_scored_over_the_exon(self):
        # IGHG1's hinge follows CH1; the reference stops before it.
        dom = number([VH + IGHG1_CH1 + "EPKSCDKTHTCPPCP"], ncpu=1, assign_c_gene=True)[0]
        assert {a.split("*")[0] for a in dom.domains[0].c_call.split(",")} == {"IGHG1"}
        assert dom.domains[0].c_call_identity == 1.0


def _c_warnings(caught) -> list[str]:
    return [str(w.message) for w in caught if "no C-gene references" in str(w.message)]


@pytest.mark.usefixtures("no_c_references")
class TestNoCReferencesWarning:
    def test_warns_when_the_database_has_no_c_genes(self):
        assert not germline.has_c_references()
        with pytest.warns(GracerWarning) as caught:
            number([VH], ncpu=1, assign_c_gene=True)
        (message,) = _c_warnings(caught)
        assert "GENE-DB" in message and "OGRDB" in message and "rebuild" in message

    def test_names_the_species_filter(self):
        with pytest.warns(GracerWarning, match=r"for species \['Homo sapiens'\]"):
            number([VH], ncpu=1, assign_c_gene=True, species=["Homo sapiens"])

    def test_stream_and_annotate_warn_too(self, tmp_path):
        from gracer import annotate, stream

        with pytest.warns(GracerWarning, match="no C-gene references"):
            list(stream([VH], ncpu=1, assign_c_gene=True))
        with pytest.warns(GracerWarning, match="no C-gene references"):
            annotate([VH], str(tmp_path / "out.tsv"), ncpu=1, assign_c_gene=True)

    def test_silent_without_the_flag(self, recwarn):
        number([VH], ncpu=1, assign_germline=True, assign_d_gene=True)
        assert not _c_warnings(recwarn)

    def test_silent_when_references_exist(self, recwarn, human_c_references):
        number([VH], ncpu=1, assign_c_gene=True)
        assert not _c_warnings(recwarn)

    def test_references_for_another_species_still_warn(self, human_c_references):
        assert germline.has_c_references(["Homo sapiens"])
        assert not germline.has_c_references(["Mus musculus"])
        with pytest.warns(GracerWarning, match=r"for species \['Mus musculus'\]"):
            notices._maybe_warn_no_c_genes(True, ["Mus musculus"])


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
    # Planted CDR3s end in N (G) + IGHJ4's whole CDR3 head, YFDY, so J is
    # IGHJ4 though the scaffold's FWR4 is IGHJ6's: the J call scores the head,
    # and on FDY alone IGHJ6's (...YYGMDV) fits D_B's YYY + G better. The G
    # keeps D_B's last Y from going to IGHJ4.
    J = "GYFDY"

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

    @pytest.mark.parametrize("backend", ["hmmer", "nw"])
    @pytest.mark.parametrize("scheme", ["imgt", "chothia", "kabat", "martin", "aho"])
    def test_d_call_does_not_depend_on_the_scheme(self, scheme, backend):
        seq = _vh_with_cdr3_body("R" + self.D_B + self.J)
        (result,) = number([seq], ncpu=1, backend=backend, scheme=scheme, assign_d_gene=True)
        dom = result.domains[0]
        assert dom.d_call == "IGHD3-22*01,IGHD3-22*02"
        assert dom.germlines["d_region_seq"] == self.D_B

    def test_trimmed_d_is_reported_over_the_matching_stretch_only(self):
        # IGHD3-22 frame 2 with three residues trimmed from each end.
        dom = self._number("RGP" + self.D_B[3:-3] + "P" + self.J)
        assert dom.germlines["d_region_seq"] == self.D_B[3:-3]
        assert dom.d_call_identity == 1.0

    def test_inverted_d_is_not_called(self):
        # IGHD2-15*01's reverse-complement frame 3, an exact match over nine
        # residues: only forward frames are scored.
        dom = self._number("R" + "SSSYHHYNI" + self.J)
        assert dom.d_call is None

    @pytest.mark.parametrize("backend", ["hmmer", "nw"])
    @pytest.mark.parametrize("scheme", ["imgt", "chothia", "kabat", "martin", "aho"])
    def test_j_encoded_residues_are_not_called_d(self, scheme, backend):
        # IGHJ6 contributes YYYYYGMDV to the CDR3; IGHD3 frames are Y-rich too.
        # Chothia's CDR3 stops before IMGT 117, dropping the final V: scored
        # on it, J trimming failed and GSYY was called IGHD3-10.
        dom = number(
            [_vh_with_cdr3_body("RGGS" + "YYYYYGMDV")],
            ncpu=1,
            backend=backend,
            scheme=scheme,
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
            # A J IMGT records without its 3' end (mouse TRAJ45*02 lacks the QP
            # of *01): F stays at 118 and the window ends short, where the
            # length rule shifted the allele right by the two missing residues.
            ("A", "TRAJ45*02", "NTGGADRLTFGKGTQLII", "......RLTFGKGTQLII..", "NTGGADRLT"),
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


# Human lysozyme C (UniProt P61626): no domain, so no call of any kind.
LYSOZYME = "KVFERCELARTLKRLGMDGYRGISLANWMCLAKWESGYNTRATNYNAGDRSTDYGIFQINSRYWCNDGKTPGAVNACHLSCSALLQDNIADAVACAKRVVRDPQGIRAWVAWRNRCQNRDVRQYVQGCGV"


@pytest.mark.parametrize(
    ("options", "kept"),
    [
        ({}, set()),
        ({"assign_germline": True}, {"v_call", "j_call"}),
        ({"mutations": True}, {"v_call", "j_call"}),
        ({"assign_d_gene": True}, {"v_call", "j_call", "d_call"}),
        ({"assign_c_gene": True}, {"v_call", "j_call", "c_call"}),
    ],
)
def test_call_columns_kept_when_calls_asked_for(tmp_path, options, kept):
    """annotate and number_dataframe write the call columns a run asked for
    even when no row fills them (here: no domain at all), so the output says
    'nothing called' rather than looking like calling was switched off."""
    import pandas as pd

    from gracer import annotate, number_dataframe

    fasta = tmp_path / "in.fasta"
    fasta.write_text(f">x\n{LYSOZYME}\n")
    out = tmp_path / "out.tsv"
    annotate(fasta, out, ncpu=1, **options)
    written = pd.read_csv(out, sep="\t")
    frame = number_dataframe(pd.DataFrame({"sequence_aa": [LYSOZYME]}), ncpu=1, **options)
    calls = {"v_call", "j_call", "d_call", "c_call"}
    for df in (written, frame):
        assert df["annotated"].isin(["F", False]).all()
        assert calls & set(df.columns) == kept
        assert df[sorted(kept)].isna().all().all()
        # Only the calls: their companion columns still go when empty.
        assert "v_call_species" not in df


def test_d_call_column_kept_beside_v_calls(tmp_path):
    """A light chain gets V and J but never a D; d_call stays under
    assign_d_gene."""
    import pandas as pd

    from gracer import annotate

    fasta = tmp_path / "in.fasta"
    fasta.write_text(f">vl\n{VL}\n")
    out = tmp_path / "out.tsv"
    annotate(fasta, out, ncpu=1, assign_d_gene=True)
    df = pd.read_csv(out, sep="\t")
    assert df["v_call"].notna().all() and df["d_call"].isna().all()
