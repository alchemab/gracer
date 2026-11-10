"""``cdr_definition``: CDR/FWR boundaries chosen independently of the numbering
scheme.

A definition's boundaries are positions in its native scheme, and those are not
fixed ranges in any other scheme: each scheme puts a longer loop's insertions
somewhere else. So the regions must come from numbering the domain under the
native scheme, which these tests check against running that scheme directly.
"""

from __future__ import annotations

import pytest
from _data import VH, VL, corpus_sequence, rejected_before_input

from gracer import number
from gracer.exceptions import SchemeError
from gracer.output.regions import REGION_LABELS, extract_regions

# Each definition and the scheme whose own regions it must reproduce.
_SCHEME_OF = {
    "imgt": "imgt",
    "kabat": "kabat",
    "chothia": "chothia",
    "chothia_legacy": "chothia_legacy",
    "abm": "martin",
}

TCR_ALPHA = corpus_sequence("tcr_1g4", "tcr_alpha")


def _regions(domain):
    return {label: getattr(domain, f"{label}_aa") for label in REGION_LABELS}


@pytest.mark.parametrize("scheme", ["imgt", "aho", "kabat", "chothia"])
@pytest.mark.parametrize("definition", sorted(_SCHEME_OF))
def test_regions_match_numbering_under_the_native_scheme(scheme, definition):
    got = number([VH, VL], scheme=scheme, cdr_definition=definition)
    want = number([VH, VL], scheme=_SCHEME_OF[definition])
    for g, w in zip(got, want):
        assert _regions(g.domains[0]) == _regions(w.domains[0])
        assert g.domains[0].junction_aa == w.domains[0].junction_aa


@pytest.mark.parametrize("definition", sorted(_SCHEME_OF))
def test_regions_follow_the_definition_with_germline_calls(definition):
    """Germline assignment reads the scheme's CDR3 before the definition is
    attached; the definition's regions must still win afterwards."""
    got = number([VH, VL], scheme="imgt", cdr_definition=definition, assign_germline=True)
    want = number([VH, VL], scheme=_SCHEME_OF[definition])
    for g, w in zip(got, want):
        assert _regions(g.domains[0]) == _regions(w.domains[0])
        assert g.domains[0].junction_aa == w.domains[0].junction_aa


@pytest.mark.parametrize("definition", ["kabat", "contact"])
def test_numbering_stays_the_schemes(definition):
    got = number([VH, VL], scheme="imgt", cdr_definition=definition)
    want = number([VH, VL], scheme="imgt")
    for g, w in zip(got, want):
        assert list(g.domains[0].numbering) == list(w.domains[0].numbering)
        assert g.domains[0].scheme == "imgt"
        assert g.domains[0].cdr_definition == definition
        # Position-based fields report positions in the output numbering.
        assert g.domains[0].v_numbering_end == w.domains[0].v_numbering_end
        assert g.domains[0].truncation_nterm == w.domains[0].truncation_nterm


def test_contact_long_l1_keeps_its_insertions_in_the_cdr():
    """Pembrolizumab's 15-residue CDR-L1 is the trap: Kabat numbering puts the
    four extra residues at 27A-D, outside Contact's L30-L36, while Chothia
    numbering puts them at 30A-D, inside it."""
    (result,) = number([VL], scheme="imgt", cdr_definition="contact")
    domain = result.domains[0]
    assert domain.cdr1_aa == "STSGYSYLHWY"
    assert domain.fwr1_aa.endswith("CRASKGV")
    # The same table read off Kabat numbering loses the loop's insertions.
    (kabat,) = number([VL], scheme="kabat")
    assert extract_regions(kabat.domains[0].numbering, "contact", "K")["cdr1"] == "YSYLHWY"


class TestNorth:
    """North, Lehmann & Dunbrack (2011) bound every CDR by framework anchors:
    after the disulfide Cys to before the conserved Trp (CDR1) or W/F (CDR3);
    CDR2 from opposite CDR1's end to before the conserved Tyr (H2), three
    residues longer on L2. As Kabat positions: H23-H35B, H50-H58, H93-H102 and
    L24-L34, L49-L56, L89-L97."""

    _KABAT = {
        "H": ((23, 35), (50, 58), (93, 102)),
        "K": ((24, 34), (49, 56), (89, 97)),
    }

    def test_pembrolizumab(self):
        vh, vl = number([VH, VL], cdr_definition="north")
        h, k = vh.domains[0], vl.domains[0]
        # H1-13, H2-10, L1-15, L2-8, L3-9 in the paper's nomenclature.
        assert (h.cdr1_aa, h.cdr2_aa, h.cdr3_aa) == ("KASGYTFTNYYMY", "GINPSNGGTN", "ARRDYRFDMGFDY")
        assert (k.cdr1_aa, k.cdr2_aa, k.cdr3_aa) == ("RASKGVSTSGYSYLH", "YLASYLES", "QHSRDLPLT")

    @pytest.mark.parametrize("seq", [VH, VL, corpus_sequence("adalimumab", "vl")])
    def test_imgt_spans_match_the_anchors_in_kabat_numbering(self, seq):
        """The table is stated in IMGT positions; the paper's anchors read off
        Kabat numbering must select the same residues, insertions included."""
        (north,) = number([seq], cdr_definition="north")
        (kabat,) = number([seq], scheme="kabat")
        domain = kabat.domains[0]
        for label, (start, end) in zip(("cdr1", "cdr2", "cdr3"), self._KABAT[domain.chain_type]):
            want = "".join(aa for (p, _), aa in domain.numbering if aa != "-" and start <= p <= end)
            assert getattr(north.domains[0], f"{label}_aa") == want, label

    def test_anchor_residues(self):
        vh, vl = number([VH, VL], cdr_definition="north")
        for d in (vh.domains[0], vl.domains[0]):
            assert d.fwr1_aa.endswith("C") and d.fwr3_aa.endswith("C")
            assert d.fwr2_aa.startswith("W") and d.fwr4_aa[0] in "WF"


def test_regions_cover_the_same_residues():
    for definition in ("kabat", "abm", "contact", "north"):
        got = number([VH, VL], scheme="imgt", cdr_definition=definition)
        want = number([VH, VL], scheme="imgt")
        for g, w in zip(got, want):
            assert "".join(_regions(g.domains[0]).values()) == "".join(
                _regions(w.domains[0]).values()
            )


@pytest.mark.parametrize("backend", ["hmmer", "nw"])
def test_junction_is_cys_to_trp_under_every_scheme_and_definition(backend):
    """AIRR's junction runs from the conserved Cys (IMGT 104) to the J
    motif's Trp/Phe (IMGT 118), whatever CDR3 a scheme or definition draws."""
    want = [d.domains[0].junction_aa for d in number([VH, VL], backend=backend)]
    assert want[0] == "CARRDYRFDMGFDYW"
    assert want[1].startswith("C") and want[1][-1] == "F"
    for scheme in ("imgt", "kabat", "chothia", "martin", "aho"):
        for definition in (None, *sorted(_SCHEME_OF)):
            got = number([VH, VL], scheme=scheme, cdr_definition=definition, backend=backend)
            assert [d.domains[0].junction_aa for d in got] == want, (scheme, definition)


@pytest.mark.parametrize(
    "scheme,definition", [("imgt", "imgt"), ("martin", "abm"), ("kabat", "KABAT")]
)
def test_the_schemes_own_definition_is_the_default(scheme, definition):
    (got,) = number([VH], scheme=scheme, cdr_definition=definition)
    (want,) = number([VH], scheme=scheme)
    assert got.domains[0].cdr_definition is None
    assert _regions(got.domains[0]) == _regions(want.domains[0])


def test_germline_calls_do_not_depend_on_the_definition():
    """D scoring reads the scheme's CDR3, as it does without a definition."""
    # Pembrolizumab VH with IGHD3-22*01 (frame 2) planted in its CDR3.
    start = VH.index("YYCAR") + len("YYCAR")
    vh = VH[:start] + "RYYYDSSGYYYGFDY" + VH[VH.index("WGQG") :]
    (got,) = number([vh], cdr_definition="contact", assign_d_gene=True)
    (want,) = number([vh], assign_d_gene=True)
    assert want.d_call
    assert got.domains[0].germlines == want.domains[0].germlines


def test_unknown_definition_raises():
    with pytest.raises(SchemeError, match="Unrecognised CDR definition: 'wolfguy'"):
        number([VH], cdr_definition="wolfguy")


class TestTCR:
    """Only IMGT defines TCR CDRs. North, though stated in IMGT numbering, is
    an antibody definition and takes the same branch as Kabat and Contact."""

    def test_unspecified_restrict_skips_tcr_chains(self):
        tcr, vh = number([TCR_ALPHA, VH], cdr_definition="kabat")
        assert tcr.domains == []
        assert vh.domains[0].cdr_definition == "kabat"

    def test_explicit_tcr_restrict_raises(self):
        with pytest.raises(SchemeError, match="TCR chains have only IMGT CDRs"):
            number([TCR_ALPHA], restrict=["A", "H"], cdr_definition="contact")

    @pytest.mark.offline
    def test_explicit_tcr_restrict_raises_before_the_input_is_read(self, tmp_path):
        """It used to be found only when the run's options were resolved a
        second time: after number() had read every input, on stream()'s first
        next(), and after annotate() had set up its writer."""
        rejected_before_input(
            tmp_path,
            SchemeError,
            "TCR chains have only IMGT CDRs",
            restrict=["A"],
            cdr_definition="kabat",
        )

    def test_imgt_definition_numbers_tcr_on_aho(self):
        (got,) = number([TCR_ALPHA], scheme="aho", cdr_definition="imgt")
        (want,) = number([TCR_ALPHA], scheme="imgt")
        assert _regions(got.domains[0]) == _regions(want.domains[0])


def test_vnar_hit_is_left_out():
    from gracer.loci import VNAR_SPECIES_LABELS
    from gracer.numbering.hmm import run_hmmer
    from gracer.runner.domains import number_sequences_from_alignment

    seqs = [("vh", VH)]
    alignments = run_hmmer(seqs)
    alignments[0][2][0]["species"] = sorted(VNAR_SPECIES_LABELS)[0]
    for definition in ("kabat", "north"):
        (got,) = number_sequences_from_alignment(
            seqs, alignments, "imgt", cdr_definition=definition
        )
        assert got.domains == [] and got.unnumbered_domains == 1


def test_nw_backend():
    (got,) = number([VL], backend="nw", cdr_definition="abm")
    (want,) = number([VL], backend="nw", scheme="martin")
    assert _regions(got.domains[0]) == _regions(want.domains[0])


def test_annotate_writes_the_definitions_regions(tmp_path):
    import csv

    from gracer import annotate

    out = tmp_path / "out.tsv"
    annotate([VL], str(out), cdr_definition="contact", annotate_regions=True)
    with out.open(newline="") as fh:
        (row,) = csv.DictReader(fh, delimiter="\t")
    assert row["cdr1_aa"] == "STSGYSYLHWY"
    # IMGT position columns: the numbering is the scheme's, not Chothia's.
    assert "38" in row and "30A" not in row


def test_cli_option_implies_regions(tmp_path):
    import csv

    from typer.testing import CliRunner

    from gracer.cli import app

    fasta = tmp_path / "in.fasta"
    fasta.write_text(f">vl\n{VL}\n")
    out = tmp_path / "out.tsv"
    result = CliRunner().invoke(
        app, ["annotate", str(fasta), "-o", str(out), "--cdr-definition", "contact"]
    )
    assert result.exit_code == 0, result.output
    with out.open(newline="") as fh:
        (row,) = csv.DictReader(fh, delimiter="\t")
    assert row["cdr1_aa"] == "STSGYSYLHWY"


def test_a_cdr_definition_implies_region_columns(tmp_path):
    """The CLI added the region columns for --cdr-definition, but annotate()
    and number_dataframe() renumbered every domain under the definition and
    wrote no column that used it."""
    import pandas as pd

    from gracer import annotate, number_dataframe

    out = tmp_path / "out.tsv"
    annotate([VH], str(out), cdr_definition="kabat")
    header = out.read_text().splitlines()[0].split("\t")
    df = number_dataframe(pd.DataFrame({"sequence_aa": [VH]}), cdr_definition="kabat")
    for columns in (header, list(df.columns)):
        assert "cdr1_aa" in columns and "fwr4_aa" in columns
