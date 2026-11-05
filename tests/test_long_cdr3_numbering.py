"""Tests that the HMM handles long-CDR3 sequences natively (no post-hoc rescue).

The germline HMMs' `I→I` transition at the V-J boundary (position 108) is
tuned in `_get_hmms` to let hmmscan align through CDR3s up to ~40 AA without
falling back to a V-only local alignment. This replaces earlier post-hoc
rescue heuristics. See `gracer/numbering/hmm.py::_tune_junction_transitions`.

These integration tests pin native HMM output on the sequences that used to
require the deleted rescue paths.
"""

from __future__ import annotations

import csv

import pytest
from _data import BLV1H12_VH, BOV2_VH

from gracer import GracerWarning, annotate, number
from gracer.numbering.schemes import SCHEMES
from gracer.numbering.schemes._base import alphabet
from gracer.runner.notices import _notify_unnumbered

# Alextatug heavy variable region — therapeutic mAb (TheraSAbDab) with a
# 31-AA HCDR3. Pre-tuning the alignment stopped at IMGT 108 and required a
# post-hoc rescue pass to reach a full FW4. With junction tuning, hmmscan
# reaches state 128 in a single domain.
_ALEXTATUG_VH = (
    "EVQLVESGGALVKPGGSLRLSCAASGFTFSKAWMSWVRQAPGKGLEWVGRIKSVTDGETTDYAAPVKGRFTISRDDSK"
    "STLYLQMNSLKTEDTAVYYCTSSFCCRGGSCPSHDTSYCGGQYKSYYYMDVWGKGTTVTVSS"
)

# OAS heavy from ERR220445 (Bashford-Rogers et al., Genome Research 2013)
# that used to require an FWR3/CDR3 boundary correction — the HMM mis-anchored
# the conserved Cys at IMGT 91 and absorbed 13 CDR3 residues into FWR3.
# Junction tuning gives the HMM enough insertion latitude to place the Cys
# correctly at IMGT 104, so the mis-anchor never happens.
_OAS_HEAVY_CYS_MISANCHOR = (
    "VASVKVSCKASGYTFTSYDINWVRQATGQGLEWMGWMNPNSGNTGYAQKFQGRVTMTNMDPVDTATYYC"
    "ARIRDYESSPYYFNVELWYFDYWGQGTLVTVSS"
)

# OAS heavy with an internal WG (WGMDV) inside CDR3 and a non-canonical tail
# ("WAKGHGHRLL"). Used to trigger a WG-motif fallback in the retired rescue
# pass, which picked the internal WG and shortened CDR3. Junction tuning +
# HMM alignment alone handles it correctly: CDR3 keeps the internal WG since
# MDV ends it, FW4 is the short non-canonical residues (which the user can
# filter as low-quality downstream — no false-positive extension into
# artifact tail).
_OAS_HEAVY_INTERNAL_WG = (
    "VRQAPGKGLECVSLTYTGGNTDYADSVKGRFTVSRDTSTNTLFLQMNSLRAEDTAVYYCAREGQKWGMDVWAKGHGHRLL"
)


def test_alextatug_long_hcdr3_natively_numbered():
    """31-AA HCDR3 antibody is numbered end-to-end with a single-domain hit."""
    results = number([_ALEXTATUG_VH], scheme="imgt", ncpu=1, backend="hmmer")
    assert len(results[0].domains) == 1
    dom = results[0].domains[0]
    assert dom.chain_type == "H"
    assert dom.cdr3_aa == "TSSFCCRGGSCPSHDTSYCGGQYKSYYYMDV"
    assert dom.fwr4_aa == "WGKGTTVTVSS"
    assert dom.end == len(_ALEXTATUG_VH) - 1  # full coverage


def test_oas_heavy_cys_not_misanchored():
    """OAS heavy with a long CDR3 places the conserved Cys correctly at IMGT 104
    (no boundary correction needed): FWR3 ends at Cys and CDR3 is the full 22-AA
    junction, not a 9-AA truncation.
    """
    results = number(
        [_OAS_HEAVY_CYS_MISANCHOR], scheme="imgt", ncpu=1, restrict={"H"}, backend="hmmer"
    )
    assert len(results[0].domains) == 1
    dom = results[0].domains[0]
    assert dom.fwr3_aa == "GYAQKFQGRVTMTNMDPVDTATYYC"
    assert dom.cdr3_aa == "ARIRDYESSPYYFNVELWYFDY"
    assert dom.fwr4_aa == "WGQGTLVTVSS"


# Synthetic VH with a CDR3 body long enough to exhaust the 26 single-letter
# IMGT insertion codes at position 111/112, triggering the two-char AA..ZZ
# codes from `numbering/schemes/_base.py::alphabet`. Real-world source: HIV
# bnAb donors like CAP256 (OAS SRR6266444, VRC26 lineage), whose 40+ AA
# CDR3s used to crash `_CompactNumbering.from_pairs` with `ord() expected a
# character, but string of length 2 found`.
_SYNTHETIC_MULTI_CHAR_INSERTION_VH = (
    "QVQLVQSGAEVKKPGATVKISCKASGYNFTKYWMHWVQQAPGKGLEWMGYINIGNGGTKFSQKFQGRV"
    "TMTTNTSISTAYMELSSLRSEDTAVYY"
    "CARGHYADSSGWYGHYADSSGWYGHYADSSGWYGHYADSSGWYGHYADSSGWYGHYADSSGWYGMDV"
    "WGQGTTVTVSS"
)


def test_multi_char_insertion_code_survives_compact_pack():
    """CDR3s that overflow the 26 single-letter IMGT insertion codes get
    two-char codes (AA..ZZ) from the scheme, which used to crash the compact
    numbering packer at `ord()`. Regression guard for the SRR6266444 crash.
    """
    results = number(
        [_SYNTHETIC_MULTI_CHAR_INSERTION_VH],
        scheme="imgt",
        ncpu=1,
        restrict={"H"},
        backend="hmmer",
    )
    assert len(results[0].domains) == 1
    dom = results[0].domains[0]
    # Sanity: numbering reifies cleanly and at least one two-char insertion
    # code round-trips through the compact store.
    pairs = list(dom.numbering)
    assert pairs, "numbering did not reify"
    ins_codes = {c for (_p, c), _a in pairs}
    assert any(len(c) == 2 for c in ins_codes), (
        f"expected a two-char insertion code in {sorted(ins_codes)}"
    )


def test_aho_long_cdr3_survives():
    """AHo numbering used to drop the whole domain when any region carried
    >26 insertions (now the engine's gate on `_MAX_INS_LETTERS`).
    Widening the cap to 52 matches AHo's insertion latitude to the full
    A–Z + AA–ZZ alphabet already used by IMGT.
    """
    results = number(
        [_SYNTHETIC_MULTI_CHAR_INSERTION_VH],
        scheme="aho",
        ncpu=1,
        restrict={"H"},
        backend="hmmer",
    )
    assert len(results[0].domains) == 1
    dom = results[0].domains[0]
    pairs = list(dom.numbering)
    assert pairs, "AHo dropped the domain instead of numbering the long CDR3"
    # AHo places CDR3 insertions on position 123 — expect two-char codes there.
    cdr3_ins = {c for (p, c), _a in pairs if p == 123 and c != " "}
    assert any(len(c) == 2 for c in cdr3_ins), (
        f"expected a two-char AHo CDR3 insertion code, got {sorted(cdr3_ins)}"
    )


def test_oas_heavy_internal_wg_stays_in_cdr3():
    """An OAS heavy with an internal WG (from CDR3 somatic hypermutation) and a
    truncated/artifact tail: CDR3 keeps the internal WG (real MDV motif ends
    it), FW4 stays as the short non-canonical fragment the HMM found. Prevents
    the pre-tuning failure mode where a fallback picked the internal WG as FW4
    anchor and produced shortened CDR3 + spurious FW4.
    """
    results = number(
        [_OAS_HEAVY_INTERNAL_WG], scheme="imgt", ncpu=1, restrict={"H"}, backend="hmmer"
    )
    assert len(results[0].domains) == 1
    dom = results[0].domains[0]
    assert dom.cdr3_aa == "AREGQKWGMDV"
    assert dom.fwr4_aa == "WAKG"


def test_compact_round_trips_gaps_in_two_byte_mode():
    """A gapped numbering with a two-letter code round-trips through the
    compact store, gap codes included.

    Two-byte mode stores each insertion code as (first char, second char or
    0x00), and reading it back drops the NUL. A gap must come back as ``' '``,
    not ``' \\x00'`` or ``'  '``. Needs both a gap and a two-char code (>26
    insertions at one anchor) in the same domain.
    """
    from gracer.numbering.compact import _CompactNumbering
    from gracer.numbering.schemes._base import gap_missing

    # Position 2 is missing -> gap; 111AA forces two-byte mode.
    regions = [
        [((1, " "), "Q"), ((3, " "), "V")],
        [((111, " "), "G"), ((111, "AA"), "Y"), ((112, " "), "D")],
    ]
    numbering = gap_missing(regions)
    compact = _CompactNumbering.from_pairs(numbering)

    assert len(compact.ins) == 2 * len(compact.pos), "test did not use two-byte mode"
    assert list(compact) == numbering
    gaps = [(p, c) for (p, c), a in compact if a == "-"]
    assert gaps, "test did not produce a gap position"
    assert all(c == " " for _p, c in gaps), f"gap insertion codes corrupted: {gaps}"


# Curated VH domains (PDB SEQRES, trimmed to the VH) with their published IMGT
# CDR3 lengths. Three stress axes: HIV bnAbs with 26-33 aa CDRH3s, VRC01-class
# heavily mutated VH1-2 antibodies, and bovine ultralong CDRH3s (61-63 aa,
# disulfide-rich knob) — twice the ~40 aa the junction tuning was calibrated
# for. Moved from the benchmarks spot check so a regression fails CI rather
# than waiting for someone to re-run a script.
_BNAB_VH: list[tuple[str, str, int]] = [
    (
        "PG9_3U2S",
        "QRLVESGGGVVQPGSSLRLSCAASGFDFSRQGMHWVRQAPGQGLEWVAFIKYDGSEKYHADSVWGRLSISRDNSKDTLYLQMNSLRVEDTATYFCVREAGGPDYRNGYNYYDFYDGYYNYHYMDVWGKGTTVTVSS",
        30,
    ),
    (
        "PG16_4DQO",
        "QEQLVESGGGVVQPGGSLRLSCLASGFTFHKYGMHWVRQAPGKGLEWVALISDDGMRKYHSDSMWGRVTISRDNSKNTLYLQFSSLKVEDTAMFFCAREAGGPIWHDDVKYYDFNDGYYNYHYMDVWGKGTTVTVSS",
        30,
    ),
    (
        "PGT121_4FQ1",
        "QMQLQESGPGLVKPSETLSLTCSVSGASISDSYWSWIRRSPGKGLEWIGYVHKSGDTNYSPSLKSRVNLSLDTSKNQVSLSLVAATAADSGKYYCARTLHGRRIYGIVAFNEWFTYFYMDVWGNGTQVTVSS",
        26,
    ),
    (
        "PGT145_3U1S",
        "QVQLVQSGAEVKKPGSSVKVSCKASGNSFSNHDVHWVRQATGQGLEWMGWMSHEGDKTGLAQKFQGRVTITRDSGASTVYMELRGLTADDTAIYYCLTGSKHRLRDYFLYNEYGPNYEEWGDYLATLDVWGHGTAVTVSS",
        33,
    ),
    (
        "VRC01_3NGB",
        "QVQLVQSGGQMKKPGESMRISCRASGYEFIDCTLNWIRLAPGKRPEWMGWLKPRGGAVNYARPLQGRVTMTRDVYSDTAFLELRSLTVDDTAVYFCTRGKNCDYNWDFEHWGRGTPVIVSS",
        14,
    ),
    (
        "VRC03_3SE8",
        "QVQLVQSGAVIKTPGSSVKISCRASGYNFRDYSIHWVRLIPDKGFEWIGWIKPLWGAVSYARQLQGRVSMTRQLSQDPDDPDWGVAYMEFSGLTPADTAEYFCVRRGSCDYCGDFPWQYWCQGTVVVVSS",
        16,
    ),
    (
        "3BNC117_4JPV",
        "QVQLLQSGAAVTKPGASVRVSCEASGYNIRDYFIHWWRQAPGQGLQWVGWINPKTGQPNNPRQFQGRVSLTRHASWDFDTYSFYMDLKALRSDDTAVYFCARQRSDYWDFDVWGSGTQVTVSS",
        12,
    ),
    ("BLV1H12_4K3D_bovine", BLV1H12_VH, 63),
    ("BOV2_6E9G_bovine", BOV2_VH, 61),
]


@pytest.mark.parametrize("backend", ["hmmer", "nw"])
@pytest.mark.parametrize(
    "seq,cdr3_len",
    [(s, n) for _, s, n in _BNAB_VH],
    ids=[name for name, _, _ in _BNAB_VH],
)
def test_bnab_and_bovine_ultralong_cdr3(seq: str, cdr3_len: int, backend: str):
    """Published CDR3 length, anchored on the conserved Cys (IMGT 104) and a
    full FR4 running to the end of the VH — a truncated alignment, a CDR3
    swallowing FR4, or a Cys mis-anchor each break one of these."""
    results = number([seq], scheme="imgt", ncpu=1, restrict={"H"}, backend=backend)
    assert len(results[0].domains) == 1
    dom = results[0].domains[0]
    assert dom.chain_type == "H"
    assert len(dom.cdr3_aa) == cdr3_len
    cdr3_start = seq.index(dom.cdr3_aa)
    assert seq[cdr3_start - 1] == "C"
    assert seq[cdr3_start + cdr3_len :] == dom.fwr4_aa
    assert len(dom.fwr4_aa) == 11
    assert dom.end == len(seq) - 1


# ── Past the single-letter codes under Chothia/Kabat/Martin ──────────────────
# These schemes put every CDR3 insertion on H100. After Z the codes continue
# AA, BB ... ZZ, so a heavy CDR3 of up to 62 residues is numbered; a longer one
# is declined, and its domain dropped rather than reported with no numbering.


@pytest.mark.parametrize("backend", ["hmmer", "nw"])
@pytest.mark.parametrize("scheme", ["chothia", "kabat", "martin"])
def test_bovine_cdr3_numbered_with_two_letter_codes(scheme: str, backend: str):
    """BOV2's 61-residue CDR3 takes 51 insertions on H100: A-Z, then AA-YY,
    in sequence order."""
    r = number([BOV2_VH], scheme=scheme, ncpu=1, restrict={"H"}, backend=backend)[0]
    assert r.unnumbered_domains == 0
    (dom,) = r.domains
    codes = [c for (p, c), a in dom.numbering if p == 100 and c != " " and a != "-"]
    assert codes == alphabet[:51]
    assert "".join(a for _p, a in dom.numbering if a != "-") == BOV2_VH[dom.start : dom.end + 1]


@pytest.mark.parametrize("backend", ["hmmer", "nw"])
@pytest.mark.parametrize(
    "scheme,numbered",
    [("chothia", False), ("kabat", False), ("martin", False), ("aho", True), ("imgt", True)],
)
@pytest.mark.filterwarnings("ignore::gracer.GracerWarning")
def test_cdr3_past_the_scheme_limit_drops_the_domain(scheme, numbered, backend):
    """BLV1H12's 63-residue CDR3 is one past what Chothia/Kabat/Martin can
    number. The domain is counted, not returned; AHo and IMGT number it."""
    r = number(
        [BLV1H12_VH], scheme=scheme, ncpu=1, restrict={"H"}, backend=backend, assign_germline=True
    )[0]
    assert len(r.domains) == int(numbered)
    assert r.unnumbered_domains == int(not numbered)
    if numbered:
        assert len(r.domains[0].cdr3_aa) == 63


@pytest.mark.filterwarnings("ignore::gracer.GracerWarning")
def test_declined_domain_writes_one_unannotated_row(tmp_path):
    """The AIRR row for a declined domain says annotated=F and keeps the
    score, instead of annotated=T with no numbering."""
    out = tmp_path / "out.tsv"
    annotate([BLV1H12_VH, BOV2_VH], str(out), scheme="chothia", ncpu=1, assign_germline=True)
    with open(out) as fh:
        rows = list(csv.DictReader(fh, delimiter="\t"))
    assert [(r["sequence_id"], r["annotated"]) for r in rows] == [("0", "F"), ("1", "T")]
    assert rows[0]["top_score"] and not rows[0]["locus"] and not rows[0]["v_call"]
    assert rows[1]["100Z"] and rows[1]["100AA"] and rows[1]["100YY"]


def _unnumbered_warnings(caught) -> list[str]:
    return [str(w.message) for w in caught if "could not number" in str(w.message)]


def test_unnumbered_warning(recwarn):
    number([BOV2_VH], scheme="kabat", ncpu=1)
    assert not _unnumbered_warnings(recwarn)

    with pytest.warns(GracerWarning) as caught:
        number([BLV1H12_VH], scheme="kabat", ncpu=1)
    (message,) = _unnumbered_warnings(caught)
    assert "kabat" in message and "62 residues" in message and "-s imgt" in message


@pytest.mark.offline
@pytest.mark.parametrize("scheme", sorted(SCHEMES))
def test_unnumbered_notice_names_the_schemes_cdr3_limit(scheme):
    """Every scheme has a limit; chothia_legacy's used to read '?'."""
    limits = {"imgt": 117, "aho": 84}
    with pytest.warns(GracerWarning, match=f"up to {limits.get(scheme, 62)} residues"):
        _notify_unnumbered(True, scheme)


def test_unnumbered_warning_reaches_annotate(tmp_path):
    """annotate() builds rows without handing SequenceResults back, so the
    flag travels on the row batch."""
    with pytest.warns(GracerWarning) as caught:
        annotate([BLV1H12_VH], str(tmp_path / "out.tsv"), scheme="martin", ncpu=1)
    assert len(_unnumbered_warnings(caught)) == 1
