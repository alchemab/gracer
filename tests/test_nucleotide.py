"""Nucleotide input on the hmmer and nw backends (``nucleotide=True``): each
read is translated in six frames, the best-scoring frame is numbered, and the
output carries the read, its orientation and the domain's span in it."""

import csv
import random

import pytest
from _data import VH, VL, run_python
from typer.testing import CliRunner

from gracer import GracerWarning, number, stream, to_dataframe
from gracer.nucleotide import (
    _J_MOTIF,
    frame_chooser,
    reverse_complement,
    translatable,
    translate,
    translate_frames,
    trim_after_j,
)
from gracer.numbering import MAX_NUCLEOTIDES, MAX_RESIDUES

_CODON = {
    "A": "GCC", "C": "TGC", "D": "GAC", "E": "GAG", "F": "TTC", "G": "GGC", "H": "CAC",
    "I": "ATC", "K": "AAG", "L": "CTG", "M": "ATG", "N": "AAC", "P": "CCC", "Q": "CAG",
    "R": "CGC", "S": "AGC", "T": "ACC", "V": "GTG", "W": "TGG", "Y": "TAC", "*": "TGA",
}  # fmt: skip


def back_translate(aa: str) -> str:
    return "".join(_CODON[a] for a in aa)


# A heavy-chain read as a 5' RACE or 10x library gives it: leader, V(D)J, and
# the start of CH1 (an Ig domain, which the J-tail trim cuts off).
LEADER = back_translate("MEFGLSWVFLVALLRGVQC")
CH1 = back_translate("ASTKGPSVFPLAPSSKSTSGGTAALGCLVKDYFPEP")
READ = LEADER + back_translate(VH) + CH1


class TestTranslation:
    def test_frames_agree_with_translate(self):
        """The batch translation slices one buffer per strand; every read,
        however short, must come out as translating it alone gives."""
        rng = random.Random(0)
        reads = ["", "A", "AC", "ACG", "ACGT", "NNNACGTRY", "acgtu"]
        reads += [
            "".join(rng.choice("ACGTN") for _ in range(rng.randint(0, 40))) for _ in range(300)
        ]
        assert translate_frames(reads) == [translate(r, f) for r in reads for f in range(6)]

    def test_both_strands_and_offsets(self):
        nt = back_translate(VH)
        assert translate(nt, 0) == VH
        assert translate("GC" + nt, 2) == VH
        assert translate(reverse_complement(nt), 3) == VH
        assert translate(reverse_complement("G" + nt), 4) == VH

    def test_reverse_complement_covers_iupac(self):
        """Every code the input check accepts has its complement; DNA codes
        come back unchanged after two reverse complements."""
        assert reverse_complement("ACGTRYSWKMBDHVN") == "NBDHVKMWSRYACGT"
        assert reverse_complement("acgtryswkmbdhvn") == "nbdhvkmwsryacgt"
        dna = "ACGTRYSWKMBDHVNacgtryswkmbdhvn"
        assert reverse_complement(reverse_complement(dna)) == dna
        assert not reverse_complement(dna).translate(str.maketrans("", "", dna))
        assert reverse_complement("ACGU") == "ACGT"

    def test_unknown_bases_translate_to_x(self):
        assert translate("ATGNNNRYSTGG", 0) == "MXXW"

    def test_translatable(self):
        assert translatable("ACGTNRYKM")
        assert not translatable("ACG-T")
        assert not translatable("ACG*")
        assert not translatable("A" * (MAX_NUCLEOTIDES + 1))


class TestTrimAfterJ:
    def test_cuts_twenty_past_the_last_motif(self):
        """The last J motif, not the first, so an scFv keeps its second domain."""
        scfv = VH + "GGGGS" * 3 + VL
        motifs = [m.start() for m in _J_MOTIF.finditer(scfv)]
        assert len(motifs) == 2 and motifs[0] < len(VH) < motifs[1]
        assert trim_after_j(scfv + "X" * 50) == (scfv + "X" * 50)[: motifs[1] + 20]

    def test_no_motif_keeps_everything(self):
        assert trim_after_j("QVQLQQWGAGLLKPSE") == "QVQLQQWGAGLLKPSE"

    @pytest.mark.parametrize(
        "inside",
        [
            "LEWLGVIWGDGSTNYNSALKSRLSISKDNSKSQVFLKMNSLQTDDTAMYYCAR",  # mouse IGHV2 CDR2
            "TAMYYCGASPRDGGGWGVGSCWYGLNFNY",  # a camel CDR3
        ],
    )
    def test_v_and_cdr3_stretches_do_not_cut(self, inside):
        """With the J's own motif mutated (WGQE, RGQG), a motif matching
        inside the domain would cut FR3 or FWR4 off: the old [WF]G.G[TS]
        matched both of these."""
        for j in ("WGQETLVTVSS", "RGQGTQVTVSS"):
            read = inside + j + "ASTKGPSVFPLAPSSKSTSG"
            assert trim_after_j(read) == read


class TestNumbering:
    @pytest.mark.parametrize("backend", ["hmmer", "nw"])
    def test_every_frame_numbers_as_the_protein(self, backend):
        """The read in each of the six frames numbers exactly as its protein,
        and the result says which frame and strand it was."""
        (ref,) = number([VH], backend=backend, ncpu=1)
        reads, frames = [], []
        for prefix in ("", "G", "GC"):
            reads += [prefix + READ, reverse_complement(prefix + READ)]
            frames += [len(prefix), 3 + len(prefix)]
        results = number(reads, backend=backend, ncpu=1, nucleotide=True)
        shift = len(LEADER) // 3
        for read, frame, res in zip(reads, frames, results):
            assert (res.sequence, res.nucleotide, res.frame) == (read, True, frame)
            assert res.rev_comp is (frame >= 3)
            (dom,) = res.domains
            assert list(dom.numbering) == list(ref.domains[0].numbering)
            assert (dom.start, dom.end) == (ref.start + shift, ref.end + shift)
            assert res.translation is not None
            assert res.translation[dom.start : dom.end + 1] == VH[ref.start : ref.end + 1]

    def test_duplicates_keep_the_frame(self):
        """number() aligns a repeated read once and copies the result."""
        a, b = number([READ, READ], ncpu=1, nucleotide=True)
        assert a is not b and a.frame == b.frame == 0 and a.domains and b.domains

    def test_stream_matches_number(self):
        reads = [READ, reverse_complement(READ), "G" + READ]
        streamed = list(stream(reads, ncpu=1, nucleotide=True, batch_size=2))
        numbered = number(reads, ncpu=1, nucleotide=True)
        assert [r.frame for r in streamed] == [r.frame for r in numbered] == [0, 3, 1]

    def test_not_a_read_is_left_unannotated(self):
        with pytest.warns(GracerWarning, match="not a nucleotide code"):
            gap, ok = number(["ACGT-" + READ, READ], ncpu=1, nucleotide=True)
        assert not gap.domains and gap.frame is None and gap.translation is None
        assert ok.domains

    def test_length_cap_counts_nucleotides(self):
        """A read is capped at MAX_NUCLEOTIDES, not the residue cap."""
        long_read = READ + "A" * (MAX_RESIDUES + 100 - len(READ))
        (res,) = number([long_read], ncpu=1, nucleotide=True)
        assert res.domains
        with pytest.warns(GracerWarning, match="nucleotides"):
            (res,) = number(["A" * (MAX_NUCLEOTIDES + 1)], ncpu=1, nucleotide=True)
        assert not res.domains

    def test_igblastp_refuses(self):
        with pytest.raises(ValueError, match="igblastp"):
            number([READ], backend="igblastp", nucleotide=True)

    def test_no_numba_for_a_small_hmmer_run(self):
        """The frame scorer runs numpy within the pre-classifier's budget, so
        a few reads on the default backend never load numba (~0.3 s)."""
        out = run_python(
            "import sys\n"
            "from gracer import number\n"
            f"(r,) = number(['{READ}'], ncpu=1, nucleotide=True)\n"
            "print(bool(r.domains), 'numba' in sys.modules)"
        )
        assert out == "True False"


class TestFrameChooser:
    def test_trim_is_off_for_c_genes(self):
        """C-gene calls read the constant region, so it must reach them."""
        named = [("0", READ)]
        trimmed, _ = frame_chooser(None, {"H"}, trim=True)(named, 1)
        whole, meta = frame_chooser(None, {"H"}, trim=False)(named, 1)
        assert whole[0][1] == translate(READ, 0) and meta == [(READ, 0)]
        assert len(trimmed[0][1]) < len(whole[0][1])

    @pytest.mark.parametrize("backend", ["hmmer", "nw"])
    def test_cut_upstream_of_v_keeps_the_frame_whole(self, backend):
        """A J motif mutated away (WGQG -> LGQG) leaves a motif-like stretch in
        the 5' UTR as the last match: cutting there drops the whole domain,
        so the frame goes on whole. A 10x lambda read with FGGG -> LGGG
        did this."""
        (m,) = _J_MOTIF.finditer(VH)
        mutated = VH[: m.start()] + "L" + VH[m.start() + 1 :]
        read = back_translate("WASGSSIGG") + LEADER + back_translate(mutated) + CH1
        assert len(trim_after_j(translate(read, 0))) < 30
        (aa,), _ = frame_chooser(None, {"H"}, trim=True)([("0", read)], 1)
        assert aa[1] == translate(read, 0)
        (res,) = number([read], backend=backend, ncpu=1, nucleotide=True)
        assert res.frame == 0 and res.domains


class TestPool:
    """A pooled run attaches each read and frame in the worker, where
    annotate() also builds its rows: a worker that skipped it would write
    amino-acid rows."""

    OPTS = ("imgt", frozenset({"H"}), False, False, False, None, False, None)

    def test_hmmer_worker(self):
        from gracer.runner.workers import _hmm_align_and_number_worker, _NumberOpts

        aa = trim_after_j(translate(READ, 0))
        args = ([("0", aa)], [None], 80.0, _NumberOpts(*self.OPTS), None, [(READ, 0)])
        (res,) = _hmm_align_and_number_worker(args)
        assert (res.sequence, res.frame, bool(res.domains)) == (READ, 0, True)

    def test_nw_worker(self):
        from gracer.runner.workers import _NumberOpts, _nw_pool_init, _nw_shared_worker

        _nw_pool_init(None, frozenset({"H"}))
        rc = reverse_complement(READ)
        aa = trim_after_j(translate(rc, 3))
        args = ([("0", aa)], None, _NumberOpts(*self.OPTS), None, [(rc, 3)])
        (res,) = _nw_shared_worker(args)
        assert (res.sequence, res.frame, res.rev_comp, bool(res.domains)) == (rc, 3, True, True)

    @pytest.mark.parametrize("backend", ["hmmer", "nw"])
    def test_pooled_matches_serial(self, monkeypatch, tmp_path, backend):
        """40 distinct reads through a real 4-worker pool, as in
        test_pool_sizing, against the serial path: number() and annotate()."""
        import pandas as pd
        from _data import point_mutants

        import gracer.runner.pool as gracer_pool
        from gracer import annotate

        prot = point_mutants(VH, "RRDYRFDMGFDY", 20) + point_mutants(VL, "QHSRDLPLT", 20)
        reads = [LEADER + back_translate(p) + CH1 for p in prot]
        reads = [reverse_complement(r) if i % 2 else r for i, r in enumerate(reads)]
        kw = dict(backend=backend, nucleotide=True, assign_germline=True)
        serial = number(reads, ncpu=1, **kw)
        annotate(reads, tmp_path / "serial.tsv", ncpu=1, **kw)

        monkeypatch.setattr(gracer_pool, "_POOL_SEQS_PER_WORKER_HMMER", 10)
        monkeypatch.setattr(gracer_pool, "_POOL_SEQS_PER_WORKER_NW", 10)
        pooled = number(reads, ncpu=4, **kw)
        annotate(reads, tmp_path / "pooled.tsv", ncpu=4, batch_size=10, **kw)

        assert [r.frame for r in serial] == [r.frame for r in pooled] == [0, 3] * 20
        for a, b in zip(serial, pooled):
            assert b.domains and [list(d.numbering) for d in a.domains] == [
                list(d.numbering) for d in b.domains
            ]
        s, p = (pd.read_csv(tmp_path / f, sep="\t") for f in ("serial.tsv", "pooled.tsv"))
        pd.testing.assert_frame_equal(s, p)
        assert (p.rev_comp == "T").sum() == 20 and p.sequence.notna().all()


class TestOutput:
    def test_columns(self):
        """sequence is the read oriented to its frame; the V-J span of it
        translates to the domain's residues in sequence_aa."""
        reads = ["GC" + READ, reverse_complement(READ)]
        results = number(reads, ncpu=1, nucleotide=True, assign_germline=True)
        df = to_dataframe(results)
        assert list(df.rev_comp) == [False, True]
        assert list(df.sequence) == ["GC" + READ, READ]
        for row in df.itertuples():
            span = row.sequence[row.v_sequence_start - 1 : row.j_sequence_end]
            assert (
                translate(span, 0)
                == row.sequence_aa[row.sequence_aa_start - 1 : row.sequence_aa_end]
            )
        # Both identities: amino-acid from the numbering, nucleotide from the
        # read laid against the called allele (annotation.nt_alignment).
        assert df.v_aa_identity.notna().all()
        assert df.v_identity.notna().all()

    def test_reverse_strand_keeps_ambiguity_codes(self):
        """A reverse-strand read's sequence is the read oriented V to J,
        ambiguity codes complemented too (R back to R, not left as Y)."""
        read = READ[:-6] + "RYKMBD"  # in CH1, past the domain
        # Written out, not built with reverse_complement: applying a table
        # that skips the codes twice would give the read back anyway.
        reverse = "HVKMRY" + reverse_complement(READ[:-6])
        results = number([reverse], ncpu=1, nucleotide=True)
        df = to_dataframe(results)
        assert list(df.rev_comp) == [True]
        assert list(df.sequence) == [read]

    def test_junction(self):
        """junction is junction_aa's codons in sequence, on either strand and
        at any frame offset; amino-acid input has none."""
        reads = ["GC" + READ, reverse_complement(READ)]
        df = to_dataframe(number(reads, ncpu=1, nucleotide=True), annotate_regions=True)
        for row in df.itertuples():
            assert row.junction_aa.startswith("C") and row.junction_aa[-1] in "WF"
            assert translate(row.junction, 0) == row.junction_aa
            assert row.junction_length == 3 * row.junction_aa_length == len(row.junction)
            # The codons sit where the junction's residues do in sequence_aa.
            first = row.sequence_aa.index(row.junction_aa)
            offset = 2 if not row.rev_comp else 0
            assert row.sequence[offset + 3 * first :].startswith(row.junction)
        aa = to_dataframe(number([VH], ncpu=1), annotate_regions=True)
        assert "junction" not in aa and aa.junction_aa.notna().all()

    def test_cli(self, tmp_path):
        from gracer.cli import app

        fasta = tmp_path / "in.fasta"
        fasta.write_text(f">r\n{reverse_complement(READ)}\n")
        out = tmp_path / "out.tsv"
        result = CliRunner().invoke(app, ["annotate", str(fasta), "-o", str(out), "--nucleotide"])
        assert result.exit_code == 0, result.output
        with out.open(newline="") as fh:
            (row,) = csv.DictReader(fh, delimiter="\t")
        assert (row["sequence"], row["rev_comp"]) == (READ, "T")
        assert row["sequence_aa"] == translate(READ, 0)


class TestSequenceColumn:
    """AIRR tables keep the read in ``sequence``, so nucleotide input reads
    that column by default; amino-acid input still reads ``sequence_aa``."""

    def test_file_and_dataframe(self, tmp_path):
        import pandas as pd

        from gracer import number_dataframe

        table = tmp_path / "in.tsv"
        pd.DataFrame({"sequence": [READ], "sequence_aa": [VH]}).to_csv(table, sep="\t", index=False)
        (res,) = number(table, ncpu=1, nucleotide=True)
        assert res.sequence == READ and res.frame == 0
        (aa,) = number(table, ncpu=1)
        assert aa.sequence == VH and aa.frame is None
        df = number_dataframe(pd.DataFrame({"sequence": [READ]}), ncpu=1, nucleotide=True)
        assert df.rev_comp.tolist() == [False]

    def test_explicit_column_wins(self, tmp_path):
        import pandas as pd

        table = tmp_path / "in.csv"
        pd.DataFrame({"read": [READ]}).to_csv(table, index=False)
        (res,) = number(table, ncpu=1, nucleotide=True, sequence_column="read")
        assert res.domains
        with pytest.raises(ValueError, match="'sequence'"):
            number(table, ncpu=1, nucleotide=True)

    def test_cli_stdin(self, tmp_path):
        from gracer.cli import app

        out = tmp_path / "out.tsv"
        tsv = f"sequence_id\tsequence\nr\t{READ}\n"
        result = CliRunner().invoke(
            app, ["annotate", "-", "-o", str(out), "--nucleotide"], input=tsv
        )
        assert result.exit_code == 0, result.output
        with out.open(newline="") as fh:
            (row,) = csv.DictReader(fh, delimiter="\t")
        assert row["sequence"] == READ and row["annotated"] == "T"
