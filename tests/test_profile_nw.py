"""
Tests for the profile Needleman-Wunsch backend (gracer/profile_nw.py).

Covers:
  - Profile loading and caching
  - Forward DP invariants (score finiteness, ascending positions/indices)
  - Per-sequence scoring and chain-type identification
  - Batch runner (run_profile_nw) interface
  - End-to-end integration via number / stream
  - CLI --backend profile_nw
"""
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from gracer import SequenceResult, number, stream
from gracer.cli import app
from gracer.numbering.profile_nw import (
    _process_sequence,
    _profile_nw,
    predict_chain_types,
    run_profile_nw,
)
from gracer.numbering.profiles import (
    _AA_IDX,
    _get_profiles,
    bucket_profiles,
    get_filtered_profiles,
)

# ── Shared test sequences ──────────────────────────────────────────────────────

# Pembrolizumab VH and VL — same sequences used in test_anarci_output.py
VH = "QVQLVQSGVEVKKPGASVKVSCKASGYTFTNYYMYWVRQAPGQGLEWMGGINPSNGGTNFNEKFKNRVTLTTDSSTTTAYMELKSLQFDDTAVYYCARRDYRFDMGFDYWGQGTTVTVSS"
VL = "EIVLTQSPATLSLSPGERATLSCRASKGVSTSGYSYLHWYQQKPGQAPRLLIYLASYLESGVPARFSGSGSGTDFTLTISSLEPEDFAVYYCQHSRDLPLTFGGGTKVEIK"
# Human lysozyme C — non-antibody negative control
LYSOZYME = (
    "MKALIVLGLVLLSVTVQGKVFERCELARTLKRLGMDGYRGISLANWMCLAKWESGYNTRA"
    "TNYNAGDRSTDYGIFQINSRYWCNDGKTPGAVNACHLSCSALLQDNIADAVACAKRVVRD"
    "PQGIRAWVAWRNRCQNRDVRQYVQGCGV"
)

_cli_runner = CliRunner()


def _encode(seq: str) -> np.ndarray:
    return np.array([_AA_IDX.get(c, -1) for c in seq.upper()], dtype=np.int32)


def _h_profile():
    """Return the first heavy-chain profile from the germline database."""
    h_profiles = [p for p in _get_profiles("germline") if p.chain_type == "H"]
    assert h_profiles, "no H-chain profile found in germline database"
    return h_profiles[0]


# ── Profile loading ────────────────────────────────────────────────────────────


class TestGetProfiles:
    def test_returns_nonempty_list(self):
        assert len(_get_profiles("germline")) > 0

    def test_profile_tuple_has_eleven_elements(self):
        assert len(_get_profiles("germline")[0]) == 11

    def test_pssm_shape_matches_hmm_length(self):
        for p in _get_profiles("germline"):
            assert p.pssm.shape == (20, p.M), f"bad pssm shape for {p.name}"
            assert p.ins_open.shape == (p.M,)
            assert p.del_ext.shape == (p.M,)

    def test_heavy_chain_profile_present(self):
        chain_types = {p.chain_type for p in _get_profiles("germline")}
        assert "H" in chain_types

    def test_pssm_values_are_finite(self):
        for p in _get_profiles("germline"):
            assert np.all(np.isfinite(p.pssm)), "PSSM contains non-finite values"

    def test_gap_costs_are_nonnegative(self):
        for p in _get_profiles("germline"):
            assert np.all(p.ins_open >= 0)
            assert np.all(p.del_open >= 0)
            assert np.all(p.ins_ext >= 0)
            assert np.all(p.del_ext >= 0)

    def test_result_is_cached(self):
        p1 = _get_profiles("germline")
        p2 = _get_profiles("germline")
        assert p1 is p2


# ── Forward DP invariants ──────────────────────────────────────────────────────


class TestProfileNW:
    def test_antibody_score_is_finite_and_positive(self):
        score, _ = _profile_nw(_encode(VH), _h_profile())
        assert np.isfinite(score)
        assert score > 0

    def test_antibody_scores_higher_than_lysozyme(self):
        prof = _h_profile()
        vh_score, _ = _profile_nw(_encode(VH), prof)
        lyz_score, _ = _profile_nw(_encode(LYSOZYME), prof)
        assert vh_score > lyz_score

    def test_returns_nonempty_states_for_antibody(self):
        _, states = _profile_nw(_encode(VH), _h_profile())
        assert len(states) > 0

    def test_state_types_are_valid(self):
        _, states = _profile_nw(_encode(VH), _h_profile())
        # states is _StateVector: list[tuple[tuple[int, str], int | None]]
        for (j, state_type), seq_idx in states:
            assert state_type in ("m", "i", "d"), f"unexpected state type {state_type!r}"
            assert j >= 1, "HMM position must be 1-indexed"
            if state_type == "d":
                assert seq_idx is None, "deletion should have seq_idx=None"
            else:
                assert seq_idx is not None and seq_idx >= 0, "match/insertion should have seq_idx>=0"

    def test_match_positions_are_strictly_ascending(self):
        _, states = _profile_nw(_encode(VH), _h_profile())
        match_pos = [j for (j, st), _ in states if st == "m"]
        assert match_pos == sorted(match_pos)
        assert len(match_pos) == len(set(match_pos)), "duplicate match positions"

    def test_sequence_indices_are_ascending(self):
        _, states = _profile_nw(_encode(VH), _h_profile())
        seq_indices = [si for (_, _st), si in states if si is not None]
        assert seq_indices == sorted(seq_indices)

    def test_all_sequence_positions_covered(self):
        _, states = _profile_nw(_encode(VH), _h_profile())
        used = sorted(si for (_, _st), si in states if si is not None)
        # C-terminal residues may not be consumed — check no internal gaps
        assert used == list(range(used[0], used[-1] + 1)), "gap in covered sequence positions"

    def test_unknown_amino_acid_does_not_crash(self):
        # X encodes to -1; should not cause an index error
        score, _ = _profile_nw(_encode("EVQLX" + VH[5:]), _h_profile())
        assert np.isfinite(score)


# ── Per-sequence scoring ───────────────────────────────────────────────────────


class TestProcessSequence:
    def _all_profiles(self):
        return _get_profiles("germline")

    def test_vh_identified_as_heavy_chain(self):
        _, svs, descs, _ = _process_sequence(VH, self._all_profiles(), score_threshold=10)
        assert len(svs) == 1
        assert descs[0]["chain_type"] == "H"

    def test_vl_identified_as_light_chain(self):
        _, svs, descs, _ = _process_sequence(VL, self._all_profiles(), score_threshold=10)
        assert len(svs) == 1
        assert descs[0]["chain_type"] in ("K", "L")

    def test_lysozyme_rejected_at_default_threshold(self):
        hit_table, svs, descs, score = _process_sequence(
            LYSOZYME, self._all_profiles(), score_threshold=80
        )
        assert svs == []
        assert hit_table == []

    def test_score_above_threshold_for_antibody(self):
        _, _, _, score = _process_sequence(VH, self._all_profiles(), score_threshold=10)
        assert score > 10

    def test_details_dict_has_required_keys(self):
        _, svs, descs, _ = _process_sequence(VH, self._all_profiles(), score_threshold=10)
        required = {"id", "chain_type", "species", "evalue", "bitscore", "query_start", "query_end"}
        assert required <= descs[0].keys()

    def test_state_vector_is_valid_format(self):
        _, svs, _, _ = _process_sequence(VH, self._all_profiles(), score_threshold=10)
        for (pos, state_type), seq_idx in svs[0]:
            assert isinstance(pos, int)
            assert state_type in ("m", "i", "d")
            assert seq_idx is None or isinstance(seq_idx, int)


# ── Batch runner interface ─────────────────────────────────────────────────────


class TestRunProfileNW:
    def test_output_length_matches_input(self):
        seqs = [("0", VH), ("1", VL)]
        results = run_profile_nw(seqs)
        assert len(results) == len(seqs)

    def test_output_is_4_tuple(self):
        hit_table, svs, descs, score = run_profile_nw([("0", VH)])[0]
        assert isinstance(hit_table, list)
        assert isinstance(svs, list)
        assert isinstance(descs, list)
        assert isinstance(score, float)

    def test_correct_chain_types_for_vh_and_vl(self):
        results = run_profile_nw([("vh", VH), ("vl", VL)])
        _, _, vh_descs, _ = results[0]
        _, _, vl_descs, _ = results[1]
        assert vh_descs[0]["chain_type"] == "H"
        assert vl_descs[0]["chain_type"] in ("K", "L")

    def test_restrict_excludes_mismatched_chain(self):
        _, svs, _, _ = run_profile_nw([("0", VH)], restrict=frozenset(["K", "L"]))[0]
        assert svs == []

    def test_restrict_accepts_correct_chain(self):
        _, svs, _, _ = run_profile_nw([("0", VH)], restrict=frozenset(["H"]))[0]
        assert len(svs) == 1

    def test_unknown_species_yields_empty_profile_set(self):
        # Filtering to a species not present in the DB now returns zero
        # profiles rather than silently falling back to every profile —
        # matches HMMER's honest "zero hits" behaviour and lets the caller
        # detect a misconfigured species restriction.
        _, svs, _, _ = run_profile_nw(
            [("0", VH)], hmmer_species=["Nonexistent species XYZ"]
        )[0]
        assert svs == []

    def test_empty_input_returns_empty(self):
        assert run_profile_nw([]) == []

    @pytest.mark.parametrize("ncpu", [1, 2])
    def test_ncpu_does_not_change_results(self, ncpu):
        seqs = [("0", VH), ("1", VL)]
        r1 = run_profile_nw(seqs, ncpu=1)
        rn = run_profile_nw(seqs, ncpu=ncpu)
        for (_, sv1, d1, s1), (_, svn, dn, sn) in zip(r1, rn):
            if d1:
                assert d1[0]["chain_type"] == dn[0]["chain_type"]


# ── Chain-class pre-classifier ─────────────────────────────────────────────────


class TestPreClassifier:
    """The ungapped-score pre-classifier narrows the HMM/profile set per
    sequence; a wrong bucket would silently drop domains, so its decisions on
    the canonical cases are pinned here."""

    def _all(self):
        return get_filtered_profiles("germline", None, None)

    def test_vh_is_heavy_bucket(self):
        assert predict_chain_types([VH], self._all()) == ["H"]

    def test_vl_is_light_bucket(self):
        assert predict_chain_types([VL], self._all()) == ["KL"]

    def test_non_antibody_is_unclassified(self):
        assert predict_chain_types([LYSOZYME], self._all()) == [None]

    def test_scfv_is_not_narrowed(self):
        # Two V domains: narrowing to one bucket would lose the other domain
        # on the hmmer backend, so multi-domain constructs must fall back to
        # the full set (guaranteed by the length gate).
        scfv = VH + "GGGGSGGGGSGGGGS" + VL
        assert predict_chain_types([scfv], self._all()) == [None]

    def test_threads_match_serial(self):
        seqs = [VH, VL, LYSOZYME] * 4
        assert predict_chain_types(seqs, self._all(), ncpu=3) == predict_chain_types(seqs, self._all())

    def test_bucket_profiles_none_for_single_bucket(self):
        assert bucket_profiles(get_filtered_profiles("germline", None, {"H"})) is None
        groups = bucket_profiles(self._all())
        assert groups is not None and set(groups) >= {"H", "KL"}

    def test_narrowing_does_not_change_process_sequence(self):
        profiles = self._all()
        buckets = bucket_profiles(profiles)
        for seq in (VH, VL, LYSOZYME):
            full = _process_sequence(seq, profiles, 98.0)
            narrowed = _process_sequence(seq, profiles, 98.0, buckets)
            assert full[1] == narrowed[1]
            assert [d["id"] for d in full[2]] == [d["id"] for d in narrowed[2]]


# ── End-to-end integration ─────────────────────────────────────────────────────


class TestRunAirrnarciProfileNW:
    def test_returns_one_result_per_sequence(self):
        results = number([VH, VL], backend="nw")
        assert len(results) == 2

    def test_results_are_sequence_result_instances(self):
        results = number([VH, VL], backend="nw")
        assert all(isinstance(r, SequenceResult) for r in results)

    def test_antibody_sequences_have_domains(self):
        results = number([VH, VL], backend="nw")
        for r in results:
            assert len(r.domains) >= 1, f"expected domains for {r.sequence[:20]}..."

    def test_lysozyme_has_no_domains(self):
        results = number([LYSOZYME], backend="nw")
        assert len(results[0].domains) == 0

    def test_chain_types_agree_with_hmmer(self):
        seqs = [VH, VL]
        hmmer = number(seqs, backend="hmmer")
        nw = number(seqs, backend="nw")
        for rh, rn in zip(hmmer, nw):
            if rh.domains and rn.domains:
                assert rh.domains[0].chain_type == rn.domains[0].chain_type

    def test_empty_list_returns_empty(self):
        assert len(number([], backend="nw")) == 0

    def test_restrict_to_heavy_excludes_light(self):
        results = number([VL], restrict=frozenset(["H"]), backend="nw")
        assert len(results[0].domains) == 0

    def test_degenerate_amino_acids_do_not_raise(self):
        for seq in ["EVQLXESGG", "QVQLBESGG", "QVQLZESGG"]:
            results = number([seq], backend="nw")
            assert len(results) == 1

    def test_scheme_imgt_produces_numbering(self):
        results = number([VH], scheme="imgt", backend="nw")
        numbering = results[0].domains[0].numbering
        assert len(numbering) > 0
        for (pos, ins), aa in numbering:
            assert isinstance(pos, int)
            assert isinstance(aa, str)

    def test_stream_gracer_yields_correct_count(self):
        results = list(stream([VH, VL], backend="nw"))
        assert len(results) == 2

    def test_stream_gracer_yields_sequence_results(self):
        for r in stream([VH, VL], backend="nw"):
            assert isinstance(r, SequenceResult)

    def test_stream_yields_correct_chain_types(self):
        results = list(stream([VH, VL], backend="nw"))
        assert results[0].domains[0].chain_type == "H"
        assert results[1].domains[0].chain_type in ("K", "L")


# ── CLI --backend flag ─────────────────────────────────────────────────────────


class TestCLIBackend:
    def _fasta(self, tmp_path: Path) -> Path:
        p = tmp_path / "seqs.fasta"
        p.write_text(f">vh\n{VH}\n>vl\n{VL}\n")
        return p

    def test_profile_nw_backend_runs_without_error(self, tmp_path):
        outfile = tmp_path / "out.tsv"
        result = _cli_runner.invoke(
            app,
            ["annotate", str(self._fasta(tmp_path)), "--outfile", str(outfile), "--backend", "nw"],
        )
        assert result.exit_code == 0, result.output

    def test_profile_nw_backend_produces_output_file(self, tmp_path):
        outfile = tmp_path / "out.tsv"
        _cli_runner.invoke(
            app,
            ["annotate", str(self._fasta(tmp_path)), "--outfile", str(outfile), "--backend", "nw"],
        )
        assert outfile.exists()

    def test_profile_nw_backend_row_count(self, tmp_path):
        import csv

        outfile = tmp_path / "out.tsv"
        _cli_runner.invoke(
            app,
            ["annotate", str(self._fasta(tmp_path)), "--outfile", str(outfile), "--backend", "nw"],
        )
        with outfile.open(newline="") as fh:
            rows = list(csv.DictReader(fh, delimiter="\t"))
        assert len(rows) == 2

    def test_hmmer_backend_flag_still_works(self, tmp_path):
        outfile = tmp_path / "out.tsv"
        result = _cli_runner.invoke(
            app,
            ["annotate", str(self._fasta(tmp_path)), "--outfile", str(outfile), "--backend", "hmmer"],
        )
        assert result.exit_code == 0, result.output
