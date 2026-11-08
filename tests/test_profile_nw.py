"""
Tests for the profile Needleman-Wunsch backend (gracer/numbering/profile_nw.py).

Covers:
  - Profile loading and caching
  - Forward DP invariants (score finiteness, ascending positions/indices)
  - Per-sequence scoring and chain-type identification
  - Batch runner (run_profile_nw) interface
  - End-to-end integration via number / stream

The CLI's --backend nw path is covered by test_cli.py::TestCLIIsALayerOverTheAPI.
"""

import numpy as np
import pytest
from _data import LYSOZYME, VH, VL

from gracer import SequenceResult, number, stream
from gracer.numbering.profile_nw import (
    _process_sequence,
    _profile_nw,
    _ungapped_score,
    _ungapped_scores_batch,
    default_score_threshold,
    predict_scan_targets,
    run_profile_nw,
)
from gracer.numbering.profiles import (
    _AA_IDX,
    _get_profiles,
    _stack_pssms,
    _ungapped_scores_numpy,
    bucket_profiles,
    get_filtered_profiles,
    scan_targets,
)


def _encode(seq: str) -> np.ndarray:
    return np.array([_AA_IDX.get(c, -1) for c in seq.upper()], dtype=np.int32)


def _h_profile():
    """Return the first heavy-chain profile from the germline database."""
    h_profiles = [p for p in _get_profiles() if p.chain_type == "H"]
    assert h_profiles, "no H-chain profile found in germline database"
    return h_profiles[0]


# ── Profile loading ────────────────────────────────────────────────────────────


class TestGetProfiles:
    def test_returns_nonempty_list(self):
        assert len(_get_profiles()) > 0

    def test_profile_tuple_has_six_elements(self):
        assert len(_get_profiles()[0]) == 6

    def test_pssm_shape_matches_hmm_length(self):
        for p in _get_profiles():
            assert p.pssm.shape == (20, p.M), f"bad pssm shape for {p.name}"
            assert p.gaps.ins_open.shape == (p.M,)
            assert p.gaps.del_ext.shape == (p.M,)

    def test_heavy_chain_profile_present(self):
        chain_types = {p.chain_type for p in _get_profiles()}
        assert "H" in chain_types

    def test_pssm_values_are_finite(self):
        for p in _get_profiles():
            assert np.all(np.isfinite(p.pssm)), "PSSM contains non-finite values"

    def test_gap_costs_are_nonnegative(self):
        for p in _get_profiles():
            assert np.all(p.gaps.ins_open >= 0)
            assert np.all(p.gaps.del_open >= 0)
            assert np.all(p.gaps.ins_ext >= 0)
            assert np.all(p.gaps.del_ext >= 0)

    def test_result_is_cached(self):
        p1 = _get_profiles()
        p2 = _get_profiles()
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
        for (j, state_type), seq_idx in states.pairs():
            assert state_type in ("m", "i", "d"), f"unexpected state type {state_type!r}"
            assert j >= 1, "HMM position must be 1-indexed"
            if state_type == "d":
                assert seq_idx is None, "deletion should have seq_idx=None"
            else:
                assert seq_idx is not None and seq_idx >= 0, (
                    "match/insertion should have seq_idx>=0"
                )

    def test_match_positions_are_strictly_ascending(self):
        _, states = _profile_nw(_encode(VH), _h_profile())
        match_pos = [j for (j, st), _ in states.pairs() if st == "m"]
        assert match_pos == sorted(match_pos)
        assert len(match_pos) == len(set(match_pos)), "duplicate match positions"

    def test_sequence_indices_are_ascending(self):
        _, states = _profile_nw(_encode(VH), _h_profile())
        seq_indices = [si for (_, _st), si in states.pairs() if si is not None]
        assert seq_indices == sorted(seq_indices)

    def test_all_sequence_positions_covered(self):
        _, states = _profile_nw(_encode(VH), _h_profile())
        used = sorted(si for (_, _st), si in states.pairs() if si is not None)
        # C-terminal residues may not be consumed — check no internal gaps
        assert used == list(range(used[0], used[-1] + 1)), "gap in covered sequence positions"

    def test_unknown_amino_acid_does_not_crash(self):
        # X encodes to -1; should not cause an index error
        score, _ = _profile_nw(_encode("EVQLX" + VH[5:]), _h_profile())
        assert np.isfinite(score)

    def test_unknown_residues_in_fw1_do_not_move_the_start_into_cdr1(self):
        # An N-terminally truncated VH with two X's in FW1. Penalised X's were
        # routed into one CDR1 insertion run, starting the alignment at ~28.
        trimmed = VH[10:]
        with_x = trimmed[:6] + "X" + trimmed[7:12] + "X" + trimmed[13:]
        ref = _profile_nw(_encode(trimmed), _h_profile())[1].pairs()
        got = _profile_nw(_encode(with_x), _h_profile())[1].pairs()
        assert got[0] == ref[0]
        assert [s for s in got if s[0][1] == "i"] == [s for s in ref if s[0][1] == "i"]

    @pytest.mark.offline
    def test_prefix_inserted_before_a_late_profile_start_is_flank(self):
        """A prefix the DP inserts off row 0 to start at column 42 is left
        unaligned, as on hmmer; kept, it was labelled as insertions before
        the profile's first state."""
        from gracer.numbering import MATCH
        from gracer.numbering.profiles import GapCosts, Profile

        m = 128
        target = "".join(np.random.default_rng(0).choice(list("ACDEFGHILMNPQRSTVWY"), m))
        pssm = np.full((20, m), -4.0, dtype=np.float32)
        pssm[[_AA_IDX[c] for c in target], np.arange(m)] = 6.0
        pssm[_AA_IDX["K"]] = -10.0

        def cost(v):
            return np.full(m, v, dtype=np.float32)

        gaps = GapCosts(cost(3.0), cost(1.0), cost(8.0), cost(4.0), cost(0.0), cost(0.0))
        profile = Profile("synthetic_H", m, pssm, gaps, "synthetic", "H")
        _, sv = _profile_nw(_encode("KKKK" + target[41:]), profile)
        assert (sv.kind[0], sv.state[0], sv.si[0]) == (MATCH, 42, 4)


# ── Default score threshold ────────────────────────────────────────────────────


class TestDefaultScoreThreshold:
    """nw's default follows the length dependence of the hmmer - nw offset, so
    it matches hmmer's flat 80 on fragments and on chains with a constant
    region alike (docs/score_threshold_calibration.md)."""

    def test_is_98_at_v_domain_length(self):
        assert default_score_threshold(110) == pytest.approx(98.0)

    def test_grows_with_length(self):
        values = [default_score_threshold(n) for n in (50, 80, 110, 250, 500)]
        assert values == sorted(values)
        assert 94 < values[0] < 98 < values[-1] < 106

    def test_none_applies_the_default_for_the_query_length(self):
        profiles = _get_profiles()
        for seq in (VH, VH[20:85], LYSOZYME):
            got = _process_sequence(seq, profiles, None)
            ref = _process_sequence(seq, profiles, default_score_threshold(len(seq)))
            assert [sv.pairs() for sv in got[1]] == [sv.pairs() for sv in ref[1]]
            assert got[2] == ref[2]

    def test_runner_resolves_only_hmmer_to_a_number(self):
        from gracer.runner.core import _resolve_score_threshold

        assert _resolve_score_threshold(None, "hmmer") == 80.0
        assert _resolve_score_threshold(None, "nw") is None
        assert _resolve_score_threshold(95, "nw") == 95.0


# ── Per-sequence scoring ───────────────────────────────────────────────────────


class TestProcessSequence:
    def _all_profiles(self):
        return _get_profiles()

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

    def test_top_score_is_kept_when_no_hit_clears_the_threshold(self):
        """top_score is the best score before the threshold, as on hmmer."""
        accepted = _process_sequence(VH, self._all_profiles(), score_threshold=10)[3]
        hits, svs, _, below = _process_sequence(
            VH, self._all_profiles(), score_threshold=accepted + 1
        )
        assert svs == [] and hits == []
        assert below == accepted

    def test_details_dict_has_required_keys(self):
        _, svs, descs, _ = _process_sequence(VH, self._all_profiles(), score_threshold=10)
        required = {"id", "chain_type", "species", "evalue", "bitscore", "query_start", "query_end"}
        assert required <= descs[0].keys()

    def test_state_vector_is_valid_format(self):
        _, svs, _, _ = _process_sequence(VH, self._all_profiles(), score_threshold=10)
        for (pos, state_type), seq_idx in svs[0].pairs():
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
        _, svs, _, _ = run_profile_nw([("0", VH)], hmmer_species=["Nonexistent species XYZ"])[0]
        assert svs == []

    def test_empty_input_returns_empty(self):
        assert run_profile_nw([]) == []

    def test_ncpu_does_not_change_results(self):
        # ncpu=2 splits the two sequences across threads (map_chunks).
        seqs = [("0", VH), ("1", VL), ("2", LYSOZYME)]
        assert run_profile_nw(seqs, ncpu=2) == run_profile_nw(seqs, ncpu=1)


# ── Chain-class pre-classifier ─────────────────────────────────────────────────


class TestPreClassifier:
    """The ungapped-score pre-classifier narrows the HMM/profile set per
    sequence; a wrong bucket would silently drop domains, so its decisions on
    the canonical cases are pinned here."""

    def _all(self):
        return get_filtered_profiles(None, None)

    @staticmethod
    def _buckets(seqs, profiles, ncpu=1):
        return [t and t[0] for t in predict_scan_targets(seqs, profiles, ncpu=ncpu)]

    def test_vh_is_heavy_bucket(self):
        assert self._buckets([VH], self._all()) == ["H"]

    def test_vl_is_light_bucket(self):
        assert self._buckets([VL], self._all()) == ["KL"]

    def test_non_antibody_is_unclassified(self):
        assert self._buckets([LYSOZYME], self._all()) == [None]

    def test_scfv_is_not_narrowed(self):
        # Two V domains: narrowing to one bucket would lose the other domain
        # on the hmmer backend, so multi-domain constructs must fall back to
        # the full set (guaranteed by the length gate).
        scfv = VH + "GGGGSGGGGSGGGGS" + VL
        assert self._buckets([scfv], self._all()) == [None]

    def test_threads_match_serial(self):
        seqs = [VH, VL, LYSOZYME] * 4
        assert self._buckets(seqs, self._all(), ncpu=3) == self._buckets(seqs, self._all())

    def test_bucket_profiles_none_for_single_bucket(self):
        assert bucket_profiles(get_filtered_profiles(None, {"H"})) is None
        buckets = bucket_profiles(self._all())
        assert buckets is not None and set(buckets.groups) >= {"H", "KL"}

    @staticmethod
    def _reference_ungapped(enc: np.ndarray, pssm: np.ndarray) -> np.float32:
        """Row-at-a-time numpy restatement of the ungapped local score, in the
        same float32 operation order, so equality with the kernel is exact."""
        m = pssm.shape[1]
        prev = np.zeros(m + 1, dtype=np.float32)
        best = np.float32(0.0)
        for aa in enc:
            cur = np.zeros(m + 1, dtype=np.float32)
            if aa >= 0:
                cur[1:] = np.maximum(prev[:-1] + pssm[aa], np.float32(0.0))
                best = max(best, cur.max())
            prev = cur
        return best

    def test_ungapped_score_matches_reference_exactly(self):
        # The kernel's inner loops are written for SIMD (a per-column running
        # max, reduced once); they must still give bit-identical scores, since
        # the floor/margin rules compare them directly.
        profiles = self._all()
        seqs = [VH, VL, LYSOZYME, VH[:40] + "X" + VH[41:], "", "W"]
        for seq in seqs:
            enc = _encode(seq)
            for p in profiles:
                assert _ungapped_score(enc, p.pssm) == self._reference_ungapped(enc, p.pssm), (
                    seq[:12],
                    p.name,
                )

    def test_batch_scores_match_per_sequence(self):
        profiles = self._all()
        encs = [_encode(s) for s in (VH, VL, LYSOZYME, VH + "X" + VL)]
        offsets = np.zeros(len(encs) + 1, dtype=np.int64)
        np.cumsum([len(e) for e in encs], out=offsets[1:])
        pssms, lengths = _stack_pssms(profiles)
        batch = _ungapped_scores_batch(np.concatenate(encs), offsets, pssms, lengths)
        for i, enc in enumerate(encs):
            for j, p in enumerate(profiles):
                assert batch[i, j] == _ungapped_score(enc, p.pssm)

    def test_numpy_scores_match_kernel_exactly(self):
        # The floor/margin rules compare scores directly, so the small-batch
        # numpy scorer must give the kernel's scores bit for bit, across
        # unknown residues, ragged lengths and empty sequences.
        profiles = self._all()
        seqs = [VH, VL, LYSOZYME, VH[:40] + "X" + VH[41:], "", "W", "XX", VH + "X" + VL]
        encs = [_encode(s) for s in seqs]
        offsets = np.zeros(len(encs) + 1, dtype=np.int64)
        np.cumsum([len(e) for e in encs], out=offsets[1:])
        pssms, lengths = _stack_pssms(profiles)
        kernel = _ungapped_scores_batch(np.concatenate(encs), offsets, pssms, lengths)
        assert np.array_equal(_ungapped_scores_numpy(encs, pssms, lengths), kernel)

    def test_scan_targets_matches_predict_scan_targets(self, monkeypatch):
        import gracer.numbering.profiles as profiles_mod

        profiles = self._all()
        seqs = [VH, VL, LYSOZYME, VH + "GGGGSGGGGSGGGGS" + VL, "", "VH*"]
        expected = predict_scan_targets(seqs, profiles)
        # profile_nw is loaded here, so force the numpy path explicitly.
        monkeypatch.setattr(profiles_mod, "_numba_scorer_loaded", lambda: False)
        monkeypatch.setattr(profiles_mod, "_numpy_cells_spent", 0)
        assert scan_targets(seqs, profiles) == expected
        assert profiles_mod._numpy_cells_spent == sum(map(len, seqs)) * len(profiles)

    def test_scan_targets_moves_to_the_kernel_past_its_budget(self, monkeypatch):
        import gracer.numbering.profile_nw as profile_nw
        import gracer.numbering.profiles as profiles_mod

        calls = []
        real = profile_nw.predict_scan_targets
        monkeypatch.setattr(
            profile_nw, "predict_scan_targets", lambda *a: calls.append(1) or real(*a)
        )
        monkeypatch.setattr(profiles_mod, "_numba_scorer_loaded", lambda: False)
        cells = len(VH) * len(self._all())
        monkeypatch.setattr(profiles_mod, "_NUMPY_PRECLASS_BUDGET_CELLS", cells)
        monkeypatch.setattr(profiles_mod, "_numpy_cells_spent", 0)
        first = scan_targets([VH], self._all())
        assert not calls  # within the budget: numpy
        assert scan_targets([VH], self._all()) == first
        assert calls == [1]  # the budget is spent: the kernel from here on

    def test_vectorised_bucket_decision_matches_per_row(self):
        # Random scores around the floor and margin, plus exact ties and
        # over-length sequences, must decide exactly as the per-row rule does.
        from gracer.numbering.profiles import _bucket_columns, _decide_bucket, _decide_buckets

        cols = _bucket_columns(self._all())
        rng = np.random.default_rng(0)
        scores = rng.uniform(0, 60, size=(5000, len(self._all()))).astype(np.float32)
        scores[:50] = 35.0  # every bucket tied
        scores[50:100, cols[0][1]] = scores[50:100, cols[1][1]].max(axis=1, keepdims=True) + 10.0
        lens = rng.integers(80, 200, size=5000)
        expected = [_decide_bucket(scores[i], int(lens[i]), cols) for i in range(5000)]
        assert _decide_buckets(scores, lens, cols) == expected

    def test_narrowing_does_not_change_process_sequence(self):
        profiles = self._all()
        buckets = bucket_profiles(profiles)
        for seq in (VH, VL, LYSOZYME):
            full = _process_sequence(seq, profiles, 98.0)
            narrowed = _process_sequence(seq, profiles, 98.0, buckets)
            assert full[1] == narrowed[1]
            assert [d["id"] for d in full[2]] == [d["id"] for d in narrowed[2]]


# ── End-to-end integration ─────────────────────────────────────────────────────


class TestNumberAndStreamNW:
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

    def test_hit_table_entries_have_the_documented_keys(self):
        """No scheme key: it read "imgt" whatever the run's scheme was."""
        (r,) = number([VH], backend="nw", scheme="kabat")
        assert set(r.hit_table[0]) == {
            "id",
            "description",
            "evalue",
            "bitscore",
            "bias",
            "query_start",
            "query_end",
            "species",
            "chain_type",
        }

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


class TestMultiDomainNW:
    """The DP finds one domain; each long unaligned stretch is re-aligned."""

    def test_scfv_returns_both_domains_in_order(self):
        hl, lh = number([VH + _LINKER + VL, VL + _LINKER + VH], backend="nw")
        assert [d.chain_type == "H" for d in hl.domains] == [True, False]
        assert [d.chain_type == "H" for d in lh.domains] == [False, True]
        for first, second in (hl.domains, lh.domains):
            assert first.end < second.start

    def test_scfv_domains_numbered_as_alone(self):
        vh, vl, scfv = number([VH, VL, VH + _LINKER + VL], backend="nw")
        got_h, got_l = scfv.domains
        assert got_h.numbering == vh.domains[0].numbering
        assert got_l.numbering == vl.domains[0].numbering
        assert got_l.start == vl.domains[0].start + len(VH) + len(_LINKER)

    def test_constant_region_is_not_a_domain(self):
        (r,) = number([VL + _IGKC], backend="nw")
        assert len(r.domains) == 1

    def test_non_domain_flank_is_skipped(self):
        (r,) = number([VH + _LINKER + LYSOZYME], backend="nw")
        assert len(r.domains) == 1 and r.domains[0].chain_type == "H"


_LINKER = "GGGGS" * 3
_IGKC = (
    "RTVAAPSVFIFPPSDEQLKSGTASVVCLLNNFYPREAKVQWKVDNALQSGNSQESVTEQDSKDSTYSLSSTLTLSKADYE"
    "KHKVYACEVTHQGLSSPVTKSFNRGEC"
)


class TestPathFixUps:
    """The nw-only fix-ups applied to a domain's state path before numbering."""

    def test_lambda_cdr2_orphan_moves_to_the_open_fwr3_slot(self):
        from gracer.numbering import StateVector
        from gracer.numbering.profile_nw import _fix_lambda_cdr2_orphan

        gap = [((s, "d"), None) for s in range(58, 64)]
        sv = StateVector.from_pairs(
            [((56, "m"), 50), ((57, "m"), 51), *gap, ((64, "m"), 52), ((65, "m"), 53)]
            + [((66, "d"), None), ((67, "m"), 54)]
        )
        _fix_lambda_cdr2_orphan(sv)
        pairs = sv.pairs()
        assert ((65, "d"), None) in pairs and ((66, "m"), 53) in pairs

    def test_lambda_cdr2_orphan_never_jumps_past_a_residue(self):
        """The only open slot lies after FWR3 residues: moving the orphan there
        would put the residues out of sequence order, so the path is kept."""
        from gracer.numbering import StateVector
        from gracer.numbering.profile_nw import _fix_lambda_cdr2_orphan

        pairs = [((56, "m"), 50), ((57, "m"), 51), ((64, "m"), 52), ((65, "m"), 53)]
        pairs += [((66, "m"), 54), ((67, "m"), 55), ((68, "d"), None), ((69, "m"), 56)]
        sv = StateVector.from_pairs(pairs)
        _fix_lambda_cdr2_orphan(sv)
        assert sv.pairs() == pairs

    def test_real_lambda_numbering_keeps_sequence_order(self):
        """A lambda chain whose nw path used to scramble FWR3 (CDR2 S moved to
        IMGT 73, after GRYSGAP)."""
        seq = (
            "QPVLTQSSSASASLGSSVKLICTLNSGYSNHIIAWHQQQPGKAPRYLMKVEGSGRYSGAPARFSGSSSGADRHLT"
            "ISNLQSDDEAVYYCETWDSNARVFGGGTKLTVL"
        )
        (d,) = number([seq], backend="nw")[0].domains
        assert "".join(a for _, a in d.numbering if a != "-") == seq[d.start : d.end + 1]

    def test_heavy_fwr4_reanchor_matches_hmmer(self):
        """An internal WG in CDR3 that NW anchors FWR4 on is moved back to the
        true WGQGT; the numbering then agrees with the hmmer backend."""
        seq = VH.replace("WGQGT", "WGRSWGWGQGT", 1)
        nw = number([seq], backend="nw")[0].domains[0]
        hm = number([seq], backend="hmmer")[0].domains[0]
        assert [p for p in nw.numbering if p[0][0] >= 105] == [
            p for p in hm.numbering if p[0][0] >= 105
        ]

    @pytest.mark.parametrize("constant", ["", "ASTKGPSVFPLAP"])
    def test_heavy_fwr4_reanchor_keeps_the_whole_fwr4(self, monkeypatch, constant):
        """NW anchored FWR4 on the internal WG, so its path runs off 128 and
        leaves TVSS as flank: the whole FWR4 is laid out from the true WG, and
        a CH1 after it stays unnumbered."""
        from gracer.numbering import StateVector
        from gracer.numbering import profile_nw as nw

        seq = VH.replace("WGQGT", "WGRSWGWGQGT", 1) + constant
        prof = _h_profile()
        cdr3 = _profile_nw(_encode(VH), prof)[1].data
        cdr3 = cdr3[:, cdr3[0] < 118]
        anchor = seq.index("WGRS")
        shifted = np.array([np.arange(118, 129), np.zeros(11), anchor + np.arange(11)])
        path = StateVector.from_data(np.concatenate([cdr3, shifted], axis=1).astype(np.int32))
        monkeypatch.setattr(nw, "_best_domain", lambda *_a: (200.0, prof, path.copy()))

        (d,) = number([seq], backend="nw")[0].domains
        assert d.fwr4_aa == "WGQGTTVTVSS"
        assert all(aa != "-" for p, aa in d.numbering if p[0] >= 118)
        assert d.end == len(VH) + 5

    @pytest.mark.offline
    @pytest.mark.parametrize(
        "fwr4,numbered",
        [("WGQGTLVTVSS", "WGQGTLVTVSS"), ("WGQGTLVTVS", "WGQGTLVTVS")],
    )
    def test_heavy_fwr4_reanchor_recovers_only_residues_that_score(self, fwr4, numbered):
        """The residues the misplaced anchor pushed past 128 are taken back
        while they score, so a short FWR4 does not take CH1's A as 128."""
        from gracer.numbering import StateVector
        from gracer.numbering.profile_nw import _fix_heavy_fwr4_anchor
        from gracer.numbering.profiles import Profile
        from gracer.numbering.schemes import number_imgt

        pssm = np.zeros((20, 128), dtype=np.float32)
        pssm[:, 117:] = -3.0
        pssm[[_AA_IDX[c] for c in "WGQGTLVTVSS"], np.arange(117, 128)] = 3.0
        prof = Profile("Homo_sapiens_H", 128, pssm, None, "Homo sapiens", "H")
        seq = VH[: VH.index("WGQGT")] + "WGRSWG" + fwr4 + "ASTKGP"
        anchor = seq.index("WGRS")
        sv = StateVector.from_pairs(
            [((117 - anchor + 1 + i, "m"), i) for i in range(anchor)]
            + [((118 + k, "m"), anchor + k) for k in range(11)]
        )
        numbering, _start, end = number_imgt(_fix_heavy_fwr4_anchor(sv, seq, prof), seq)
        assert "".join(aa for p, aa in numbering if p[0] >= 118) == numbered
        assert end == anchor + 5 + len(numbered)

    @pytest.mark.offline
    def test_heavy_fwr4_reanchor_keeps_an_fwr4_longer_than_its_states(self):
        """A 12-residue FWR4 (an indel in J) behind a CDR3-internal WG.GT:
        the re-anchor lays 11 residues on 118-128 and keeps the twelfth as an
        insertion after 128 rather than dropping it from the domain."""
        from gracer.numbering import StateVector
        from gracer.numbering.profile_nw import _fix_heavy_fwr4_anchor
        from gracer.numbering.profiles import Profile
        from gracer.numbering.schemes import number_imgt

        prof = Profile("Homo_sapiens_H", 128, np.zeros((20, 128)), None, "Homo sapiens", "H")
        fwr4 = "WGQGTTLVTVSS"
        seq = VH[: VH.index("WGQGT")] + "WGKGT" + fwr4
        anchor = seq.index("WGKGT")
        sv = StateVector.from_pairs(
            [((117 - anchor + 1 + i, "m"), i) for i in range(anchor)]
            + [((118 + k, "m"), anchor + k) for k in range(5)]
            + [((123, "i"), anchor + 5 + k) for k in range(6)]
            + [((123 + k, "m"), anchor + 11 + k) for k in range(6)]
        )
        numbering, _start, end = number_imgt(_fix_heavy_fwr4_anchor(sv, seq, prof), seq)
        numbered = [(p, aa) for p, aa in numbering if p[0] >= 118 and aa != "-"]
        assert "".join(aa for _, aa in numbered) == fwr4
        assert numbered[-1][0] == (128, "A")
        assert end == len(seq) - 1

    @pytest.mark.offline
    def test_heavy_fwr4_reanchor_takes_the_last_overlapping_motif(self):
        """A CDR3 ending in WG before a J reading WGTGT gives WGWGTGT: its
        first W-G-x-G-T hit starts at the CDR3's WG, which the re-anchor took
        for FWR4 and so left the path alone."""
        from gracer.numbering import StateVector
        from gracer.numbering.profile_nw import _fix_heavy_fwr4_anchor
        from gracer.numbering.profiles import Profile
        from gracer.numbering.schemes import number_imgt

        prof = Profile("Homo_sapiens_H", 128, np.zeros((20, 128)), None, "Homo sapiens", "H")
        fwr4 = VH.index("WGQGT")
        seq = VH[:fwr4] + "WGWGTGT" + VH[fwr4 + 5 :]
        anchor = seq.index("WGWGTGT")
        sv = StateVector.from_pairs(
            [((117 - anchor + 1 + i, "m"), i) for i in range(anchor)]
            + [((118, "m"), anchor), ((119, "m"), anchor + 1)]
            + [((120, "i"), anchor + 2), ((120, "i"), anchor + 3)]
            + [((120 + k, "m"), anchor + 4 + k) for k in range(9)]
        )
        numbering, _start, _end = number_imgt(_fix_heavy_fwr4_anchor(sv, seq, prof), seq)
        numbered = [(p, aa) for p, aa in numbering if p[0] >= 118]
        assert "".join(aa for _, aa in numbered) == seq[anchor + 2 :][:11]
        assert all(ins == " " for (_, ins), _ in numbered)

    @pytest.mark.offline
    def test_heavy_fwr4_reanchor_does_not_extend_a_path_that_ended_early(self):
        """A truncated FWR4 before a linker: the path stops at 126, so it is
        laid out again but not lengthened into the linker."""
        from gracer.numbering import StateVector
        from gracer.numbering.profile_nw import _fix_heavy_fwr4_anchor
        from gracer.numbering.profiles import Profile
        from gracer.numbering.schemes import number_imgt

        prof = Profile("Homo_sapiens_H", 128, np.ones((20, 128)), None, "Homo sapiens", "H")
        seq = VH[: VH.index("WGQGT")] + "WGRSWGWGQGTTV" + "GGGGS" * 2
        anchor, w = seq.index("WGRS"), seq.index("WGQGT")
        sv = StateVector.from_pairs(
            [((117 - anchor + 1 + i, "m"), i) for i in range(anchor)]
            + [((118, "m"), anchor), ((119, "m"), anchor + 1)]
            + [((120, "i"), anchor + 2 + k) for k in range(4)]
            + [((120 + k, "m"), w + k) for k in range(7)]
        )
        numbering, _start, end = number_imgt(_fix_heavy_fwr4_anchor(sv, seq, prof), seq)
        assert "".join(aa for p, aa in numbering if p[0] >= 118) == "WGQGTTV"
        assert end == w + 6
