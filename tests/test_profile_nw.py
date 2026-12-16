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

from gracer import number, stream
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
    def test_pssm_shape_matches_hmm_length(self):
        for p in _get_profiles():
            assert p.pssm.shape == (20, p.M), f"bad pssm shape for {p.name}"
            assert p.gaps.ins_open.shape == (p.M,)
            assert p.gaps.del_ext.shape == (p.M,)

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
    def test_antibody_path_invariants(self):
        """Positive finite score; valid states; matches and residues ascending;
        no residue skipped inside the aligned span."""
        score, states = _profile_nw(_encode(VH), _h_profile())
        assert np.isfinite(score) and score > 0
        pairs = states.pairs()
        assert pairs
        for (j, state_type), seq_idx in pairs:
            assert state_type in ("m", "i", "d"), f"unexpected state type {state_type!r}"
            assert j >= 1, "HMM position must be 1-indexed"
            if state_type == "d":
                assert seq_idx is None, "deletion should have seq_idx=None"
            else:
                assert seq_idx is not None and seq_idx >= 0
        match_pos = [j for (j, st), _ in pairs if st == "m"]
        assert match_pos == sorted(match_pos)
        assert len(match_pos) == len(set(match_pos)), "duplicate match positions"
        used = [si for _, si in pairs if si is not None]
        assert used == sorted(used)
        # C-terminal residues may not be consumed; check there are no internal gaps.
        assert used == list(range(used[0], used[-1] + 1)), "gap in covered sequence positions"

    def test_antibody_scores_higher_than_lysozyme(self):
        prof = _h_profile()
        vh_score, _ = _profile_nw(_encode(VH), prof)
        lyz_score, _ = _profile_nw(_encode(LYSOZYME), prof)
        assert vh_score > lyz_score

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
        _, svs, descs, score = _process_sequence(VH, self._all_profiles(), score_threshold=10)
        assert len(svs) == 1
        assert descs[0]["chain_type"] == "H"
        assert score > 10
        required = {"id", "chain_type", "species", "evalue", "bitscore", "query_start", "query_end"}
        assert required <= descs[0].keys()
        for (pos, state_type), seq_idx in svs[0].pairs():
            assert isinstance(pos, int)
            assert state_type in ("m", "i", "d")
            assert seq_idx is None or isinstance(seq_idx, int)

    def test_vl_identified_as_light_chain(self):
        _, svs, descs, _ = _process_sequence(VL, self._all_profiles(), score_threshold=10)
        assert len(svs) == 1
        assert descs[0]["chain_type"] in ("K", "L")

    def test_lysozyme_rejected(self):
        hit_table, svs, _, _ = _process_sequence(LYSOZYME, self._all_profiles(), score_threshold=80)
        assert svs == []
        assert hit_table == []

    def test_top_score_is_kept_when_no_hit_clears_the_threshold(self):
        """top_score is the best score before the threshold, as on hmmer."""
        accepted = _process_sequence(VH, self._all_profiles(), score_threshold=10)[3]
        hits, svs, _, below = _process_sequence(
            VH, self._all_profiles(), score_threshold=accepted + 1
        )
        assert svs == [] and hits == []
        assert below == accepted


# ── Batch runner interface ─────────────────────────────────────────────────────


class TestRunProfileNW:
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
        scfv = VH + _LINKER + VL
        assert self._buckets([scfv], self._all()) == [None]

    def test_threads_match_serial(self):
        seqs = [VH, VL, LYSOZYME] * 4
        assert self._buckets(seqs, self._all(), ncpu=3) == self._buckets(seqs, self._all())

    def test_bucket_profiles_none_for_single_bucket(self):
        # One species: the test database's alpaca IGH would make two in H.
        assert bucket_profiles(get_filtered_profiles(["Homo sapiens"], {"H"})) is None
        assert bucket_profiles(get_filtered_profiles(None, {"H"})) is not None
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
        seqs = [VH, VL, LYSOZYME, VH + _LINKER + VL, "", "VH*"]
        expected = predict_scan_targets(seqs, profiles)
        # profile_nw is loaded here, so force the numpy path explicitly.
        monkeypatch.setattr(profiles_mod, "_numba_scorer_loaded", lambda: False)
        monkeypatch.setattr(profiles_mod, "_numpy_cells_spent", 0)
        assert scan_targets(seqs, profiles) == expected
        # The scFv is over _PRECLASS_MAX_LEN, so it is not scored or charged.
        scored = [s for s in seqs if len(s) <= profiles_mod._PRECLASS_MAX_LEN]
        assert len(scored) == len(seqs) - 1
        assert profiles_mod._numpy_cells_spent == sum(map(len, scored)) * len(profiles)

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

    def test_stream_yields_correct_chain_types(self):
        results = list(stream([VH, VL], backend="nw"))
        assert len(results) == 2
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

    @staticmethod
    def _reanchor(seq: str, anchor: int, fwr4_path: list, pssm: np.ndarray):
        """IMGT numbering of ``seq`` after the heavy FWR4 re-anchor, on a path
        matching every residue before ``anchor`` up to 117, then ``fwr4_path``."""
        from gracer.numbering import StateVector
        from gracer.numbering.profile_nw import _fix_heavy_fwr4_anchor
        from gracer.numbering.profiles import Profile
        from gracer.numbering.schemes import number_imgt

        prof = Profile("Homo_sapiens_H", 128, pssm, None, "Homo sapiens", "H")
        sv = StateVector.from_pairs(
            [((117 - anchor + 1 + i, "m"), i) for i in range(anchor)] + fwr4_path
        )
        return number_imgt(_fix_heavy_fwr4_anchor(sv, seq, prof), seq)

    @pytest.mark.offline
    @pytest.mark.parametrize(
        "fwr4,numbered",
        [("WGQGTLVTVSS", "WGQGTLVTVSS"), ("WGQGTLVTVS", "WGQGTLVTVS")],
    )
    def test_heavy_fwr4_reanchor_recovers_only_residues_that_score(self, fwr4, numbered):
        """The residues the misplaced anchor pushed past 128 are taken back
        while they score, so a short FWR4 does not take CH1's A as 128."""
        pssm = np.zeros((20, 128), dtype=np.float32)
        pssm[:, 117:] = -3.0
        pssm[[_AA_IDX[c] for c in "WGQGTLVTVSS"], np.arange(117, 128)] = 3.0
        seq = VH[: VH.index("WGQGT")] + "WGRSWG" + fwr4 + "ASTKGP"
        anchor = seq.index("WGRS")
        path = [((118 + k, "m"), anchor + k) for k in range(11)]
        numbering, _start, end = self._reanchor(seq, anchor, path, pssm)
        assert "".join(aa for p, aa in numbering if p[0] >= 118) == numbered
        assert end == anchor + 5 + len(numbered)

    @pytest.mark.offline
    def test_heavy_fwr4_reanchor_keeps_an_fwr4_longer_than_its_states(self):
        """A 12-residue FWR4 (an indel in J) behind a CDR3-internal WG.GT:
        the re-anchor lays 11 residues on 118-128 and keeps the twelfth as an
        insertion after 128 rather than dropping it from the domain."""
        fwr4 = "WGQGTTLVTVSS"
        seq = VH[: VH.index("WGQGT")] + "WGKGT" + fwr4
        anchor = seq.index("WGKGT")
        path = (
            [((118 + k, "m"), anchor + k) for k in range(5)]
            + [((123, "i"), anchor + 5 + k) for k in range(6)]
            + [((123 + k, "m"), anchor + 11 + k) for k in range(6)]
        )
        numbering, _start, end = self._reanchor(seq, anchor, path, np.zeros((20, 128)))
        numbered = [(p, aa) for p, aa in numbering if p[0] >= 118 and aa != "-"]
        assert "".join(aa for _, aa in numbered) == fwr4
        assert numbered[-1][0] == (128, "A")
        assert end == len(seq) - 1

    @pytest.mark.offline
    def test_heavy_fwr4_reanchor_takes_the_last_overlapping_motif(self):
        """A CDR3 ending in WG before a J reading WGTGT gives WGWGTGT: its
        first W-G-x-G-T hit starts at the CDR3's WG, which the re-anchor took
        for FWR4 and so left the path alone."""
        fwr4 = VH.index("WGQGT")
        seq = VH[:fwr4] + "WGWGTGT" + VH[fwr4 + 5 :]
        anchor = seq.index("WGWGTGT")
        path = (
            [((118, "m"), anchor), ((119, "m"), anchor + 1)]
            + [((120, "i"), anchor + 2), ((120, "i"), anchor + 3)]
            + [((120 + k, "m"), anchor + 4 + k) for k in range(9)]
        )
        numbering, _start, _end = self._reanchor(seq, anchor, path, np.zeros((20, 128)))
        numbered = [(p, aa) for p, aa in numbering if p[0] >= 118]
        assert "".join(aa for _, aa in numbered) == seq[anchor + 2 :][:11]
        assert all(ins == " " for (_, ins), _ in numbered)

    @pytest.mark.offline
    def test_heavy_fwr4_reanchor_does_not_extend_a_path_that_ended_early(self):
        """A truncated FWR4 before a linker: the path stops at 126, so it is
        laid out again but not lengthened into the linker."""
        seq = VH[: VH.index("WGQGT")] + "WGRSWGWGQGTTV" + "GGGGS" * 2
        anchor, w = seq.index("WGRS"), seq.index("WGQGT")
        path = (
            [((118, "m"), anchor), ((119, "m"), anchor + 1)]
            + [((120, "i"), anchor + 2 + k) for k in range(4)]
            + [((120 + k, "m"), w + k) for k in range(7)]
        )
        numbering, _start, end = self._reanchor(seq, anchor, path, np.ones((20, 128)))
        assert "".join(aa for p, aa in numbering if p[0] >= 118) == "WGQGTTV"
        assert end == w + 6


@pytest.mark.parametrize("tail", ["A", "AS", "AST"])
@pytest.mark.parametrize("light", [False, True])
def test_residues_past_a_complete_fr4_are_not_fr4_insertions(tail, light):
    # A read ending 1-3 residues into the constant region: the C-terminal
    # flank policy used to stretch the alignment over them as insertions
    # after the last state (128A), where hmmer leaves them out of the domain.
    seq = (VL if light else VH) + tail
    nw, hmmer = (
        number([seq], backend=b, ncpu=1, species=["Homo sapiens"])[0].domains[0]
        for b in ("nw", "hmmer")
    )
    assert nw.end == hmmer.end == len(seq) - len(tail) - 1
    assert nw.numbering[-1] == hmmer.numbering[-1]


class TestJitCompileNotice:
    """Any cached index of any kernel counted as a warm cache, so the hmmer
    pre-classifier's index hid the first nw run's compile, as did a stale
    index or one for another Python."""

    @pytest.fixture
    def cache(self, tmp_path, monkeypatch):
        import gracer.numbering.profile_nw as nw

        monkeypatch.setattr(nw, "_JIT_CACHE_DIR", tmp_path)
        monkeypatch.setattr(nw, "_jit_checked", set())
        monkeypatch.delenv("NUMBA_CACHE_DIR", raising=False)
        return tmp_path

    @staticmethod
    def _index(cache, kernel, *, stale=False, tag=None):
        import os
        import sys
        from pathlib import Path

        import gracer.numbering.profile_nw as nw

        tag = tag or f"py{sys.version_info.major}{sys.version_info.minor}"
        path = cache / f"profile_nw.{kernel}-400.{tag}.nbi"
        path.write_bytes(b"")
        source = Path(nw.__file__).stat().st_mtime
        when = source - 60 if stale else source + 60
        os.utime(path, (when, when))

    @pytest.mark.parametrize(
        "present",
        [
            [],
            [("_ungapped_scores_batch", {})],
            [("_nw_jit", {"stale": True})],
            [("_nw_jit", {"tag": "py200"})],
        ],
        ids=["empty", "other_kernel_only", "stale", "other_python"],
    )
    def test_cold_kernel_is_announced(self, cache, capsys, present):
        from gracer.numbering.profile_nw import _maybe_notify_jit_compile

        for kernel, kw in present:
            self._index(cache, kernel, **kw)
        _maybe_notify_jit_compile("_nw_jit")
        assert "compiling numba kernels" in capsys.readouterr().err

    def test_warm_kernel_is_silent_and_each_kernel_is_checked_once(self, cache, capsys):
        from gracer.numbering.profile_nw import _maybe_notify_jit_compile

        self._index(cache, "_nw_jit")
        _maybe_notify_jit_compile("_nw_jit")
        assert capsys.readouterr().err == ""
        _maybe_notify_jit_compile("_ungapped_scores_batch")
        _maybe_notify_jit_compile("_ungapped_scores_batch")
        assert capsys.readouterr().err.count("compiling numba kernels") == 1

    def test_numba_cache_dir_is_where_it_looks(self, cache, tmp_path, capsys, monkeypatch):
        """With NUMBA_CACHE_DIR set (the Docker image sets it), numba caches in
        a subdirectory there, and the in-tree __pycache__ is not read: looking
        only in-tree announced a compile on every warm run."""
        from gracer.numbering.profile_nw import _maybe_notify_jit_compile

        user = tmp_path / "user"
        (user / "numbering_abc").mkdir(parents=True)
        monkeypatch.setenv("NUMBA_CACHE_DIR", str(user))
        self._index(user / "numbering_abc", "_nw_jit")
        self._index(cache, "_ungapped_scores_batch")  # in-tree only
        _maybe_notify_jit_compile("_nw_jit")
        assert capsys.readouterr().err == ""
        _maybe_notify_jit_compile("_ungapped_scores_batch")
        assert "compiling numba kernels" in capsys.readouterr().err


def test_compile_kernels_caches_every_cached_kernel(tmp_path):
    """The Docker image calls compile_kernels() at build time; a cache=True
    kernel it misses compiles in every container, and fails for a user who
    cannot write the cache (review M20). Kernels are found by inspection, so
    a new one is covered without editing this test."""
    from _data import run_python

    cache = tmp_path / "numba"
    out = run_python(
        "import numba\n"
        "from gracer.numbering import profile_nw as m\n"
        "m.compile_kernels()\n"
        "ks = [n for n, f in vars(m).items() if isinstance(f, numba.core.registry.CPUDispatcher)"
        " and type(f._cache).__name__ != 'NullCache']\n"
        "print('kernels=' + ','.join(sorted(ks)))\n"
        "print('uncompiled=' + ','.join(sorted(n for n in ks if not getattr(m, n).signatures)))",
        NUMBA_CACHE_DIR=str(cache),
    )
    lines = dict(line.split("=", 1) for line in out.splitlines() if "=" in line)
    kernels = set(lines["kernels"].split(","))
    assert "_ungapped_scores_batch" in kernels and "_nw_jit" in kernels, kernels
    assert lines["uncompiled"] == ""
    cached = {p.name.split(".")[-3].rsplit("-", 1)[0] for p in cache.rglob("*.nbi")}
    assert cached == kernels


def test_unwritable_numba_cache_compiles_uncached():
    """Where numba can write no cache directory (a sandbox, a read-only
    container) it raises as a cache=True kernel is decorated, which aborted a
    default run at the point it outgrew the numpy pre-classifier. The run has
    to cross that budget to prove anything, so it is set to 0 halfway."""
    from _data import run_python

    out = run_python(
        "import contextlib, io\n"
        "from numba.core import caching\n"
        "def refuse(self):\n"
        "    raise PermissionError(1, 'Operation not permitted')\n"
        "caching._CacheLocator.ensure_cache_path = refuse\n"
        "import sys\n"
        "from gracer import number\n"
        "from gracer.numbering import profiles\n"
        f"seqs = [{VH!r}, {VL!r}]\n"
        "def run(backend):\n"
        "    results = number(seqs, backend=backend, ncpu=1)\n"
        "    return [(r.domains[0].chain_type, r.domains[0].numbering) for r in results]\n"
        "before = run('hmmer')\n"
        "assert 'gracer.numbering.profile_nw' not in sys.modules\n"
        "profiles._NUMPY_PRECLASS_BUDGET_CELLS = 0\n"
        "err = io.StringIO()\n"
        "with contextlib.redirect_stderr(err):\n"
        "    after = run('hmmer')\n"
        "    nw = run('nw')\n"
        "assert sys.modules['gracer.numbering.profile_nw']._jit_uncached\n"
        "assert 'NUMBA_CACHE_DIR' in err.getvalue(), err.getvalue()\n"
        "print(before == after, [c for c, _ in nw])"
    )
    assert out.splitlines()[-1] == "True ['H', 'K']"


def test_other_numba_errors_are_not_taken_for_an_unwritable_cache(monkeypatch):
    """Only numba's missing cache directory falls back to no cache; a retry on
    any other error would hide it."""
    import gracer.numbering.profile_nw as nw

    calls = []

    def njit(**options):
        calls.append(options)

        def decorate(func):
            raise RuntimeError("some other numba failure")

        return decorate

    monkeypatch.setattr(nw.numba, "njit", njit)
    monkeypatch.setattr(nw, "_jit_uncached", False)
    with pytest.raises(RuntimeError, match="some other numba failure"):
        nw._njit(nogil=True)(lambda: None)
    assert calls == [{"cache": True, "nogil": True}]
    assert not nw._jit_uncached
