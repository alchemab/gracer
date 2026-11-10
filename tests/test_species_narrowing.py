"""Species narrowing of the HMMER scan by the ungapped pre-classifier.

With several species in the database, each sequence is scanned only against
the species whose profile in its predicted chain bucket scores near the top.
A dropped species whose HMM would have won changes the numbering, so the rule
and the e-value bookkeeping are pinned here. The test database's only second
IG species is alpaca, for IGH alone, so the HMMER test relabels its
light-chain HMMs as another species.
"""

from __future__ import annotations

import numpy as np
import pytest
from _data import VH, VL

import gracer.numbering.hmm as hmm
from gracer.numbering.hmm import run_hmmer
from gracer.numbering.profile_nw import predict_scan_targets
from gracer.numbering.profiles import (
    _PRECLASS_SPECIES_MARGIN,
    _PRECLASS_VNAR_MARGIN,
    Profile,
    _bucket_columns,
    _decide_species,
    get_filtered_profiles,
)
from gracer.runner.workers import _narrows_scan


def _profile(species: str, chain: str) -> Profile:
    return Profile(f"{species}_{chain}", 1, np.zeros((20, 1)), None, species, chain)  # type: ignore[arg-type]


class TestDecideSpecies:
    PROFILES = [
        _profile("Homo sapiens", "H"),
        _profile("Vicugna pacos", "H"),
        _profile("Mus musculus", "H"),
        _profile("Homo sapiens", "K"),
        _profile("Mus musculus", "K"),
    ]

    def _decide(self, row, bucket):
        scores = np.array([row], dtype=np.float32)
        return _decide_species(scores, [bucket], self.PROFILES, _bucket_columns(self.PROFILES))[0]

    def test_keeps_species_within_the_margin_of_the_buckets_top(self):
        m = _PRECLASS_SPECIES_MARGIN
        got = self._decide([100, 100 - m, 100 - m - 0.5, 0, 0], "H")
        assert got == frozenset({"Homo sapiens", "Vicugna pacos"})

    def test_only_the_predicted_buckets_profiles_count(self):
        # A light profile scoring above every heavy one does not set the top.
        got = self._decide([100, 90, 50, 200, 200], "H")
        assert got == frozenset({"Homo sapiens", "Vicugna pacos"})

    def test_shark_vnar_species_get_the_tighter_margin(self):
        profiles = [
            _profile("Homo sapiens", "H"),
            _profile("Mus musculus", "H"),
            _profile("Ginglymostoma cirratum", "H"),
        ]
        cut = (_PRECLASS_SPECIES_MARGIN + _PRECLASS_VNAR_MARGIN) / 2
        scores = np.array([[100, 100 - cut, 100 - cut]], dtype=np.float32)
        (got,) = _decide_species(scores, ["H"], profiles, _bucket_columns(profiles))
        assert got == frozenset({"Homo sapiens", "Mus musculus"})

    def test_buckets_with_equal_masks_keep_their_own_species(self):
        # Two buckets of two profiles each, different species, same keep mask
        # (first kept, second dropped): each must get its own bucket's species,
        # whichever bucket a batch happens to decide first.
        profiles = [
            _profile("Homo sapiens", "H"),
            _profile("Vicugna pacos", "H"),
            _profile("Mus musculus", "K"),
            _profile("Homo sapiens", "K"),
        ]
        scores = np.array([[100, 0, 0, 0], [0, 0, 100, 0]], dtype=np.float32)
        got = _decide_species(scores, ["H", "KL"], profiles, _bucket_columns(profiles))
        assert got == [frozenset({"Homo sapiens"}), frozenset({"Mus musculus"})]

    def test_no_bucket_no_narrowing(self):
        assert self._decide([100, 100, 100, 100, 100], None) is None


def test_predict_scan_targets_on_the_test_database():
    # Human only: the test database's alpaca IGH scores within the species
    # margin of a human VH, so it would be kept beside human in H.
    profiles = get_filtered_profiles(["Homo sapiens"], None)
    hs = frozenset({"Homo sapiens"})
    assert predict_scan_targets([VH, VL], profiles) == [("H", hs), ("KL", hs)]


def test_one_species_in_one_bucket_does_not_narrow():
    profiles = get_filtered_profiles(["Homo sapiens"], None)
    assert not _narrows_scan(profiles, {"H"})
    assert _narrows_scan(profiles, {"H", "K", "L"})
    # The test database's alpaca IGH makes two species in H.
    assert _narrows_scan(get_filtered_profiles(None, None), {"H"})
    two_species = [_profile("Homo sapiens", "H"), _profile("Mus musculus", "H")]
    assert _narrows_scan(two_species, {"H"})
    # One bucket and one species loaded (an alpaca-only build): the default
    # restrict spans every bucket, but there is no HMM to drop.
    assert not _narrows_scan([_profile("Vicugna pacos", "H")], set("HKLABGD"))


@pytest.fixture
def light_chains_as_another_species(monkeypatch):
    real = hmm._split_hmm_name

    def split(name):
        species, chain = real(name)
        return ("Fakeus fakeus" if chain in "KL" else species), chain

    monkeypatch.setattr(hmm, "_split_hmm_name", split)


def test_narrowed_scan_keeps_the_full_scans_evalue(light_chains_as_another_species):
    ig = frozenset({"H", "K", "L"})
    # Threshold 0 so the light-chain HMMs' hits on a VH show in the hit table.
    (full,) = run_hmmer([("vh", VH)], restrict=ig, score_threshold=0)
    (narrow,) = run_hmmer(
        [("vh", VH)], restrict=ig, score_threshold=0, scan_species=frozenset({"Homo sapiens"})
    )
    # The light-chain HMMs were not scanned...
    assert len(narrow[0]) < len(full[0])
    # ...but Z is still the three-HMM set's, so the domain is unchanged.
    assert narrow[2][0]["evalue"] == full[2][0]["evalue"]
    assert narrow[2][0]["bitscore"] == full[2][0]["bitscore"]
    assert narrow[1][0].data.tolist() == full[1][0].data.tolist()


def test_chain_narrowed_grouped_scan_keeps_the_full_scans_evalue():
    """The grouped scan narrows a VH to the heavy bucket; Z must still count
    every chain the user asked for."""
    from gracer.runner.workers import _run_hmmer_grouped

    ig = frozenset({"H", "K", "L"})
    (full,) = run_hmmer([("vh", VH)], restrict=ig)
    (narrow,) = _run_hmmer_grouped(
        [("vh", VH)], [("H", frozenset({"Homo sapiens"}))], ig, 1, 80, None
    )
    assert narrow[2][0]["evalue"] == full[2][0]["evalue"]
    assert narrow[1][0].data.tolist() == full[1][0].data.tolist()


def test_an_empty_species_narrowing_falls_back_to_the_bucket_only(
    light_chains_as_another_species,
):
    """A light-bucket read whose kept species has no light HMM scans the light
    set, not every chain the user asked for."""
    ig = frozenset({"H", "K", "L"})
    (narrow,) = run_hmmer(
        [("vh", VH)],
        restrict=ig,
        score_threshold=0,
        scan_species=frozenset({"Homo sapiens"}),
        scan_chains=frozenset({"K", "L"}),
    )
    assert narrow[0]
    assert {hmm._split_hmm_name(str(h["id"]))[1] for h in narrow[0]} <= {"K", "L"}


def test_a_narrowing_that_leaves_nothing_scans_everything(light_chains_as_another_species):
    (full,) = run_hmmer([("vh", VH)], restrict={"H"})
    (narrow,) = run_hmmer([("vh", VH)], restrict={"H"}, scan_species=frozenset({"Fakeus fakeus"}))
    assert narrow[2][0]["evalue"] == full[2][0]["evalue"]
