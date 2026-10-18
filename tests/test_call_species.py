"""``*_call_species`` names the species of every allele in ``*_call``."""

from __future__ import annotations

from _data import VH

from gracer import number
from gracer.annotation.germline import GermlineHit

HS, VP = "Homo sapiens", "Vicugna pacos"


def test_a_tie_across_species_lists_both_scored_species_first():
    hit = GermlineHit(VP, "IGHV3S1*01", 0.9, [(HS, "IGHV3-23*01"), (VP, "IGHV3S1*01")])
    assert hit.call == "IGHV3-23*01,IGHV3S1*01"
    assert hit.call_species == f"{VP},{HS}"


def test_one_species():
    tied = [(HS, "IGHV3-23*01"), (HS, "IGHV3-23*04")]
    assert GermlineHit(HS, "IGHV3-23*01", 0.9, tied).call_species == HS
    assert GermlineHit(HS, "IGHV3-23*01", 0.9, []).call_species == HS


def test_reaches_the_result_and_the_table():
    results = number([VH], assign_germline=True)
    assert results[0].v_call_species == HS
    assert results.to_pandas()["v_call_species"].tolist() == [HS]
