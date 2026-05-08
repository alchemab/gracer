from pathlib import Path
from unittest.mock import patch

import pytest
from airrnarci import run_airrnarci, SequenceResult, SequenceError, DatabaseError

TESTS_DIR = Path(__file__).parent


def _parse_fasta(path: Path) -> list[tuple[str, str]]:
    entries: list[tuple[str, str]] = []
    name, seq_parts = None, []
    for line in path.read_text().splitlines():
        if line.startswith(">"):
            if name is not None:
                entries.append((name, "".join(seq_parts)))
            name, seq_parts = line[1:], []
        else:
            seq_parts.append(line.strip())
    if name is not None:
        entries.append((name, "".join(seq_parts)))
    return entries


_all_entries: list[tuple[str, str, str]] = []
for _fasta in sorted((TESTS_DIR / "test_sequences").glob("*.fasta")):
    for _header, _seq in _parse_fasta(_fasta):
        _all_entries.append((_fasta.stem, _header, _seq))

SEQUENCES = [seq for _, _, seq in _all_entries]

_LYSOZYME_INDICES = [i for i, (stem, _, _) in enumerate(_all_entries) if stem == "human_lysozyme_c"]
_ANTIBODY_INDICES = [i for i in range(len(_all_entries)) if i not in set(_LYSOZYME_INDICES)]
_VL_INDICES = [i for i, (_, header, _) in enumerate(_all_entries) if header == "vl"]


def test_run_airrnarci_returns_one_result_per_sequence():
    results = run_airrnarci(SEQUENCES, scheme="imgt")
    assert len(results) == len(SEQUENCES)


def test_run_airrnarci_result_types():
    results = run_airrnarci(SEQUENCES, scheme="imgt")
    assert all(isinstance(r, SequenceResult) for r in results)


@pytest.mark.parametrize("backend", ["hmmer", "profile_nw"])
def test_run_airrnarci_antibody_sequences_numbered(backend):
    results = run_airrnarci(SEQUENCES, scheme="imgt", backend=backend)
    for i in _ANTIBODY_INDICES:
        stem, header, _ = _all_entries[i]
        assert len(results[i].domains) >= 1, (
            f"{stem} {header} should have at least one domain (backend={backend})"
        )


@pytest.mark.parametrize("backend", ["hmmer", "profile_nw"])
def test_run_airrnarci_lysozyme_not_numbered(backend):
    results = run_airrnarci(SEQUENCES, scheme="imgt", backend=backend)
    for i in _LYSOZYME_INDICES:
        assert len(results[i].domains) == 0, (
            f"lysozyme should have no antibody domains (backend={backend})"
        )



@pytest.mark.parametrize("backend", ["hmmer", "profile_nw"])
def test_vl_numbered_with_alpaca_in_species(backend):
    """
    Regression: in ANARCI, explicitly listing alpaca in species alongside other
    species silently prevented VL (kappa/lambda) sequences from being numbered.
    This test ensures airrnarci numbers VL sequences correctly whether or not alpaca
    is present in species.
    """
    assert _VL_INDICES, "no vl test sequences found"

    vl_sequences = [_all_entries[i][2] for i in _VL_INDICES]

    results_default = run_airrnarci(
        vl_sequences,
        scheme="imgt",
        assign_germline=True,
        backend=backend,
    )
    results_with_alpaca = run_airrnarci(
        vl_sequences,
        scheme="imgt",
        assign_germline=True,
        species=["Homo sapiens", "Mus musculus", "Vicugna pacos"],
        backend=backend,
    )

    for seq_idx, entry_idx in enumerate(_VL_INDICES):
        stem, header, _ = _all_entries[entry_idx]
        assert len(results_with_alpaca[seq_idx].domains) >= 1, (
            f"{stem} {header}: VL not numbered when alpaca is in species (backend={backend})"
        )
        assert len(results_with_alpaca[seq_idx].domains) == len(results_default[seq_idx].domains), (
            f"{stem} {header}: domain count differs when alpaca is in species (backend={backend})"
        )


def test_empty_sequence_list_returns_empty():
    results = run_airrnarci([])
    assert results == []


def test_degenerate_amino_acids_do_not_raise():
    # X (any), B (Asp/Asn), Z (Glu/Gln), J (Leu/Ile) are IUPAC codes supported by HMMER
    for seq in ["MKVSX", "EVQLVBSGG", "QVQLZESGG", "QVQLJESGG"]:
        results = run_airrnarci([seq])
        assert len(results) == 1
        assert isinstance(results[0], SequenceResult)


def test_truly_invalid_amino_acids_raise_sequence_error():
    with pytest.raises(SequenceError, match="Unknown amino acid"):
        run_airrnarci(["MKVS1"])
    with pytest.raises(SequenceError, match="Unknown amino acid"):
        run_airrnarci(["EVQL*SGG"])


def test_below_threshold_sequence_returns_empty_domains():
    # lysozyme_c does not hit any antibody HMM; raising the threshold further
    # ensures even marginal hits are excluded, leaving domains empty.
    lysozyme_seq = [seq for stem, _, seq in _all_entries if stem == "human_lysozyme_c"]
    assert lysozyme_seq, "no lysozyme test sequence found"
    results = run_airrnarci(lysozyme_seq, bit_score_threshold=1e6)
    for r in results:
        assert len(r.domains) == 0


def test_missing_hmm_database_raises_database_error():
    with patch("airrnarci.hmm._get_hmms", side_effect=DatabaseError("HMM database not found")):
        with pytest.raises(DatabaseError, match="HMM database not found"):
            run_airrnarci(SEQUENCES[:1])
