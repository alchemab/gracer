"""Test inputs shared across modules: the bundled FASTA corpus, the ANARCI
reference snapshots, and the handful of sequences most tests are built on.

pytest's default ``prepend`` import mode puts ``tests/`` on ``sys.path``, so a
test module imports this as ``from _data import ...``.
"""

from __future__ import annotations

import json
from pathlib import Path

TESTS_DIR = Path(__file__).parent
SEQUENCES_DIR = TESTS_DIR / "test_sequences"
ANARCI_OUTPUT_DIR = TESTS_DIR / "anarci_output"


def parse_fasta(path: Path) -> list[tuple[str, str]]:
    """``(header, sequence)`` pairs in file order; the header excludes ``>``."""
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


def corpus_sequence(stem: str, chain: str) -> str:
    """One chain (``vh``/``vl``/...) of a ``test_sequences/<stem>.fasta`` file."""
    return dict(parse_fasta(SEQUENCES_DIR / f"{stem}.fasta"))[chain]


def load_reference_numbering(json_path: Path) -> list[list[tuple[tuple[int, str], str]]]:
    """ANARCI JSON snapshot → list of domains, each a list of ((pos, ins), aa).

    ANARCI numbers every position from 1, marking those before the first
    residue with '-'. gracer leaves positions it did not observe out (issue
    13), so the snapshot's leading and trailing '-' entries are dropped to
    compare like with like; gaps between residues are kept."""
    data = json.loads(json_path.read_text())
    domains_raw = data[0][0]  # data[0] = sequence entry, data[0][0] = domain list
    out = []
    for domain in domains_raw:
        numbering = [((pos, ins), aa) for (pos, ins), aa in domain[0]]
        residues = [i for i, (_p, aa) in enumerate(numbering) if aa != "-"]
        out.append(numbering[residues[0] : residues[-1] + 1] if residues else [])
    return out


def load_snapshot(name: str, scheme: str = "imgt") -> list[list[tuple[tuple[int, str], str]]]:
    """The ANARCI snapshot ``anarci_output/<name>[_<scheme>]_anarci_output.json``,
    loaded as :func:`load_reference_numbering` does. IMGT snapshots predate the
    per-scheme ones and carry no scheme suffix."""
    suffix = "" if scheme == "imgt" else f"_{scheme}"
    return load_reference_numbering(ANARCI_OUTPUT_DIR / f"{name}{suffix}_anarci_output.json")


# Pembrolizumab VH/VL: the default antibody pair for tests that just need a
# heavy and a light chain.
VH = corpus_sequence("pembrolizumab", "vh")
VL = corpus_sequence("pembrolizumab", "vl")
# Human lysozyme C: the non-antibody negative control.
LYSOZYME = parse_fasta(SEQUENCES_DIR / "human_lysozyme_c.fasta")[0][1]
# Bovine ultralong VH domains (PDB SEQRES, trimmed to the VH), with IMGT CDR3s
# of 61 and 63 residues: either side of the 62 that Chothia/Kabat/Martin can
# number on H100 with the A-Z and AA-ZZ insertion codes.
BOV2_VH = (
    "QVQLRESGPSLVKPSQTLSLTCTASGFSLSDKAVGWVRQAPGKALEWLGSIDTGGNAGYNPGLKSRLSITQDNSKSQVSLSVST"
    "VTTEDSATYYCTTVQQKTKKSCPDGYTYDCGAARRTCCSRYDFCGYSMYARADWDWYCTANYINTYEFYVDAWGQGLLVTVSS"
)
BLV1H12_VH = (
    "QVQLRESGPSLVKPSQTLSLTCTASGFSLSDKAVGWVRQAPGKALEWLGSIDTGGNTGYNPGLKSRLSITKDNSKSQVSLSVSS"
    "VTTEDSATYYCTSVHQETKKYQSCPDGYRERSDCSNRPACGTSDCCRVSVFGNCLTTLPVSYSYTYNYEWHVDVWGQGLLVTVSS"
)


def point_mutants(seq: str, motif: str, n: int, offset: int = 2) -> list[str]:
    """``n`` distinct variants of ``seq``, each substituting the residue
    ``offset`` places into ``motif`` (at most 20, one per amino acid)."""
    i = seq.index(motif) + offset
    return [seq[:i] + aa + seq[i + 1 :] for aa in "ACDEFGHIKLMNPQRSTVWY"[:n]]
