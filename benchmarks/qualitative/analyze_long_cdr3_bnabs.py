"""
Long-CDR3 spot check on curated bnAb and bovine ultralong VH domains.

Compares CDR3 boundaries and heavy-chain V/J germline calls across:
  - GRACER (NW backend, HMMER backend, and --igblastp wrapper)
  - ANARCI (multi-species allowed)
  - antpack SingleChainAnnotator (IMGT)

The nine curated VH sequences (from PDB SEQRES, trimmed to VH domain) cover
three stress axes:
  - PG9/PG16/PGT121/PGT145 — HIV bnAbs with 26-33 aa CDRH3
  - VRC01/VRC03/3BNC117    — VRC01-class VH1-2 restricted, high SHM
  - BLV1H12 / BOV-2        — bovine ultralong CDRH3 (61-63 aa, cysteine knob)

Usage (from benchmarks/):
    conda run -n better_anarci python qualitative/analyze_long_cdr3_bnabs.py
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

BENCH_ROOT = Path(__file__).parent.parent
OUT_DIR = BENCH_ROOT / "qualitative" / "results" / "long_cdr3_bnabs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

VH_SEQUENCES: list[tuple[str, str, int]] = [
    # (id, VH domain, expected CDR3 length)
    ("PG9_3U2S",   "QRLVESGGGVVQPGSSLRLSCAASGFDFSRQGMHWVRQAPGQGLEWVAFIKYDGSEKYHADSVWGRLSISRDNSKDTLYLQMNSLRVEDTATYFCVREAGGPDYRNGYNYYDFYDGYYNYHYMDVWGKGTTVTVSS", 30),
    ("PG16_4DQO",  "QEQLVESGGGVVQPGGSLRLSCLASGFTFHKYGMHWVRQAPGKGLEWVALISDDGMRKYHSDSMWGRVTISRDNSKNTLYLQFSSLKVEDTAMFFCAREAGGPIWHDDVKYYDFNDGYYNYHYMDVWGKGTTVTVSS", 30),
    ("PGT121_4FQ1","QMQLQESGPGLVKPSETLSLTCSVSGASISDSYWSWIRRSPGKGLEWIGYVHKSGDTNYSPSLKSRVNLSLDTSKNQVSLSLVAATAADSGKYYCARTLHGRRIYGIVAFNEWFTYFYMDVWGNGTQVTVSS", 26),
    ("PGT145_3U1S","QVQLVQSGAEVKKPGSSVKVSCKASGNSFSNHDVHWVRQATGQGLEWMGWMSHEGDKTGLAQKFQGRVTITRDSGASTVYMELRGLTADDTAIYYCLTGSKHRLRDYFLYNEYGPNYEEWGDYLATLDVWGHGTAVTVSS", 33),
    ("VRC01_3NGB", "QVQLVQSGGQMKKPGESMRISCRASGYEFIDCTLNWIRLAPGKRPEWMGWLKPRGGAVNYARPLQGRVTMTRDVYSDTAFLELRSLTVDDTAVYFCTRGKNCDYNWDFEHWGRGTPVIVSS", 14),
    ("VRC03_3SE8", "QVQLVQSGAVIKTPGSSVKISCRASGYNFRDYSIHWVRLIPDKGFEWIGWIKPLWGAVSYARQLQGRVSMTRQLSQDPDDPDWGVAYMEFSGLTPADTAEYFCVRRGSCDYCGDFPWQYWCQGTVVVVSS", 16),
    ("3BNC117_4JPV","QVQLLQSGAAVTKPGASVRVSCEASGYNIRDYFIHWWRQAPGQGLQWVGWINPKTGQPNNPRQFQGRVSLTRHASWDFDTYSFYMDLKALRSDDTAVYFCARQRSDYWDFDVWGSGTQVTVSS", 12),
    ("BLV1H12_4K3D_bovine", "QVQLRESGPSLVKPSQTLSLTCTASGFSLSDKAVGWVRQAPGKALEWLGSIDTGGNTGYNPGLKSRLSITKDNSKSQVSLSVSSVTTEDSATYYCTSVHQETKKYQSCPDGYRERSDCSNRPACGTSDCCRVSVFGNCLTTLPVSYSYTYNYEWHVDVWGQGLLVTVSS", 63),
    ("BOV2_6E9G_bovine",    "QVQLRESGPSLVKPSQTLSLTCTASGFSLSDKAVGWVRQAPGKALEWLGSIDTGGNAGYNPGLKSRLSITQDNSKSQVSLSVSTVTTEDSATYYCTTVQQKTKKSCPDGYTYDCGAARRTCCSRYDFCGYSMYARADWDWYCTANYINTYEFYVDAWGQGLLVTVSS", 61),
]


def _write_fasta(path: Path) -> None:
    with path.open("w") as fh:
        for name, seq, _ in VH_SEQUENCES:
            fh.write(f">{name}\n{seq}\n")


def _run_gracer_variant(fasta: Path, backend: str, use_igblastp: bool = False) -> dict[str, tuple[int, str, str]]:
    """Return {seq_id: (cdr3_len, v_call, j_call)} by row order."""
    import csv
    tag = "igblastp" if use_igblastp else backend
    out = OUT_DIR / f"gracer_{tag}.tsv"
    cmd = [
        "gracer", str(fasta),
        "-a", "-R",
        "-o", str(out),
    ]
    if use_igblastp:
        cmd.append("--igblastp")
    else:
        cmd += ["--backend", backend]
    subprocess.run(cmd, check=True)
    result = {}
    with out.open() as fh:
        for i, r in enumerate(csv.DictReader(fh, delimiter="\t")):
            name = VH_SEQUENCES[i][0]
            cdr3 = r.get("cdr3_aa", "") or ""
            v_call = (r.get("v_call", "") or "").split(",")[0].split("*")[0]
            j_call = (r.get("j_call", "") or "").split(",")[0].split("*")[0]
            result[name] = (len(cdr3), v_call, j_call)
    return result


def _run_anarci() -> dict[str, tuple[int, str, str, str]]:
    """{seq_id: (cdr3_len, v_call, j_call, species)}"""
    from anarci import anarci
    inputs = [(name, seq) for name, seq, _ in VH_SEQUENCES]
    results, details, _ = anarci(
        inputs, scheme="imgt", output=False, assign_germline=True,
        allowed_species=["human", "mouse", "alpaca", "rabbit", "rat", "cow", "pig"],
    )
    out = {}
    for i, (name, _, _) in enumerate(VH_SEQUENCES):
        if results[i] is None:
            out[name] = (0, "FAIL", "FAIL", "")
            continue
        numbering, _, _ = results[i][0]
        d = details[i][0]
        species = d.get("species", "?")
        germline = d.get("germlines", {})
        v_gene = germline.get("v_gene", (("?", "?"), 0.0))[0][1]
        j_gene = germline.get("j_gene", (("?", "?"), 0.0))[0][1]
        cdr3 = "".join(aa for (pos, _ins), aa in numbering if 105 <= pos <= 117 and aa != "-")
        out[name] = (len(cdr3), v_gene, j_gene, species)
    return out


def _run_antpack() -> dict[str, tuple[int, str]]:
    """{seq_id: (cdr3_len, err_or_empty)}"""
    from antpack import SingleChainAnnotator
    ann = SingleChainAnnotator(chains=["H", "K", "L"], scheme="imgt")
    out = {}
    for name, seq, _ in VH_SEQUENCES:
        numbering, _pident, _chain, err = ann.analyze_seq(seq)
        if err:
            out[name] = (0, err)
            continue
        cdr3 = ""
        for i, pos in enumerate(numbering):
            if not pos or pos == "-":
                continue
            try:
                base = int("".join(c for c in pos if c.isdigit()))
            except ValueError:
                continue
            if 105 <= base <= 117:
                cdr3 += seq[i]
        out[name] = (len(cdr3), "")
    return out


def _fmt(n: int) -> str:
    return "FAIL" if n == 0 else str(n)


def main() -> None:
    fasta = OUT_DIR / "vh.fasta"
    _write_fasta(fasta)

    print(f">>> Running GRACER (NW backend)...", flush=True)
    g_nw = _run_gracer_variant(fasta, "nw")
    print(f">>> Running GRACER (HMMER backend)...", flush=True)
    g_hm = _run_gracer_variant(fasta, "hmmer")
    print(f">>> Running GRACER (igblastp wrapper)...", flush=True)
    g_ig = _run_gracer_variant(fasta, "nw", use_igblastp=True)
    print(f">>> Running ANARCI...", flush=True)
    an = _run_anarci()
    print(f">>> Running antpack...", flush=True)
    ap = _run_antpack()

    # Table
    header = f"\n{'Ab':<22} {'exp':>4} {'g_nw':>4} {'g_hm':>4} {'g_ig':>4} {'anarci':>6} {'antpack':>7}  V_gracer / V_anarci ({'species':<7})"
    lines = [header, "-" * len(header)]
    for name, _seq, exp_len in VH_SEQUENCES:
        v_gr = g_nw[name][1] or "-"
        v_an = an[name][1] or "-"
        sp = an[name][3]
        lines.append(
            f"{name:<22} {exp_len:>4} "
            f"{_fmt(g_nw[name][0]):>4} {_fmt(g_hm[name][0]):>4} {_fmt(g_ig[name][0]):>4} "
            f"{_fmt(an[name][0]):>6} {_fmt(ap[name][0]):>7}  "
            f"{v_gr} / {v_an} ({sp})"
        )
    summary = "\n".join(lines) + "\n"
    print(summary)

    (OUT_DIR / "summary.txt").write_text(summary)
    print(f"\n(wrote {OUT_DIR / 'summary.txt'})")


if __name__ == "__main__":
    main()
