import typer

from gracer.cli.common import _console, _die, _err, app
from gracer.paths import GRACER_DIR

_EXAMPLE_FASTA = GRACER_DIR / "example_data" / "OAS_Jaffe2022_subset.fasta"

# Per-sequence expected values: (sequence_id, expected_locus, expected_v_gene_prefix)
# v_gene_prefix matches the first two dash-separated components of the v_call
# (e.g. "IGHV1-2" matches "IGHV1-2*06"). This level is stable across allele updates.
_VALIDATE_EXPECTED: list[tuple[str, str, str]] = [
    ("Jaffe2022_1_VH", "IGH", "IGHV1-2"),
    ("Jaffe2022_1_VL", "IGL", "IGLV3-25"),
    ("Jaffe2022_2_VH", "IGH", "IGHV3-74"),
    ("Jaffe2022_2_VL", "IGK", "IGKV2-28"),
    ("Jaffe2022_3_VH", "IGH", "IGHV3-23"),
    ("Jaffe2022_3_VL", "IGL", "IGLV2-23"),
    ("Jaffe2022_4_VH", "IGH", "IGHV3-33"),
    ("Jaffe2022_4_VL", "IGL", "IGLV2-23"),
    ("Jaffe2022_5_VH", "IGH", "IGHV1-2"),
    ("Jaffe2022_5_VL", "IGL", "IGLV1-51"),
]


@app.command(
    "validate",
    context_settings={"help_option_names": ["-h", "--help"]},
)
def validate() -> None:
    """Run bundled example sequences and verify expected output.

    Useful for checking that the install and the built database work end-to-end.
    """
    from Bio import SeqIO

    from gracer.annotation.germline import _ensure_loaded, all_germlines
    from gracer.exceptions import GracerError
    from gracer.germline_db.builder.config import (
        interrupted_install_message,
        missing_database_message,
    )
    from gracer.loci import CHAIN_TYPE_TO_LOCUS
    from gracer.paths import DB_DIR, HMM_DIR, INSTALL_MARKER
    from gracer.runner.core import number

    # The germline check below would otherwise read a half-swapped database.
    if INSTALL_MARKER.exists():
        _die(interrupted_install_message(DB_DIR))
    if not (HMM_DIR / "germline.hmm").exists():
        _die(missing_database_message(DB_DIR))
    # The example set is human heavy, kappa and lambda chains: a database
    # without human IG fails every check, so say why instead.
    _ensure_loaded()
    human_v = {c for c, by_sp in all_germlines.get("V", {}).items() if "Homo sapiens" in by_sp}
    missing = sorted({"H", "K", "L"} - human_v)
    if missing:
        loci = ", ".join(CHAIN_TYPE_TO_LOCUS[c] for c in missing)
        _die(
            "validate numbers human antibody sequences, but the database at "
            f"{DB_DIR} has no human {loci} germlines. Add them with "
            "`gracer db build --preset antibody` (combine presets by repeating "
            "--preset, e.g. --preset antibody --preset tcr)."
        )

    _console.print("Running validation on bundled OAS Jaffe 2022 example sequences...")

    seqs: list[str] = []
    seq_ids: list[str] = []
    for rec in SeqIO.parse(str(_EXAMPLE_FASTA), "fasta"):
        seq_ids.append(rec.id)
        seqs.append(str(rec.seq))

    try:
        results = number(seqs, scheme="imgt", assign_germline=True)
    except GracerError as exc:
        _die(str(exc))

    failures: list[str] = []
    if len(seq_ids) != len(_VALIDATE_EXPECTED):
        # zip would stop at the shorter list and leave the rest unchecked.
        failures.append(
            f"example FASTA has {len(seq_ids)} sequences, expected {len(_VALIDATE_EXPECTED)}"
        )
    for (expected_id, expected_locus, expected_v_prefix), result, sid in zip(
        _VALIDATE_EXPECTED, results, seq_ids
    ):
        if sid != expected_id:
            failures.append(f"ID mismatch: got {sid!r}, expected {expected_id!r}")
            continue

        if not result.domains:
            failures.append(f"{sid}: no domains annotated")
            continue

        dom = result.domains[0]
        locus = CHAIN_TYPE_TO_LOCUS.get(dom.chain_type, dom.chain_type)
        if locus != expected_locus:
            failures.append(f"{sid}: locus {locus!r} != expected {expected_locus!r}")

        v_call = dom.v_call
        if v_call is None:
            failures.append(f"{sid}: no v_call assigned")
        else:
            v_gene = v_call.split("*")[0]
            if v_gene != expected_v_prefix:
                failures.append(
                    f"{sid}: v_call {v_call!r} does not match expected prefix {expected_v_prefix!r}"
                )

    if failures:
        _err.print("[bold red]VALIDATION FAILED[/bold red]")
        for msg in failures:
            _err.print(f"  [red]✗[/red] {msg}")
        raise typer.Exit(1)
    else:
        _console.print(
            f"[bold green]VALIDATION PASSED[/bold green] — "
            f"all {len(_VALIDATE_EXPECTED)} sequences annotated with expected locus and V gene"
        )
