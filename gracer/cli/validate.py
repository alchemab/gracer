import typer

from gracer.cli.common import _console, _err, _gracer_DIR, app

_EXAMPLE_FASTA = _gracer_DIR / "example_data" / "OAS_Jaffe2022_subset.fasta"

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

    from gracer.runner import run_gracer

    _console.print("Running validation on bundled OAS Jaffe 2022 example sequences...")

    seqs: list[str] = []
    seq_ids: list[str] = []
    for rec in SeqIO.parse(str(_EXAMPLE_FASTA), "fasta"):
        seq_ids.append(rec.id)
        seqs.append(str(rec.seq))

    results = run_gracer(seqs, scheme="imgt", assign_germline=True)

    failures: list[str] = []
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
        from gracer.annotation.output import _CHAIN_TYPE_TO_LOCUS
        locus = _CHAIN_TYPE_TO_LOCUS.get(dom.chain_type, dom.chain_type)
        if locus != expected_locus:
            failures.append(f"{sid}: locus {locus!r} != expected {expected_locus!r}")

        v_hit = dom.germlines.get("v_gene")
        if v_hit is None:
            failures.append(f"{sid}: no v_call assigned")
        else:
            v_call = v_hit.call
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
