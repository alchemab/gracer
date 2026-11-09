import sys
from enum import Enum
from pathlib import Path
from typing import Annotated

import typer
from rich.markup import escape

from gracer.cli.common import _USER_ERRORS, _die, _err, app
from gracer.cli.run import Locus, Scheme, _resolve_restrict, _resolve_species


class NumberingBackend(str, Enum):
    hmmer = "hmmer"
    nw = "nw"


@app.command(
    "renumber",
    context_settings={"help_option_names": ["-h", "--help"]},
)
def renumber(
    input_file: Annotated[
        str,
        typer.Argument(help="Structure: PDB (.pdb/.ent) or mmCIF (.cif/.mmcif), optionally .gz."),
    ],
    outfile: Annotated[
        str | None,
        typer.Option(
            "--outfile",
            "-o",
            help="Output structure, PDB or mmCIF by extension (.gz compresses). Default: stdout, in the input's format.",
            rich_help_panel="Input / Output",
        ),
    ] = None,
    map_file: Annotated[
        str | None,
        typer.Option(
            "--map",
            "-m",
            help="Also write a TSV mapping each residue of a numbered chain from its old number to its new one.",
            rich_help_panel="Input / Output",
        ),
    ] = None,
    scheme: Annotated[
        Scheme,
        typer.Option(
            "--scheme",
            "-s",
            help="Numbering scheme (TCR chains support only imgt and aho; VNAR supports only imgt).",
            rich_help_panel="Numbering",
            case_sensitive=False,
        ),
    ] = Scheme.imgt,
    restrict: Annotated[
        list[Locus] | None,
        typer.Option(
            "--restrict-locus",
            help="Restrict to AIRR locus (repeatable).",
            rich_help_panel="Numbering",
            case_sensitive=False,
        ),
    ] = None,
    restrict_species: Annotated[
        list[str] | None,
        typer.Option(
            "--restrict-species",
            help="Restrict HMM profiles to a species, e.g. 'Homo sapiens' (repeatable)",
            rich_help_panel="Numbering",
        ),
    ] = None,
    backend: Annotated[
        NumberingBackend,
        typer.Option(
            "--backend",
            help="Alignment backend: 'hmmer' (default) or 'nw' (faster).",
            rich_help_panel="Numbering",
            case_sensitive=False,
        ),
    ] = NumberingBackend.hmmer,
    score_threshold: Annotated[
        float | None,
        typer.Option(
            "--score-threshold",
            "-t",
            help="Minimum domain score (default 80 for hmmer; for nw 98 on a V domain, scaled with length).",
            rich_help_panel="Numbering",
        ),
    ] = None,
) -> None:
    """Renumber the antibody / TCR chains of a PDB or mmCIF structure.

    Residues of each numbered domain take their position under --scheme.
    Residues before the first domain count down to 0, residues after a domain
    continue past the scheme's last position, and each further domain in a
    chain (scFv) is offset by 1000. Residues the file lists as missing
    (mmCIF _pdbx_poly_seq_scheme, PDB REMARK 465) are numbered in place, so a
    gap does not shift its neighbours. Other chains are left as they are; only
    the first model is written.
    """
    if not Path(input_file).is_file():
        _die(f"Input file not found: {input_file!r}")
    for out in (outfile, map_file):
        if out is not None:
            out_dir = Path(out).parent
            if str(out_dir) != "." and not out_dir.exists():
                _die(f"Output directory does not exist: {str(out_dir)!r}")

    from gracer.structure import _format_of
    from gracer.structure import renumber as _renumber

    scheme_value = scheme.value
    try:
        in_fmt, _ = _format_of(input_file)
        if outfile is not None:
            _format_of(outfile)
        result = _renumber(
            input_file,
            scheme=scheme_value,
            restrict=_resolve_restrict(restrict, scheme_value),
            species=_resolve_species(restrict_species, scheme_value),
            score_threshold=score_threshold,
            backend=backend.value,
        )
        if outfile is None:
            result.save(sys.stdout, fmt=in_fmt)
        else:
            result.save(outfile)
        if map_file is not None:
            result.save_mapping(map_file)
    except _USER_ERRORS as e:
        _die(str(e))

    numbered = list(dict.fromkeys(r.chain for r in result.residues if r.domain is not None))
    if not numbered:
        _err.print("[yellow]Warning:[/yellow] no chain was numbered; the structure is unchanged.")
    for b in result.chain_breaks:
        _err.print(
            f"[yellow]Warning:[/yellow] chain {b.chain} has a break inside domain {b.domain} "
            f"between residues {b.before[0]}{b.before[1].strip()} and "
            f"{b.after[0]}{b.after[1].strip()} ({b.distance} Å, missing density the file "
            "does not list). Only the observed residues were numbered, so numbers next to "
            "the gap may be shifted."
        )
    if outfile is not None:
        _err.print(
            f"[bold green]Wrote[/bold green] {escape(str(outfile))} "
            f"({len(numbered)} chain(s) renumbered: {', '.join(numbered) or 'none'})"
        )
