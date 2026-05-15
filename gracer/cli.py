import hashlib
import shutil
import sys
import tempfile
from datetime import datetime, timezone
from importlib.metadata import version as _pkg_version
from pathlib import Path
from textwrap import wrap
from typing import Annotated, Any

import pyhmmer
import requests
import typer
import yaml
from rich.console import Console

# Keys whose list values should be serialised as YAML flow sequences so the
# lock file matches the inline style used in the user-facing default config.
_FLOW_SEQUENCE_KEYS = {"loci", "source_priority"}


class _LockFileDumper(yaml.Dumper):
    """YAML dumper that renders select list keys as flow sequences."""

    def represent_mapping(
        self, tag: str, mapping: object, flow_style: bool = False
    ) -> yaml.MappingNode:
        node = super().represent_mapping(tag, mapping, flow_style=flow_style)
        for key_node, value_node in node.value:
            if (
                isinstance(key_node.value, str)
                and key_node.value in _FLOW_SEQUENCE_KEYS
                and value_node.tag == "tag:yaml.org,2002:seq"
            ):
                value_node.flow_style = True
        return node

app = typer.Typer(
    name="gracer",
    add_completion=False,
    rich_markup_mode="rich",
)

_console = Console()
_err = Console(stderr=True)

_gracer_DIR = Path(__file__).parent
_PIPELINE_DIR = _gracer_DIR / "build_database"

_FASTA_SUFFIXES = {".fa", ".fasta", ".faa"}
_DB_DIR = _gracer_DIR / "build_database" / "database"


def _hash_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


_VALID_LOCI = {"IGH", "IGK", "IGL", "TRA", "TRB", "TRG", "TRD"}


def _validate_build_config(cfg: dict[str, Any]) -> None:
    """Validate build config; calls typer.Exit(1) on hard errors."""
    import re

    ogrdb_cfg = cfg.get("ogrdb") or {}
    gene_db_cfg = cfg.get("gene_db") or {}

    if ogrdb_cfg.get("enabled", False) and not ogrdb_cfg.get("species"):
        _err.print(
            "[bold red]Error:[/bold red] ogrdb.enabled is true but ogrdb.species is empty or missing."
        )
        raise typer.Exit(1)

    if gene_db_cfg.get("enabled", False) and not gene_db_cfg.get("species"):
        _err.print(
            "[bold red]Error:[/bold red] gene_db.enabled is true but gene_db.species is empty or missing."
        )
        raise typer.Exit(1)

    ogrdb_version = ogrdb_cfg.get("version", "latest")
    if ogrdb_version != "latest" and not (
        isinstance(ogrdb_version, int) and ogrdb_version > 0
    ):
        _err.print(
            f'[bold red]Error:[/bold red] ogrdb.version must be a positive integer or "latest", got {ogrdb_version!r}.'
        )
        raise typer.Exit(1)

    genedb_global_version = str(gene_db_cfg.get("version", "latest"))
    if genedb_global_version != "latest" and not re.match(
        r"^\d{4}-\d{2}-\d{2}$", genedb_global_version
    ):
        _err.print(
            f'[bold red]Error:[/bold red] gene_db.version must be "latest" or "YYYY-MM-DD", got {genedb_global_version!r}.'
        )
        raise typer.Exit(1)

    for item in ogrdb_cfg.get("species") or []:
        if not isinstance(item, dict):
            continue
        loci = item.get("loci")
        if loci:
            unknown = sorted(set(loci) - _VALID_LOCI)
            if unknown:
                _err.print(
                    f"[bold red]Error:[/bold red] Unknown loci {unknown} for {item.get('label')!r}. "
                    f"Valid: {sorted(_VALID_LOCI)}."
                )
                raise typer.Exit(1)

    for item in gene_db_cfg.get("species") or []:
        if not isinstance(item, dict):
            continue
        loci = item.get("loci")
        if loci:
            unknown = sorted(set(loci) - _VALID_LOCI)
            if unknown:
                _err.print(
                    f"[bold red]Error:[/bold red] Unknown loci {unknown} for {item.get('label')!r}. "
                    f"Valid: {sorted(_VALID_LOCI)}."
                )
                raise typer.Exit(1)
        per_ver = item.get("version")
        if per_ver is not None:
            per_ver_str = str(per_ver)
            if per_ver_str != "latest" and not re.match(
                r"^\d{4}-\d{2}-\d{2}$", per_ver_str
            ):
                _err.print(
                    f'[bold red]Error:[/bold red] gene_db species version for {item.get("label")!r} '
                    f'must be "latest" or "YYYY-MM-DD", got {per_ver_str!r}.'
                )
                raise typer.Exit(1)


def _import_pipeline() -> tuple[Any, Any, Any]:
    """Import build pipeline modules from the build_database package."""
    from gracer.build_database import (fetch_genedb, fetch_ogrdb,
                                          format_alignments)

    return fetch_genedb, fetch_ogrdb, format_alignments


def _build_database(
    force: bool = False,
    build_config: str = "",
) -> None:
    dat_dir = _DB_DIR / "hmms"

    if dat_dir.exists() and not force:
        _err.print(
            f"[yellow]HMM database already exists at {dat_dir}. Use --force to rebuild.[/yellow]"
        )
        raise typer.Exit(1)

    # Resolve config path: explicit arg > cwd/build_config.yml > package default
    if build_config:
        config_path = Path(build_config)
        _console.print(f"Using custom build config: {config_path}")
    elif Path("build_config.yml").exists():
        config_path = Path("build_config.yml")
        _console.print(f"Using custom build config: {config_path.resolve()}")
    else:
        config_path = _gracer_DIR / "build_database" / "default_build_config.yml"

    if not config_path.exists():
        _err.print(
            f"[bold red]Error:[/bold red] build config not found at {config_path!r}."
        )
        raise typer.Exit(1)

    cfg = yaml.safe_load(config_path.read_text())

    _validate_build_config(cfg)

    schema_version = cfg.get("schema_version", 1)
    if schema_version > 1:
        _err.print(
            f"[yellow]Warning:[/yellow] build config schema_version {schema_version} "
            "is newer than this version of gracer (supports schema_version 1). "
            "Some fields may be ignored."
        )

    _SUPPORTED_PRIORITY = ["ogrdb", "gene_db", "custom_fasta"]
    source_priority = cfg.get("source_priority", _SUPPORTED_PRIORITY)
    if source_priority != _SUPPORTED_PRIORITY:
        _err.print(
            f"[yellow]Warning:[/yellow] source_priority {source_priority!r} differs from "
            f"the only supported order {_SUPPORTED_PRIORITY!r}; using default order."
        )

    gene_db_cfg = cfg.get("gene_db") or {}
    ogrdb_cfg = cfg.get("ogrdb") or {}
    filters_cfg = cfg.get("filters") or {}
    genedb_enabled       = gene_db_cfg.get("enabled", True) and gene_db_cfg.get("version") is not None or gene_db_cfg.get("enabled", False)
    genedb_global_version = gene_db_cfg.get("version", "latest")
    genedb_species_raw = gene_db_cfg.get("species") or []
    ogrdb_species = ogrdb_cfg.get("species") or []
    exclude_pseudogenes = bool(filters_cfg.get("exclude_pseudogenes", False))
    exclude_partial = bool(filters_cfg.get("exclude_partial", False))

    ogrdb_version = ogrdb_cfg.get("version", "latest")

    # Build resolved genedb entries: each item gets a version (per-species or global).
    # Preserve the 'loci' field so TCR-only entries can be distinguished from IG entries.
    genedb_entries: list[dict[str, Any]] = []
    if genedb_enabled:
        for item in genedb_species_raw:
            label     = item if isinstance(item, str) else item.get("label", "")
            per_ver   = None if isinstance(item, str) else item.get("version")
            loci      = None if isinstance(item, str) else item.get("loci")
            resolved_v = per_ver or genedb_global_version
            entry: dict[str, Any] = {"label": label, "version": str(resolved_v)}
            if loci:
                entry["loci"] = loci
            genedb_entries.append(entry)

    use_genedb = bool(genedb_entries)

    # Parse custom_fasta entries; each item may be a plain path string or a dict
    # with 'path' and optional 'sequence_type' ("nt"/"aa") keys.
    # The legacy 'is_nt' boolean key is also accepted for backward compatibility.
    _raw_custom = cfg.get("custom_fasta") or []
    custom_fasta_list: list[dict[str, object]] = []
    for item in _raw_custom:
        if isinstance(item, str):
            custom_fasta_list.append({"path": item, "is_nt": None})
        elif isinstance(item, dict):
            seq_type = item.get("sequence_type")
            if seq_type is not None:
                is_nt: bool | None = seq_type == "nt"
            else:
                is_nt = item.get("is_nt")
            custom_fasta_list.append({"path": item.get("path", ""), "is_nt": is_nt})

    # Validate custom FASTA paths up-front
    for entry in custom_fasta_list:
        p = Path(str(entry["path"]))
        if not p.is_file():
            _err.print(f"[bold red]Error:[/bold red] custom_fasta path not found: {p}")
            raise typer.Exit(1)

    if not use_genedb and not ogrdb_species and not custom_fasta_list:
        _err.print(
            "[bold red]Error:[/bold red] no species configured. Set ogrdb.species, gene_db.version, or custom_fasta."
        )
        raise typer.Exit(1)

    if not _PIPELINE_DIR.is_dir():
        _err.print(
            "[bold red]Error:[/bold red] build_database not found in installed package."
        )
        raise typer.Exit(1)

    fetch_genedb, fetch_ogrdb, format_alignments = _import_pipeline()

    with tempfile.TemporaryDirectory() as _tmpdir:
        tmpdir = Path(_tmpdir)

        for sub in (
            "fasta",
            "fasta_nt",
            "alignments",
            "hmms",
        ):
            (tmpdir / sub).mkdir(parents=True, exist_ok=True)

        # ── Step 1a: OGRDB (runs first; takes priority over gene_db) ───────
        ogrdb_written: set[str] = set()
        per_entry_set_versions: dict[tuple[str, str | None], dict[str, int]] = {}
        if ogrdb_species:
            _console.print("[bold cyan]\\[1a/4][/bold cyan] Downloading from OGRDB...")
            # Extract pinned set versions keyed by (label, strain) from resolved config
            pre_resolved: dict[tuple[str, str | None], dict[str, int]] = {}
            for item in fetch_ogrdb._expand_species_items(ogrdb_species):
                if isinstance(item, dict) and "set_versions" in item:
                    label = item.get("label", "")
                    strain = item.get("strains")
                    if label:
                        pre_resolved[(label, strain)] = item["set_versions"]
            try:
                result = fetch_ogrdb.main(
                    species=ogrdb_species,
                    version=ogrdb_version,
                    output_dir=tmpdir,
                    nt_output_dir=tmpdir,
                    pre_resolved=pre_resolved or None,
                )
            except Exception as exc:
                if isinstance(exc, (requests.ConnectionError, requests.Timeout)):
                    _console.print(
                        "[bold red]Error:[/bold red] Could not reach OGRDB "
                        f"({exc.__class__.__name__}). Check your network connection "
                        "and try again."
                    )
                elif isinstance(exc, ValueError):
                    _console.print(f"[bold red]Error:[/bold red] {exc}")
                else:
                    _console.print(
                        f"[bold red]Error:[/bold red] OGRDB download failed: {exc}"
                    )
                raise typer.Exit(1)
            ogrdb_written, per_entry_set_versions = result if result else (set(), {})

        # ── Step 1b: GENE-DB (skipped for species already covered by OGRDB) ─
        resolved_genedb_entries: list[dict[str, str]] = []
        _TCR_LOCI: frozenset[str] = frozenset({"TRA", "TRB", "TRG", "TRD"})
        if use_genedb:
            # Drop entries whose species was already fully written by OGRDB,
            # but keep entries with TCR-only loci (OGRDB only covers IG chains).
            def _is_tcr_only(entry: dict[str, Any]) -> bool:
                loci = entry.get("loci")
                return bool(loci) and frozenset(loci) <= _TCR_LOCI

            remaining = [
                entry for entry in genedb_entries
                if fetch_genedb.normalise_species(entry["label"]) not in ogrdb_written
                or _is_tcr_only(entry)
            ]
            if remaining:
                _console.print(
                    "[bold cyan]\\[1b/4][/bold cyan] Downloading from IMGT/GENE-DB..."
                )
                resolved_genedb_entries = fetch_genedb.main(
                    species=remaining,
                    output_dir=tmpdir,
                    nt_output_dir=tmpdir,
                )
                _console.print(
                    "\n[yellow] IMGT® software and data are provided to the academic users and NPO's"
                    " (Not for Profit Organization(s)) under the CC BY-NC-ND 4.0 license."
                    " Any other use of IMGT® material, from the private sector, needs a financial"
                    " arrangement with CNRS.[/yellow]\n"
                )

        # ── Step 1c: custom FASTA files ────────────────────────────────────
        if custom_fasta_list:
            from gracer.build_database.custom_fasta import \
                process_custom_fasta

            _console.print(
                "[bold cyan]\\[1c/4][/bold cyan] Processing custom FASTA files..."
            )
            for entry in custom_fasta_list:
                process_custom_fasta(
                    file_path=str(entry["path"]),
                    output_dir=tmpdir,
                    is_nt=entry["is_nt"],  # type: ignore[arg-type]
                )

        # ── Step 2: format alignments ───────────────────────────────────────
        _console.print("[bold cyan]\\[2/4][/bold cyan] Formatting alignments...")
        format_alignments.main(
            work_dir=tmpdir,
            exclude_pseudogenes=exclude_pseudogenes,
            exclude_partial=exclude_partial,
        )

        # ── Step 3 & 4: build + press HMMs (pyhmmer, no external binaries) ───
        _console.print("[bold cyan]\\[3/4][/bold cyan] Building HMM database...")
        alphabet = pyhmmer.easel.Alphabet.amino()
        background = pyhmmer.plan7.Background(alphabet)
        builder = pyhmmer.plan7.Builder(alphabet, architecture="hand")
        hmm_file_path = tmpdir / "hmms" / "germline.hmm"
        stockholm_path = tmpdir / "alignments" / "alignments.stockholm"
        hmms = []
        with pyhmmer.easel.MSAFile(
            str(stockholm_path), digital=True, alphabet=alphabet
        ) as msa_file:
            for msa in msa_file:
                hmm, _, _ = builder.build_msa(msa, background)
                hmms.append(hmm)
        with open(hmm_file_path, "wb") as fh:
            for hmm in hmms:
                hmm.write(fh)

        _console.print("[bold cyan]\\[4/4][/bold cyan] Pressing HMM database...")
        pyhmmer.hmmer.hmmpress(hmms, str(hmm_file_path))

        # ── Install results ─────────────────────────────────────────────────
        db_data_dir = _DB_DIR
        db_data_dir.mkdir(exist_ok=True)
        shutil.copy(
            tmpdir / "alignments" / "database.json",
            db_data_dir / "database.json",
        )

        if dat_dir.exists():
            shutil.rmtree(dat_dir)
        shutil.copytree(tmpdir / "hmms", dat_dir)

    # ── Optional: IgBLAST BLAST databases (reads from installed database.json) ──
    if shutil.which("makeblastdb"):
        _console.print(
            "[bold cyan]\\[5/5][/bold cyan] Building IgBLAST databases..."
        )
        try:
            from gracer.build_database.build_igblast_db import \
                build as _build_igblast
            from gracer.build_database.build_igblast_db import \
                build_nt as _build_igblast_nt
            _build_igblast(
                db_json_path=_DB_DIR / "database.json",
                output_dir=_DB_DIR / "igblast",
            )
            _build_igblast_nt(
                db_json_path=_DB_DIR / "database.json",
                output_dir=_DB_DIR / "igblast_nt",
            )
        except Exception as exc:
            _console.print(
                f"[yellow]Warning:[/yellow] IgBLAST database build failed: {exc}"
            )
    else:
        _console.print(
            "[yellow]makeblastdb not found — skipping IgBLAST database build.[/yellow] "
        )

    # ── Save resolved build config for reproducibility ──────────────────
    resolved_cfg = cfg.copy()
    resolved_cfg["schema_version"] = 1
    if per_entry_set_versions:
        # Rebuild species list: one entry per (label, strain) pair with set_versions
        resolved_species = []
        for (label, strain), set_vers in per_entry_set_versions.items():
            entry: dict[str, object] = {"label": label}
            if strain:
                entry["strains"] = [strain]
            if set_vers:
                entry["set_versions"] = set_vers
            resolved_species.append(entry)
        resolved_ogrdb: dict[str, object] = {"species": resolved_species}
        resolved_cfg["ogrdb"] = resolved_ogrdb
    if resolved_genedb_entries:
        resolved_gene_db: dict = {"species": resolved_genedb_entries}
        resolved_cfg["gene_db"] = resolved_gene_db
    resolved_config_path = _DB_DIR / "gracer-build.lock.yml"
    resolved_config_path.write_text(
        yaml.dump(resolved_cfg, Dumper=_LockFileDumper, default_flow_style=False, allow_unicode=True)
    )

    hmm_file = _DB_DIR / "hmms" / "germline.hmm"
    build_info = {
        "built_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "gracer_version": _pkg_version("gracer"),
        "hmm_sha256": _hash_file(hmm_file),
    }
    (_DB_DIR / "build_info.yml").write_text(
        yaml.dump(build_info, default_flow_style=False)
    )

    _console.print("[bold green]gracer database built successfully.[/bold green]")


def save_build_config(dest: str | Path | None = None) -> Path:
    """Export the build config to *dest* (default: ./gracer-build.lock.yml).

    If a database has been built, exports the resolved lockfile with pinned
    versions instead of 'latest'.  Falls back to the package template otherwise.
    Merges build_info (hash, timestamp, version) as a top-level key when available.
    """
    resolved = _DB_DIR / "gracer-build.lock.yml"
    resolved_legacy = _DB_DIR / "build_config_resolved.yml"  # pre-v2 name
    if not resolved.exists() and resolved_legacy.exists():
        resolved = resolved_legacy
    src = resolved if resolved.exists() else _gracer_DIR / "build_database" / "default_build_config.yml"
    out = Path(dest) if dest else Path("gracer-build.lock.yml")

    cfg = yaml.safe_load(src.read_text()) or {}

    info_path = _DB_DIR / "build_info.yml"
    if info_path.exists():
        cfg["build_info"] = yaml.safe_load(info_path.read_text()) or {}

    out.write_text(yaml.dump(cfg, Dumper=_LockFileDumper, default_flow_style=False, allow_unicode=True))
    return out


def _read_input_file(filepath: str, sequence_column: str = "sequence_aa") -> list[str]:
    """Read sequences from a FASTA, AIRR TSV, CSV, or Parquet file, or stdin ('-')."""
    from gracer.runner import read_fasta

    if filepath == "-":
        from Bio import SeqIO

        return [str(r.seq) for r in SeqIO.parse(sys.stdin, "fasta")]  # type: ignore[no-untyped-call]

    path = Path(filepath)
    stem = path.stem
    suffix = path.suffix.lower()

    is_gz = suffix == ".gz"
    base_suffix = Path(stem).suffix.lower() if is_gz else suffix

    if base_suffix in _FASTA_SUFFIXES or (is_gz and base_suffix in _FASTA_SUFFIXES):
        return [seq for _, seq in read_fasta(filepath)]

    import pandas as pd

    if suffix == ".parquet":
        df = pd.read_parquet(filepath)
        if sequence_column not in df.columns:
            _err.print(
                f"[bold red]Error:[/bold red] Input Parquet must have a '{sequence_column}' column."
            )
            raise typer.Exit(1)
        return list(df[sequence_column].tolist())

    delimiter = "\t" if base_suffix == ".tsv" else ","
    df = pd.read_csv(filepath, delimiter=delimiter)
    if sequence_column not in df.columns:
        _err.print(
            f"[bold red]Error:[/bold red] Input TSV/CSV must have a '{sequence_column}' column."
        )
        raise typer.Exit(1)
    return list(df[sequence_column].tolist())


_EXAMPLE_FASTA = Path(__file__).parent / "example_data" / "OAS_Jaffe2022_subset.fasta"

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


def _run_validate() -> None:
    """Run bundled example data through the pipeline and check expected output."""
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


@app.command(
    context_settings={"help_option_names": ["-h", "--help"]}, no_args_is_help=True
)
def main(
    ctx: typer.Context,
    input_file: Annotated[
        str | None,
        typer.Argument(
            help="Input file: FASTA (.fa/.fasta/.faa[.gz]), AIRR TSV (.tsv), CSV (.csv[.gz]), or Parquet (.parquet)"
        ),
    ] = None,
    sequence_column: Annotated[
        str,
        typer.Option(
            "--sequence-column",
            "-c",
            help="Column name containing amino acid sequences in TSV/CSV/Parquet input (default: sequence_aa)",
        ),
    ] = "sequence_aa",
    version: Annotated[
        bool,
        typer.Option("--version", "-v", help="Print version and exit", is_eager=True),
    ] = False,
    validate: Annotated[
        bool,
        typer.Option(
            "--validate",
            help="Run bundled example sequences and verify expected output (checks installation)",
        ),
    ] = False,
    build: Annotated[
        bool,
        typer.Option(
            "--build",
            "-b",
            help="Download germlines and build HMM database",
        ),
    ] = False,
    build_config: Annotated[
        str,
        typer.Option(
            "--build-config",
            metavar="PATH",
            help="Path to build_config.yml to use when building the database",
        ),
    ] = "",
    force: Annotated[
        bool,
        typer.Option(
            "--force", "-f", help="Force rebuild even if database already exists"
        ),
    ] = False,
    save_config: Annotated[
        bool,
        typer.Option(
            "--save-build-config",
            help="Save the resolved build config (lockfile) to ./gracer-build.lock.yml and exit",
        ),
    ] = False,
    database_info: Annotated[
        bool,
        typer.Option(
            "--database-info",
            help="Print build metadata (timestamp, version, SHA-256 hash) for the current database and exit",
        ),
    ] = False,
    outfile: Annotated[
        str,
        typer.Option(
            "--outfile",
            "-o",
            help="Output AIRR TSV file path (default: anarci_output.tsv)",
        ),
    ] = "gracer_output.tsv",
    scheme: Annotated[
        str,
        typer.Option(
            "--scheme",
            "-s",
            help="Numbering scheme: imgt, chothia, kabat, martin, aho, wolfguy",
        ),
    ] = "imgt",
    restrict: Annotated[
        list[str] | None,
        typer.Option(
            "--restrict",
            "-r",
            help="Restrict to chain types. Accepts AIRR locus names (IGH, IGK, IGL, TRA, TRB, TRG, TRD) "
            "or legacy shortcuts: ig, tr, heavy, light, H, K, L, A, B, G, D",
        ),
    ] = None,
    hitfile: Annotated[
        str | None,
        typer.Option("--outfile-hits", "-ht", help="Output file for domain hit tables"),
    ] = None,
    ncpu: Annotated[
        int,
        typer.Option(
            "--ncpu", "-p", help="Number of parallel workers (default: all CPU cores)"
        ),
    ] = 0,
    assign_germline: Annotated[
        bool,
        typer.Option(
            "--assign-germline", "-a", help="Assign the closest V/J germline genes"
        ),
    ] = False,
    assign_d_gene: Annotated[
        bool,
        typer.Option(
            "--assign-d-gene", "-d", help="Assign D gene (heavy/TRB/TRD only; requires --assign-germline)"
        ),
    ] = False,
    assign_c_gene: Annotated[
        bool,
        typer.Option(
            "--assign-c-gene", "-c", help="Assign C gene (requires --assign-germline)"
        ),
    ] = False,
    use_species: Annotated[
        str | None,
        typer.Option(
            "--use-species", help="Restrict germline assignment to this species"
        ),
    ] = None,
    bit_score_threshold: Annotated[
        int,
        typer.Option(
            "--bit-score-threshold", "-t", help="HMMER bit score threshold (default 80)"
        ),
    ] = 80,
    backend: Annotated[
        str,
        typer.Option(
            "--backend",
            help="Alignment backend: 'hmmer' (default, accurate) or 'profile_nw' (~3x faster, single domain per sequence)",
        ),
    ] = "hmmer",
    annotate_regions: Annotated[
        bool,
        typer.Option(
            "--annotate-regions",
            "-R",
            help="Add fwr1/cdr1/fwr2/cdr2/fwr3/cdr3/fwr4 columns to output",
        ),
    ] = False,
    igblastp: Annotated[
        bool,
        typer.Option(
            "--igblastp",
            help="Use igblastp (AA input) instead of HMM pipeline for annotation and germline assignment",
        ),
    ] = False,
    igblastn: Annotated[
        bool,
        typer.Option(
            "--igblastn",
            help="Use igblastn (NT input) instead of HMM pipeline for annotation and germline assignment",
        ),
    ] = False,
    strict_airr: Annotated[
        bool,
        typer.Option(
            "--strict-airr",
            help="Suppress GRACER-specific extension columns; emit only AIRR-standard fields (plus numbered positions)",
        ),
    ] = False,
) -> None:
    """AIRR compliant antibody and TCR sequence numbering."""

    if version:
        _console.print(_pkg_version("gracer"))
        raise typer.Exit(0)

    if validate:
        _run_validate()
        raise typer.Exit(0)

    if save_config:
        out = save_build_config()
        _console.print(f"Build config saved to [bold]{out}[/bold]")
        raise typer.Exit(0)

    if database_info:
        info_path = _DB_DIR / "build_info.yml"
        if not info_path.exists():
            _err.print(
                "[bold red]Error:[/bold red] No database found. Run with --build first."
            )
            raise typer.Exit(1)
        info = yaml.safe_load(info_path.read_text())
        _console.print(f"built_at:          {info.get('built_at', 'unknown')}")
        _console.print(f"gracer_version: {info.get('gracer_version', 'unknown')}")
        _console.print(f"hmm_sha256:        {info.get('hmm_sha256', 'unknown')}")
        raise typer.Exit(0)

    if build:
        _build_database(
            force=force,
            build_config=build_config,
        )
        return

    if input_file is None:
        if sys.stdin.isatty():
            _console.print(ctx.get_help())
            raise typer.Exit(0)
        input_file = "-"

    if input_file != "-" and not Path(input_file).is_file():
        _err.print(f"[bold red]Error:[/bold red] Input file not found: {input_file!r}")
        raise typer.Exit(1)

    try:
        from gracer.annotation.germline import \
            _ensure_loaded as _load_germlines
        from gracer.runner import (airr_tsv_output, all_species,
                                      stream_gracer, valid_schemes)

        _load_germlines()
    except ImportError as e:
        _err.print(f"[bold red]Fatal Error:[/bold red] {e}")
        raise typer.Exit(1)

    if scheme not in valid_schemes:
        _err.print(
            f"[bold red]Error:[/bold red] Unknown scheme '{scheme}'. Choose from: {', '.join(sorted(valid_schemes))}"
        )
        raise typer.Exit(1)

    if outfile != "-":
        out_dir = Path(outfile).parent
        if str(out_dir) != "." and not out_dir.exists():
            _err.print("[bold red]Error:[/bold red] Output directory does not exist.")
            raise typer.Exit(1)

    hit_path = None
    if hitfile:
        p = Path(hitfile)
        if p.parent != Path(".") and not p.parent.exists():
            _err.print(
                "[bold red]Error:[/bold red] Hit output file directory does not exist."
            )
            raise typer.Exit(1)
        hit_path = hitfile

    # Accept both AIRR locus names and legacy single-letter / group shortcuts
    _locus_to_chain = {
        "IGH": "H",
        "IGK": "K",
        "IGL": "L",
        "TRA": "A",
        "TRB": "B",
        "TRG": "G",
        "TRD": "D",
    }
    _group_to_chains = {
        "ig": ["H", "K", "L"],
        "tr": ["A", "B", "G", "D"],
        "heavy": ["H"],
        "light": ["K", "L"],
    }
    if restrict:
        restrict_set: set[str] = set()
        for r in restrict:
            upper = r.upper()
            if upper in _locus_to_chain:
                restrict_set.add(_locus_to_chain[upper])
            else:
                restrict_set.update(_group_to_chains.get(r.lower(), [r.upper()]))
        restrict = restrict_set
    else:
        restrict = {"H", "K", "L", "A", "B", "G", "D"}

    effective_ncpu = ncpu if ncpu > 0 else None  # None → run_anarci uses os.cpu_count()

    if scheme not in ("imgt", "aho") and restrict - {"H", "K", "L"}:
        _err.print(
            f"[yellow]Warning:[/yellow] Non-IG chains cannot be numbered with {scheme}. Ignoring."
        )
        restrict -= {"A", "B", "G", "D"}

    species = None
    if use_species:
        if use_species not in all_species:
            _err.print(f"[bold red]Error:[/bold red] Unknown species '{use_species}'.")
            raise typer.Exit(1)
        species = [use_species]

    try:
        sequences = _read_input_file(input_file, sequence_column=sequence_column)
    except typer.Exit:
        raise
    except Exception as e:
        _err.print(f"[bold red]Error reading input:[/bold red] {e}")
        raise typer.Exit(1)

    if igblastp or igblastn:
        if igblastp and igblastn:
            _err.print("[bold red]Error:[/bold red] --igblastp and --igblastn are mutually exclusive.")
            raise typer.Exit(1)
        if backend != "hmmer":
            _err.print("[yellow]Warning:[/yellow] --backend is ignored when --igblastp/--igblastn is set.")
        if scheme != "imgt":
            _err.print("[yellow]Warning:[/yellow] --scheme is ignored when --igblastp/--igblastn is set.")

    try:
        results = airr_tsv_output(
            stream_gracer(
                sequences,
                scheme=scheme,
                restrict=restrict,
                ncpu=effective_ncpu,
                assign_germline=assign_germline,
                assign_d_gene=assign_d_gene,
                assign_c_gene=assign_c_gene,
                species=species,
                bit_score_threshold=bit_score_threshold,
                backend=backend,
                igblastp=igblastp,
                igblastn=igblastn,
            ),
            outfile,
            annotate_regions=annotate_regions or igblastp or igblastn,
            strict_airr=strict_airr,
        )

        if hit_path:
            _hit_fields = [
                "id",
                "description",
                "evalue",
                "bitscore",
                "bias",
                "query_start",
                "query_end",
            ]
            with open(hit_path, "w") as f:
                print("# Hit file for gracer", file=f)
                for i, result in enumerate(results):
                    print("NAME    ", i, file=f)
                    print(
                        "SEQUENCE "
                        + "\n".join(
                            "\nSEQUENCE ".join(wrap(block, width=71))
                            for block in result.sequence.splitlines()
                        ),
                        file=f,
                    )
                    if result.hit_table:
                        pad = max(
                            max(
                                len(str(entry[k]))
                                for entry in result.hit_table
                                for k in _hit_fields
                            ),
                            max(len(k) for k in _hit_fields),
                        )
                        print(" ".join(k.rjust(pad) for k in _hit_fields), file=f)
                        for entry in result.hit_table:
                            print(
                                " ".join(str(entry[k]).rjust(pad) for k in _hit_fields),
                                file=f,
                            )
                    print("//", file=f)

    except Exception as e:
        _err.print(f"[bold red]Error:[/bold red] {e}")
        raise typer.Exit(1)


if __name__ == "__main__":
    app()
