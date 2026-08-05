import hashlib
import shutil
import tempfile
from datetime import datetime, timezone
from importlib.metadata import version as _pkg_version
from pathlib import Path
from typing import Any, NoReturn, Sequence

import pyhmmer
import requests
import yaml

from gracer.cli.common import (_console, _DB_DIR, _gracer_DIR, _PIPELINE_DIR)
from gracer.exceptions import DatabaseError


def _fail(msg: str) -> NoReturn:
    """Raise DatabaseError with a plain-text message.

    Error rendering (Rich formatting, exit code) belongs to the CLI wrapper;
    library callers get an exception they can catch and handle. The `Error:`
    prefix is added by the CLI, so keep messages here without it.
    """
    raise DatabaseError(msg)

_FLOW_SEQUENCE_KEYS = {"loci", "source_priority"}


# Bundled V-QUEST source corpora shipped with the package. Preset configs
# declare ``v_quest.bundle: <name>`` to opt in; the runtime resolves the name
# to a directory containing per-gene FASTAs plus a SOURCE.txt manifest, which
# fetch_vquest reads instead of hitting the live V-QUEST endpoint. This exists
# to give the vnar preset deterministic, offline-capable behaviour — V-QUEST
# itself exposes no historical archive, so without the bundle every
# ``--preset vnar`` build would silently follow whatever IMGT ships that day.
# Add a new entry here to bundle another V-QUEST corpus.
_BUNDLED_V_QUEST_SOURCES: dict[str, Path] = {
    "vnar": _gracer_DIR / "build_database" / "data" / "vnar",
}


# Short attribution reminders emitted once per build for each upstream source
# that actually contributed records. Both OGRDB and IMGT (GENE-DB + V-QUEST
# reference) are now openly licensed and require attribution rather than
# commercial-use warnings — OGRDB has always been permissively licensed; IMGT
# broadened to CC BY-4.0 on 1 July 2026 with its ELIXIR Core Data Resource
# designation. The prior CC BY-NC-ND commercial-use warning is therefore
# obsolete and has been removed.
_OGRDB_ATTRIBUTION = (
    "[yellow]Please cite OGRDB in derivative works: "
    "https://ogrdb.airr-community.org[/yellow]"
)
_IMGT_ATTRIBUTION = (
    "[yellow]Please cite IMGT® in derivative works: "
    "https://www.imgt.org/about/CitingIMGT.php[/yellow]"
)


class _LockFileDumper(yaml.Dumper):  # type: ignore[misc]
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


def _hash_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


_VALID_LOCI = {"IGH", "IGK", "IGL", "TRA", "TRB", "TRG", "TRD"}


_PRESETS: dict[str, dict[str, Any]] = {
    "antibody": {
        "ogrdb": {"species": []},
        "gene_db": {
            "species": [
                {"label": "Homo sapiens", "loci": ["IGH", "IGK", "IGL"]},
                {"label": "Mus musculus", "loci": ["IGH", "IGK", "IGL"]},
            ],
        },
        "v_quest": {"species": []},
    },
    "tcr": {
        "ogrdb": {"species": []},
        "gene_db": {
            "species": [
                {"label": "Homo sapiens", "loci": ["TRA", "TRB", "TRG", "TRD"]},
                {"label": "Mus musculus", "loci": ["TRA", "TRB", "TRG", "TRD"]},
            ],
        },
        "v_quest": {"species": []},
    },
    "vhh": {
        "ogrdb": {"species": []},
        "gene_db": {
            "species": [
                {"label": "Vicugna pacos", "loci": ["IGH"]},
            ],
        },
        "v_quest": {"species": []},
    },
    # Shark IgNAR/VNAR heavy-chain-only domains. IMGT/GENE-DB does not carry
    # any Chondrichthyes germlines; V-QUEST reference does (108 IGHV alleles
    # across 8 elasmobranch species, IGHJ, IGHD). Numbering uses conventional
    # heavy-chain schemes — no VNAR-native scheme exists yet — so germline
    # calls are indicative rather than precise.
    #
    # The source FASTAs are bundled at gracer/build_database/data/vnar/ rather
    # than fetched live, because V-QUEST exposes no historical archive: the
    # bundle pins the shark corpus to a specific release (recorded in that
    # directory's SOURCE.txt) so a rebuild reproduces byte-for-byte regardless
    # of what IMGT is serving today. Refresh via scripts/refresh_vnar_bundle.py.
    "vnar": {
        "ogrdb": {"species": []},
        "gene_db": {"species": []},
        "v_quest": {
            "bundle": "vnar",
            "species": [
                {"label": "Chondrichthyes", "loci": ["IGH"]},
            ],
        },
    },
}


VALID_PRESETS: tuple[str, ...] = tuple(_PRESETS)


def _expand_presets(presets: list[str]) -> dict[str, Any]:
    """Merge one or more presets into an in-memory build config dict.

    Presets are opaque: each contributes fixed OGRDB, GENE-DB, and/or V-QUEST
    species lists. Duplicates across presets are silently allowed (no preset
    overlaps today; merging preserves order).
    """
    unknown = [p for p in presets if p not in _PRESETS]
    if unknown:
        _fail(
            f"Unknown preset(s) {unknown}. Choose from: {list(VALID_PRESETS)}."
        )

    ogrdb_species: list[dict[str, Any]] = []
    genedb_species: list[dict[str, Any]] = []
    vquest_species: list[dict[str, Any]] = []
    vquest_bundles: list[str] = []
    for name in presets:
        p = _PRESETS[name]
        ogrdb_species.extend(p["ogrdb"]["species"])
        genedb_species.extend(p["gene_db"]["species"])
        vq = p.get("v_quest", {})
        vquest_species.extend(vq.get("species", []))
        bundle = vq.get("bundle")
        if bundle:
            vquest_bundles.append(bundle)

    # Combining multiple bundled v_quest presets would require merging distinct
    # bundle directories, which we don't do today — flag it as an unsupported
    # combo now rather than silently pick one.
    if len(set(vquest_bundles)) > 1:
        _fail(
            "Cannot combine presets that each pin a different V-QUEST bundle: "
            f"{sorted(set(vquest_bundles))}."
        )

    v_quest_cfg: dict[str, Any]
    if vquest_species:
        v_quest_cfg = {"enabled": True, "version": "latest", "species": vquest_species}
        if vquest_bundles:
            v_quest_cfg["bundle"] = vquest_bundles[0]
    else:
        v_quest_cfg = {"enabled": False}

    cfg: dict[str, Any] = {
        "schema_version": 1,
        "source_priority": ["gene_db", "ogrdb", "v_quest", "custom_fasta"],
        "filters": {"exclude_pseudogenes": True, "exclude_partial": True},
        "ogrdb": (
            {"enabled": True, "version": "latest", "species": ogrdb_species}
            if ogrdb_species
            else {"enabled": False}
        ),
        "gene_db": (
            {"enabled": True, "version": "latest", "species": genedb_species}
            if genedb_species
            else {"enabled": False}
        ),
        "v_quest": v_quest_cfg,
        "custom_fasta": [],
    }
    return cfg


def _validate_build_config(cfg: dict[str, Any]) -> None:
    """Validate build config; raises DatabaseError on hard errors."""
    import re

    ogrdb_cfg = cfg.get("ogrdb") or {}
    gene_db_cfg = cfg.get("gene_db") or {}
    v_quest_cfg = cfg.get("v_quest") or {}

    if ogrdb_cfg.get("enabled", False) and not ogrdb_cfg.get("species"):
        _fail("ogrdb.enabled is true but ogrdb.species is empty or missing.")

    if gene_db_cfg.get("enabled", False) and not gene_db_cfg.get("species"):
        _fail("gene_db.enabled is true but gene_db.species is empty or missing.")

    if v_quest_cfg.get("enabled", False) and not v_quest_cfg.get("species"):
        _fail("v_quest.enabled is true but v_quest.species is empty or missing.")

    # Reverse trap: species listed but not enabled. Under current semantics
    # this silently downloads nothing, which is almost always a config mistake.
    if gene_db_cfg.get("species") and not gene_db_cfg.get("enabled", False):
        _fail(
            "gene_db.species is populated but gene_db.enabled is not true; "
            "IMGT/GENE-DB would be silently skipped. Add `enabled: true` under gene_db, or remove "
            "the species list if this section is intentionally disabled."
        )

    if v_quest_cfg.get("species") and not v_quest_cfg.get("enabled", False):
        _fail(
            "v_quest.species is populated but v_quest.enabled is not true; "
            "V-QUEST reference would be silently skipped. Add `enabled: true` under v_quest, or remove "
            "the species list if this section is intentionally disabled."
        )

    ogrdb_version = ogrdb_cfg.get("version", "latest")
    if ogrdb_version != "latest" and not (
        isinstance(ogrdb_version, int) and ogrdb_version > 0
    ):
        _fail(
            f'ogrdb.version must be a positive integer or "latest", got {ogrdb_version!r}.'
        )

    genedb_global_version = str(gene_db_cfg.get("version", "latest"))
    if genedb_global_version != "latest" and not re.match(
        r"^\d{4}-\d{2}-\d{2}$", genedb_global_version
    ):
        _fail(
            f'gene_db.version must be "latest" or "YYYY-MM-DD", got {genedb_global_version!r}.'
        )

    for item in ogrdb_cfg.get("species") or []:
        if not isinstance(item, dict):
            continue
        loci = item.get("loci")
        if loci:
            unknown = sorted(set(loci) - _VALID_LOCI)
            if unknown:
                _fail(
                    f"Unknown loci {unknown} for {item.get('label')!r}. "
                    f"Valid: {sorted(_VALID_LOCI)}."
                )

    for item in gene_db_cfg.get("species") or []:
        if not isinstance(item, dict):
            continue
        loci = item.get("loci")
        if loci:
            unknown = sorted(set(loci) - _VALID_LOCI)
            if unknown:
                _fail(
                    f"Unknown loci {unknown} for {item.get('label')!r}. "
                    f"Valid: {sorted(_VALID_LOCI)}."
                )
        per_ver = item.get("version")
        if per_ver is not None:
            per_ver_str = str(per_ver)
            if per_ver_str != "latest" and not re.match(
                r"^\d{4}-\d{2}-\d{2}$", per_ver_str
            ):
                _fail(
                    f'gene_db species version for {item.get("label")!r} '
                    f'must be "latest" or "YYYY-MM-DD", got {per_ver_str!r}.'
                )

    # V-QUEST versions are IMGT release strings like "202625-4"; only "latest"
    # or an exact match against the current live release is accepted (V-QUEST
    # does not expose historical releases, so pinning is best-effort audit).
    for item in v_quest_cfg.get("species") or []:
        if not isinstance(item, dict):
            continue
        loci = item.get("loci")
        if loci:
            unknown = sorted(set(loci) - _VALID_LOCI)
            if unknown:
                _fail(
                    f"Unknown loci {unknown} for {item.get('label')!r}. "
                    f"Valid: {sorted(_VALID_LOCI)}."
                )
        per_ver = item.get("version")
        if per_ver is not None:
            per_ver_str = str(per_ver)
            if per_ver_str != "latest" and not re.match(
                r"^\d{6}-\d+$", per_ver_str
            ):
                _fail(
                    f'v_quest species version for {item.get("label")!r} '
                    f'must be "latest" or an IMGT release string like "202625-4", got {per_ver_str!r}.'
                )


def _import_pipeline() -> tuple[Any, Any, Any, Any]:
    """Import build pipeline modules from the build_database package."""
    from gracer.build_database import (fetch_genedb, fetch_ogrdb,
                                          fetch_vquest, format_alignments)

    return fetch_genedb, fetch_ogrdb, fetch_vquest, format_alignments


def _build_database(
    force: bool = False,
    build_config: str = "",
    presets: list[str] | None = None,
    cli_custom_fasta: list[str] | None = None,
) -> None:
    dat_dir = _DB_DIR / "hmms"

    if dat_dir.exists() and not force:
        _fail(
            f"HMM database already exists at {dat_dir}. Rebuild with --force "
            "(CLI) or force=True (Python)."
        )

    if presets and build_config:
        _fail("preset and build_config are mutually exclusive.")

    cli_custom_fasta = cli_custom_fasta or []

    # Resolve config: --preset > --build-config > cwd/build_config.yml > package default.
    # Special case: --custom-fasta with no other source flag builds a custom-only config
    # (no remote fetches) — the most likely intent for someone supplying private germlines.
    if presets:
        cfg = _expand_presets(presets)
        _console.print(f"Using preset(s): {', '.join(presets)}")
    elif not build_config and not Path("build_config.yml").exists() and cli_custom_fasta:
        cfg = {
            "schema_version": 1,
            "source_priority": ["gene_db", "ogrdb", "v_quest", "custom_fasta"],
            "filters": {"exclude_pseudogenes": True, "exclude_partial": True},
            "ogrdb": {"enabled": False},
            "gene_db": {"enabled": False},
            "v_quest": {"enabled": False},
            "custom_fasta": [],
        }
        _console.print("Using custom FASTA only (no IMGT/GENE-DB or OGRDB downloads).")
    else:
        if build_config:
            config_path = Path(build_config)
            _console.print(f"Using custom build config: {config_path}")
        elif Path("build_config.yml").exists():
            config_path = Path("build_config.yml")
            _console.print(f"Using custom build config: {config_path.resolve()}")
        else:
            config_path = _gracer_DIR / "build_database" / "default_build_config.yml"
            _console.print(
                "Using package default build config (IMGT/GENE-DB: human + mouse IG). "
                "[dim]Tip: for TCR, VHH, or shark VNAR builds, try "
                "--preset tcr / --preset vhh / --preset vnar; "
                "see `gracer db build --help` for the full list.[/dim]"
            )

        if not config_path.exists():
            _fail(f"build config not found at {config_path!r}.")

        cfg = yaml.safe_load(config_path.read_text())

    _validate_build_config(cfg)

    schema_version = cfg.get("schema_version", 1)
    if schema_version > 1:
        _console.print(
            f"[yellow]Warning:[/yellow] build config schema_version {schema_version} "
            "is newer than this version of gracer (supports schema_version 1). "
            "Some fields may be ignored."
        )

    _SUPPORTED_PRIORITY = ["gene_db", "ogrdb", "v_quest", "custom_fasta"]
    # Accept legacy orderings so pre-flip lockfiles and pre-v_quest configs
    # still load cleanly.  The runtime order is dictated by the current
    # _SUPPORTED_PRIORITY regardless of what the file says (the field is
    # documentation-only); a legacy ordering only affects the tie-break for
    # species declared under multiple sources, which is discussed in
    # build-config.md.
    _ACCEPTED_PRIORITIES = [
        _SUPPORTED_PRIORITY,
        ["ogrdb", "gene_db", "v_quest", "custom_fasta"],   # pre-flip
        ["ogrdb", "gene_db", "custom_fasta"],              # pre-v_quest
    ]
    source_priority = cfg.get("source_priority", _SUPPORTED_PRIORITY)
    if source_priority not in _ACCEPTED_PRIORITIES:
        _console.print(
            f"[yellow]Warning:[/yellow] source_priority {source_priority!r} differs from "
            f"the current supported order {_SUPPORTED_PRIORITY!r}; using default order."
        )

    gene_db_cfg = cfg.get("gene_db") or {}
    ogrdb_cfg = cfg.get("ogrdb") or {}
    v_quest_cfg = cfg.get("v_quest") or {}
    filters_cfg = cfg.get("filters") or {}
    genedb_enabled = bool(gene_db_cfg.get("enabled", False))
    genedb_global_version = gene_db_cfg.get("version", "latest")
    genedb_species_raw = gene_db_cfg.get("species") or []
    ogrdb_species = ogrdb_cfg.get("species") or []
    vquest_enabled = bool(v_quest_cfg.get("enabled", False))
    vquest_species = v_quest_cfg.get("species") or [] if vquest_enabled else []
    # Resolve v_quest.bundle -> filesystem directory. Unknown bundle names are
    # a hard error rather than silently dropping to live fetch, because that
    # would defeat the reproducibility promise the bundle is there to provide.
    vquest_bundle_name = v_quest_cfg.get("bundle") if vquest_enabled else None
    vquest_local_source: Path | None = None
    if vquest_bundle_name:
        if vquest_bundle_name not in _BUNDLED_V_QUEST_SOURCES:
            _fail(
                f"Unknown v_quest.bundle {vquest_bundle_name!r}. "
                f"Known: {sorted(_BUNDLED_V_QUEST_SOURCES)}."
            )
        vquest_local_source = _BUNDLED_V_QUEST_SOURCES[vquest_bundle_name]
        if not vquest_local_source.is_dir():
            _fail(
                f"Bundled V-QUEST source for {vquest_bundle_name!r} not found at "
                f"{vquest_local_source}. Package data may be incomplete; try "
                "reinstalling gracer."
            )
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

    # Append CLI --custom-fasta paths (auto-detect sequence type).
    for cli_path in cli_custom_fasta:
        custom_fasta_list.append({"path": cli_path, "is_nt": None})

    # Validate custom FASTA paths up-front
    for entry in custom_fasta_list:
        p = Path(str(entry["path"]))
        if not p.is_file():
            _fail(f"custom_fasta path not found: {p}")

    if not use_genedb and not ogrdb_species and not vquest_species and not custom_fasta_list:
        _fail(
            "no species configured. Set ogrdb.species, gene_db.species, "
            "v_quest.species, or custom_fasta."
        )

    if not _PIPELINE_DIR.is_dir():
        _fail("build_database not found in installed package.")

    fetch_genedb, fetch_ogrdb, fetch_vquest, format_alignments = _import_pipeline()

    with tempfile.TemporaryDirectory() as _tmpdir:
        tmpdir = Path(_tmpdir)

        for sub in (
            "fasta",
            "fasta_nt",
            "alignments",
            "hmms",
        ):
            (tmpdir / sub).mkdir(parents=True, exist_ok=True)

        # ── Step 1a: GENE-DB (runs first; takes priority over ogrdb) ────────
        resolved_genedb_entries: list[dict[str, Any]] = []
        _IG_LOCI: frozenset[str] = frozenset({"IGH", "IGK", "IGL"})
        genedb_wrote_ig: set[str] = set()
        if use_genedb:
            _console.print(
                "[bold cyan]\\[1a/5][/bold cyan] Downloading from IMGT/GENE-DB..."
            )
            resolved_genedb_entries = fetch_genedb.main(
                species=genedb_entries,
                output_dir=tmpdir,
                nt_output_dir=tmpdir,
            )
            # OGRDB (step 1b) only carries IG loci, so it collides with gene_db
            # only where gene_db wrote IG for the same species.  An entry with
            # no explicit `loci` field means "all loci gene_db has for that
            # species", which normally includes IG.
            for entry in resolved_genedb_entries:
                norm = fetch_genedb.normalise_species(entry["label"])
                if not norm:
                    continue
                loci = entry.get("loci")
                if not loci or set(loci) & _IG_LOCI:
                    genedb_wrote_ig.add(norm)

        # ── Step 1b: OGRDB (skipped for species where gene_db wrote IG) ─────
        ogrdb_written: set[str] = set()
        per_entry_set_versions: dict[tuple[str, str | None], dict[str, int]] = {}
        remaining_ogrdb: list[Any] = [
            entry for entry in ogrdb_species
            if fetch_genedb.normalise_species(
                entry.get("label", "") if isinstance(entry, dict) else entry
            ) not in genedb_wrote_ig
        ]
        if remaining_ogrdb:
            _console.print("[bold cyan]\\[1b/5][/bold cyan] Downloading from OGRDB...")
            # Extract pinned set versions keyed by (label, strain) from resolved config
            pre_resolved: dict[tuple[str, str | None], dict[str, int]] = {}
            for item in fetch_ogrdb._expand_species_items(remaining_ogrdb):
                if isinstance(item, dict) and "set_versions" in item:
                    label = item.get("label", "")
                    strain = item.get("strains")
                    if label:
                        pre_resolved[(label, strain)] = item["set_versions"]
            try:
                result = fetch_ogrdb.main(
                    species=remaining_ogrdb,
                    version=ogrdb_version,
                    output_dir=tmpdir,
                    nt_output_dir=tmpdir,
                    pre_resolved=pre_resolved or None,
                )
            except Exception as exc:
                if isinstance(exc, (requests.ConnectionError, requests.Timeout)):
                    _fail(
                        f"Could not reach OGRDB ({exc.__class__.__name__}). "
                        "Check your network connection and try again."
                    )
                elif isinstance(exc, ValueError):
                    _fail(str(exc))
                else:
                    _fail(f"OGRDB download failed: {exc}")
            ogrdb_written, per_entry_set_versions = result if result else (set(), {})

        # ── Step 1c: V-QUEST reference directory ────────────────────────────
        # Runs after gene_db so higher-priority sources win on species overlap.
        # Entry-level dedupe (as gene_db does against ogrdb) isn't sufficient
        # here because V-QUEST entries can be taxonomic groups covering many
        # species; instead fetch_vquest.main drops records for species already
        # written by ogrdb/gene_db before writing.
        resolved_vquest_entries: list[dict[str, str]] = []
        vquest_written: set[str] = set()
        if vquest_species:
            step_label = (
                "Loading bundled IMGT/V-QUEST reference"
                if vquest_local_source
                else "Downloading from IMGT/V-QUEST reference"
            )
            _console.print(
                f"[bold cyan]\\[1c/5][/bold cyan] {step_label}..."
            )
            genedb_written = {
                fetch_genedb.normalise_species(e["label"]) or ""
                for e in resolved_genedb_entries
            }
            genedb_written.discard("")
            try:
                resolved_vquest_entries, vquest_written = fetch_vquest.main(
                    species=vquest_species,
                    output_dir=tmpdir,
                    nt_output_dir=tmpdir,
                    skip_species_keys=ogrdb_written | genedb_written,
                    local_source_dir=vquest_local_source,
                )
            except Exception as exc:
                if isinstance(exc, (requests.ConnectionError, requests.Timeout)):
                    _fail(
                        f"Could not reach IMGT V-QUEST ({exc.__class__.__name__}). "
                        "Check your network connection and try again."
                    )
                elif isinstance(exc, ValueError):
                    _fail(str(exc))
                else:
                    _fail(f"V-QUEST download failed: {exc}")

        # ── Step 1d: custom FASTA files ────────────────────────────────────
        if custom_fasta_list:
            from gracer.build_database.custom_fasta import \
                process_custom_fasta
            from gracer.exceptions import CustomFastaError

            _console.print(
                "[bold cyan]\\[1d/5][/bold cyan] Processing custom FASTA files..."
            )
            for entry in custom_fasta_list:
                try:
                    process_custom_fasta(
                        file_path=str(entry["path"]),
                        output_dir=tmpdir,
                        is_nt=entry["is_nt"],  # type: ignore[arg-type]
                    )
                except CustomFastaError as exc:
                    _fail(str(exc))

        # ── Attribution reminders: one line per upstream source used ─────────
        # Deduped across gene_db + v_quest so a combined preset (e.g. antibody
        # + vnar) does not emit the IMGT line twice. Custom FASTA carries the
        # user's own provenance so no reminder is emitted for it.
        if ogrdb_written:
            _console.print(_OGRDB_ATTRIBUTION)
        if resolved_genedb_entries or resolved_vquest_entries:
            _console.print(_IMGT_ATTRIBUTION)

        # ── Step 2: format alignments ───────────────────────────────────────
        _console.print("[bold cyan]\\[2/5][/bold cyan] Formatting alignments...")
        format_alignments.main(
            work_dir=tmpdir,
            exclude_pseudogenes=exclude_pseudogenes,
            exclude_partial=exclude_partial,
        )

        # ── Step 3 & 4: build + press HMMs (pyhmmer, no external binaries) ───
        _console.print("[bold cyan]\\[3/5][/bold cyan] Building HMM database...")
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
                # Strip build-time metadata so the resulting HMM database is
                # byte-deterministic given identical inputs, preserving the
                # reproducibility claim of --save-build-config (§2.2).
                hmm.creation_time = None
                hmm.command_line = None
                hmms.append(hmm)
        with open(hmm_file_path, "wb") as fh:
            for hmm in hmms:
                hmm.write(fh)

        _console.print("[bold cyan]\\[4/5][/bold cyan] Pressing HMM database...")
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
    # Each source block is rewritten from scratch: used sources get
    # {enabled: true, species: [...pinned...]}; unused sources collapse to
    # {enabled: false} so an unpinned "version: latest" never appears in the lockfile.
    resolved_cfg = cfg.copy()
    resolved_cfg["schema_version"] = 1
    if per_entry_set_versions:
        resolved_species = []
        for (label, strain), set_vers in per_entry_set_versions.items():
            resolved_entry: dict[str, object] = {"label": label}
            if strain:
                resolved_entry["strains"] = [strain]
            if set_vers:
                resolved_entry["set_versions"] = set_vers
            resolved_species.append(resolved_entry)
        resolved_cfg["ogrdb"] = {"enabled": True, "species": resolved_species}
    else:
        resolved_cfg["ogrdb"] = {"enabled": False}
    if resolved_genedb_entries:
        resolved_cfg["gene_db"] = {"enabled": True, "species": resolved_genedb_entries}
    else:
        resolved_cfg["gene_db"] = {"enabled": False}
    if resolved_vquest_entries:
        v_quest_resolved: dict[str, Any] = {"enabled": True, "species": resolved_vquest_entries}
        if vquest_bundle_name:
            v_quest_resolved["bundle"] = vquest_bundle_name
        resolved_cfg["v_quest"] = v_quest_resolved
    else:
        resolved_cfg["v_quest"] = {"enabled": False}
    resolved_cfg["source_priority"] = _SUPPORTED_PRIORITY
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


def build_database(
    preset: "str | list[str] | None" = None,
    build_config: "str | Path | None" = None,
    custom_fasta: "str | Path | Sequence[str | Path] | None" = None,
    force: bool = False,
) -> dict[str, Any]:
    """Build the HMM germline database from Python.

    Programmatic equivalent of ``gracer db build``. Accepts either a preset name,
    a build_config.yml, or a previously-exported ``gracer-build.lock.yml`` for
    reproducible rebuilds. To export a lockfile for the resulting database
    (or any already-built database), call :func:`save_build_config` — no need
    to rebuild.

    Parameters
    ----------
    preset:
        Named preset(s): ``"antibody"``, ``"tcr"``, ``"vhh"``, ``"vnar"``, or a
        list combining several. Mutually exclusive with ``build_config``.
    build_config:
        Path to a build_config.yml or gracer-build.lock.yml (same file format).
        Mutually exclusive with ``preset``.
    custom_fasta:
        One or more IMGT-formatted FASTA paths to include in the build.
        When passed alone (no ``preset`` / ``build_config`` / cwd build_config),
        the build is custom-only with no remote downloads.
    force:
        Rebuild even if a database already exists.

    Returns
    -------
    dict with ``database_dir``, ``built_at``, ``gracer_version``, ``hmm_sha256``.

    Raises
    ------
    DatabaseError
        On any build failure — invalid config, unreachable source, missing
        custom FASTA, existing database without ``force=True``, etc.
    """
    if isinstance(preset, str):
        presets: list[str] | None = [preset]
    elif preset is None:
        presets = None
    else:
        presets = list(preset)

    if custom_fasta is None:
        custom_paths: list[str] = []
    elif isinstance(custom_fasta, (str, Path)):
        custom_paths = [str(custom_fasta)]
    else:
        custom_paths = [str(p) for p in custom_fasta]

    _build_database(
        force=force,
        build_config=str(build_config) if build_config else "",
        presets=presets,
        cli_custom_fasta=custom_paths,
    )

    info_path = _DB_DIR / "build_info.yml"
    info = yaml.safe_load(info_path.read_text()) if info_path.exists() else {}

    return {
        "database_dir": _DB_DIR,
        "built_at": info.get("built_at"),
        "gracer_version": info.get("gracer_version"),
        "hmm_sha256": info.get("hmm_sha256"),
    }


def save_build_config(dest: str | Path | None = None) -> Path:
    """Export the resolved build lockfile to *dest* (default: ./gracer-build.lock.yml).

    Refuses to run when no database has been built — a lockfile without pinned
    versions and the HMM SHA-256 is not a lockfile.  Merges build_info (hash,
    timestamp, version) as a top-level key.
    """
    resolved = _DB_DIR / "gracer-build.lock.yml"
    resolved_legacy = _DB_DIR / "build_config_resolved.yml"  # pre-v2 name
    if not resolved.exists() and resolved_legacy.exists():
        resolved = resolved_legacy
    if not resolved.exists():
        _fail(
            f"no built database found at {_DB_DIR}. Run `gracer db build` (or "
            "`gracer.build_database(...)`) first."
        )

    out = Path(dest) if dest else Path("gracer-build.lock.yml")
    cfg = yaml.safe_load(resolved.read_text()) or {}

    info_path = _DB_DIR / "build_info.yml"
    if info_path.exists():
        cfg["build_info"] = yaml.safe_load(info_path.read_text()) or {}

    out.write_text(yaml.dump(cfg, Dumper=_LockFileDumper, default_flow_style=False, allow_unicode=True))
    return out


def get_database_info() -> dict[str, Any]:
    """Return build metadata for the installed germline HMM database.

    Programmatic equivalent of ``gracer db info``. The returned dict contains
    ``built_at``, ``gracer_version``, and ``hmm_sha256`` — the same fields
    ``gracer db info`` prints. When a resolved lockfile is present alongside
    the build metadata, an additional ``sources`` key maps each contributing
    source (``ogrdb``, ``gene_db``, ``v_quest``, ``custom_fasta``) to the
    species entries (or file paths for ``custom_fasta``) that fed the build.

    Raises
    ------
    DatabaseError
        When no database has been built (``build_info.yml`` is missing).
    """
    info_path = _DB_DIR / "build_info.yml"
    if not info_path.exists():
        raise DatabaseError(
            f"No database found at {_DB_DIR}. Run `gracer db build` (or "
            "`gracer.build_database(...)`) first."
        )
    info: dict[str, Any] = yaml.safe_load(info_path.read_text()) or {}

    lock_path = _DB_DIR / "gracer-build.lock.yml"
    lock_path_legacy = _DB_DIR / "build_config_resolved.yml"  # pre-v2 name
    lock_file = lock_path if lock_path.exists() else lock_path_legacy
    if lock_file.exists():
        cfg = yaml.safe_load(lock_file.read_text()) or {}
        sources: dict[str, Any] = {}
        for src in ("ogrdb", "gene_db", "v_quest"):
            src_cfg = cfg.get(src) or {}
            if src_cfg.get("enabled") and src_cfg.get("species"):
                sources[src] = src_cfg["species"]
        custom = cfg.get("custom_fasta") or []
        if custom:
            sources["custom_fasta"] = custom
        if sources:
            info["sources"] = sources
    return info
