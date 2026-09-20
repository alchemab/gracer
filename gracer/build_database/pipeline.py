import hashlib
import os
import shutil
import tempfile
from datetime import datetime, timezone
from importlib.metadata import version as _pkg_version
from pathlib import Path
from contextlib import contextmanager
from typing import Any, Callable, Iterator, NoReturn, Sequence

import pyhmmer
import requests
import yaml

from gracer.paths import DB_DIR as _DB_DIR
from gracer.paths import GRACER_DIR as _gracer_DIR
from gracer.paths import PIPELINE_DIR as _PIPELINE_DIR

# Progress reporting. The pipeline runs long enough that silence is unhelpful,
# but a library must not decide where its output goes, so steps are announced
# through an injected callback. _build_database sets it for the duration of a
# build; the default discards. Messages carry Rich console markup because the
# CLI is the only caller that renders them — anything else can ignore or strip
# it. Errors do not go here: they raise DatabaseError (see _fail).
_Reporter = Callable[[str], None]


def _no_report(_message: str) -> None:
    pass


_report: _Reporter = _no_report


@contextmanager
def _reporting(reporter: "_Reporter | None") -> Iterator[None]:
    global _report
    previous = _report
    _report = reporter or _no_report
    try:
        yield
    finally:
        _report = previous

from gracer.exceptions import DatabaseError


def _fail(msg: str) -> NoReturn:
    """Raise DatabaseError with a plain-text message.

    Error rendering (Rich formatting, exit code) belongs to the CLI wrapper;
    library callers get an exception they can catch and handle. The `Error:`
    prefix is added by the CLI, so keep messages here without it.
    """
    raise DatabaseError(msg)

_FLOW_SEQUENCE_KEYS = {"loci", "source_priority"}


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
        "gene_db": {
            "species": [
                {"label": "Homo sapiens", "loci": ["IGH", "IGK", "IGL"]},
                {"label": "Mus musculus", "loci": ["IGH", "IGK", "IGL"]},
            ],
        },
    },
    "tcr": {
        "gene_db": {
            "species": [
                {"label": "Homo sapiens", "loci": ["TRA", "TRB", "TRG", "TRD"]},
                {"label": "Mus musculus", "loci": ["TRA", "TRB", "TRG", "TRD"]},
            ],
        },
    },
    "vhh": {
        "gene_db": {
            "species": [
                {"label": "Vicugna pacos", "loci": ["IGH"]},
            ],
        },
    },
    # Shark IgNAR/VNAR heavy-chain-only domains. IMGT/GENE-DB does not carry
    # any Chondrichthyes germlines; V-QUEST reference does (108 IGHV alleles
    # across 8 elasmobranch species, IGHJ, IGHD). Numbering uses conventional
    # heavy-chain schemes — no VNAR-native scheme exists yet — so germline
    # calls are indicative rather than precise.
    "vnar": {
        "v_quest": {
            "species": [
                {"label": "Chondrichthyes", "loci": ["IGH"]},
            ],
        },
    },
}


VALID_PRESETS: tuple[str, ...] = tuple(_PRESETS)


#: Germline releases the presets pin to, bumped with each gracer release. Pinning
#: rather than tracking "latest" means two people on the same gracer get the same
#: database from the same preset, without having to exchange a lockfile first —
#: otherwise a preset build is silently a different database every release cycle.
#: ``latest=True`` (``--latest``) opts out when currency matters more.
_PRESET_GENEDB_VERSION = "2026-09-14"
_PRESET_VQUEST_VERSION = "202631-1"


def _expand_presets(presets: list[str], latest: bool = False) -> dict[str, Any]:
    """Merge one or more presets into an in-memory build config dict.

    Presets are opaque: each contributes fixed OGRDB, GENE-DB, and/or V-QUEST
    species lists. Duplicates across presets are silently allowed (no preset
    overlaps today; merging preserves order).

    *latest* resolves germlines against the newest upstream release instead of the
    versions pinned above.
    """
    unknown = [p for p in presets if p not in _PRESETS]
    if unknown:
        _fail(
            f"Unknown preset(s) {unknown}. Choose from: {list(VALID_PRESETS)}."
        )

    ogrdb_species: list[dict[str, Any]] = []
    genedb_species: list[dict[str, Any]] = []
    vquest_species: list[dict[str, Any]] = []
    for name in presets:
        p = _PRESETS[name]
        for _key, _dest in (("ogrdb", ogrdb_species), ("gene_db", genedb_species),
                            ("v_quest", vquest_species)):
            _dest.extend(p.get(_key, {}).get("species", []))

    genedb_version = "latest" if latest else _PRESET_GENEDB_VERSION
    vquest_version = "latest" if latest else _PRESET_VQUEST_VERSION

    v_quest_cfg: dict[str, Any]
    if vquest_species:
        v_quest_cfg = {"enabled": True, "version": vquest_version, "species": vquest_species}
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
            {"enabled": True, "version": genedb_version, "species": genedb_species}
            if genedb_species
            else {"enabled": False}
        ),
        "v_quest": v_quest_cfg,
        "custom_fasta": [],
    }
    return cfg


def _describe_type(value: Any) -> str:
    """Human-readable YAML-ish type name for error messages."""
    return {
        dict: "a mapping",
        list: "a list",
        str: "a string",
        int: "a number",
        float: "a number",
        bool: "a boolean",
        type(None): "empty",
    }.get(type(value), f"a {type(value).__name__}")


def _require_mapping(value: Any, what: str) -> dict[str, Any]:
    """Return *value* as a mapping, or fail with a message naming *what*.

    ``None`` (an absent or empty YAML block) is treated as an empty mapping;
    any other non-mapping is a config error rather than a traceback.
    """
    if value is None:
        return {}
    if not isinstance(value, dict):
        _fail(f"{what} must be a mapping, got {_describe_type(value)}.")
    return value


def _require_species_list(value: Any, what: str) -> list[Any]:
    """Return *value* as a list of species entries, or fail cleanly.

    A bare string is rejected explicitly: iterating it would silently yield one
    entry per character, producing a build that quietly fetches nothing useful.
    """
    if value is None:
        return []
    if isinstance(value, str):
        _fail(
            f"{what} must be a list of species, got a string. "
            f"Did you mean `{what}:` followed by a `- {value}` list item?"
        )
    if not isinstance(value, list):
        _fail(f"{what} must be a list of species, got {_describe_type(value)}.")
    return value


def _check_species_item(item: Any, what: str) -> None:
    """Fail unless *item* is a usable species entry (a label string or mapping).

    Anything else (a number, a nested list, ``None``) would otherwise reach the
    fetchers and raise an AttributeError partway through a build.
    """
    if not isinstance(item, (str, dict)):
        _fail(
            f"{what} entries must be a species name or a mapping with a "
            f"'label' key, got {_describe_type(item)} ({item!r})."
        )


def _check_loci(item: dict[str, Any], what: str) -> None:
    """Validate the optional 'loci' field of a species entry."""
    loci = item.get("loci")
    if not loci:
        return
    label = item.get("label")
    if isinstance(loci, str):
        _fail(
            f"loci for {label!r} in {what} must be a list, got a string. "
            f"Did you mean `loci: [{loci}]`?"
        )
    if not isinstance(loci, list):
        _fail(
            f"loci for {label!r} in {what} must be a list, got "
            f"{_describe_type(loci)}."
        )
    bad = [x for x in loci if not isinstance(x, str)]
    if bad:
        _fail(
            f"loci for {label!r} in {what} must be strings, got "
            f"{_describe_type(bad[0])} ({bad[0]!r})."
        )
    unknown = sorted(set(loci) - _VALID_LOCI)
    if unknown:
        _fail(f"Unknown loci {unknown} for {label!r}. Valid: {sorted(_VALID_LOCI)}.")


@contextmanager
def _fetch_errors(reachable_as: str, failed_as: str) -> Iterator[None]:
    """Translate a fetcher's exceptions into DatabaseError naming the source.

    ``reachable_as`` names the service in the network-unreachable message,
    ``failed_as`` in the generic one — V-QUEST spells those differently.
    """
    try:
        yield
    except (requests.ConnectionError, requests.Timeout) as exc:
        _fail(
            f"Could not reach {reachable_as} ({exc.__class__.__name__}). "
            "Check your network connection and try again."
        )
    except ValueError as exc:
        _fail(str(exc))
    except Exception as exc:
        _fail(f"{failed_as} download failed: {exc}")


def _validate_build_config(cfg: dict[str, Any]) -> None:
    """Validate build config; raises DatabaseError on hard errors."""
    import re

    if cfg is None:
        _fail(
            "build config is empty. It must be a mapping with at least one "
            "enabled source (gene_db, ogrdb, v_quest, or custom_fasta)."
        )
    if not isinstance(cfg, dict):
        _fail(
            f"build config must be a mapping at the top level, got "
            f"{_describe_type(cfg)}."
        )

    ogrdb_cfg = _require_mapping(cfg.get("ogrdb"), "ogrdb")
    gene_db_cfg = _require_mapping(cfg.get("gene_db"), "gene_db")
    v_quest_cfg = _require_mapping(cfg.get("v_quest"), "v_quest")
    _require_mapping(cfg.get("filters"), "filters")

    custom_fasta = cfg.get("custom_fasta")
    if custom_fasta is not None and not isinstance(custom_fasta, list):
        _fail(
            f"custom_fasta must be a list of paths, got "
            f"{_describe_type(custom_fasta)}."
        )
    for item in custom_fasta or []:
        if not isinstance(item, (str, dict)):
            _fail(
                f"custom_fasta entries must be a path or a mapping with a "
                f"'path' key, got {_describe_type(item)} ({item!r})."
            )

    for _src_name, _src_cfg in (
        ("ogrdb", ogrdb_cfg),
        ("gene_db", gene_db_cfg),
        ("v_quest", v_quest_cfg),
    ):
        _require_species_list(_src_cfg.get("species"), f"{_src_name}.species")
        if _src_cfg.get("enabled", False) and not _src_cfg.get("species"):
            _fail(
                f"{_src_name}.enabled is true but {_src_name}.species "
                "is empty or missing."
            )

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

    # Per-item checks, in source order. ogrdb has no per-species version syntax
    # to police; gene_db and v_quest differ only in the accepted spelling —
    # v_quest also takes an IMGT release string like "202631-1" alongside the
    # archive date (the vquest-releases archive dir name).
    for _src_name, _src_cfg, _ver_re, _ver_hint in (
        ("ogrdb", ogrdb_cfg, "", ""),
        ("gene_db", gene_db_cfg, r"^\d{4}-\d{2}-\d{2}$", '"latest" or "YYYY-MM-DD"'),
        (
            "v_quest",
            v_quest_cfg,
            r"^(\d{6}-\d+|\d{4}-\d{2}-\d{2})$",
            '"latest", an IMGT release string like "202631-1", '
            'or a date "YYYY-MM-DD"',
        ),
    ):
        for item in _src_cfg.get("species") or []:
            _check_species_item(item, f"{_src_name}.species")
            if not isinstance(item, dict):
                continue
            _check_loci(item, f"{_src_name}.species")
            per_ver = item.get("version")
            if not _ver_re or per_ver is None:
                continue
            per_ver_str = str(per_ver)
            if per_ver_str != "latest" and not re.match(_ver_re, per_ver_str):
                _fail(
                    f'{_src_name} species version for {item.get("label")!r} '
                    f"must be {_ver_hint}, got {per_ver_str!r}."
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
    reporter: "_Reporter | None" = None,
    latest: bool = False,
) -> None:
    with _reporting(reporter):
        _build_database_inner(force, build_config, presets, cli_custom_fasta, latest)


def _build_database_inner(
    force: bool = False,
    build_config: str = "",
    presets: list[str] | None = None,
    cli_custom_fasta: list[str] | None = None,
    latest: bool = False,
) -> None:
    dat_dir = _DB_DIR / "hmms"

    if dat_dir.exists() and not force:
        _fail(
            f"HMM database already exists at {dat_dir}. Rebuild with --force "
            "(CLI) or force=True (Python)."
        )

    if presets and build_config:
        _fail("preset and build_config are mutually exclusive.")

    if latest and not presets:
        _fail(
            "latest only applies to --preset builds. A build config or lockfile "
            "carries its own germline versions; edit them there instead."
        )

    cli_custom_fasta = cli_custom_fasta or []

    # Resolve config: --preset > --build-config > cwd/build_config.yml > package default.
    # Special case: --custom-fasta with no other source flag builds a custom-only config
    # (no remote fetches) — the most likely intent for someone supplying private germlines.
    if presets:
        cfg = _expand_presets(presets, latest)
        _report(f"Using preset(s): {', '.join(presets)}")
    elif not build_config and not Path("build_config.yml").exists() and cli_custom_fasta:
        # No presets means every source disabled — exactly this config.
        cfg = _expand_presets([])
        _report("Using custom FASTA only (no IMGT/GENE-DB or OGRDB downloads).")
    else:
        if build_config:
            config_path = Path(build_config)
            _report(f"Using custom build config: {config_path}")
        elif Path("build_config.yml").exists():
            config_path = Path("build_config.yml")
            _report(f"Using custom build config: {config_path.resolve()}")
        else:
            config_path = _gracer_DIR / "build_database" / "default_build_config.yml"
            _report(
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
        _report(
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
        _report(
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
            _report(
                "[bold cyan]\\[1a/5][/bold cyan] Downloading from IMGT/GENE-DB..."
            )
            with _fetch_errors("IMGT/GENE-DB", "IMGT/GENE-DB"):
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
            _report("[bold cyan]\\[1b/5][/bold cyan] Downloading from OGRDB...")
            # Extract pinned set versions keyed by (label, strain) from resolved config
            pre_resolved: dict[tuple[str, str | None], dict[str, int]] = {}
            for item in fetch_ogrdb._expand_species_items(remaining_ogrdb):
                if isinstance(item, dict) and "set_versions" in item:
                    label = item.get("label", "")
                    strain = item.get("strains")
                    if label:
                        pre_resolved[(label, strain)] = item["set_versions"]
            with _fetch_errors("OGRDB", "OGRDB"):
                result = fetch_ogrdb.main(
                    species=remaining_ogrdb,
                    version=ogrdb_version,
                    output_dir=tmpdir,
                    nt_output_dir=tmpdir,
                    pre_resolved=pre_resolved or None,
                )
            ogrdb_written, per_entry_set_versions = result if result else (set(), {})

        # ── Step 1c: V-QUEST reference directory ────────────────────────────
        # Runs after gene_db so higher-priority sources win on species overlap.
        # Entry-level dedupe (as gene_db does against ogrdb) isn't sufficient
        # here because V-QUEST entries can be taxonomic groups covering many
        # species; instead fetch_vquest.main drops records for species already
        # written by ogrdb/gene_db before writing.
        resolved_vquest_entries: list[dict[str, str]] = []
        if vquest_species:
            _report(
                "[bold cyan]\\[1c/5][/bold cyan] Downloading from IMGT/V-QUEST reference..."
            )
            genedb_written = {
                fetch_genedb.normalise_species(e["label"]) or ""
                for e in resolved_genedb_entries
            }
            genedb_written.discard("")
            with _fetch_errors("IMGT V-QUEST", "V-QUEST"):
                resolved_vquest_entries, _ = fetch_vquest.main(
                    species=vquest_species,
                    output_dir=tmpdir,
                    nt_output_dir=tmpdir,
                    skip_species_keys=ogrdb_written | genedb_written,
                )

        # ── Step 1d: custom FASTA files ────────────────────────────────────
        if custom_fasta_list:
            from gracer.build_database.custom_fasta import \
                process_custom_fasta
            from gracer.exceptions import CustomFastaError

            _report(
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
            _report(_OGRDB_ATTRIBUTION)
        if resolved_genedb_entries or resolved_vquest_entries:
            _report(_IMGT_ATTRIBUTION)

        # ── Step 2: format alignments ───────────────────────────────────────
        _report("[bold cyan]\\[2/5][/bold cyan] Formatting alignments...")
        format_alignments.main(
            work_dir=tmpdir,
            exclude_pseudogenes=exclude_pseudogenes,
            exclude_partial=exclude_partial,
        )

        # ── Step 3 & 4: build + press HMMs (pyhmmer, no external binaries) ───
        _report("[bold cyan]\\[3/5][/bold cyan] Building HMM database...")
        alphabet = pyhmmer.easel.Alphabet.amino()
        background = pyhmmer.plan7.Background(alphabet)
        builder = pyhmmer.plan7.Builder(alphabet, architecture="hand")
        hmm_file_path = tmpdir / "hmms" / "germline.hmm"
        stockholm_path = tmpdir / "alignments" / "alignments.stockholm"
        # A config can be structurally valid yet yield no alignable V genes —
        # e.g. a custom FASTA holding only J-REGIONs, or a species/loci
        # combination with nothing left after the pseudogene/partial filters.
        # Catch that here: pyhmmer would otherwise raise "Could not determine
        # format of file" against a temp path that no longer exists by the time
        # the user reads it.
        if not stockholm_path.exists() or stockholm_path.stat().st_size == 0:
            _fail(
                "no alignments were produced, so there is nothing to build HMMs "
                "from. Every configured source was fetched, but no V-REGION "
                "survived to the alignment stage.\n"
                "Common causes: a custom FASTA with no V-REGION records; a "
                "species/loci combination with no functional genes; or filters "
                "(exclude_pseudogenes / exclude_partial) removing every entry.\n"
                "Check the step [2/5] output above for which species and chains "
                "were written."
            )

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
        if not hmms:
            _fail(
                "the alignment file parsed but contained no usable alignments, "
                "so no HMMs could be built. Check the step [2/5] output above "
                "for which species and chains were written."
            )

        with open(hmm_file_path, "wb") as fh:
            for hmm in hmms:
                hmm.write(fh)

        _report("[bold cyan]\\[4/5][/bold cyan] Pressing HMM database...")
        pyhmmer.hmmer.hmmpress(hmms, str(hmm_file_path))

        # ── Install results ─────────────────────────────────────────────────
        # Staged, then swapped by rename. Copying straight over the live
        # database would leave it unusable-but-plausible if the copy died
        # partway: `db info` reads build_info.yml, so a half-installed database
        # reports the *previous* build as healthy while numbering fails. The
        # slow copies below happen off to the side; the live database is only
        # touched by the same-filesystem renames in the swap block, and a
        # failure there is rolled back.
        db_data_dir = _DB_DIR
        db_data_dir.mkdir(exist_ok=True)

        staging_hmms = db_data_dir / ".hmms.incoming"
        staging_json = db_data_dir / ".database.json.incoming"
        backup_hmms = db_data_dir / ".hmms.backup"

        # Clear leftovers from an earlier interrupted install.
        for stale_dir in (staging_hmms, backup_hmms):
            if stale_dir.exists():
                shutil.rmtree(stale_dir, ignore_errors=True)
        staging_json.unlink(missing_ok=True)

        shutil.copytree(tmpdir / "hmms", staging_hmms)
        shutil.copy(tmpdir / "alignments" / "database.json", staging_json)

        # hmms/ and database.json must move together: a new HMM set paired with
        # the previous database.json is as broken as a missing one. Track how
        # far the swap got so a partial swap can be unwound in reverse.
        _SWAP_NOTHING, _SWAP_OLD_MOVED, _SWAP_NEW_IN_PLACE, _SWAP_DONE = range(4)
        swap_stage = _SWAP_NOTHING
        try:
            if dat_dir.exists():
                dat_dir.rename(backup_hmms)
            swap_stage = _SWAP_OLD_MOVED
            staging_hmms.rename(dat_dir)
            swap_stage = _SWAP_NEW_IN_PLACE
            os.replace(staging_json, db_data_dir / "database.json")
            swap_stage = _SWAP_DONE
        finally:
            if swap_stage != _SWAP_DONE:
                # Unwind in reverse so the previous database comes back intact.
                if swap_stage >= _SWAP_NEW_IN_PLACE:
                    dat_dir.rename(staging_hmms)
                if swap_stage >= _SWAP_OLD_MOVED and backup_hmms.exists():
                    backup_hmms.rename(dat_dir)
                shutil.rmtree(staging_hmms, ignore_errors=True)
                staging_json.unlink(missing_ok=True)
            shutil.rmtree(backup_hmms, ignore_errors=True)

    # ── Optional: IgBLAST BLAST databases (reads from installed database.json) ──
    if shutil.which("makeblastdb"):
        _report(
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
            _report(
                f"[yellow]Warning:[/yellow] IgBLAST database build failed: {exc}"
            )
    else:
        _report(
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
        resolved_cfg["v_quest"] = {"enabled": True, "species": resolved_vquest_entries}
    else:
        resolved_cfg["v_quest"] = {"enabled": False}
    resolved_cfg["source_priority"] = _SUPPORTED_PRIORITY

    hmm_file = _DB_DIR / "hmms" / "germline.hmm"
    new_sha = _hash_file(hmm_file)
    this_version = _pkg_version("gracer")
    build_info = {
        "built_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "gracer_version": this_version,
        "hmm_sha256": new_sha,
    }
    (_DB_DIR / "build_info.yml").write_text(
        yaml.dump(build_info, default_flow_style=False)
    )

    # Stamp the build that just happened, not the one we were asked to reproduce.
    # `resolved_cfg` starts as a copy of the supplied config, so echoing its
    # build_info would give the exported lockfile a hash this database does not
    # have: rebuilding from a lockfile and diffing it against the exported one
    # would then always match, hiding exactly the drift the hash exists to catch.
    # With the real values here, the two lockfiles are identical if and only if
    # the rebuild genuinely reproduced the database.
    resolved_cfg["build_info"] = build_info
    resolved_config_path = _DB_DIR / "gracer-build.lock.yml"
    resolved_config_path.write_text(
        yaml.dump(resolved_cfg, Dumper=_LockFileDumper, default_flow_style=False, allow_unicode=True)
    )

    # A lockfile that does not reproduce is the failure the hash exists to catch,
    # so it exits non-zero rather than warning. The database is still built and
    # usable — it simply is not the one that was asked for. Adopting it needs no
    # flag: the lockfile written above describes *this* build, so committing it
    # makes the next build from it match and exit 0.
    expected = cfg.get("build_info") or {}
    expected_sha = expected.get("hmm_sha256")
    expected_ver = expected.get("gracer_version")

    # Fires whether or not the hash matches: an identical database says nothing
    # about the code that consumes it, and numbering or annotation may have moved.
    if expected_ver and expected_ver != this_version:
        _report(
            f"[yellow]Warning:[/yellow] this lockfile was written by gracer "
            f"{expected_ver} and you are running {this_version}. Results may differ "
            f"even where the database is byte-identical, because the code that "
            f"reads it has changed."
        )

    if expected_sha and expected_sha != new_sha:
        if expected_ver and expected_ver != this_version:
            cause = (
                f"The lockfile was written by gracer {expected_ver}; a different "
                f"gracer cannot be expected to reproduce it."
            )
        else:
            cause = (
                "gracer versions match, so an upstream germline release changed "
                "since the lockfile was written."
            )
        _fail(
            f"this database does not reproduce the supplied lockfile.\n"
            f"  expected {expected_sha}\n"
            f"  got      {new_sha}\n"
            f"{cause}\n"
            f"The database is built and usable. To adopt it as the new reference, "
            f"commit the lockfile just written to {resolved_config_path}, which "
            f"records this build."
        )

    _report("[bold green]gracer database built successfully.[/bold green]")


def build_database(
    preset: "str | list[str] | None" = None,
    build_config: "str | Path | None" = None,
    custom_fasta: "str | Path | Sequence[str | Path] | None" = None,
    force: bool = False,
    reporter: "_Reporter | None" = None,
    latest: bool = False,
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
    latest:
        Resolve preset germlines against the newest upstream release instead of
        the versions the presets pin. ``preset`` only — a build config or lockfile
        carries its own versions.

    reporter:
        Called with a progress message as each build step starts. Messages
        carry Rich console markup, which the CLI renders and other callers can
        ignore. Failures raise :class:`DatabaseError` rather than going here.

    Returns
    -------
    dict with ``database_dir``, ``built_at``, ``gracer_version``, ``hmm_sha256``.

    Raises
    ------
    DatabaseError
        On any build failure — invalid config, unreachable source, missing
        custom FASTA, existing database without ``force=True``, etc. Also when a
        supplied lockfile records an ``hmm_sha256`` the rebuild does not
        reproduce; the database is built and installed before this is raised.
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
        reporter=reporter,
        latest=latest,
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
