import hashlib
import os
import shutil
import tempfile
from datetime import datetime, timezone
from importlib.metadata import version as _pkg_version
from pathlib import Path
from contextlib import contextmanager
from typing import Any, Callable, Iterator, NamedTuple, NoReturn, Sequence

import pyhmmer
import requests
import yaml

from gracer.germline_db._imgt import PARTIAL_MODES
from gracer.exceptions import DatabaseError
from gracer.loci import ALL_LOCI, IG_LOCI
from gracer.paths import DB_DIR as _DB_DIR
from gracer.paths import HMM_DIR as _HMM_DIR
from gracer.paths import IGBLAST_DB_DIR as _IGBLAST_DB_DIR
from gracer.paths import IGBLAST_NT_DB_DIR as _IGBLAST_NT_DB_DIR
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


def _fail(msg: str) -> NoReturn:
    """Raise DatabaseError with a plain-text message.

    Error rendering (Rich formatting, exit code) belongs to the CLI wrapper;
    library callers get an exception they can catch and handle. The `Error:`
    prefix is added by the CLI, so keep messages here without it.
    """
    raise DatabaseError(msg)

_FLOW_SEQUENCE_KEYS = {"loci"}


# Attribution reminders, emitted once per build for each upstream source that
# contributed records. OGRDB and IMGT (GENE-DB + V-QUEST; CC BY 4.0 since
# 1 July 2026) both require attribution, not commercial-use restrictions.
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


_VALID_LOCI = frozenset(ALL_LOCI)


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
        "filters": {"exclude_pseudogenes": True, "exclude_partial": "5prime"},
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


# Version spellings each source accepts besides "latest": gene_db pins by
# archive date; v_quest also takes the IMGT release string ("202631-1") that
# names the vquest-releases archive directory.
_VERSION_FORMATS: dict[str, tuple[str, str]] = {
    "gene_db": (r"^\d{4}-\d{2}-\d{2}$", '"latest" or "YYYY-MM-DD"'),
    "v_quest": (
        r"^(\d{6}-\d+|\d{4}-\d{2}-\d{2})$",
        '"latest", an IMGT release string like "202631-1", or a date "YYYY-MM-DD"',
    ),
}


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

    # Refused rather than warned about: a newer schema read as v1 would build
    # something other than what the file asks for, which is the drift lockfiles
    # exist to stop.
    schema_version = cfg.get("schema_version", 1)
    if schema_version != 1:
        _fail(
            f"build config schema_version {schema_version!r} is not supported by "
            f"gracer {_pkg_version('gracer')}, which reads schema_version 1. "
            "Upgrade gracer to build from this config."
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
        if isinstance(item, dict):
            if not item.get("path"):
                _fail(f"custom_fasta entry {item!r} has no 'path'.")
            if item.get("sequence_type") not in (None, "nt", "aa"):
                _fail(
                    f"custom_fasta sequence_type for {item['path']!r} must be "
                    f'"nt" or "aa", got {item["sequence_type"]!r}.'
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

    # Reverse trap: species listed but not enabled. A disabled source is
    # skipped, so this is almost always a config mistake.
    for _src_name, _src_cfg, _src_label in (
        ("ogrdb", ogrdb_cfg, "OGRDB"),
        ("gene_db", gene_db_cfg, "IMGT/GENE-DB"),
        ("v_quest", v_quest_cfg, "V-QUEST reference"),
    ):
        if _src_cfg.get("species") and not _src_cfg.get("enabled", False):
            _fail(
                f"{_src_name}.species is populated but {_src_name}.enabled is not true; "
                f"{_src_label} would be silently skipped. Add `enabled: true` under "
                f"{_src_name}, or remove the species list if this section is "
                "intentionally disabled."
            )

    ogrdb_version = ogrdb_cfg.get("version", "latest")
    if ogrdb_version != "latest" and not (
        isinstance(ogrdb_version, int) and ogrdb_version > 0
    ):
        _fail(
            f'ogrdb.version must be a positive integer or "latest", got {ogrdb_version!r}.'
        )

    for _src_name, _src_cfg in (("gene_db", gene_db_cfg), ("v_quest", v_quest_cfg)):
        _ver_re, _ver_hint = _VERSION_FORMATS[_src_name]
        _version = str(_src_cfg.get("version", "latest"))
        if _version != "latest" and not re.match(_ver_re, _version):
            _fail(f"{_src_name}.version must be {_ver_hint}, got {_version!r}.")

    # Per-item checks, in source order. ogrdb has no per-species version syntax
    # to police.
    for _src_name, _src_cfg in (
        ("ogrdb", ogrdb_cfg), ("gene_db", gene_db_cfg), ("v_quest", v_quest_cfg),
    ):
        for item in _src_cfg.get("species") or []:
            _check_species_item(item, f"{_src_name}.species")
            if not isinstance(item, dict):
                continue
            _check_loci(item, f"{_src_name}.species")
            per_ver = item.get("version")
            if _src_name not in _VERSION_FORMATS or per_ver is None:
                continue
            _ver_re, _ver_hint = _VERSION_FORMATS[_src_name]
            per_ver_str = str(per_ver)
            if per_ver_str != "latest" and not re.match(_ver_re, per_ver_str):
                _fail(
                    f'{_src_name} species version for {item.get("label")!r} '
                    f"must be {_ver_hint}, got {per_ver_str!r}."
                )


def _build_database(
    force: bool = False,
    build_config: str = "",
    presets: list[str] | None = None,
    cli_custom_fasta: list[str] | None = None,
    reporter: "_Reporter | None" = None,
    latest: bool = False,
    allow_mismatch: bool = False,
) -> None:
    """Resolve the config, fetch every source and build the database, check
    it against the lockfile supplied (if any), then install it and write the
    lockfile describing it."""
    with _reporting(reporter):
        if _HMM_DIR.exists() and not force:
            _fail(
                f"HMM database already exists at {_HMM_DIR}. Rebuild with --force "
                "(CLI) or force=True (Python)."
            )
        if presets and build_config:
            _fail("preset and build_config are mutually exclusive.")
        if latest and not presets:
            _fail(
                "latest only applies to --preset builds. A build config or lockfile "
                "carries its own germline versions; edit them there instead."
            )

        cfg, base_dir = _resolve_config(build_config, presets, bool(cli_custom_fasta), latest)
        plan = _plan_sources(cfg, base_dir, cli_custom_fasta or [])
        with tempfile.TemporaryDirectory() as tmp:
            tmpdir = Path(tmp)
            fetched = _fetch_sources(plan, tmpdir)
            _build_hmms(tmpdir, plan)
            build_info = _hash_build(tmpdir)
            # Before _install, so a lockfile that does not reproduce leaves the
            # live database untouched instead of replacing it.
            _check_reproduces(cfg, build_info, allow_mismatch)
            _write_lockfile(tmpdir, plan, fetched, build_info)
            _install(tmpdir)
        _build_igblast_dbs()
        _report("[bold green]gracer database built successfully.[/bold green]")


def _resolve_config(
    build_config: str, presets: list[str] | None, has_cli_custom_fasta: bool, latest: bool,
) -> tuple[dict[str, Any], Path]:
    """The build config to use, validated, and the directory its relative
    custom_fasta paths resolve against.

    The caller has to name what to build: --preset, --build-config, or
    --custom-fasta on its own (a custom-only build with no remote fetches).
    There is no implicit default, so a build never depends on which directory
    it ran in or on which germline release was newest that week.
    """
    if presets:
        _report(f"Using preset(s): {', '.join(presets)}")
        cfg: Any = _expand_presets(presets, latest)
        base_dir = Path.cwd()
    elif build_config:
        config_path = Path(build_config)
        if not config_path.is_file():
            _fail(f"build config not found at {str(config_path)!r}.")
        _report(f"Using build config: {config_path}")
        cfg = yaml.safe_load(config_path.read_text())
        base_dir = config_path.resolve().parent
    elif has_cli_custom_fasta:
        # No presets means every source disabled — exactly this config.
        _report("Using custom FASTA only (no IMGT/GENE-DB or OGRDB downloads).")
        cfg = _expand_presets([])
        base_dir = Path.cwd()
    else:
        _fail(
            "nothing to build. Name the germlines with one of:\n"
            "  --preset antibody         human + mouse IG (also tcr, vhh, vnar)\n"
            "  --build-config PATH       a build config or an exported lockfile\n"
            "  --custom-fasta PATH       your own germlines, no downloads\n"
            "`gracer db init-config` writes an annotated build config to start from."
        )
    _validate_build_config(cfg)
    return cfg, base_dir


class _CustomFasta(NamedTuple):
    path: Path                  # absolute
    sequence_type: str | None   # "nt" / "aa"; None = detect per record
    sha256: str                 # of the file as read for this build


class _SourcePlan(NamedTuple):
    """What a validated config asks the fetch step for."""

    genedb_entries: list[dict[str, Any]]   # each with a resolved version
    ogrdb_species: list[Any]
    ogrdb_version: Any
    vquest_species: list[Any]
    custom_fasta: list[_CustomFasta]
    exclude_pseudogenes: bool
    exclude_partial: str   # one of _imgt.PARTIAL_MODES


def _partial_mode(value: Any) -> str:
    """``filters.exclude_partial`` as one of _imgt.PARTIAL_MODES. ``false``
    and ``true`` read as ``none`` and ``all``."""
    if value is False:
        return "none"
    if value is True:
        return "all"
    if value in PARTIAL_MODES:
        return str(value)
    _fail(
        f"filters.exclude_partial must be one of {', '.join(PARTIAL_MODES)} "
        f"(or true / false), got {value!r}."
    )


def _plan_custom_fasta(
    cfg: dict[str, Any], base_dir: Path, cli_custom_fasta: list[str],
) -> list[_CustomFasta]:
    """Config entries (a path, or a mapping with 'path' and optional
    'sequence_type' and 'sha256') then --custom-fasta paths, which always
    auto-detect. Config paths resolve against *base_dir*, CLI ones against the
    working directory. Fails on a missing file, or on one whose content no
    longer matches the sha256 a lockfile recorded for it — caught here, before
    any download, rather than as an unexplained database hash mismatch."""
    entries: list[tuple[Path, str | None, str | None]] = []
    for item in cfg.get("custom_fasta") or []:
        if isinstance(item, str):
            item = {"path": item}
        path = base_dir / Path(item["path"]).expanduser()
        entries.append((path, item.get("sequence_type"), item.get("sha256")))
    entries += [(Path(path), None, None) for path in cli_custom_fasta]

    planned: list[_CustomFasta] = []
    for path, sequence_type, expected_sha in entries:
        path = path.resolve()
        if not path.is_file():
            _fail(f"custom_fasta path not found: {path}")
        sha = _hash_file(path)
        if expected_sha and expected_sha != sha:
            _fail(
                f"custom FASTA {path} has changed since the lockfile was written.\n"
                f"  expected {expected_sha}\n"
                f"  got      {sha}\n"
                "To build from the file as it is now, delete its sha256 line from "
                "the lockfile."
            )
        planned.append(_CustomFasta(path, sequence_type, sha))
    return planned


def _plan_sources(
    cfg: dict[str, Any], base_dir: Path, cli_custom_fasta: list[str],
) -> _SourcePlan:
    """Flatten the validated config into per-source fetch lists; fails when
    nothing is configured or a custom FASTA path is missing."""
    gene_db_cfg = cfg.get("gene_db") or {}
    ogrdb_cfg = cfg.get("ogrdb") or {}
    v_quest_cfg = cfg.get("v_quest") or {}
    filters_cfg = cfg.get("filters") or {}

    # Each gene_db entry gets a version (per-species or global). The 'loci'
    # field is kept so TCR-only entries can be told apart from IG entries.
    genedb_entries: list[dict[str, Any]] = []
    if gene_db_cfg.get("enabled", False):
        global_version = gene_db_cfg.get("version", "latest")
        for item in gene_db_cfg.get("species") or []:
            if isinstance(item, str):
                item = {"label": item}
            entry: dict[str, Any] = {
                "label": item.get("label", ""),
                "version": str(item.get("version") or global_version),
            }
            if item.get("loci"):
                entry["loci"] = item["loci"]
            genedb_entries.append(entry)

    custom_fasta = _plan_custom_fasta(cfg, base_dir, cli_custom_fasta)

    plan = _SourcePlan(
        genedb_entries=genedb_entries,
        ogrdb_species=(ogrdb_cfg.get("species") or []) if ogrdb_cfg.get("enabled", False) else [],
        ogrdb_version=ogrdb_cfg.get("version", "latest"),
        vquest_species=(v_quest_cfg.get("species") or []) if v_quest_cfg.get("enabled", False) else [],
        custom_fasta=custom_fasta,
        exclude_pseudogenes=bool(filters_cfg.get("exclude_pseudogenes", True)),
        exclude_partial=_partial_mode(filters_cfg.get("exclude_partial", "5prime")),
    )
    if not (plan.genedb_entries or plan.ogrdb_species or plan.vquest_species or plan.custom_fasta):
        _fail(
            "no species configured. Set ogrdb.species, gene_db.species, "
            "v_quest.species, or custom_fasta."
        )
    return plan


class _Fetched(NamedTuple):
    """What each source actually contributed, pinned for the lockfile."""

    genedb_entries: list[dict[str, Any]]
    ogrdb_set_versions: dict[tuple[str, str | None], dict[str, int]]
    vquest_entries: list[dict[str, str]]


def _fetch_sources(plan: _SourcePlan, tmpdir: Path) -> _Fetched:
    """Step 1: write every source's germline FASTAs under *tmpdir*, higher
    priority sources first so they win on species overlap."""
    # Imported here rather than at module scope: they pull in Biopython, which
    # `db info` and `export_lockfile` never need.
    from gracer.germline_db import fetch_genedb, fetch_ogrdb, fetch_vquest

    for sub in ("fasta", "fasta_nt", "alignments", "hmms"):
        (tmpdir / sub).mkdir(parents=True, exist_ok=True)

    # ── Step 1a: GENE-DB (runs first; takes priority over ogrdb) ────────────
    resolved_genedb_entries: list[dict[str, Any]] = []
    genedb_wrote_ig: set[str] = set()
    if plan.genedb_entries:
        _report("[bold cyan]\\[1a/5][/bold cyan] Downloading from IMGT/GENE-DB...")
        with _fetch_errors("IMGT/GENE-DB", "IMGT/GENE-DB"):
            resolved_genedb_entries = fetch_genedb.main(
                species=plan.genedb_entries,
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
            if not loci or set(loci) & IG_LOCI:
                genedb_wrote_ig.add(norm)

    # ── Step 1b: OGRDB (skipped for species where gene_db wrote IG) ─────────
    ogrdb_written: set[str] = set()
    ogrdb_set_versions: dict[tuple[str, str | None], dict[str, int]] = {}
    remaining_ogrdb: list[Any] = [
        entry for entry in plan.ogrdb_species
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
                version=plan.ogrdb_version,
                output_dir=tmpdir,
                nt_output_dir=tmpdir,
                pre_resolved=pre_resolved or None,
            )
        ogrdb_written, ogrdb_set_versions = result if result else (set(), {})

    # ── Step 1c: V-QUEST reference directory ────────────────────────────────
    # Runs after gene_db so higher-priority sources win on species overlap.
    # Entry-level dedupe (as gene_db does against ogrdb) isn't sufficient
    # here because V-QUEST entries can be taxonomic groups covering many
    # species; instead fetch_vquest.main drops records for species already
    # written by ogrdb/gene_db before writing.
    resolved_vquest_entries: list[dict[str, str]] = []
    if plan.vquest_species:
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
                species=plan.vquest_species,
                output_dir=tmpdir,
                nt_output_dir=tmpdir,
                skip_species_keys=ogrdb_written | genedb_written,
            )

    # ── Step 1d: custom FASTA files ─────────────────────────────────────────
    if plan.custom_fasta:
        from gracer.germline_db.custom_fasta import process_custom_fasta
        from gracer.exceptions import CustomFastaError

        _report("[bold cyan]\\[1d/5][/bold cyan] Processing custom FASTA files...")
        for custom in plan.custom_fasta:
            is_nt = None if custom.sequence_type is None else custom.sequence_type == "nt"
            try:
                process_custom_fasta(file_path=custom.path, output_dir=tmpdir, is_nt=is_nt)
            except CustomFastaError as exc:
                _fail(str(exc))

    # ── Attribution reminders: one line per upstream source used ────────────
    # Deduped across gene_db + v_quest so a combined preset (e.g. antibody
    # + vnar) does not emit the IMGT line twice. Custom FASTA carries the
    # user's own provenance so no reminder is emitted for it.
    if ogrdb_written:
        _report(_OGRDB_ATTRIBUTION)
    if resolved_genedb_entries or resolved_vquest_entries:
        _report(_IMGT_ATTRIBUTION)

    return _Fetched(resolved_genedb_entries, ogrdb_set_versions, resolved_vquest_entries)


def _build_hmms(tmpdir: Path, plan: _SourcePlan) -> None:
    """Steps 2-4: align the fetched germlines, build one HMM per alignment
    with pyhmmer (no external binaries) and press them, all under *tmpdir*."""
    from gracer.germline_db import format_alignments

    _report("[bold cyan]\\[2/5][/bold cyan] Formatting alignments...")
    format_alignments.main(
        work_dir=tmpdir,
        exclude_pseudogenes=plan.exclude_pseudogenes,
        exclude_partial=plan.exclude_partial,
    )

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


def _install(tmpdir: Path) -> None:
    """Move the built database and its metadata from *tmpdir* into the live
    database directory, all or nothing.

    Staged, then swapped by rename. Copying straight over the live database
    would leave it unusable-but-plausible if the copy died partway, and the
    pieces only make sense together: new HMMs with the previous database.json
    are as broken as no HMMs, and `db info` and `export-lock` read
    build_info.yml and the lockfile, so new germlines under the previous
    metadata report a build that is not on disk. The slow copies happen off to
    the side; the live database is only touched by the same-filesystem renames
    in the swap block, and a failure there is rolled back.
    """
    # (name in the live directory, where the build left it)
    entries = [
        ("hmms", tmpdir / "hmms"),
        ("database.json", tmpdir / "alignments" / "database.json"),
        ("build_info.yml", tmpdir / "build_info.yml"),
        (_LOCKFILE_NAME, tmpdir / _LOCKFILE_NAME),
    ]
    _DB_DIR.mkdir(parents=True, exist_ok=True)

    def incoming(name: str) -> Path:
        return _DB_DIR / f".{name}.incoming"

    def backup(name: str) -> Path:
        return _DB_DIR / f".{name}.backup"

    def remove(path: Path) -> None:
        if path.is_dir():
            shutil.rmtree(path, ignore_errors=True)
        else:
            path.unlink(missing_ok=True)

    # Clear leftovers from an earlier interrupted install.
    for name, _ in entries:
        remove(incoming(name))
        remove(backup(name))

    # Track what has moved so a partial swap can be unwound in reverse.
    backed_up: list[str] = []
    placed: list[str] = []
    try:
        for name, source in entries:
            if source.is_dir():
                shutil.copytree(source, incoming(name))
            else:
                shutil.copy(source, incoming(name))
        for name, _ in entries:
            live = _DB_DIR / name
            if live.exists():
                os.replace(live, backup(name))
                backed_up.append(name)
            os.replace(incoming(name), live)
            placed.append(name)
    except BaseException:
        for name in reversed(placed):
            os.replace(_DB_DIR / name, incoming(name))
        for name in reversed(backed_up):
            os.replace(backup(name), _DB_DIR / name)
        raise
    else:
        # Only once the swap has succeeded: if the rollback above fails
        # partway, the backups are the previous database and must survive.
        for name, _ in entries:
            remove(backup(name))
    finally:
        for name, _ in entries:
            remove(incoming(name))


def _build_igblast_dbs() -> None:
    """Step 5 (optional): IgBLAST BLAST databases from the installed
    database.json. A failure here only warns: the HMM database is complete.

    The previous build's BLAST databases are removed first, so a skipped or
    failed build leaves none rather than ones made from different germlines,
    which the igblast backends would otherwise use without complaint."""
    for stale in (_IGBLAST_DB_DIR, _IGBLAST_NT_DB_DIR):
        shutil.rmtree(stale, ignore_errors=True)
    if not shutil.which("makeblastdb"):
        _report(
            "[yellow]makeblastdb not found — skipping IgBLAST database build.[/yellow] "
            "The igblastp/igblastn backends need NCBI BLAST+ on PATH and a rebuild."
        )
        return
    _report("[bold cyan]\\[5/5][/bold cyan] Building IgBLAST databases...")
    try:
        from gracer.germline_db.build_igblast_db import build, build_nt
        build()
        build_nt()
    except Exception as exc:
        _report(f"[yellow]Warning:[/yellow] IgBLAST database build failed: {exc}")


def _source_block(species: list[Any]) -> dict[str, Any]:
    """A lockfile source block: the pinned species, or disabled when the source
    contributed nothing, so an unpinned "version: latest" never appears."""
    return {"enabled": True, "species": species} if species else {"enabled": False}


# The two files numbering reads: the HMMs drive alignment, database.json holds
# every germline sequence used for V/D/J calls (D genes, J_cdr3 and the nt
# tables never reach the HMMs). Both are byte-deterministic for given inputs.
_HASHED_FILES = (("hmm_sha256", "hmms/germline.hmm"), ("database_sha256", "alignments/database.json"))


def _hash_build(tmpdir: Path) -> dict[str, str]:
    """build_info for the database staged under *tmpdir*, hashed before install."""
    info = {
        "built_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "gracer_version": _pkg_version("gracer"),
    }
    for key, rel_path in _HASHED_FILES:
        info[key] = _hash_file(tmpdir / rel_path)
    return info


def _check_reproduces(
    cfg: dict[str, Any], build_info: dict[str, str], allow_mismatch: bool,
) -> None:
    """Fail when *cfg* is a lockfile whose hashes this build does not match.

    Runs before install, so a failed reproduction leaves the live database as it
    was. ``allow_mismatch`` installs the build anyway; the lockfile written
    afterwards records it, so committing that file adopts it. A lockfile written
    before database_sha256 existed is checked on the HMM hash alone.
    """
    expected = cfg.get("build_info") or {}
    expected_ver = expected.get("gracer_version")
    this_version = build_info["gracer_version"]
    other_gracer = bool(expected_ver) and expected_ver != this_version

    mismatched = [
        f"  {key}\n    expected {expected[key]}\n    got      {build_info[key]}"
        for key, _ in _HASHED_FILES
        if expected.get(key) and expected[key] != build_info[key]
    ]
    if not mismatched:
        # An identical database says nothing about the code that reads it.
        if other_gracer:
            _report(
                f"[yellow]Warning:[/yellow] this lockfile was written by gracer "
                f"{expected_ver} and you are running {this_version}. The database "
                f"is identical, but numbering and annotation may still differ "
                f"because the code that reads it has changed."
            )
        return

    if other_gracer:
        cause = (
            f"The lockfile was written by gracer {expected_ver} and you are running "
            f"{this_version}; a different gracer cannot be expected to reproduce it."
        )
    else:
        cause = (
            "gracer versions match, so an upstream germline release changed "
            "since the lockfile was written."
        )
    message = "this build does not reproduce the supplied lockfile.\n" + "\n".join(mismatched) + f"\n{cause}"
    if allow_mismatch:
        _report(f"[yellow]Warning:[/yellow] {message}\nInstalling it anyway (allow_mismatch).")
        return
    _fail(
        f"{message}\nThe installed database was left unchanged. To install this "
        "build instead, rerun with --allow-mismatch (CLI) or allow_mismatch=True "
        "(Python); the lockfile it writes records the new build."
    )


def _write_lockfile(
    tmpdir: Path, plan: _SourcePlan, fetched: _Fetched, build_info: dict[str, str],
) -> None:
    """Write build_info.yml and the lockfile for the build staged under
    *tmpdir*, for _install to move into place with it.

    The lockfile is assembled from what was actually built, not copied from the
    config: echoing the config would carry over a supplied lockfile's build_info
    (so a rebuild diffed against its export always "matched") and drop any
    --custom-fasta paths, which never appear in the config.
    """
    ogrdb_species: list[dict[str, object]] = []
    for (label, strain), set_vers in fetched.ogrdb_set_versions.items():
        entry: dict[str, object] = {"label": label}
        if strain:
            entry["strains"] = [strain]
        if set_vers:
            entry["set_versions"] = set_vers
        ogrdb_species.append(entry)
    custom_fasta: list[dict[str, str]] = []
    for custom in plan.custom_fasta:
        item = {"path": str(custom.path), "sha256": custom.sha256}
        if custom.sequence_type:
            item["sequence_type"] = custom.sequence_type
        custom_fasta.append(item)

    lockfile = {
        "schema_version": 1,
        "filters": {
            "exclude_pseudogenes": plan.exclude_pseudogenes,
            "exclude_partial": plan.exclude_partial,
        },
        "gene_db": _source_block(fetched.genedb_entries),
        "ogrdb": _source_block(ogrdb_species),
        "v_quest": _source_block(fetched.vquest_entries),
        "custom_fasta": custom_fasta,
        "build_info": build_info,
    }
    (tmpdir / "build_info.yml").write_text(yaml.dump(build_info, default_flow_style=False))
    _dump_lockfile(lockfile, tmpdir / _LOCKFILE_NAME)


def _dump_lockfile(lockfile: dict[str, Any], path: Path) -> None:
    path.write_text(
        yaml.dump(lockfile, Dumper=_LockFileDumper, default_flow_style=False, allow_unicode=True)
    )


def build_database(
    preset: "str | list[str] | None" = None,
    build_config: "str | Path | None" = None,
    custom_fasta: "str | Path | Sequence[str | Path] | None" = None,
    force: bool = False,
    reporter: "_Reporter | None" = None,
    latest: bool = False,
    allow_mismatch: bool = False,
) -> dict[str, Any]:
    """Build the HMM germline database from Python.

    Programmatic equivalent of ``gracer db build``. Takes a preset, a
    build_config.yml or a previously-exported ``gracer-build.lock.yml``, and/or
    custom FASTA files; at least one is required. To export the lockfile of the
    resulting database (or any already-built one), call :func:`export_lockfile`.

    Parameters
    ----------
    preset:
        Named preset(s): ``"antibody"``, ``"tcr"``, ``"vhh"``, ``"vnar"``, or a
        list combining several. Mutually exclusive with ``build_config``.
    build_config:
        Path to a build_config.yml or gracer-build.lock.yml (same file format).
        Relative ``custom_fasta`` paths in it resolve against its directory.
        Mutually exclusive with ``preset``.
    custom_fasta:
        One or more IMGT-formatted FASTA paths to include in the build. When
        passed alone (no ``preset`` / ``build_config``), the build is
        custom-only with no remote downloads.
    force:
        Rebuild even if a database already exists.
    latest:
        Resolve preset germlines against the newest upstream release instead of
        the versions the presets pin. ``preset`` only — a build config or lockfile
        carries its own versions.
    allow_mismatch:
        Install the build even when it does not reproduce the hashes recorded in
        the supplied lockfile. Without it, such a build fails and the installed
        database is left unchanged.
    reporter:
        Called with a progress message as each build step starts. Messages
        carry Rich console markup, which the CLI renders and other callers can
        ignore. Failures raise :class:`DatabaseError` rather than going here.

    Returns
    -------
    dict with ``database_dir``, ``built_at``, ``gracer_version``,
    ``hmm_sha256`` and ``database_sha256``.

    Raises
    ------
    DatabaseError
        On any build failure — nothing to build, invalid config, unreachable
        source, missing or changed custom FASTA, existing database without
        ``force=True``, or a lockfile this build does not reproduce (unless
        ``allow_mismatch=True``).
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
        allow_mismatch=allow_mismatch,
    )

    info = yaml.safe_load((_DB_DIR / "build_info.yml").read_text())
    return {"database_dir": _DB_DIR, **{key: info.get(key) for key in (
        "built_at", "gracer_version", "hmm_sha256", "database_sha256")}}


_LOCKFILE_NAME = "gracer-build.lock.yml"


def export_lockfile(dest: str | Path | None = None) -> Path:
    """Copy the installed database's lockfile to *dest* (default:
    ./gracer-build.lock.yml).

    Custom FASTA paths inside *dest*'s directory are written relative to it, so
    a lockfile committed beside its FASTA files rebuilds from any checkout.
    Fails when no database has been built.
    """
    installed = _DB_DIR / _LOCKFILE_NAME
    if not installed.exists():
        _fail(
            f"no built database found at {_DB_DIR}. Run `gracer db build` (or "
            "`gracer.build_database(...)`) first."
        )
    out = Path(dest) if dest else Path(_LOCKFILE_NAME)
    lockfile = yaml.safe_load(installed.read_text())
    out_dir = out.resolve().parent
    for item in lockfile.get("custom_fasta") or []:
        path = Path(item["path"])
        if path.is_absolute() and path.is_relative_to(out_dir):
            item["path"] = str(path.relative_to(out_dir))
    _dump_lockfile(lockfile, out)
    return out


def init_build_config(dest: str | Path | None = None) -> Path:
    """Write the annotated build config template to *dest* (default:
    ./build_config.yml), to edit and pass to ``build_database(build_config=...)``.
    Refuses to overwrite an existing file."""
    out = Path(dest) if dest else Path("build_config.yml")
    if out.exists():
        _fail(f"{out} already exists; remove it or choose another path.")
    shutil.copyfile(_PIPELINE_DIR / "build_config_template.yml", out)
    return out


def get_database_info() -> dict[str, Any]:
    """Return build metadata for the installed germline HMM database.

    Programmatic equivalent of ``gracer db info``. The returned dict contains
    ``built_at``, ``gracer_version``, ``hmm_sha256`` and ``database_sha256``
    (absent for databases built before it was recorded). When the lockfile is
    present, ``filters`` holds the sequence filters the build applied and
    ``sources`` maps each contributing source (``ogrdb``, ``gene_db``,
    ``v_quest``, ``custom_fasta``) to the species entries (or file entries for
    ``custom_fasta``) that fed the build.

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

    lock_file = _DB_DIR / _LOCKFILE_NAME
    if lock_file.exists():
        cfg = yaml.safe_load(lock_file.read_text()) or {}
        if cfg.get("filters"):
            info["filters"] = cfg["filters"]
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
