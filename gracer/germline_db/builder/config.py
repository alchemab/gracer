"""Build configs: the presets, validation of a config or lockfile, and
resolving which one a build uses."""

from importlib.metadata import version as _pkg_version
from pathlib import Path
from typing import Any

import yaml

from gracer.germline_db._imgt import PARTIAL_MODES
from gracer.germline_db.builder._common import _fail, _report
from gracer.loci import ALL_LOCI

_VALID_LOCI = frozenset(ALL_LOCI)


_PRESETS: dict[str, dict[str, Any]] = {
    "antibody": {
        "gene_db": {
            "species": [
                {"label": "Homo sapiens", "loci": ["IGH", "IGK", "IGL"]},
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
    # One or two species per vertebrate clade, for mining IG domains from
    # mixed-origin data (e.g. RCSB): species not listed number by homology to
    # the nearest panel member. Not every species: close relatives (great apes,
    # lemur, horse, mink) split human hits between them, which in a 132-HMM
    # build left 37% of human heavy chains labelled human and ran 8x slower.
    "vertebrate": {
        "gene_db": {
            "species": [
                {"label": "Homo sapiens", "loci": ["IGH", "IGK", "IGL"]},
                {"label": "Mus musculus", "loci": ["IGH", "IGK", "IGL"]},
                {"label": "Oryctolagus cuniculus", "loci": ["IGH", "IGK", "IGL"]},
                {"label": "Vicugna pacos", "loci": ["IGH"]},
                {"label": "Gallus gallus", "loci": ["IGH", "IGL"]},
                {"label": "Oncorhynchus mykiss", "loci": ["IGH"]},
            ],
        },
        "v_quest": {
            "species": [
                {"label": "Chondrichthyes", "loci": ["IGH"]},
            ],
        },
    },
}


VALID_PRESETS: tuple[str, ...] = tuple(_PRESETS)

#: One line per preset, for the message a missing database gives.
PRESET_SUMMARIES: dict[str, str] = {
    "antibody": "human IG (IGH, IGK, IGL) from IMGT/GENE-DB",
    "tcr": "human and mouse TCR (TRA, TRB, TRG, TRD) from IMGT/GENE-DB",
    "vhh": "alpaca IGH (VHH) from IMGT/GENE-DB",
    "vnar": "shark IGH (VNAR) from IMGT/V-QUEST; IMGT numbering only",
    "vertebrate": "an IG panel of one or two species per vertebrate clade",
}


def missing_database_message(db_dir: Path) -> str:
    """What to do when no database is built at *db_dir*: every preset, the
    config route, and where GRACER_DB_DIR points the search."""
    width = max(map(len, VALID_PRESETS))
    presets = "\n".join(
        f"  gracer db build --preset {name:<{width}}   {PRESET_SUMMARIES[name]}"
        for name in VALID_PRESETS
    )
    return (
        f"no germline database at {db_dir}. Build one from a preset (repeat "
        f"--preset to combine them):\n{presets}\n"
        "or from a config or lockfile: gracer db build --build-config FILE. "
        "Set GRACER_DB_DIR to use a database built elsewhere."
    )


def interrupted_install_message(db_dir: Path) -> str:
    """What to do when a build died while swapping a new database into
    *db_dir*, or one is swapping it right now."""
    return (
        f"the germline database at {db_dir} is being replaced, or a build was "
        "interrupted while replacing it, so its files may come from two different "
        "builds. If a `gracer db build` is running, wait for it and retry; "
        "otherwise rebuild it (for example gracer db build --build-config "
        f"{db_dir / 'gracer-build.lock.yml'} --force, which puts the previous "
        "database back first, or gracer db build --preset NAME --force if this "
        "was its first install)."
    )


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
    species lists, merged in order. vertebrate repeats antibody's, vhh's and
    vnar's entries, so an entry identical to one already merged is dropped:
    otherwise ``--preset vnar --preset vertebrate`` fetched the same files
    twice and listed them twice in the lockfile.

    *latest* resolves germlines against the newest upstream release instead of the
    versions pinned above.
    """
    unknown = [p for p in presets if p not in _PRESETS]
    if unknown:
        _fail(f"Unknown preset(s) {unknown}. Choose from: {list(VALID_PRESETS)}.")

    ogrdb_species: list[dict[str, Any]] = []
    genedb_species: list[dict[str, Any]] = []
    vquest_species: list[dict[str, Any]] = []
    for name in presets:
        p = _PRESETS[name]
        for _key, _dest in (
            ("ogrdb", ogrdb_species),
            ("gene_db", genedb_species),
            ("v_quest", vquest_species),
        ):
            for entry in p.get(_key, {}).get("species", []):
                if entry not in _dest:
                    _dest.append(entry)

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


def _check_bool(mapping: dict[str, Any], key: str, what: str) -> None:
    """Fail unless *mapping*'s *key*, when present, is a YAML boolean. Read by
    truthiness, the string "false" would switch it on and a blank value off."""
    if key in mapping and not isinstance(mapping[key], bool):
        value = mapping[key]
        _fail(f"{what} must be true or false, got {_describe_type(value)} ({value!r}).")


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
    if isinstance(item, str) and not item.strip():
        _fail(f"{what} entry {item!r} is blank; every species entry names one.")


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
        _fail(f"loci for {label!r} in {what} must be a list, got {_describe_type(loci)}.")
    bad = [x for x in loci if not isinstance(x, str)]
    if bad:
        _fail(
            f"loci for {label!r} in {what} must be strings, got "
            f"{_describe_type(bad[0])} ({bad[0]!r})."
        )
    unknown = sorted(set(loci) - _VALID_LOCI)
    if unknown:
        _fail(f"Unknown loci {unknown} for {label!r}. Valid: {sorted(_VALID_LOCI)}.")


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


# The keys each level of a config or lockfile may carry. Anything else is
# refused: an unread key is a silent change of meaning (`locus:` for `loci:`
# builds every locus), which is the drift a build config exists to rule out.
_TOP_LEVEL_KEYS = frozenset(
    {"schema_version", "filters", "ogrdb", "gene_db", "v_quest", "custom_fasta", "build_info"}
)
_FILTER_KEYS = frozenset({"exclude_pseudogenes", "exclude_partial"})
_SOURCE_KEYS = frozenset({"enabled", "version", "species"})
_SPECIES_KEYS = {
    "gene_db": frozenset({"label", "loci", "version"}),
    "v_quest": frozenset({"label", "loci", "version"}),
    "ogrdb": frozenset({"label", "loci", "strains", "set_versions"}),
}
_CUSTOM_FASTA_KEYS = frozenset({"path", "sequence_type", "sha256"})


def _check_keys(mapping: dict[str, Any], allowed: frozenset[str], what: str) -> None:
    """Fail on a key *mapping* has that *allowed* does not, naming the
    closest allowed key when it looks like a typo."""
    import difflib

    for key in mapping:
        if key in allowed:
            continue
        close = difflib.get_close_matches(str(key), sorted(allowed), n=1)
        hint = f" Did you mean {close[0]!r}?" if close else ""
        _fail(f"unknown key {key!r} in {what}.{hint} Allowed: {', '.join(sorted(allowed))}.")


def _validate_build_config(cfg: dict[str, Any]) -> None:
    """Validate build config; raises DatabaseError on hard errors."""
    import re

    if cfg is None:
        _fail(
            "build config is empty. It must be a mapping with at least one "
            "enabled source (gene_db, ogrdb, v_quest, or custom_fasta)."
        )
    if not isinstance(cfg, dict):
        _fail(f"build config must be a mapping at the top level, got {_describe_type(cfg)}.")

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

    _check_keys(cfg, _TOP_LEVEL_KEYS, "the build config")
    ogrdb_cfg = _require_mapping(cfg.get("ogrdb"), "ogrdb")
    gene_db_cfg = _require_mapping(cfg.get("gene_db"), "gene_db")
    v_quest_cfg = _require_mapping(cfg.get("v_quest"), "v_quest")
    filters_cfg = _require_mapping(cfg.get("filters"), "filters")
    _check_keys(filters_cfg, _FILTER_KEYS, "filters")
    _check_bool(filters_cfg, "exclude_pseudogenes", "filters.exclude_pseudogenes")
    _partial_mode(filters_cfg.get("exclude_partial", "5prime"))
    for _src_name, _src_cfg in (
        ("ogrdb", ogrdb_cfg),
        ("gene_db", gene_db_cfg),
        ("v_quest", v_quest_cfg),
    ):
        _check_keys(_src_cfg, _SOURCE_KEYS, _src_name)
        _check_bool(_src_cfg, "enabled", f"{_src_name}.enabled")

    custom_fasta = cfg.get("custom_fasta")
    if custom_fasta is not None and not isinstance(custom_fasta, list):
        _fail(f"custom_fasta must be a list of paths, got {_describe_type(custom_fasta)}.")
    for item in custom_fasta or []:
        if not isinstance(item, (str, dict)):
            _fail(
                f"custom_fasta entries must be a path or a mapping with a "
                f"'path' key, got {_describe_type(item)} ({item!r})."
            )
        if isinstance(item, dict):
            _check_keys(item, _CUSTOM_FASTA_KEYS, "custom_fasta entries")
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
            _fail(f"{_src_name}.enabled is true but {_src_name}.species is empty or missing.")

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
    if ogrdb_version != "latest" and not (isinstance(ogrdb_version, int) and ogrdb_version > 0):
        _fail(f'ogrdb.version must be a positive integer or "latest", got {ogrdb_version!r}.')

    for _src_name, _src_cfg in (("gene_db", gene_db_cfg), ("v_quest", v_quest_cfg)):
        _ver_re, _ver_hint = _VERSION_FORMATS[_src_name]
        _version = str(_src_cfg.get("version", "latest"))
        if _version != "latest" and not re.match(_ver_re, _version):
            _fail(f"{_src_name}.version must be {_ver_hint}, got {_version!r}.")

    # Per-item checks, in source order. ogrdb has no per-species version syntax
    # to police.
    for _src_name, _src_cfg in (
        ("ogrdb", ogrdb_cfg),
        ("gene_db", gene_db_cfg),
        ("v_quest", v_quest_cfg),
    ):
        for item in _src_cfg.get("species") or []:
            _check_species_item(item, f"{_src_name}.species")
            if not isinstance(item, dict):
                continue
            _check_keys(item, _SPECIES_KEYS[_src_name], f"{_src_name}.species entries")
            # After _check_keys, so a `lable:` typo still gets its hint. Each
            # source otherwise failed differently and only after network work.
            label = item.get("label")
            if not isinstance(label, str) or not label.strip():
                _fail(
                    f"{_src_name}.species entry {item!r} has no 'label'; "
                    "every species entry names one."
                )
            _check_loci(item, f"{_src_name}.species")
            per_ver = item.get("version")
            if _src_name not in _VERSION_FORMATS or per_ver is None:
                continue
            _ver_re, _ver_hint = _VERSION_FORMATS[_src_name]
            per_ver_str = str(per_ver)
            if per_ver_str != "latest" and not re.match(_ver_re, per_ver_str):
                _fail(
                    f"{_src_name} species version for {item.get('label')!r} "
                    f"must be {_ver_hint}, got {per_ver_str!r}."
                )


def _resolve_config(
    build_config: str,
    presets: list[str] | None,
    has_cli_custom_fasta: bool,
    latest: bool,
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
        cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        base_dir = config_path.resolve().parent
    elif has_cli_custom_fasta:
        # No presets means every source disabled — exactly this config.
        _report("Using custom FASTA only (no IMGT/GENE-DB or OGRDB downloads).")
        cfg = _expand_presets([])
        base_dir = Path.cwd()
    else:
        _fail(
            "nothing to build. Name the germlines with one of:\n"
            "  --preset antibody         human IG (also tcr, vhh, vnar, vertebrate)\n"
            "  --build-config PATH       a build config or an exported lockfile\n"
            "  --custom-fasta PATH       your own germlines, no downloads\n"
            "`gracer db init-config` writes an annotated build config to start from."
        )
    _validate_build_config(cfg)
    return cfg, base_dir
