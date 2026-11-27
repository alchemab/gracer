"""Build configs: the presets, validation of a config or lockfile, and
resolving which one a build uses."""

import difflib
import re
import shlex
from pathlib import Path
from typing import Any

import yaml

from gracer._version import gracer_version
from gracer.germline_db._imgt import PARTIAL_MODES
from gracer.germline_db.builder._common import _fail, _report
from gracer.loci import ALL_LOCI, IG_LOCI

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
    # across 8 cartilaginous-fish taxa, IGHJ, IGHD). Numbering uses conventional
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
                {"label": "Danio rerio", "loci": ["IGH"]},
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
    "vnar": "shark VNAR and cartilaginous-fish IGH from IMGT/V-QUEST; VNAR in IMGT numbering only",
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
        f"{shlex.quote(str(db_dir / 'gracer-build.lock.yml'))} --force, which puts the previous "
        "database back first, or gracer db build --preset NAME --force if this "
        "was its first install)."
    )


#: Germline releases gracer pins, bumped with each gracer release: every entry
#: that names no version (a preset's, a `species:` request's, a config's)
#: resolves to these. Pinning rather than tracking "latest" means two people on
#: the same gracer get the same database from the same request, without having
#: to exchange a lockfile first. ``latest=True`` (``--latest``) resolves those
#: entries to the newest upstream release instead; an explicit version wins
#: either way. OGRDB versions each germline set on its own, so it has no
#: release to pin; the lockfile records the set versions a build used.
# Full release directory names, so a pinned build makes no GitHub API call to
# find its release (60 an hour without GITHUB_TOKEN).
_PINNED_GENEDB_VERSION = "2026-09-14_GENEDB_202637-7"
_PINNED_VQUEST_VERSION = "2026-08-17_VQUEST_202631-1"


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

    pinned = {
        "ogrdb": "latest",
        "gene_db": _PINNED_GENEDB_VERSION,
        "v_quest": _PINNED_VQUEST_VERSION,
    }
    species: dict[str, list[dict[str, Any]]] = {source: [] for source in pinned}
    for name in presets:
        for source, merged in species.items():
            for entry in _PRESETS[name].get(source, {}).get("species", []):
                if entry not in merged:
                    merged.append(entry)

    sources = {
        source: {"version": "latest" if latest else version, "species": species[source]}
        for source, version in pinned.items()
        if species[source]
    }
    return {
        "schema_version": 1,
        # No filters: a preset takes the defaults the build applies, and so
        # does not override filters set by a config it is combined with.
        "filters": {},
        **sources,
        "custom_fasta": [],
    }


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
    "gene_db": (
        # Archive directories before 2022-11 are named _WBM_ (Wayback Machine
        # snapshots) or _JH-GeneDL_, not _GENEDB_.
        r"^\d{4}-\d{2}-\d{2}(_[A-Za-z-]+_[\w.-]+)?$",
        '"latest", a date "YYYY-MM-DD", or a release directory like "2026-09-14_GENEDB_202637-7"',
    ),
    "v_quest": (
        r"^(\d{6}-\d+|\d{4}-\d{2}-\d{2}(_VQUEST_\d{6}-\d+)?)$",
        '"latest", an IMGT release string like "202631-1", a date "YYYY-MM-DD", '
        'or a release directory like "2026-08-17_VQUEST_202631-1"',
    ),
}


# The keys each level of a config or lockfile may carry. Anything else is
# refused: an unread key is a silent change of meaning (`locus:` for `loci:`
# builds every locus), which is the drift a build config exists to rule out.
_TOP_LEVEL_KEYS = frozenset(
    {
        "schema_version",
        "presets",
        "species",
        "filters",
        "ogrdb",
        "gene_db",
        "v_quest",
        "custom_fasta",
        "build_info",
    }
)
#: The remote sources by config key, in their default priority order, with the
#: name the build output gives each.
SOURCE_TITLES = {"gene_db": "GENE-DB", "ogrdb": "OGRDB", "v_quest": "V-QUEST"}
# A top-level `species:` request: a label, optionally narrowed to loci, and the
# source to try first.
_REQUEST_KEYS = frozenset({"label", "loci", "source"})
_FILTER_KEYS = frozenset({"exclude_pseudogenes", "exclude_partial"})
# The remote sources, in the order they are checked and fetched, with the name
# their error messages give them.
_REMOTE_SOURCES = (
    ("ogrdb", "OGRDB"),
    ("gene_db", "IMGT/GENE-DB"),
    ("v_quest", "V-QUEST reference"),
)
# `enabled` is read for configs and lockfiles written before a source was on
# simply by listing species; gracer no longer writes or documents it.
_SOURCE_KEYS = frozenset({"enabled", "version", "species"})
_SPECIES_KEYS = {
    "gene_db": frozenset({"label", "loci", "strains", "version"}),
    "v_quest": frozenset({"label", "loci", "version"}),
    "ogrdb": frozenset({"label", "loci", "strains", "set_versions"}),
}
_CUSTOM_FASTA_KEYS = frozenset({"path", "sequence_type", "sha256"})
_BUILD_INFO_KEYS = frozenset({"built_at", "gracer_version", "hmm_sha256", "database_sha256"})


def _check_keys(mapping: dict[str, Any], allowed: frozenset[str], what: str) -> None:
    """Fail on a key *mapping* has that *allowed* does not, naming the
    closest allowed key when it looks like a typo."""

    for key in mapping:
        if key in allowed:
            continue
        close = difflib.get_close_matches(str(key), sorted(allowed), n=1)
        hint = f" Did you mean {close[0]!r}?" if close else ""
        _fail(f"unknown key {key!r} in {what}.{hint} Allowed: {', '.join(sorted(allowed))}.")


def _validate_build_config(cfg: dict[str, Any]) -> None:
    """Validate build config; raises DatabaseError on hard errors."""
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
            f"gracer {gracer_version()}, which reads schema_version 1. "
            "Upgrade gracer to build from this config."
        )

    _check_keys(cfg, _TOP_LEVEL_KEYS, "the build config")
    _check_presets(cfg.get("presets"))
    _check_requests(cfg.get("species"))
    ogrdb_cfg = _require_mapping(cfg.get("ogrdb"), "ogrdb")
    gene_db_cfg = _require_mapping(cfg.get("gene_db"), "gene_db")
    v_quest_cfg = _require_mapping(cfg.get("v_quest"), "v_quest")
    filters_cfg = _require_mapping(cfg.get("filters"), "filters")
    # A lockfile's record of the build it describes; its hashes are compared
    # only after a whole build, so a bad shape must fail here, not there.
    build_info = _require_mapping(cfg.get("build_info"), "build_info")
    # A misspelt hash key (hmm_sha265) was read as no hash: the rebuild was
    # then checked against nothing, without a word.
    _check_keys(build_info, _BUILD_INFO_KEYS, "build_info")
    for key, value in build_info.items():
        hashed = key.endswith("_sha256")
        if not isinstance(value, str) if hashed else isinstance(value, (dict, list)):
            want = "a string" if hashed else "a single value"
            _fail(f"build_info.{key} must be {want}, got {_describe_type(value)} ({value!r}).")
    _check_keys(filters_cfg, _FILTER_KEYS, "filters")
    _check_bool(filters_cfg, "exclude_pseudogenes", "filters.exclude_pseudogenes")
    _partial_mode(filters_cfg.get("exclude_partial", "5prime"))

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
            # Read as paths and a hex digest later; another type was a
            # TypeError traceback there (path: 123 is a number in YAML).
            for key in ("path", "sha256"):
                if key in item and not isinstance(item[key], str):
                    _fail(
                        f"custom_fasta {key} must be a string, got "
                        f"{_describe_type(item[key])} ({item[key]!r}); quote it in YAML."
                    )
            if item.get("sequence_type") not in (None, "nt", "aa"):
                _fail(
                    f"custom_fasta sequence_type for {item['path']!r} must be "
                    f'"nt" or "aa", got {item["sequence_type"]!r}.'
                )

    sources = {"ogrdb": ogrdb_cfg, "gene_db": gene_db_cfg, "v_quest": v_quest_cfg}
    for name, title in _REMOTE_SOURCES:
        src = sources[name]
        _check_keys(src, _SOURCE_KEYS, name)
        _check_bool(src, "enabled", f"{name}.enabled")
        species = src.get("species")
        _require_species_list(species, f"{name}.species")
        # A source is on when it lists species; an old `enabled:` is read.
        enabled = src.get("enabled", bool(species))
        if enabled and not species:
            _fail(f"{name}.enabled is true but {name}.species is empty or missing.")
        # The reverse: a disabled source is skipped, so species listed under
        # one is almost always a config mistake.
        if species and not enabled:
            _fail(
                f"{name}.species is populated but {name}.enabled is false; "
                f"{title} would be silently skipped. Remove `enabled: false` "
                f"under {name}, or remove the species list if this section is "
                "intentionally disabled."
            )
        _check_version(name, src.get("version", "latest"), f"{name}.version")
        for item in species or []:
            _check_species_item(item, f"{name}.species")
            if not isinstance(item, dict):
                continue
            _check_keys(item, _SPECIES_KEYS[name], f"{name}.species entries")
            # After _check_keys, so a `lable:` typo still gets its hint. Each
            # source otherwise failed differently and only after network work.
            label = item.get("label")
            if not isinstance(label, str) or not label.strip():
                _fail(
                    f"{name}.species entry {item!r} has no 'label'; every species entry names one."
                )
            _check_loci(item, f"{name}.species")
            tcr = sorted(set(item.get("loci") or []) - IG_LOCI)
            if name == "ogrdb" and tcr:
                # Refused here, not after OGRDB is fetched and the build has
                # nothing to align ("no V-REGION survived").
                _fail(
                    f"ogrdb carries IG germline sets only, but {item.get('label')!r} asks "
                    f"it for {', '.join(tcr)}. Take TCR loci from gene_db or v_quest, or "
                    "use a species request (species:), which picks a source per locus."
                )
            strains = item.get("strains")
            if strains is not None and not (
                (isinstance(strains, str) and strains.strip())
                or (
                    isinstance(strains, list)
                    and strains
                    and all(isinstance(x, str) and x.strip() for x in strains)
                )
            ):
                _fail(
                    f"strains for {label!r} in {name}.species must be a strain name or a "
                    f"list of them, got {strains!r}."
                )
            if "set_versions" in item:
                _check_set_versions(item["set_versions"], label)
            # A per-species version of None inherits the source's (steps.py).
            # OGRDB pins sets, not species, so has no per-species version.
            if name != "ogrdb" and item.get("version") is not None:
                _check_version(name, item["version"], f"{name} species version for {label!r}")


def _check_set_versions(value: Any, label: str) -> None:
    """Fail unless *value* maps OGRDB germline set names to positive integer
    versions. A value read as anything else was ignored, and the set
    fetched at its newest; one that is not an integer named a cache path."""
    what = f"set_versions for {label!r} in ogrdb.species"
    if not isinstance(value, dict) or not value:
        _fail(
            f"{what} must map germline set names to versions "
            f"(e.g. {{Human IGH VDJbase: 3}}), got {value!r}."
        )
    for name, version in value.items():
        if not isinstance(name, str) or not name.strip():
            _fail(f"{what}: set names must be strings, got {name!r}.")
        if isinstance(version, bool) or not isinstance(version, int) or version <= 0:
            _fail(f"{what}: the version of {name!r} must be a positive integer, got {version!r}.")


def _check_presets(value: Any) -> None:
    """Validate a config's `presets:` list."""
    if value is None:
        return
    if isinstance(value, str):
        _fail(f"presets must be a list, got a string. Did you mean `presets: [{value}]`?")
    if not isinstance(value, list):
        _fail(f"presets must be a list of preset names, got {_describe_type(value)}.")
    unknown = [p for p in value if p not in _PRESETS]
    if unknown:
        _fail(f"Unknown preset(s) {unknown}. Choose from: {list(VALID_PRESETS)}.")


def _check_requests(value: Any) -> None:
    """Validate a config's top-level `species:` requests: a label, or a
    mapping with a label and optional loci and source."""
    species = _require_species_list(value, "species")
    for item in species:
        _check_species_item(item, "species")
        if not isinstance(item, dict):
            continue
        _check_keys(item, _REQUEST_KEYS, "species entries")
        label = item.get("label")
        if not isinstance(label, str) or not label.strip():
            _fail(f"species entry {item!r} has no 'label'; every species entry names one.")
        _check_loci(item, "species")
        source = item.get("source")
        if source is not None and source not in SOURCE_TITLES:
            _fail(
                f"source for {label!r} must be one of {', '.join(SOURCE_TITLES)}, got {source!r}."
            )


def _check_version(source: str, value: Any, what: str) -> None:
    """Fail unless *value* is a version *source* takes: "latest", an OGRDB set
    number, or a GENE-DB / V-QUEST release in its format. *what* names it.
    str() first, so an unquoted YAML date passes."""
    if source == "ogrdb":
        if value != "latest" and (
            isinstance(value, bool) or not isinstance(value, int) or value <= 0
        ):
            _fail(f'{what} must be a positive integer or "latest", got {value!r}.')
        return
    pattern, hint = _VERSION_FORMATS[source]
    text = str(value)
    if text != "latest" and not re.match(pattern, text):
        _fail(f"{what} must be {hint}, got {text!r}.")


def _request(item: str | dict[str, Any]) -> dict[str, Any]:
    """A `species:` request as a mapping."""
    return {"label": item} if isinstance(item, str) else dict(item)


def _canonical(cfg: dict[str, Any], latest: bool) -> dict[str, Any]:
    """A validated config in the one shape the build reads: its presets merged
    in, every enabled source a block of species mappings, and every GENE-DB and
    V-QUEST entry carrying its own version (its block's, else gracer's pin, or
    "latest" with *latest*). A disabled source is an empty block. The top-level
    `species:` requests are kept as mappings, for :mod:`.expand` to resolve."""
    defaults = {
        "gene_db": "latest" if latest else _PINNED_GENEDB_VERSION,
        "v_quest": "latest" if latest else _PINNED_VQUEST_VERSION,
    }
    out: dict[str, Any] = {
        "schema_version": 1,
        "filters": dict(cfg.get("filters") or {}),
        "species": [_request(item) for item in cfg.get("species") or []],
        "custom_fasta": list(cfg.get("custom_fasta") or []),
    }
    for source in SOURCE_TITLES:
        block = cfg.get(source) or {}
        entries = []
        if block.get("enabled", True):
            for item in block.get("species") or []:
                entry = _request(item)
                if source != "ogrdb":
                    entry["version"] = str(
                        entry.get("version") or block.get("version") or defaults[source]
                    )
                if source == "gene_db" and entry.get("strains"):
                    # IMGT files a strain's records under "Species_Strain",
                    # so `strains:` (as OGRDB takes it) becomes those labels.
                    strains = entry.pop("strains")
                    for strain in [strains] if isinstance(strains, str) else strains:
                        entries.append({**entry, "label": f"{entry['label']}_{strain}"})
                    continue
                entries.append(entry)
        out[source] = {"species": entries}
        if source == "ogrdb" and "version" in block:
            out[source]["version"] = block["version"]
    if out["species"]:
        # A request replaces what the file's own source sections list for its
        # species too, not only a preset's entries: it says where its loci
        # come from.
        requests = {"species": out["species"], "filters": {}, "custom_fasta": []}
        out = _merge(
            {**out, "species": []}, {**requests, **{s: {"species": []} for s in SOURCE_TITLES}}
        )
    if cfg.get("build_info"):
        out["build_info"] = cfg["build_info"]
    if cfg.get("presets"):
        expanded = _expand_presets(cfg["presets"], latest)
        # A source block's version covers the presets' entries for that
        # source as well as the block's own.
        for source in SOURCE_TITLES:
            version = (cfg.get(source) or {}).get("version")
            if version is not None and source in expanded:
                expanded[source]["version"] = version
        return _merge(_canonical(expanded, latest), out)
    return out


def _species_key(label: str) -> str:
    """The key a label's germlines are filed under, strain dropped, as the
    sources write them (``Bos taurus_Hereford`` → ``Bos_taurus``)."""
    return re.sub(r"[^A-Za-z0-9]+", "_", label.split("_", 1)[0]).strip("_")


def _entry_identity(source: str, entry: dict[str, Any]) -> tuple[Any, ...]:
    """What makes two entries of one source ask for the same thing, versions aside."""
    loci = tuple(entry.get("loci") or ())
    if source == "ogrdb":
        strains = entry.get("strains")
        strains = tuple([strains] if isinstance(strains, str) else strains or ())
        return (entry["label"], strains, loci)
    return (entry["label"], loci)


def _merge(base: dict[str, Any], extra: dict[str, Any], by_locus: bool = False) -> dict[str, Any]:
    """*extra* layered over *base*, both canonical.

    An *extra* entry replaces a *base* entry asking for the same thing (so a
    config's version overrides a preset's), and an *extra* `species:` request
    replaces every *base* entry for that species, in any source: the request
    says where its loci come from. With *by_locus* (adding to an installed
    database), a request naming loci replaces only those loci, so the
    database keeps the species' others. Filters set in *extra* win. A
    lockfile's build_info describes one build, so a merge drops it."""
    # Per species, the loci *extra* requests take over (None: all of them).
    requested: dict[str, frozenset[str] | None] = {}
    for r in extra["species"]:
        key = _species_key(r["label"])
        loci = frozenset(r["loci"]) if by_locus and r.get("loci") else None
        prior = requested.get(key, frozenset())
        requested[key] = None if loci is None or prior is None else prior | loci

    def kept(entry: dict[str, Any], universe: Any = ALL_LOCI) -> dict[str, Any] | None:
        """*entry* without the loci *extra* takes over, None when nothing is left."""
        key = _species_key(entry["label"])
        if key not in requested:
            return entry
        taken = requested[key]
        if taken is None:
            return None
        own = entry.get("loci") or [locus for locus in ALL_LOCI if locus in universe]
        left = [locus for locus in own if locus not in taken]
        if not left:
            return None
        return entry if left == own and entry.get("loci") else {**entry, "loci": left}

    def keep_all(entries: list[dict[str, Any]], universe: Any = ALL_LOCI) -> list[dict[str, Any]]:
        return [e for e in (kept(entry, universe) for entry in entries) if e is not None]

    out: dict[str, Any] = {
        "schema_version": 1,
        "filters": {**base["filters"], **extra["filters"]},
        "species": keep_all(base["species"]) + extra["species"],
        "custom_fasta": base["custom_fasta"]
        + [c for c in extra["custom_fasta"] if c not in base["custom_fasta"]],
    }
    for source in SOURCE_TITLES:
        b, e = base[source], extra[source]
        replaced = {_entry_identity(source, entry) for entry in e["species"]}
        # OGRDB holds IG sets only, so a bare OGRDB entry means its IG loci.
        universe = IG_LOCI if source == "ogrdb" else ALL_LOCI
        entries = (
            keep_all(
                [x for x in b["species"] if _entry_identity(source, x) not in replaced],
                universe,
            )
            + e["species"]
        )
        out[source] = {"species": entries}
        if source == "ogrdb":
            versions = {block["version"] for block in (b, e) if "version" in block}
            if len(versions) > 1:
                _fail(
                    f"ogrdb.version is set to {' and '.join(map(repr, sorted(versions, key=str)))} "
                    "by two of the inputs combined; OGRDB takes one version per build."
                )
            if versions:
                out[source]["version"] = versions.pop()
    return out


def _repeated_key(node: Any) -> str | None:
    """A key given twice in one mapping anywhere under *node* (a composed YAML
    node), with its line; YAML keeps the last, so a second `presets:`
    replaced the first without a word."""
    if isinstance(node, yaml.MappingNode):
        seen: set[str] = set()
        for key, value in node.value:
            if isinstance(key, yaml.ScalarNode):
                if key.value in seen:
                    return f"{key.value!r} (line {key.start_mark.line + 1})"
                seen.add(key.value)
            found = _repeated_key(value)
            if found:
                return found
    elif isinstance(node, yaml.SequenceNode):
        for item in node.value:
            found = _repeated_key(item)
            if found:
                return found
    return None


def _read_yaml(path: Path, what: str) -> Any:
    """The one YAML document in *path*, failing with a message naming *what*
    and the problem rather than a traceback: unreadable, not UTF-8, not
    YAML, more than one document, or a key given twice in one mapping."""
    try:
        text = path.read_bytes().decode("utf-8-sig")
    except OSError as exc:
        _fail(f"cannot read the {what} {str(path)!r}: {exc.strerror or exc}.")
    except UnicodeDecodeError:
        _fail(f"the {what} {str(path)!r} is not UTF-8 text; re-save it as UTF-8.")
    try:
        repeated = _repeated_key(yaml.compose(text, Loader=yaml.SafeLoader))
        loaded = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        # Its str() names the line and column, and says "expected a single
        # document" for a second one.
        _fail(f"the {what} {str(path)!r} is not valid YAML:\n{exc}")
    if repeated:
        _fail(f"the {what} {str(path)!r} gives the key {repeated} twice; keep one.")
    return loaded


def _read_installed(path: Path, what: str) -> dict[str, Any]:
    """An installed database's YAML metadata file *path*, failing with a
    message that says to rebuild when it is damaged (not YAML, or not a
    mapping) rather than a traceback."""
    data = _read_yaml(path, what)
    if data is None:
        return {}
    if not isinstance(data, dict):
        _fail(
            f"the {what} {str(path)!r} is damaged (not a mapping); rebuild the "
            "database with everything it should hold (gracer db build ... --force)."
        )
    return data


def _load_config(path: Path) -> dict[str, Any]:
    """A build config or lockfile from *path*, validated."""
    if not path.is_file():
        _fail(f"build config not found at {str(path)!r}.")
    _report(f"Using build config: {path}")
    cfg = _read_yaml(path, "build config")
    # An annotate provenance sidecar is the installed lockfile plus the run's
    # settings under `run:`, so it rebuilds the database that produced it.
    if isinstance(cfg, dict):
        cfg.pop("run", None)
    _validate_build_config(cfg)
    return cfg  # type: ignore[no-any-return]


def _resolve_config(
    build_config: str,
    presets: list[str] | None,
    has_cli_custom_fasta: bool,
    latest: bool,
    species: list[str | dict[str, Any]] | None = None,
    base: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], Path]:
    """The canonical config a build uses, and the directory its relative
    custom_fasta paths resolve against.

    The inputs combine, each layered over the ones before it (see
    :func:`_merge`): *presets*, the *build_config* file, then *species*
    requests; the result is then layered over *base* (the installed
    database's lockfile, when adding to it), where a request naming loci
    replaces only those loci. A lockfile's build_info, against which the
    build is checked, is kept only when the lockfile is the sole input.

    The caller has to name what to build: there is no implicit default, so a
    build never depends on which directory it ran in.
    """
    parts: list[dict[str, Any]] = []
    base_dir = Path.cwd()
    installed: dict[str, Any] | None = None
    if base is not None:
        base = {k: v for k, v in base.items() if k != "build_info"}
        _validate_build_config(base)
        installed = _canonical(base, latest=False)
    if presets:
        _report(f"Using preset(s): {', '.join(presets)}")
        parts.append(_canonical(_expand_presets(presets, latest), latest))
    if build_config:
        config_path = Path(build_config)
        parts.append(_canonical(_load_config(config_path), latest))
        base_dir = config_path.resolve().parent
    if species:
        requests = {"species": list(species)}
        _validate_build_config(requests)
        parts.append(_canonical(requests, latest))
    if not parts and installed is not None:
        # `db add` with only --custom-fasta: the installed request as it is.
        parts.append(installed)
        installed = None
    if not parts:
        if not has_cli_custom_fasta:
            _fail(
                "nothing to build. Name the germlines with one or more of:\n"
                "  --preset antibody         human IG (also tcr, vhh, vnar, vertebrate)\n"
                "  --species LABEL           a species, from whichever source has it\n"
                "  --build-config PATH       a build config or an exported lockfile\n"
                "  --custom-fasta PATH       your own germlines, no downloads\n"
                "`gracer db list-species` lists the species; `gracer db init-config` "
                "writes an annotated build config."
            )
        # Custom FASTA alone: every source disabled.
        _report("Using custom FASTA only (no IMGT/GENE-DB or OGRDB downloads).")
        parts.append(_canonical(_expand_presets([]), latest))
    cfg = parts[0]
    for part in parts[1:]:
        cfg = _merge(cfg, part)
    if installed is not None:
        cfg = _merge(installed, cfg, by_locus=True)
    if has_cli_custom_fasta:
        # The lockfile's hashes describe a build without these files.
        cfg.pop("build_info", None)
    _validate_build_config(cfg)
    return cfg, base_dir
