"""Lockfiles: hashing a staged build, checking it against the lockfile it was
built from, and writing and exporting the lockfile that describes it."""

import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from gracer._version import gracer_version
from gracer.germline_db import require_database
from gracer.germline_db.builder._common import _fail, _hash_file, _report, _warn
from gracer.germline_db.builder.config import _read_installed
from gracer.germline_db.builder.steps import _Fetched, _SourcePlan
from gracer.paths import DB_DIR as _DB_DIR

_FLOW_SEQUENCE_KEYS = {"loci"}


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


_LOCKFILE_NAME = "gracer-build.lock.yml"


def _source_block(species: list[Any]) -> dict[str, Any]:
    """A lockfile source block: the pinned species, or empty when the source
    contributed nothing, so an unpinned "version: latest" never appears."""
    return {"species": species} if species else {}


# The two files numbering reads: the HMMs drive alignment, database.json holds
# every germline sequence used for V/D/J calls (D genes, J_cdr3 and the nt
# tables never reach the HMMs). Both are byte-deterministic for given inputs,
# across the macOS and Linux builds tested too (steps._write_hmms prints the
# HMM probabilities without the system logf), except that HMMER's E-value
# calibration can differ in its last bit between platforms and, rarely, so in
# the last printed digit of a STATS line.
_HASHED_FILES = (
    ("hmm_sha256", "hmms/germline.hmm"),
    ("database_sha256", "alignments/database.json"),
)


def _hash_build(tmpdir: Path) -> dict[str, str]:
    """build_info for the database staged under *tmpdir*, hashed before install."""
    info = {
        "built_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "gracer_version": gracer_version(),
    }
    for key, rel_path in _HASHED_FILES:
        info[key] = _hash_file(tmpdir / rel_path)
    return info


def _check_reproduces(
    cfg: dict[str, Any],
    build_info: dict[str, str],
    allow_mismatch: bool,
    plan: "_SourcePlan | None" = None,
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
        if any(expected.get(key) for key, _ in _HASHED_FILES):
            _report("[green]Reproduced the lockfile:[/green] database hashes match.")
        elif expected:
            # A build_info with no hash checks nothing; said, not assumed.
            _warn(
                "the lockfile's build_info records no hmm_sha256 or database_sha256, "
                "so this build could not be checked against it."
            )
        # An identical database says nothing about the code that reads it.
        if other_gracer:
            _warn(
                f"this lockfile was written by gracer "
                f"{expected_ver} and you are running {this_version}. The database "
                f"is identical, but numbering and annotation may still differ "
                f"because the code that reads it has changed."
            )
        return

    # Same germlines (database.json holds every sequence the HMMs are built
    # from): only how the HMMs were computed or printed is left to differ.
    db_key = "database_sha256"
    hmm_only = bool(expected.get(db_key)) and expected[db_key] == build_info[db_key]
    if other_gracer:
        cause = (
            f"The lockfile was written by gracer {expected_ver} and you are running "
            f"{this_version}; a different gracer cannot be expected to reproduce it."
        )
        if hmm_only and _prints_with_system_logf(str(expected_ver)):
            cause += (
                " The germlines match (database_sha256). gracer 1.2.0 and earlier "
                "printed the HMM file through the system maths library, which on "
                "Linux can round a value's last digit differently, so a lockfile "
                "those versions wrote on Linux may not reproduce on any platform."
            )
    elif hmm_only:
        cause = (
            "The germlines match (database_sha256) and so does the gracer version, "
            "so the HMMs were built from the same alignments. The HMM file can "
            "still differ: HMMER's E-value calibration can come out a last digit "
            "apart on another platform, the lockfile's hmm_sha256 may have been "
            "edited, or this gracer may be a different build under the same "
            "version number."
        )
    else:
        # One version number can cover several builds between releases (a
        # development checkout), whose database.json may differ.
        cause = (
            "gracer versions match, so "
            + _mismatch_cause(cfg, plan)
            + " Or this gracer is a different build under the same version number,"
            " such as a development checkout."
        )
    message = (
        "this build does not reproduce the supplied lockfile.\n"
        + "\n".join(mismatched)
        + f"\n{cause}"
    )
    if allow_mismatch:
        _warn(f"{message}\nInstalling it anyway (allow_mismatch).")
        return
    _fail(
        f"{message}\nThe installed database was left unchanged. To install this "
        "build instead, rerun with --allow-mismatch (CLI) or allow_mismatch=True "
        "(Python); the lockfile it writes records the new build."
    )


def _prints_with_system_logf(version: str) -> bool:
    """Whether gracer *version* wrote germline.hmm's probabilities through the
    system ``logf`` (1.2.0 and earlier), before steps._write_hmms."""
    m = re.match(r"(\d+)\.(\d+)\.(\d+)", version)
    return m is not None and tuple(map(int, m.groups())) <= (1, 2, 0)


def _mismatch_cause(cfg: dict[str, Any], plan: "_SourcePlan | None") -> str:
    """What else can change a database between two builds by one gracer: a
    custom FASTA (named when the lockfile pinned its hash, which then failed or
    was overridden), or a germline release republished upstream."""
    causes = []
    if plan is not None:
        changed = [
            c.path.name
            for c in plan.custom_fasta
            if c.recorded_sha256 and c.recorded_sha256 != c.sha256
        ]
        unpinned = [c.path.name for c in plan.custom_fasta if not c.recorded_sha256]
        if changed:
            causes.append(
                f"the custom FASTA {', '.join(changed)} differs from the file the "
                "lockfile was built from"
            )
        if unpinned:
            causes.append(
                f"the custom FASTA {', '.join(unpinned)}, whose hash the lockfile "
                "does not record, has changed"
            )
    if any((cfg.get(src) or {}).get("species") for src in ("gene_db", "ogrdb", "v_quest")):
        causes.append("an upstream germline release was changed after it was pinned")
    if not causes:
        return "the inputs changed since the lockfile was written."
    return " or ".join(causes) + "."


def _write_lockfile(
    tmpdir: Path,
    plan: _SourcePlan,
    fetched: _Fetched,
    build_info: dict[str, str],
    contents: list[dict[str, Any]] | None = None,
) -> None:
    """Write build_info.yml and the lockfile for the build staged under
    *tmpdir*, for _install to move into place with it.

    The lockfile is assembled from what was actually built, not copied from the
    config: echoing the config would carry over a supplied lockfile's build_info
    (so a rebuild diffed against its export always "matched") and drop any
    --custom-fasta paths, which never appear in the config.
    """
    ogrdb_species: list[dict[str, object]] = []
    for (label, strain, loci), set_vers in fetched.ogrdb_set_versions.items():
        entry: dict[str, object] = {"label": label}
        if strain:
            entry["strains"] = [strain]
        # A loci restriction must be kept, or a rebuild fetches every locus
        # and the sets this build never pinned come in at "latest".
        if loci:
            entry["loci"] = list(loci)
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
    # The contents summary goes to build_info.yml only: the lockfile says how
    # to build the database, and the summary is what came of it.
    info: dict[str, Any] = {**build_info, **({"contents": contents} if contents else {})}
    (tmpdir / "build_info.yml").write_text(
        yaml.dump(info, default_flow_style=False), encoding="utf-8"
    )
    _dump_lockfile(lockfile, tmpdir / _LOCKFILE_NAME)


def _dump_lockfile(lockfile: dict[str, Any], path: Path) -> None:
    # UTF-8, not the locale's encoding: custom FASTA paths are kept verbatim,
    # and a lockfile has to rebuild the same database on any platform.
    path.write_text(
        yaml.dump(lockfile, Dumper=_LockFileDumper, default_flow_style=False, allow_unicode=True),
        encoding="utf-8",
    )


def installed_lockfile(out_dir: Path) -> dict[str, Any]:
    """The installed database's lockfile, for writing into *out_dir*: custom
    FASTA paths inside that directory become relative to it, so the written
    file rebuilds from any checkout. Fails as :func:`export_lockfile` does."""
    installed = _DB_DIR / _LOCKFILE_NAME
    require_database(_DB_DIR, installed)
    lockfile = _read_installed(installed, "installed lockfile")
    for item in lockfile.get("custom_fasta") or []:
        path = Path(item["path"])
        if path.is_absolute() and path.is_relative_to(out_dir):
            item["path"] = str(path.relative_to(out_dir))
    return lockfile


def export_lockfile(dest: str | Path | None = None) -> Path:
    """Copy the installed database's lockfile to *dest* (default:
    ./gracer-build.lock.yml).

    Custom FASTA paths inside *dest*'s directory are written relative to it, so
    a lockfile committed beside its FASTA files rebuilds from any checkout.
    Fails when no database has been built, or while a build is installing one
    or was interrupted doing so (the live lockfile may not describe it).
    """
    out = Path(dest) if dest else Path(_LOCKFILE_NAME)
    lockfile = installed_lockfile(out.resolve().parent)
    try:
        _dump_lockfile(lockfile, out)
    except OSError as exc:
        _fail(f"could not write the lockfile to {str(out)!r}: {exc.strerror or exc}.")
    return out
