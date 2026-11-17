"""Resolving top-level `species:` requests into per-source entries.

A request names a species and, optionally, its loci and the source to try
first. Each locus goes to the first source, in priority order (GENE-DB, OGRDB,
V-QUEST, or the requested source first), that has both V and J genes for it.
The result is ordinary source entries with explicit loci and versions, so the
lockfile a build writes records exactly where each locus came from and a
rebuild from it needs no resolving.

Availability comes from each source's listing, fetched once per build and
only for the sources a request reaches: the GENE-DB release the build
downloads anyway (cached), OGRDB's species and set lists, and one GitHub call
listing the V-QUEST release.
"""

from typing import Any

from gracer.exceptions import DatabaseError
from gracer.germline_db.builder._common import _fail, _report, _warn
from gracer.germline_db.builder.config import (
    _PINNED_GENEDB_VERSION,
    _PINNED_VQUEST_VERSION,
    SOURCE_TITLES,
    _partial_mode,
)
from gracer.loci import ALL_LOCI, IG_LOCI


class _Availability:
    """Per source, which loci a label has both V and J genes for (None when
    the source does not carry the label), from listings fetched on first use."""

    def __init__(self, latest: bool, filters: dict[str, Any] | None = None) -> None:
        # GENE-DB is judged on what the build's filters keep: a locus they
        # empty is not assigned to it, so a lower source can supply it.
        filters = filters or {}
        self.exclude_pseudogenes = bool(filters.get("exclude_pseudogenes", True))
        self.exclude_partial = _partial_mode(filters.get("exclude_partial", "5prime"))
        self.genedb_version = "latest" if latest else _PINNED_GENEDB_VERSION
        self.vquest_version = "latest" if latest else _PINNED_VQUEST_VERSION
        self._genedb: dict[str, set[str]] | None = None
        self._ogrdb_ids: dict[str, str] | None = None
        self._ogrdb_loci: dict[str, set[str]] = {}
        self._vquest: dict[str, set[str]] | None = None
        self._vquest_files: tuple[str, str, tuple[str, ...]] | None = None
        self._ogrdb_hint_failed = False

    def loci(self, source: str, label: str) -> set[str] | None:
        if source == "gene_db":
            return self._genedb_listing().get(label)
        if source == "ogrdb":
            return self._ogrdb(label)
        return self._vquest_listing().get(label)

    def ogrdb_carries(self, label: str) -> bool:
        """Whether OGRDB has *label*, from its species list alone."""
        return label in self._ogrdb_species()

    def ogrdb_hint(self, label: str) -> bool:
        """:meth:`ogrdb_carries` for a hint only: False, and no further tries,
        when OGRDB cannot be listed, so an outage does not fail a build that
        takes nothing from it."""
        if self._ogrdb_hint_failed:
            return False
        try:
            return self.ogrdb_carries(label)
        except DatabaseError:
            self._ogrdb_hint_failed = True
            return False

    def labels(self) -> set[str]:
        """Every label any source carries, for suggestions."""
        return (
            set(self._genedb_listing()) | set(self._ogrdb_species()) | set(self._vquest_listing())
        )

    def _genedb_listing(self) -> dict[str, set[str]]:
        if self._genedb is None:
            from gracer.germline_db.builder.steps import _fetch_errors
            from gracer.germline_db.sources.list_available import list_genedb_available

            date = None if self.genedb_version == "latest" else self.genedb_version
            with _fetch_errors("IMGT/GENE-DB", "IMGT/GENE-DB"):
                _, entries = list_genedb_available(
                    date, self.exclude_pseudogenes, self.exclude_partial
                )
            self._genedb = {e["label"]: _buildable(e["counts"]) for e in entries}
        return self._genedb

    def _ogrdb_species(self) -> dict[str, str]:
        if self._ogrdb_ids is None:
            from gracer.germline_db.builder.steps import _fetch_errors
            from gracer.germline_db.sources import ogrdb

            with _fetch_errors("OGRDB", "OGRDB"):
                self._ogrdb_ids = {
                    s["label"]: s["id"] for s in ogrdb.list_ogrdb_species() if s.get("label")
                }
        return self._ogrdb_ids

    def _ogrdb(self, label: str) -> set[str] | None:
        """The IG loci OGRDB files germline sets under for *label*. Set listings
        carry no allele counts, so a locus with a set counts as available; the
        fetch warns if one turns out to lack V or J."""
        species_id = self._ogrdb_species().get(label)
        if species_id is None:
            return None
        if label not in self._ogrdb_loci:
            from gracer.germline_db.builder.steps import _fetch_errors
            from gracer.germline_db.sources import ogrdb

            with _fetch_errors("OGRDB", "OGRDB"):
                sets = ogrdb.list_germline_sets(species_id)
            self._ogrdb_loci[label] = {(s.get("locus") or "")[:3] for s in sets} & set(IG_LOCI)
        return self._ogrdb_loci[label]

    def _vquest_listing(self) -> dict[str, set[str]]:
        if self._vquest is None:
            from gracer.germline_db import key_to_label
            from gracer.germline_db.builder.steps import _fetch_errors
            from gracer.germline_db.sources import vquest

            with _fetch_errors("IMGT V-QUEST", "V-QUEST"):
                release_dir, _ = vquest.resolve_release(
                    None if self.vquest_version == "latest" else self.vquest_version
                )
                files = vquest.list_release_files(release_dir)
            self._vquest_files = (release_dir, self.vquest_version, files)
            genes: dict[str, set[str]] = {}
            for path in files:
                parts = path.split("/")
                if len(parts) == 3:
                    genes.setdefault(key_to_label(parts[0]), set()).add(
                        parts[-1].removesuffix(".fasta.gz")
                    )
            self._vquest = {
                label: {locus for locus in ALL_LOCI if {f"{locus}V", f"{locus}J"} <= g}
                for label, g in genes.items()
            }
        return self._vquest

    def vquest_groups(self) -> dict[str, str]:
        """Each species V-QUEST files under a taxonomic group (a label with no
        space, such as Chondrichthyes) → that group, read from the groups' V
        files. For the error on an unknown label only: those species are
        listed by name in a build's contents, but only the group is a label."""
        self._vquest_listing()
        if self._vquest_files is None:
            return {}
        from gracer.germline_db import key_to_label
        from gracer.germline_db.builder.steps import _fetch_errors
        from gracer.germline_db.sources import genedb, vquest

        release_dir, _, files = self._vquest_files
        members: dict[str, str] = {}
        for path in files:
            group, kind, name = (path.split("/") + ["", ""])[:3]
            if " " in key_to_label(group) or not name[3:4] == "V":
                continue
            with _fetch_errors("IMGT V-QUEST", "V-QUEST"):
                text = vquest._download_fasta(
                    release_dir, group, kind, name.removesuffix(".fasta.gz")
                )
            for line in (text or "").splitlines():
                fields = line[1:].split("|") if line.startswith(">") else []
                if len(fields) > 2 and fields[2].strip():
                    # Normalised as the build does: IMGT misspells some
                    # (Ginglyomostoma), and the contents table shows the fix.
                    species = key_to_label(genedb.normalise_species(fields[2].strip()))
                    members.setdefault(species, key_to_label(group))
        return members


def _buildable(counts: dict[str, dict[str, int]]) -> set[str]:
    return {locus for locus, c in counts.items() if c.get("V") and c.get("J")}


def expand_species(cfg: dict[str, Any], latest: bool) -> None:
    """Replace *cfg*'s top-level `species:` requests (canonical config) with
    the source entries that supply them, reporting where each locus comes
    from. Fails, before any germline download, on a label no source carries."""
    requests = cfg.get("species") or []
    if not requests:
        return
    _report("Resolving species:")
    available = _Availability(latest, cfg.get("filters"))
    unknown: list[str] = []
    for request in requests:
        label = request["label"]
        override = request.get("source")
        order = [override] if override else []
        order += [s for s in SOURCE_TITLES if s != override]
        explicit = request.get("loci")
        # Without loci, every locus: whatever the sources have for the species.
        loci = explicit or list(ALL_LOCI)

        assigned: dict[str, list[str]] = {}
        missing: list[str] = []
        carried = False
        for locus in loci:
            for source in order:
                if source == "ogrdb" and locus not in IG_LOCI:
                    # OGRDB carries IG only: its species list says whether it
                    # has the label, with no set listing.
                    carried = carried or available.ogrdb_carries(label)
                    continue
                has = available.loci(source, label)
                carried = carried or has is not None
                if has and locus in has:
                    assigned.setdefault(source, []).append(locus)
                    break
            else:
                missing.append(locus)
        if not carried:
            unknown.append(label)
            continue

        for source, source_loci in assigned.items():
            entry: dict[str, Any] = {"label": label, "loci": source_loci}
            if source == "gene_db":
                entry["version"] = available.genedb_version
            elif source == "v_quest":
                entry["version"] = available.vquest_version
            cfg[source]["species"].append(entry)

        parts = [
            f"{', '.join(source_loci)} from {SOURCE_TITLES[source]}"
            for source, source_loci in assigned.items()
        ]
        if missing and not explicit:
            parts.append(f"no source has {', '.join(missing)}")
        line = f"  {label}: " + ("; ".join(parts) or "nothing")
        # The default order puts GENE-DB first; OGRDB curates differently and
        # can be the better set (rhesus), so say it is there to choose.
        if not override and "gene_db" in assigned and available.ogrdb_hint(label):
            line += f" [dim](OGRDB also has {label}: add source: ogrdb to use it)[/dim]"
        _report(line)
        if missing and explicit:
            _warn(
                f"no source has both V and J genes for {label} "
                f"{', '.join(missing)}, so no HMM is built for "
                f"{'it' if len(missing) == 1 else 'them'}."
            )
    if unknown:
        groups = available.vquest_groups()
        filed = [
            f"  {label!r} is in the V-QUEST group {groups[label]!r}"
            for label in unknown
            if label in groups
        ]
        message = _unknown_message(unknown, available.labels())
        if filed:
            # Listed by name in a build's contents, so it reads as a label.
            message += (
                "\n" + "\n".join(filed) + "\nV-QUEST files these species under a "
                "group; request the group label to build them, with its other species."
            )
        _fail(message)
    cfg["species"] = []


def _unknown_message(unknown: list[str], carried: set[str]) -> str:
    from gracer.germline_db.sources.genedb import unknown_labels

    return (
        "no source (IMGT/GENE-DB, OGRDB, V-QUEST) carries a species labelled:\n"
        + unknown_labels(unknown, carried)
        + "\nLabels match exactly, case included. Run `gracer db list-species` to "
        "see every label."
    )
