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

import difflib
import re
from typing import Any

from gracer.germline_db.builder._common import _fail, _report, _warn
from gracer.germline_db.builder.config import (
    _PINNED_GENEDB_VERSION,
    _PINNED_VQUEST_VERSION,
    SOURCE_TITLES,
    _species_key,
)
from gracer.loci import ALL_LOCI, IG_LOCI

# Without `loci`, a request asks for every IG locus, plus the TCR loci for the
# two species whose TCR germlines the sources carry in full (as a bare GENE-DB
# label does).
_TCR_DEFAULT_SPECIES = frozenset({"Homo_sapiens", "Mus_musculus"})


class _Availability:
    """Per source, which loci a label has both V and J genes for (None when
    the source does not carry the label), from listings fetched on first use."""

    def __init__(self, latest: bool) -> None:
        self.genedb_version = "latest" if latest else _PINNED_GENEDB_VERSION
        self.vquest_version = "latest" if latest else _PINNED_VQUEST_VERSION
        self._genedb: dict[str, set[str]] | None = None
        self._ogrdb_ids: dict[str, str] | None = None
        self._ogrdb_loci: dict[str, set[str]] = {}
        self._vquest: dict[str, set[str]] | None = None

    def loci(self, source: str, label: str) -> set[str] | None:
        if source == "gene_db":
            return self._genedb_listing().get(label)
        if source == "ogrdb":
            return self._ogrdb(label)
        return self._vquest_listing().get(label)

    def ogrdb_carries(self, label: str) -> bool:
        """Whether OGRDB has *label*, from its species list alone."""
        return label in self._ogrdb_species()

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
                _, entries = list_genedb_available(date)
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
    available = _Availability(latest)
    unknown: list[str] = []
    for request in requests:
        label = request["label"]
        override = request.get("source")
        order = [override] if override else []
        order += [s for s in SOURCE_TITLES if s != override]
        explicit = request.get("loci")
        loci = explicit or [
            locus
            for locus in ALL_LOCI
            if locus in IG_LOCI or _species_key(label) in _TCR_DEFAULT_SPECIES
        ]

        assigned: dict[str, list[str]] = {}
        missing: list[str] = []
        carried = False
        for locus in loci:
            for source in order:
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
            cfg[source]["enabled"] = True

        parts = [
            f"{', '.join(source_loci)} from {SOURCE_TITLES[source]}"
            for source, source_loci in assigned.items()
        ]
        if missing and not explicit:
            parts.append(f"no source has {', '.join(missing)}")
        line = f"  {label}: " + ("; ".join(parts) or "nothing")
        # The default order puts GENE-DB first; OGRDB curates differently and
        # can be the better set (rhesus), so say it is there to choose.
        if not override and "gene_db" in assigned and available.ogrdb_carries(label):
            line += f" [dim](OGRDB also has {label}: add source: ogrdb to use it)[/dim]"
        _report(line)
        if missing and explicit:
            _warn(
                f"no source has both V and J genes for {label} "
                f"{', '.join(missing)}, so no HMM is built for "
                f"{'it' if len(missing) == 1 else 'them'}."
            )
    if unknown:
        _fail(_unknown_message(unknown, available.labels()))
    cfg["species"] = []


def _unknown_message(unknown: list[str], carried: set[str]) -> str:
    by_casefold = {label.casefold(): label for label in carried}
    lines = []
    for label in unknown:
        # `list-species` shows bare GENE-DB labels as "Mus musculus (+64 strains)".
        without_note = re.sub(r"\s*\(\+\d+ strains?\)$", "", label)
        if by_casefold.get(label.casefold()):
            close = [by_casefold[label.casefold()]]
        elif without_note in carried:
            close = [without_note]
        else:
            close = difflib.get_close_matches(label, sorted(carried), n=3, cutoff=0.75)
        hint = f" (did you mean {' or '.join(repr(c) for c in close)}?)" if close else ""
        lines.append(f"  {label!r}{hint}")
    return (
        "no source (IMGT/GENE-DB, OGRDB, V-QUEST) carries a species labelled:\n"
        + "\n".join(lines)
        + "\nLabels match exactly, case included. Run `gracer db list-species` to "
        "see every label."
    )
