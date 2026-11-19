"""
Enumerate species/loci available in OGRDB, IMGT/GENE-DB and IMGT/V-QUEST.

Powers ``gracer db list-species``, for preparing a custom ``build_config.yml``.

Labels returned here are the exact strings that must appear under
``ogrdb.species[*].label``, ``gene_db.species[*].label`` or
``v_quest.species[*].label``.
"""

from collections import defaultdict
from typing import Any

from ...loci import ALL_LOCI, CHAIN_TYPE_TO_LOCUS
from .. import key_to_label
from .._imgt import IMGT_FIELDS, REGION_GENE, allele_loci, excluded_by_filters
from . import genedb as fetch_genedb
from . import ogrdb as fetch_ogrdb
from . import vquest as fetch_vquest


def _sorted_loci(loci: set[str]) -> list[str]:
    return [x for x in ALL_LOCI if x in loci]


def _matches(label: str, query: str | None) -> bool:
    """Whether *label* contains *query*, case ignored; every label without one."""
    return not query or query.casefold() in label.casefold()


def _is_buildable(counts: dict[str, int]) -> bool:
    """A locus is buildable if it has at least one V and one J allele."""
    return counts.get("V", 0) >= 1 and counts.get("J", 0) >= 1


def list_ogrdb_available(query: str | None = None) -> list[dict[str, Any]]:
    """List every OGRDB species, and each strain, with per-locus allele counts.

    Each species gets a row with ``strain: None``, counting what its bare label
    builds: every set, of every strain. A species with strain-specific sets
    also gets one row per strain, counting what ``strains: [<strain>]`` builds:
    that strain's sets plus the sets filed under no strain. An allele listed
    by several of the counted sets counts once.

    Fetches every germline set in parallel (~53 sets total across all species
    at time of writing) to count allele descriptions by locus and gene type.

    Returns a list of dicts with keys:
        label:   species label (verbatim for build_config.yml)
        strain:  strain name (verbatim for the ``strains:`` key), or None
        strains: number of strains the bare row covers (0 for a strain row)
        loci:    sorted AIRR loci that contribute at least one allele
        counts:  ``{locus: {"V": n, "J": n, "D": n}}`` per locus and gene type
        sets:    ``{germline_set_name: version}`` of the counted sets, at the
                 newest version, which an unversioned build takes; OGRDB
                 versions each set on its own, so there is no one release
    """
    from concurrent.futures import ThreadPoolExecutor

    all_species = fetch_ogrdb.list_ogrdb_species()

    # Enumerate every germline set and remember its species/strain/locus.
    jobs: list[tuple[str, str, str | None, str]] = []  # (set_id, label, strain, locus)
    for sp in all_species:
        label = sp.get("label")
        sp_id = sp.get("id")
        # A query skips the other species' sets, the slow part of the listing.
        if not label or sp_id is None or not _matches(label, query):
            continue
        for gset in fetch_ogrdb.list_germline_sets(sp_id):
            locus = (gset.get("locus") or "")[:3]
            if locus not in ALL_LOCI:
                continue
            strain = (gset.get("species_subgroup") or "").strip() or None
            jobs.append((gset["germline_set_id"], label, strain, locus))

    # Fetch each set's allele_descriptions in parallel. Sets are small JSON
    # payloads; 8 concurrent workers keeps OGRDB happy and completes in ~2s.
    # A failed fetch propagates: swallowing it would drop the species from
    # the listing as though OGRDB did not carry it.
    def _set_alleles(set_id: str) -> tuple[dict[str, set[str]], str, str]:
        data = fetch_ogrdb.get_germline_set(set_id, "latest")
        gset = data.get("GermlineSet", [{}])[0]
        labels: dict[str, set[str]] = defaultdict(set)
        for a in gset.get("allele_descriptions", []):
            if a.get("sequence_type") in ("V", "J", "D"):
                labels[a["sequence_type"]].add(a.get("label", ""))
        version = gset.get("release_version")
        shown = f"{int(version)}" if isinstance(version, (int, float)) else str(version or "?")
        return labels, str(gset.get("germline_set_name") or set_id), shown

    with ThreadPoolExecutor(max_workers=8) as ex:
        set_alleles = list(ex.map(_set_alleles, (sid for sid, *_ in jobs)))

    # Count what each label and strain would build (ogrdb._asks_for): a strain
    # takes its own sets and those filed under no strain (mouse IGKJ "all
    # strains"), and the bare label every set. Mouse light-chain V and J sit
    # in different sets, so counting the sets apart showed neither as
    # buildable. Alleles are counted once per label, as the build writes them.
    sets_by_label: dict[str, list[tuple[str | None, str, dict[str, set[str]], str, str]]] = (
        defaultdict(list)
    )
    for (_sid, label, strain, locus), (alleles, set_name, version) in zip(jobs, set_alleles):
        sets_by_label[label].append((strain, locus, alleles, set_name, version))

    entries: list[dict[str, Any]] = []
    for label in sorted(sets_by_label):
        sets = sets_by_label[label]
        strains = sorted({s for s, *_ in sets if s is not None})
        for strain in [None, *strains]:
            loci_map: dict[str, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
            versions: dict[str, str] = {}
            for set_strain, locus, alleles, set_name, version in sets:
                if strain is None or set_strain in (None, strain):
                    versions[set_name] = version
                    for gene_type, names in alleles.items():
                        loci_map[locus][gene_type] |= names
            counts = {
                locus: {g: len(names) for g, names in genes.items() if names}
                for locus, genes in loci_map.items()
            }
            counts = {locus: c for locus, c in counts.items() if c}
            if counts:
                entries.append(
                    {
                        "label": label,
                        "strain": strain,
                        "strains": len(strains) if strain is None else 0,
                        "loci": _sorted_loci(set(counts)),
                        "counts": counts,
                        "sets": dict(sorted(versions.items())),
                    }
                )
    return entries


def list_genedb_available(
    date: str | None = None,
    exclude_pseudogenes: bool = False,
    exclude_partial: str = "none",
) -> tuple[str, list[dict[str, Any]]]:
    """List species/loci in an IMGT/GENE-DB release with per-locus allele counts.

    Downloads the combined NT FASTA for *date* (or the latest release when
    *date* is ``None`` or ``"latest"``) and enumerates every species label that
    contributes at least one V/J/D allele, plus each bare species whose records
    are all strain-labelled.  Counts are what the label would build: a bare
    species row sums its own records and every strain's, matching how
    ``gene_db.species[*].label`` selects records.

    Returns ``(resolved_date, entries)`` where each entry has keys:
        label:  species string as written in IMGT FASTA field 3, strain suffix
                included (e.g. ``"Bos taurus_Hereford"``), or a bare species
        strains: number of strain-suffixed labels folded into this row (0 for
                a strain row)
        loci:   sorted AIRR loci that contribute at least one allele
        counts: ``{locus: {"V": n, "J": n, "D": n}}`` — allele counts per locus
                and gene type. Missing gene types are absent from the inner
                dict, not zero-filled. Use :func:`_is_buildable` on each inner
                dict to check whether a locus has both V and J alleles.
    """
    # *exclude_pseudogenes* / *exclude_partial* count only what a build with
    # those filters keeps; a label whose records they all drop is listed with
    # no loci, so it still reads as carried.
    release_dir = fetch_genedb.resolve_release(date)
    resolved_date = release_dir.split("_")[0]
    fasta_text = fetch_genedb.download_nt_fasta(release_dir)

    # (species, locus, gene_type) → count
    counts: dict[tuple[str, str, str], int] = defaultdict(int)
    strains: dict[str, set[str]] = defaultdict(set)
    filtered_out: set[str] = set()
    for line in fasta_text.splitlines():
        if not line.startswith(">"):
            continue
        parts = line[1:].split("|")
        if len(parts) < 5:
            continue
        allele = parts[1].strip()
        species = parts[2].strip()
        region = parts[4].strip()
        gene_type = REGION_GENE.get(region)
        # The allele prefix (IGHV, TRBJ, ...) carries the locus; field 4 of the
        # header is only the region.
        loci = allele_loci(allele)
        if gene_type is None or not loci:
            continue
        fields = dict(zip(IMGT_FIELDS, parts))
        if excluded_by_filters(fields, exclude_pseudogenes, exclude_partial):
            filtered_out.update(fetch_genedb.matching_labels(species))
            continue
        for label in fetch_genedb.matching_labels(species):
            # A TRAVx/DVy gene counts under TRA and TRD alike.
            for chain, _ in loci:
                counts[(label, CHAIN_TYPE_TO_LOCUS[chain], gene_type)] += 1
            if label != species:
                strains[label].add(species)

    # Reshape counts → per-species per-locus dict
    per_species: dict[str, dict[str, dict[str, int]]] = defaultdict(lambda: defaultdict(dict))
    for (species, locus, gene_type), n in counts.items():
        per_species[species][locus][gene_type] = n

    for label in filtered_out:
        per_species.setdefault(label, defaultdict(dict))  # carried, with nothing kept
    entries: list[dict[str, Any]] = []
    for species in sorted(per_species):
        locus_counts = dict(per_species[species])
        entries.append(
            {
                "label": species,
                "strains": len(strains.get(species, ())),
                "loci": _sorted_loci(set(locus_counts.keys())),
                "counts": {k: dict(v) for k, v in locus_counts.items()},
            }
        )
    return resolved_date, entries


def list_vquest_available(
    version: str | None = None,
    query: str | None = None,
) -> tuple[str, list[dict[str, Any]]]:
    """List species/groups in a V-QUEST reference release with per-locus allele counts.

    *version* takes what ``v_quest.version`` takes: ``None`` / ``"latest"``, an
    IMGT release string (``"202631-1"``) or an archive date (``"YYYY-MM-DD"``).
    One row per V-QUEST directory, which is a species or a taxonomic group
    (e.g. ``Chondrichthyes``). Counts are every record in the files the build
    would download for that locus, before the build's sequence filters.

    Returns ``(imgt_release, entries)`` where each entry has keys:
        label:  label for ``v_quest.species[*].label`` (directory name, with
                underscores as spaces)
        loci:   sorted AIRR loci that contribute at least one allele
        counts: ``{locus: {"V": n, "J": n, "D": n}}``, shaped as in
                :func:`list_genedb_available`
    """
    from concurrent.futures import ThreadPoolExecutor

    release_dir, imgt_release = fetch_vquest.resolve_release(version)
    buildable_genes = {g for genes in fetch_vquest._LOCUS_GENES.values() for g in genes}
    # "{dir}/{IG|TR}/{gene}.fasta.gz" → (dir, gene); other genes (IGI) are not built.
    files: list[tuple[str, str]] = []
    for path in fetch_vquest.list_release_files(release_dir):
        parts = path.split("/")
        gene = parts[-1].removesuffix(".fasta.gz")
        if len(parts) == 3 and gene in buildable_genes and _matches(key_to_label(parts[0]), query):
            files.append((parts[0], gene))

    def _count_file(item: tuple[str, str]) -> int:
        dir_name, gene = item
        text = fetch_vquest._download_fasta(
            release_dir,
            dir_name,
            "IG" if gene.startswith("IG") else "TR",
            gene,
        )
        return sum(1 for line in (text or "").splitlines() if line.startswith(">"))

    # ~350 small files on raw.githubusercontent.com, which the API rate limit
    # does not cover.
    with ThreadPoolExecutor(max_workers=16) as ex:
        file_counts = list(ex.map(_count_file, files))

    per_dir: dict[str, dict[str, dict[str, int]]] = defaultdict(lambda: defaultdict(dict))
    for (dir_name, gene), n in zip(files, file_counts):
        if n:
            per_dir[dir_name][gene[:3]][gene[3]] = n

    entries: list[dict[str, Any]] = []
    for dir_name in sorted(per_dir):
        locus_counts = dict(per_dir[dir_name])
        entries.append(
            {
                "label": key_to_label(dir_name),
                "loci": _sorted_loci(set(locus_counts.keys())),
                "counts": {k: dict(v) for k, v in locus_counts.items()},
            }
        )
    return imgt_release, entries


LocusRow = tuple[list[str], list[str], dict[str, dict[str, int]], list[str]]
"""One table row: leading cells, buildable loci, allele counts, trailing cells."""


def _print_locus_table(
    console: Any, head: list[str], rows: list[LocusRow], tail: list[str]
) -> None:
    """Print *rows* with one column per locus any row has, each cell its ``V/J/D`` counts.

    Each locus header carries the ``V/J/D`` key, laid out as its cells are.

    The *head* columns (labels) never wrap, since a label is only useful copied
    whole. When the table is wider than the console, each count cell stacks
    ``V/``, ``J/`` and ``D`` on their own lines rather than letting the cell
    fold mid-number, which read ``392/11/60`` as ``392/``, ``11/6``, ``0``.
    """
    from rich.measure import Measurement
    from rich.table import Table

    loci = _sorted_loci({loc for _, row_loci, _, _ in rows for loc in row_loci})
    for sep in ("/", "/\n"):
        # A stacked or wrapping (trailing) column makes a row several lines tall.
        tbl = Table(header_style="bold", show_lines=sep != "/" or bool(tail))
        for name in head:
            tbl.add_column(name, no_wrap=True)
        for locus in loci:
            tbl.add_column(f"{locus}\n{sep.join('VJD')}", justify="right", no_wrap=True)
        for name in tail:
            tbl.add_column(name)
        for head_cells, row_loci, counts, tail_cells in rows:
            cells = [
                sep.join(str(counts[loc].get(g, 0)) for g in "VJD") if loc in row_loci else ""
                for loc in loci
            ]
            tbl.add_row(*head_cells, *cells, *tail_cells)
        # Rich clamps a measurement to the width it is given, so measure
        # unbounded; the minimum lets the trailing columns wrap.
        unbounded = console.options.update_width(10**6)
        if Measurement.get(console, unbounded, tbl).minimum <= console.width:
            break
    console.print(tbl)


def print_available_species(
    genedb_date: str | None = None,
    vquest_version: str | None = None,
    query: str | None = None,
) -> bool:
    """Print OGRDB, GENE-DB and V-QUEST availability as rich tables to stdout.

    A source that cannot be listed gets a warning line in its place. Returns
    whether any source answered (an empty listing counts), so the caller can
    tell a partial listing from none at all.
    """
    from rich.console import Console

    console = Console()
    answered = 0

    console.print("[bold cyan]OGRDB[/bold cyan]  https://ogrdb.airr-community.org")
    try:
        ogrdb = list_ogrdb_available(query)
    except Exception as exc:
        console.print(f"  [yellow]Could not reach OGRDB: {exc}[/yellow]")
        ogrdb = None
    else:
        answered += 1

    # Only under a source that answered: "no label contains" under one that
    # could not be reached claimed it lacks the species.
    if query and ogrdb == []:
        console.print(f"  [dim]no label contains {query!r}[/dim]")
    if ogrdb:
        shown_ogrdb: list[tuple[str, str, list[str], dict[str, dict[str, int]], str]] = []
        for e in ogrdb:
            buildable_loci = [loc for loc in e["loci"] if _is_buildable(e["counts"][loc])]
            if buildable_loci:
                strain = e["strain"] or (
                    f"[dim]all {e['strains']}[/dim]" if e.get("strains") else "[dim]—[/dim]"
                )
                # A bare row over strains counts every strain's sets; its
                # strain rows below list them, so it does not repeat 40 of them.
                sets = (
                    "[dim]per strain, below[/dim]"
                    if e.get("strains")
                    else ", ".join(f"{name} {ver}" for name, ver in e.get("sets", {}).items())
                )
                shown_ogrdb.append((e["label"], strain, buildable_loci, e["counts"], sets))
        hidden_ogrdb = len(ogrdb) - len(shown_ogrdb)
        note = f"; [dim]{hidden_ogrdb} fragmentary entries hidden[/dim]" if hidden_ogrdb else ""
        console.print(
            f"  entries: showing [bold green]{len(shown_ogrdb)}[/bold green] buildable "
            f"(≥ 1 locus with V ≥ 1 and J ≥ 1){note}"
        )
        _print_locus_table(
            console,
            ["Species label", "Strain"],
            [
                ([label, strain], loci, counts, [sets])
                for label, strain, loci, counts, sets in shown_ogrdb
            ],
            ["Germline set versions"],
        )

    console.print()
    console.print(
        "[bold cyan]IMGT/GENE-DB[/bold cyan]  https://github.com/JamieHeather/genedb-releases"
    )
    try:
        resolved_date, genedb = list_genedb_available(genedb_date)
        genedb = [e for e in genedb if _matches(e["label"], query)]
    except Exception as exc:
        console.print(f"  [yellow]Could not fetch GENE-DB release: {exc}[/yellow]")
        genedb = None
    else:
        answered += 1
        console.print(f"  release: [bold]{resolved_date}[/bold]")
    if query and genedb == []:
        console.print(f"  [dim]no label contains {query!r}[/dim]")
    if genedb:
        # Filter: keep only labels with ≥1 buildable locus, and within those,
        # only the loci that are buildable (V ≥ 1 and J ≥ 1). Fragmentary rows
        # (e.g. a strain-suffixed label with a single J allele) are hidden;
        # `list_genedb_available()` still returns them for programmatic use.
        shown: list[tuple[str, list[str], dict[str, dict[str, int]]]] = []
        for e in genedb:
            buildable_loci = [loc for loc in e["loci"] if _is_buildable(e["counts"][loc])]
            if buildable_loci:
                label = e["label"]
                if e["strains"]:
                    label += f" [dim](+{e['strains']} strains)[/dim]"
                shown.append((label, buildable_loci, e["counts"]))
        hidden = len(genedb) - len(shown)
        console.print(
            f"  labels: showing [bold green]{len(shown)}[/bold green] buildable "
            f"(≥ 1 locus with V ≥ 1 and J ≥ 1); "
            f"[dim]{hidden} fragmentary labels hidden[/dim]"
        )
        _print_locus_table(
            console,
            ["Species label"],
            [([label], loci, counts, []) for label, loci, counts in shown],
            [],
        )

    console.print()
    console.print(
        "[bold cyan]IMGT/V-QUEST reference[/bold cyan]  https://github.com/aretasg/vquest-releases"
    )
    try:
        imgt_release, vquest = list_vquest_available(vquest_version, query)
    except Exception as exc:
        console.print(f"  [yellow]Could not fetch V-QUEST release: {exc}[/yellow]")
        vquest = None
    else:
        answered += 1
        console.print(f"  release: [bold]{imgt_release}[/bold]")
    if query and vquest == []:
        console.print(f"  [dim]no label contains {query!r}[/dim]")
    if vquest:
        shown_vq: list[tuple[str, list[str], dict[str, dict[str, int]]]] = []
        for e in vquest:
            buildable_loci = [loc for loc in e["loci"] if _is_buildable(e["counts"][loc])]
            if buildable_loci:
                shown_vq.append((e["label"], buildable_loci, e["counts"]))
        hidden_vq = len(vquest) - len(shown_vq)
        note = f"; [dim]{hidden_vq} fragmentary labels hidden[/dim]" if hidden_vq else ""
        console.print(
            f"  labels: showing [bold green]{len(shown_vq)}[/bold green] buildable "
            f"(≥ 1 locus with V ≥ 1 and J ≥ 1){note}"
        )
        _print_locus_table(
            console,
            ["Species / group label"],
            [([label], loci, counts, []) for label, loci, counts in shown_vq],
            [],
        )

    console.print()
    console.print(
        "[dim]A bare species label selects all of its strains, and its counts include "
        "them. For OGRDB, `strains:` narrows a label to the strains listed; a strain's "
        "counts include the sets OGRDB files under no strain, which every strain gets. "
        "For GENE-DB, the strain is part of the label (Bos taurus_Hereford); leave "
        "out the (+N strains) note. "
        "V-QUEST labels are directory names: a species, a strain, or a taxonomic "
        "group such as Chondrichthyes.\n"
        "Counts show V/J/D alleles per locus. Only loci with V ≥ 1 and J ≥ 1 "
        "are shown; gracer.list_ogrdb_available(), gracer.list_genedb_available() and "
        "gracer.list_vquest_available() return fragmentary entries too.[/dim]"
    )
    return answered > 0
