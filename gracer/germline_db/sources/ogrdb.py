"""
Download germline sequences from OGRDB (ogrdb.airr-community.org) and write
per-species per-chain FASTA files compatible with alignments/formatting.py.

For V genes, the OGRDB ``/gapped`` FASTA endpoint provides authoritative
IMGT-aligned nucleotide sequences (with '.' at gap positions).  These are
translated codon-by-codon, preserving gap positions, so the resulting AA
sequences are correctly IMGT-gapped without any heuristic re-alignment.

J/D/C genes use the ``coding_sequence`` field from the JSON response and are
translated without gapping.

Species config format
---------------------
Each item in the *species* list passed to main() may be either a plain label
string or a dict with optional ``strains`` key (always a list):

    "Homo sapiens"                                              # all subgroups
    {"label": "Mus musculus"}                                   # all subgroups
    {"label": "Mus musculus", "strains": ["C57BL/6"]}          # single strain
    {"label": "Mus musculus", "strains": ["C57BL/6", "BALB/c"]}  # multiple

A scalar string value for ``strains`` is coerced to a single-element list.
The ``strains`` value is matched against the ``species_subgroup`` field returned
by the OGRDB germline-sets endpoint.  An empty/None subgroup matches only when
no strain is specified.
"""

import json
import re
import warnings
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import pandas as pd

from ...exceptions import GracerWarning
from ...io import parse_fasta
from ...loci import IG_LOCI, LOCUS_TO_CHAIN
from .. import label_to_key
from .._imgt import make_header, valid_allele_name
from ..builder._common import _examples, _fail, _report, _warn
from ..translate import (
    _c_translation,
    _d_six_frame,
    _j_frame,
    _j_leftover,
    _translate,
    _translate_gapped_nt,
)
from ._http import cached_text, last_good_text, session
from .genedb import Buckets, Supplied, _report_supplied, _write_buckets, unknown_labels

OGRDB_BASE = "https://ogrdb.airr-community.org/api_v2/germline"

_GENE_TYPES = ("V", "J", "D", "C")

# One requested entry for a species: (strain, or None for every strain;
# loci, or None for all of them).
_Entry = tuple[str | None, tuple[str, ...] | None]


# ── Species config helpers ───────────────────────────────────────────────────


def describe_entry(label: str, strain: str | None, loci: tuple[str, ...] | None) -> str:
    """A species entry as a config author would recognise it in an error."""
    parts = [f"strains: [{strain}]"] if strain else []
    if loci:
        parts.append(f"loci: [{', '.join(loci)}]")
    return f"the {label!r} entry" + (f" ({'; '.join(parts)})" if parts else "")


def _parse_species_item(item: str | dict[str, Any]) -> tuple[str | None, str | None]:
    """Return (label, strain_or_None) from a config item (str or dict)."""
    if isinstance(item, str):
        return item, None
    return item.get("label"), item.get("strains")


def _expand_species_items(items: list[Any]) -> list[dict[str, Any]]:
    """Expand items with ``strains: [...]`` into individual (label, strain) dicts.

    ``{"label": "Mus musculus", "strains": ["C57BL/6", "BALB/c"]}`` becomes two
    separate dicts each with ``strains`` as a single string.  A scalar string
    ``strains`` value is first coerced to a single-element list.
    """
    result: list[dict[str, Any]] = []
    for item in items:
        if isinstance(item, str):
            result.append({"label": item})
        elif isinstance(item, dict):
            strains = item.get("strains")
            if isinstance(strains, str):
                strains = [strains]
            if isinstance(strains, list):
                base = {k: v for k, v in item.items() if k != "strains"}
                for s in strains:
                    result.append({**base, "strains": s})
            else:
                result.append(item)
        else:
            result.append(item)
    return result


# ── Network helpers ──────────────────────────────────────────────────────────


def _request(url: str) -> dict[str, Any]:
    r = session.get(url, timeout=10)
    r.raise_for_status()
    result: dict[str, Any] = r.json()
    return result


def _listing(url: str, key: str) -> dict[str, list[Any]]:
    """OGRDB's reply at *url*, checked to hold the list *key* names before
    anything reads or keeps it: a reply of another shape was a KeyError or
    TypeError traceback, and kept as the last good copy. RuntimeError, which
    the build reports as a failed download."""
    data = _request(url)
    items = data.get(key) if isinstance(data, dict) else None
    if not isinstance(items, list) or not all(isinstance(i, (dict, int, float)) for i in items):
        raise RuntimeError(
            f"OGRDB's reply from {url} is not the {key!r} list expected; its API may "
            "have changed, or something else answered in its place."
        )
    return {key: items}


def list_ogrdb_species() -> list[dict[str, Any]]:
    """Return list of {id, label} dicts for species available in OGRDB."""
    text = last_good_text(
        "ogrdb/species",
        lambda: json.dumps(_listing(f"{OGRDB_BASE}/species", "species")),
        "OGRDB species list",
    )
    species_list: list[dict[str, Any]] = json.loads(text)["species"]
    return species_list


def list_germline_sets(species_id: str) -> list[dict[str, Any]]:
    """Return germline set metadata for a species_id.

    Each entry includes ``species_subgroup`` (strain name or empty/None) and
    ``species_subgroup_type`` (e.g. 'none' or 'strain').
    """
    text = last_good_text(
        f"ogrdb/sets/{species_id}",
        lambda: json.dumps(_listing(f"{OGRDB_BASE}/sets/{species_id}", "germline_species")),
        "OGRDB germline set list",
    )
    sets_list: list[dict[str, Any]] = json.loads(text)["germline_species"]
    return sets_list


def get_germline_set_versions(set_id: str) -> list[Any]:
    """Return list of available version numbers (floats) for set_id."""
    versions: list[Any] = _listing(f"{OGRDB_BASE}/set/{set_id}/versions", "versions")["versions"]
    return versions


def get_germline_set(set_id: str, version: str = "latest") -> dict[str, Any]:
    """Return raw OGRDB GermlineSet JSON for set_id at version. A numbered
    version never changes, so it is kept in the download cache."""
    url = f"{OGRDB_BASE}/set/{set_id}/{version}/airr"
    if str(version) == "latest":
        return _request(url)
    text = cached_text(f"ogrdb/{set_id}/{version}/airr.json", lambda: json.dumps(_request(url)))
    result: dict[str, Any] = json.loads(text or "{}")
    return result


# ── Translation ──────────────────────────────────────────────────────────────


def _infer_frame(seq_type: str, j_codon_frame: str | None = None) -> int:
    # Only J carries a frame offset; V and D are in frame (C: _c_translation).
    if seq_type == "J":
        return int(j_codon_frame) - 1 if j_codon_frame is not None else 0
    return 0


# ── Gapped V-gene FASTA ───────────────────────────────────────────────────────


def _fetch_gapped_fasta(gset_id: str, version: str) -> dict[str, str]:
    """Return {allele_label: gapped_nt_seq} from the OGRDB gapped-FASTA endpoint."""
    url = f"{OGRDB_BASE}/set/{gset_id}/{version}/gapped"

    def fetch() -> str:
        r = session.get(url, timeout=10)
        r.raise_for_status()
        return r.text

    text = (
        fetch()
        if str(version) == "latest"
        else cached_text(f"ogrdb/{gset_id}/{version}/gapped.fasta", fetch)
    )
    seqs: dict[str, str] = {}
    for title, seq in parse_fasta((text or "").splitlines()):
        # The allele is the first word before any '|'; a bare '>' names none.
        label = title.split("|")[0].split()
        if label:
            seqs[label[0]] = seq
    return seqs


def _lookup_gapped(gapped_nt: dict[str, str], label: str) -> str | None:
    """Find *label* in *gapped_nt* using progressively looser matching.

    OGRDB gapped FASTA keys use full IMGT notation (e.g. ``IGLV0-DXAF*00``)
    while the JSON allele label may omit the family number and/or allele
    designation (e.g. ``IGLV-DXAF``).  Try:
      1. exact match
      2. strip allele (``*XX``) from both sides
      3. additionally strip family number from the FASTA key

    Steps 2 and 3 apply only to a label with no allele designation: a label
    that names one (``IGHV1-2*05``) must not take a sibling allele's sequence.
    """
    if label in gapped_nt:
        return gapped_nt[label]
    if "*" in label:
        return None
    label_base = label
    for key, seq in gapped_nt.items():
        key_base = key.split("*")[0]
        if key_base == label_base:
            return seq
        key_no_family = re.sub(r"^([A-Z]+)\d+(-)", r"\1\2", key_base)
        if key_no_family == label_base:
            return seq
    return None


# ── FASTA writing ────────────────────────────────────────────────────────────


def _make_header(allele: str, species_label: str, seq_type: str, functional: bool) -> str:
    region = f"{seq_type}-REGION" if seq_type in ("V", "J", "D") else seq_type
    return make_header("OGRDB", allele, species_label, "F" if functional else "ORF", region)


# ── Validation ───────────────────────────────────────────────────────────────


def validate_species(labels: list[str], available: set[str] | None = None) -> None:
    """Raise ValueError for any species label not present in OGRDB.

    *available* — if given, validates against this set instead of hitting the
    OGRDB /species endpoint. Callers that already have the species list can
    pass it to avoid a redundant network round-trip. Without it, a failure to
    reach OGRDB propagates: a hard-coded list would pass a species OGRDB has
    dropped and refuse one it has added.
    """
    known = (
        frozenset(available)
        if available is not None
        else frozenset(s["label"] for s in list_ogrdb_species())
    )
    unknown = [s for s in labels if s not in known]
    if unknown:
        raise ValueError(
            "OGRDB carries no species labelled:\n"
            + unknown_labels(unknown, known)
            + f"\nAvailable in OGRDB: {', '.join(sorted(known))}."
        )


# ── Core download logic ──────────────────────────────────────────────────────


def _resolve_set_version(
    gset_id: str,
    set_name: str,
    version: str | int,
    pinned: dict[str, int] | None,
) -> int | str:
    """The version of one germline set to fetch: a pin from a resolved config,
    else the newest (*version* "latest") or *version* itself. When OGRDB does
    not carry what was asked for, the warning to give instead: this runs in a
    download thread, and the caller warns in set order."""
    if pinned and set_name in pinned:
        return pinned[set_name]
    available = {int(v) for v in get_germline_set_versions(gset_id)}
    if str(version).lower() == "latest":
        if not available:
            return f"No versions found for {set_name}; skipping"
        return max(available)
    if int(version) not in available:
        return (
            f"Version {int(version)} not available for {set_name} "
            f"(available: {sorted(available)}); skipping"
        )
    return int(version)


# Sets fetched at once. Each OGRDB request takes ~0.5 s however small its
# reply, and a build makes up to three per set, one after another; the server
# answers 8 in parallel in the time of one (list_available uses as many).
_FETCH_WORKERS = 8


def _download_set(
    gset_id: str, set_name: str, version: str | int, pinned: dict[str, int] | None
) -> tuple[int | str, list[dict[str, Any]], dict[str, str]]:
    """One set's version (or the warning :func:`_resolve_set_version` gives),
    allele descriptions and gapped V FASTA. Network only, so it is safe in a
    thread; a failed fetch raises, which is fatal to the build: carrying on
    would install a database missing the set."""
    set_ver = _resolve_set_version(gset_id, set_name, version, pinned)
    if isinstance(set_ver, str):
        return set_ver, [], {}
    data = get_germline_set(gset_id, str(set_ver))
    allele_descs: list[dict[str, Any]] = data.get("GermlineSet", [{}])[0].get(
        "allele_descriptions", []
    )
    # The gapped FASTA is the only source of V genes; without it the set
    # would install with none.
    gapped_nt: dict[str, str] = {}
    if any(a.get("sequence_type") == "V" for a in allele_descs):
        gapped_nt = _fetch_gapped_fasta(gset_id, str(set_ver))
    return set_ver, allele_descs, gapped_nt


def _strain_tag(strain: str) -> str:
    """A strain as an allele-name suffix: ``NZB/BlNJ`` → ``NZB-BlNJ``."""
    return (strain or "all-strains").replace("/", "-").replace(" ", "-")


def _asks_for(entry: _Entry, set_strain: str, set_locus: str) -> bool:
    """Whether *entry* asks for a set of *set_locus* filed under *set_strain*
    ("" for none). A strain's entry also asks for the sets filed under none:
    they hold genes no strain set carries (mouse ``IGKJ (all strains)``)."""
    strain, loci = entry
    return (loci is None or set_locus in loci) and (strain is None or set_strain in ("", strain))


def fetch_species(
    species_label: str,
    version: str | int = "latest",
    entries: list[_Entry] | None = None,
    pinned_set_versions: dict[str, int] | None = None,
    closed: dict[_Entry, frozenset[str]] | None = None,
    nt_buckets: "Buckets | None" = None,
    species_id: str | None = None,
    set_origins: dict[str, tuple[str, str]] | None = None,
    supplied: Supplied | None = None,
) -> tuple[Buckets, dict[str, int]]:
    """
    Fetch the germline sets for *species_label*.

    *entries*           – the requested ``(strain, loci)`` entries, None in
                          either meaning all (see :func:`_asks_for`); a set is
                          fetched when any entry asks for it. Without any,
                          every set is fetched, as a bare GENE-DB label
                          selects all strains.
    *version*           – version to use for all germline sets: an integer or
                          "latest".  OGRDB sets (e.g. IGH_VDJ, IGHC) each have
                          their own independent version history.
    *pinned_set_versions* – germline_set_name → pinned version, taking priority
                            over *version*.  Intended for reproducing a previous
                            build from a resolved config.
    *closed*            – entry → the only sets it fetches: a lockfile entry
                          pins every set its build took, so a set it does not
                          name was left out (a ``version: N`` the set lacks).
    *species_id*        – OGRDB's id for *species_label*, when the caller already
                          has the species list; looked up otherwise.
    *set_origins*       – if given, filled with germline_set_name → (its
                          strain, "" for a set filed under none; its locus).
    *supplied*          – (species key, chain) → the higher-priority source
                          that already supplies it; sets of those chains are
                          not fetched, and each is reported.

    The entries are fetched together and merged under one species, so a set
    two entries ask for is fetched once. An allele listed by more than
    one set with the same sequence is written once; a label that names
    different sequences in different strains (OGRDB reuses some temporary
    labels) is written for each, with the strain appended (``IGKV-YKPT_NZB-BlNJ``),
    so no gene is lost. An allele a set lists with no usable sequence (a V
    with no IMGT-gapped record) is left out, with a warning naming it.

    Returns (buckets, resolved_set_versions) where resolved_set_versions maps
    germline_set_name → integer version actually used.
    """
    species_key = label_to_key(species_label)
    entries = entries or [(None, None)]
    strains = list(dict.fromkeys(s for s, _ in entries if s is not None))

    sp_id = species_id
    if sp_id is None:
        sp_id = next(
            (s["id"] for s in list_ogrdb_species() if s["label"] == species_label),
            None,
        )
    if sp_id is None:
        raise ValueError(f"Species {species_label!r} not found in OGRDB.")

    all_sets = list_germline_sets(sp_id)

    set_names = sorted({m.get("germline_set_name", m.get("germline_set_id", "")) for m in all_sets})
    unpinnable = sorted(set(pinned_set_versions or {}) - set(set_names))
    if unpinnable:
        # Pins are looked up by set name, so one OGRDB does not have was
        # skipped without a word and every set fetched at the newest version.
        raise ValueError(
            f"set_versions for {species_label!r} names {', '.join(map(repr, unpinnable))}, "
            f"which OGRDB has no germline set called. Its sets: {', '.join(set_names) or 'none'}."
        )

    available_strains = sorted({(m.get("species_subgroup") or "").strip() for m in all_sets} - {""})
    unknown = [s for s in strains if s not in available_strains]
    if unknown:
        raise ValueError(
            f"Strain {unknown[0]!r} not found for {species_label!r} in OGRDB.\n"
            f"Available strains: {', '.join(available_strains) or 'none'}"
        )

    resolved_set_versions: dict[str, int] = {}
    seen_loci: set[str] = set()
    skipped: list[tuple[str, str]] = []
    # Pass 1: every allele of every selected set, as
    # (set strain, chain, gene type, label, functional, aa or None for D, nt).
    records: list[tuple[str, str, str, str, bool, str | None, str]] = []
    # (chain, label, ungapped nt) → the V's gapped nt, written to fasta_nt/
    # for germlines/ (nt_germlines). Kept out of records, whose ungapped nt
    # decides which labels collide across sets.
    v_gapped: dict[tuple[str, str, str], str] = {}
    # C genes are translated once every set is read: the codon the J-C
    # splice splits is completed from the chain's J genes (see _c_translation).
    c_alleles: list[tuple[str, str, str, bool, str]] = []
    j_leftovers: dict[str, Counter[str]] = {}

    # The sets to fetch, as (id, name, strain, locus, chain), in OGRDB's order.
    jobs: list[tuple[str, str, str, str, str]] = []
    for gset_meta in all_sets:
        locus = gset_meta.get("locus", "")
        chain = LOCUS_TO_CHAIN.get(locus[:3])
        if chain is None:
            continue

        subgroup = (gset_meta.get("species_subgroup") or "").strip()
        gset_id = gset_meta["germline_set_id"]
        set_name = gset_meta.get("germline_set_name", gset_id)
        askers = [e for e in entries if _asks_for(e, subgroup, locus[:3])]
        if not askers:
            continue
        if closed and all(e in closed and set_name not in closed[e] for e in askers):
            seen_loci.add(locus)  # OGRDB has it; the lockfile left it out
            continue
        if supplied and (species_key, chain) in supplied:
            skipped.append((species_key, chain))
            seen_loci.add(locus)  # OGRDB has it, so no missing-locus warning
            continue
        jobs.append((gset_id, set_name, subgroup, locus, chain))

    # Downloaded in parallel, read in order below, so the output and its
    # warnings do not depend on which reply came first. On a failure the
    # queued downloads are cancelled and the first failing set's error raised.
    pool = ThreadPoolExecutor(max_workers=max(1, min(_FETCH_WORKERS, len(jobs))))
    try:
        downloads = list(
            pool.map(lambda job: _download_set(job[0], job[1], version, pinned_set_versions), jobs)
        )
    finally:
        pool.shutdown(cancel_futures=True)

    for (gset_id, set_name, subgroup, locus, chain), (set_ver, allele_descs, gapped_nt) in zip(
        jobs, downloads
    ):
        if isinstance(set_ver, str):
            warnings.warn(set_ver, GracerWarning, stacklevel=2)
            continue

        set_record_count = 0
        omitted: list[str] = []  # alleles with no usable sequence
        # Non-functional V alleles whose gapped record opens with a stop codon
        # (mouse IGHV-DUV7, IGHV-6CYM): expected of a pseudogene, and dropped
        # by the default exclude_pseudogenes anyway, so not warned about.
        stopped: list[str] = []
        bad_labels = 0  # alleles whose label is no allele name (see _imgt)
        for allele in allele_descs:
            gene_type = allele.get("sequence_type")
            if gene_type not in _GENE_TYPES:
                continue
            label = allele["label"]
            if not isinstance(label, str) or not valid_allele_name(label):
                bad_labels += 1
                continue
            functional = bool(allele.get("functional", False))

            if gene_type == "V":
                gapped = _lookup_gapped(gapped_nt, label)
                aa_seq = _translate_gapped_nt(gapped) if gapped else ""
                if not gapped or not aa_seq:
                    (stopped if gapped and not functional else omitted).append(label)
                    continue
                ungapped_nt = gapped.replace(".", "").replace("-", "")
                v_gapped.setdefault((chain, label, ungapped_nt), gapped)
                records.append((subgroup, chain, gene_type, label, functional, aa_seq, ungapped_nt))
                set_record_count += 1
                continue

            nt_seq = allele.get("coding_sequence", "")
            if not nt_seq:
                omitted.append(label)
                continue
            if gene_type == "D":
                records.append((subgroup, chain, gene_type, label, functional, None, nt_seq))
                set_record_count += 1
                continue

            if gene_type == "C":
                c_alleles.append((subgroup, chain, label, functional, nt_seq))
                set_record_count += 1
                continue

            frame = _j_frame(nt_seq, _infer_frame(gene_type, allele.get("j_codon_frame")))
            aa_seq = _translate(nt_seq, frame)
            j_leftovers.setdefault(chain, Counter())[_j_leftover(nt_seq, frame)] += 1
            if not aa_seq:
                omitted.append(label)
                continue
            records.append((subgroup, chain, gene_type, label, functional, aa_seq, nt_seq))
            set_record_count += 1

        if bad_labels:
            # Counted, not named: the label is what cannot be trusted.
            warnings.warn(
                f"{set_name} v{set_ver}: left out {bad_labels} allele(s) whose OGRDB "
                "label is not an allele name (a locus prefix such as IGHV, then "
                "letters, digits and * / . _ ( ) -)",
                GracerWarning,
                stacklevel=2,
            )
        if set_record_count == 0:
            warnings.warn(
                f"Skipping empty germline set: {set_name} v{set_ver}", GracerWarning, stacklevel=2
            )
            continue
        # A first build has no lockfile hash to catch a gene upstream lost.
        if omitted:
            warnings.warn(
                f"{set_name} v{set_ver}: left out {len(omitted)} allele(s) OGRDB lists "
                "with no usable sequence (a V needs an IMGT-gapped record that "
                "translates): " + _examples(omitted),
                GracerWarning,
                stacklevel=2,
            )
        if stopped:
            _report(
                f"  {set_name} v{set_ver}: left out {len(stopped)} non-functional V "
                f"allele(s) whose sequence opens with a stop codon: {_examples(stopped)}"
            )

        resolved_set_versions[set_name] = set_ver
        if set_origins is not None:
            set_origins[set_name] = (subgroup, locus[:3])
        seen_loci.add(locus)

    untranslated: list[str] = []
    for sub, chain, label, functional, nt_seq in c_alleles:
        leftovers = j_leftovers.get(chain)
        leftover = leftovers.most_common(1)[0][0] if leftovers else None
        aa_seq = _c_translation(nt_seq, leftover)
        if aa_seq:
            records.append((sub, chain, "C", label, functional, aa_seq, nt_seq))
        else:
            untranslated.append(label)
    if untranslated:
        warnings.warn(
            f"{species_label}: left out {len(untranslated)} C allele(s) with no "
            "stop-free translation: " + _examples(untranslated),
            GracerWarning,
            stacklevel=2,
        )

    # Labels that name different sequences in different sets get the strain.
    variants: dict[tuple[str, str, str], set[tuple[str | None, str]]] = {}
    for _sub, r_chain, r_type, r_label, _f, r_aa, r_nt in records:
        variants.setdefault((r_chain, r_type, r_label), set()).add((r_aa, r_nt))
    colliding = {k for k, v in variants.items() if len(v) > 1}

    # Pass 2: emit in set and allele order, each distinct allele once. Every
    # bucket key carries the gene type, so each output file holds its alleles
    # in the order OGRDB lists them.
    buckets: Buckets = {}
    emitted: set[tuple[str, str, str, str | None, str]] = set()
    for r_sub, r_chain, r_type, r_label, r_func, r_aa, r_nt in records:
        if (r_chain, r_type, r_label, r_aa, r_nt) in emitted:
            continue
        emitted.add((r_chain, r_type, r_label, r_aa, r_nt))
        name = r_label
        if (r_chain, r_type, r_label) in colliding:
            name = f"{r_label}_{_strain_tag(r_sub)}"
        key = (species_key, r_chain, r_type)
        header = _make_header(name, species_label, r_type, r_func)
        if r_aa is None:  # D: six-frame translations, one record per frame
            if nt_buckets is not None:
                nt_buckets.setdefault(key, []).append((header, r_nt))
            for allele_f, d_aa in _d_six_frame(name, r_nt):
                buckets.setdefault(key, []).append(
                    (_make_header(allele_f, species_label, r_type, r_func), d_aa)
                )
            continue
        buckets.setdefault(key, []).append((header, r_aa))
        if nt_buckets is not None and r_type in ("V", "J") and r_nt:
            nt = v_gapped.get((r_chain, r_label, r_nt), r_nt) if r_type == "V" else r_nt
            nt_buckets.setdefault(key, []).append((header, nt))

    if supplied:
        _report_supplied("OGRDB", skipped, supplied)

    expected_ig = {l for l in IG_LOCI if any(loci is None or l in loci for _, loci in entries)}
    missing_ig = expected_ig - seen_loci
    if missing_ig:
        strain_desc = f" (strains={', '.join(strains)})" if strains else ""
        # A warning, not a progress line, so a Python caller sees it too.
        _warn(
            f"{species_label!r}{strain_desc} is missing IG loci in OGRDB: "
            f"{', '.join(sorted(missing_ig))}"
        )

    return buckets, resolved_set_versions


def get_ogrdb_dataframe(
    species: list[Any] | None = None,
    version: str | int = "latest",
) -> "pd.DataFrame":
    """
    Fetch OGRDB germline sequences and return them as a pandas DataFrame.

    Parameters
    ----------
    species :
        List of species items accepted by :func:`fetch_species` — plain label
        strings or dicts with ``label`` and optional ``strains`` key (string or list).
        Defaults to all supported species.
    version :
        Version to use for all germline sets: an integer or ``"latest"``.
        Each set resolves independently when ``"latest"`` is used.

    Returns
    -------
    pandas.DataFrame with columns:
        gene_type, chain_type, species, gene_name, sequence, functional, partial
    """
    import pandas as pd

    species_items: list[Any] = species or []
    all_sp = list_ogrdb_species()

    available = {s["label"] for s in all_sp}
    if species_items:
        labels_raw = [_parse_species_item(item)[0] for item in species_items]
        labels_filtered: list[str] = [l for l in labels_raw if l is not None]
        validate_species(labels_filtered, available=available)
        items_to_fetch = species_items
    else:
        items_to_fetch = [s["label"] for s in all_sp]

    ids = {s["label"]: s["id"] for s in all_sp}
    rows = []
    for item in items_to_fetch:
        label, strain = _parse_species_item(item)
        if label is None:
            continue
        strains = [strain] if isinstance(strain, str) else strain or [None]
        buckets, _ = fetch_species(
            label,
            version=version,
            entries=[(s, None) for s in strains],
            species_id=ids.get(label),
        )
        for (species_key, chain, gene_type), records in buckets.items():
            for header, aa_seq in records:
                parts = header.split("|")
                gene_name = parts[1].strip() if len(parts) > 1 else ""
                functional = parts[3].strip() if len(parts) > 3 else None
                partial = bool(parts[13].strip()) if len(parts) > 13 else False
                rows.append(
                    {
                        "gene_type": gene_type,
                        "chain_type": chain,
                        "species": species_key,
                        "gene_name": gene_name,
                        "sequence": aa_seq,
                        "functional": functional,
                        "partial": partial,
                    }
                )

    return pd.DataFrame(rows)


def main(
    species: list[Any] | None = None,
    version: str | int = "latest",
    *,
    output_dir: str | Path,
    nt_output_dir: str | Path | None = None,
    supplied: Supplied | None = None,
) -> tuple[set[str], dict[tuple[str, str | None, tuple[str, ...] | None], dict[str, int]]]:
    """
    *species*       – list of species items; each item may be:
                      - a plain label string: ``"Homo sapiens"``
                      - a dict with ``label`` + optional ``strains`` (string):
                        ``{"label": "Mus musculus", "strains": "C57BL/6"}``
                      - a dict with ``label`` + ``strains`` list (fetched
                        together, merged under the one species):
                        ``{"label": "Mus musculus", "strains": ["C57BL/6", "BALB/c"]}``
                      - any dict may carry ``set_versions`` (``{set_name: int}``),
                        as a resolved lockfile does, to pin its sets exactly
    *version*       – version for all germline sets: integer or "latest".
    *output_dir*    – root directory for fasta/ output.
    *nt_output_dir* – if provided, also write NT FASTA files (V genes
                      IMGT-gapped, J and D ungapped) to fasta_nt/ relative
                      to this directory.
    *supplied*      – (species key, chain) a higher-priority source already
                      supplies; see :func:`fetch_species`.

    Returns ``(written_species, per_entry_set_versions)`` where
    ``per_entry_set_versions`` maps ``(label, strain_or_None, loci_or_None)``
    → ``{set_name: actual_int_version}``.
    """
    species_items = _expand_species_items(species or [])
    labels_raw = [_parse_species_item(item)[0] for item in species_items]
    labels_str: list[str] = [l for l in labels_raw if l is not None]

    all_sp = list_ogrdb_species()
    species_ids = {s["label"]: s["id"] for s in all_sp}
    if labels_str:
        validate_species(labels_str, available={s["label"] for s in all_sp})
    all_buckets: Buckets = {}
    all_nt_buckets: Buckets = {}
    per_entry_set_versions: dict[
        tuple[str, str | None, tuple[str, ...] | None], dict[str, int]
    ] = {}

    # No explicit list means "every species OGRDB advertises". Plain string
    # items carry neither a strain nor a loci restriction, so the two cases
    # differ only in where the labels come from.
    if not species_items:
        species_items = [s["label"] for s in all_sp if isinstance(s.get("label"), str)]

    # One fetch per species, with all its entries together: a set two
    # entries ask for (a bare entry and a loci-restricted one, or two
    # strains' strain-free sets) is then fetched and written once, and a
    # label two strains use for different genes is seen, and kept apart.
    groups: dict[str, list[_Entry]] = {}
    # A lockfile's pins, by the entry they were resolved for.
    pins: dict[tuple[str, _Entry], dict[str, int]] = {}
    for item in species_items:
        label, strain = _parse_species_item(item)
        if label is None:
            continue
        loci = item.get("loci") if isinstance(item, dict) else None
        entry = (strain, tuple(loci) if loci else None)
        # `in`, not truthiness: `set_versions: null` must fail, not fetch latest.
        if isinstance(item, dict) and "set_versions" in item:
            earlier = pins.get((label, entry))
            if earlier is not None and earlier != item["set_versions"]:
                _fail(
                    f"ogrdb lists {describe_entry(label, *entry)} twice, with different "
                    f"set_versions ({earlier} and {item['set_versions']}); keep one."
                )
            pins[(label, entry)] = item["set_versions"]
        if entry not in groups.setdefault(label, []):
            groups[label].append(entry)

    for label, requested in groups.items():
        # A bare entry asks for every strain, which covers the named ones
        # with the same loci.
        entries = [(s, loci) for s, loci in requested if s is None or (None, loci) not in requested]
        named = list(dict.fromkeys(s for s, _ in entries if s is not None))
        # Named strains a bare entry does not cover are fetched too, so name
        # them even beside one.
        _report(f"  Fetching OGRDB: {label}" + (f" (strains={', '.join(named)})" if named else ""))
        # From every requested entry, the ones a bare entry covers included:
        # the merged fetch takes their sets, so it must take their pins too.
        pinned: dict[str, int] = {}
        pinned_by: dict[str, _Entry] = {}
        for entry in requested:
            for name, ver in pins.get((label, entry), {}).items():
                if name in pinned and pinned[name] != ver:
                    raise ValueError(
                        f"OGRDB set {name!r} is pinned to version {pinned[name]} by "
                        f"{describe_entry(label, *pinned_by[name])} and to {ver} by "
                        f"{describe_entry(label, *entry)}; pin it once, or to one version."
                    )
                pinned[name] = ver
                pinned_by.setdefault(name, entry)
        # An entry with pins fetches only the sets they name, so a set its
        # build skipped stays out of the rebuild. Closed only when the
        # entries a bare one covers are all pinned too; any open one asks
        # for its sets as before.
        closed: dict[_Entry, frozenset[str]] = {}
        for entry in entries:
            covered = [
                r for r in requested if r == entry or (entry[0] is None and r[1] == entry[1])
            ]
            if all((label, r) in pins for r in covered):
                closed[entry] = frozenset().union(*(pins[(label, r)] for r in covered))
        set_origins: dict[str, tuple[str, str]] = {}
        buckets, set_vers = fetch_species(
            label,
            version=version,
            entries=entries,
            pinned_set_versions=pinned or None,
            closed=closed or None,
            nt_buckets=all_nt_buckets if nt_output_dir is not None else None,
            species_id=species_ids.get(label),
            set_origins=set_origins,
            supplied=supplied,
        )
        for k, v in buckets.items():
            all_buckets.setdefault(k, []).extend(v)
        # The lockfile keeps one entry per requested (label, strain, loci):
        # each pins the sets it asked for, the strain-free ones included.
        for strain, loci_key in entries:
            vers = {
                name: ver
                for name, ver in set_vers.items()
                if _asks_for((strain, loci_key), *set_origins[name])
            }
            if vers:
                per_entry_set_versions[(label, strain, loci_key)] = vers

    written_species = _write_buckets(all_buckets, output_dir, all_nt_buckets, nt_output_dir)
    return written_species, per_entry_set_versions
