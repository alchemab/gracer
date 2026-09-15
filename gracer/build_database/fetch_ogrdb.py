"""
Download germline sequences from OGRDB (ogrdb.airr-community.org) and write
per-species per-chain FASTA files compatible with format_alignments.py.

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

import re
import warnings
from pathlib import Path
from typing import Any

import requests

from . import label_to_key
from .translate import _d_six_frame, _translate, _translate_gapped_nt

OGRDB_BASE = "https://ogrdb.airr-community.org/api_v2/germline"

# ── OGRDB locus → chain_type ─────────────────────────────────────────────────
_LOCUS_CHAIN = {
    "IGH": "H",
    "IGK": "K",
    "IGL": "L",
    "TRA": "A",
    "TRB": "B",
    "TRG": "G",
    "TRD": "D",
}

# Known-good OGRDB species used as an offline fallback when the /species
# endpoint is unreachable. The live endpoint is source of truth — this is only
# consulted if the network call fails. Update if a species is added to OGRDB
# and offline validation should recognise it.
_FALLBACK_OGRDB_SPECIES = frozenset({
    "Homo sapiens",
    "Mus musculus",
    "Macaca mulatta",
    "Oncorhynchus mykiss",
})


def _supported_ogrdb_labels() -> frozenset[str]:
    """Return the current set of OGRDB species labels.

    Fetches from the live /species endpoint and falls back to
    :data:`_FALLBACK_OGRDB_SPECIES` if the network call fails.
    Not cached: callers that need to avoid repeated calls should cache locally.
    """
    try:
        return frozenset(s["label"] for s in list_ogrdb_species())
    except Exception:
        return _FALLBACK_OGRDB_SPECIES

_GENE_TYPES = ("V", "J", "D", "C")

# (species_key, chain, gene_type) → [(header, aa_seq), ...]
Buckets = dict[tuple[str, str, str], list[tuple[str, str]]]


# ── Species config helpers ───────────────────────────────────────────────────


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

_session = requests.Session()
_session.headers["User-Agent"] = "gracer-build"


def _request(url: str) -> dict[str, Any]:
    r = _session.get(url, timeout=10)
    r.raise_for_status()
    result: dict[str, Any] = r.json()
    return result


def list_ogrdb_species() -> list[dict[str, Any]]:
    """Return list of {id, label} dicts for species available in OGRDB."""
    result = _request(f"{OGRDB_BASE}/species")
    species_list: list[dict[str, Any]] = result["species"]
    return species_list


def list_germline_sets(species_id: str) -> list[dict[str, Any]]:
    """Return germline set metadata for a species_id.

    Each entry includes ``species_subgroup`` (strain name or empty/None) and
    ``species_subgroup_type`` (e.g. 'none' or 'strain').
    """
    result = _request(f"{OGRDB_BASE}/sets/{species_id}")
    sets_list: list[dict[str, Any]] = result["germline_species"]
    return sets_list


def get_germline_set_versions(set_id: str) -> list[Any]:
    """Return list of available version numbers (floats) for set_id."""
    result = _request(f"{OGRDB_BASE}/set/{set_id}/versions")
    versions: list[Any] = result["versions"]
    return versions


def get_germline_set(set_id: str, version: str = "latest") -> dict[str, Any]:
    """Return raw OGRDB GermlineSet JSON for set_id at version."""
    return _request(f"{OGRDB_BASE}/set/{set_id}/{version}/airr")


# ── Translation ──────────────────────────────────────────────────────────────


def _infer_frame(seq_type: str, j_codon_frame: str | None = None) -> int:
    # Only J carries a frame offset; V/D/C are already in frame.
    if seq_type == "J":
        return int(j_codon_frame) - 1 if j_codon_frame is not None else 0
    return 0


# ── Gapped V-gene FASTA ───────────────────────────────────────────────────────


def _fetch_gapped_fasta(gset_id: str, version: str) -> dict[str, str]:
    """Return {allele_label: gapped_nt_seq} from the OGRDB gapped-FASTA endpoint."""
    url = f"{OGRDB_BASE}/set/{gset_id}/{version}/gapped"
    r = _session.get(url, timeout=10)
    r.raise_for_status()
    seqs: dict[str, str] = {}
    label: str | None = None
    for line in r.text.splitlines():
        line = line.strip()
        if line.startswith(">"):
            label = line[1:].split("|")[0].split()[0]
            seqs[label] = ""
        elif label is not None:
            seqs[label] += line
    return seqs


def _lookup_gapped(gapped_nt: dict[str, str], label: str) -> str | None:
    """Find *label* in *gapped_nt* using progressively looser matching.

    OGRDB gapped FASTA keys use full IMGT notation (e.g. ``IGLV0-DXAF*00``)
    while the JSON allele label may omit the family number and/or allele
    designation (e.g. ``IGLV-DXAF``).  Try:
      1. exact match
      2. strip allele (``*XX``) from both sides
      3. additionally strip family number from the FASTA key
    """
    if label in gapped_nt:
        return gapped_nt[label]
    label_base = label.split("*")[0]
    for key, seq in gapped_nt.items():
        key_base = key.split("*")[0]
        if key_base == label_base:
            return seq
        key_no_family = re.sub(r"^([A-Z]+)\d+(-)", r"\1\2", key_base)
        if key_no_family == label_base:
            return seq
    return None


# ── FASTA writing ────────────────────────────────────────────────────────────


def _make_header(
    allele: str, species_label: str, seq_type: str, functional: bool
) -> str:
    func_str = "F" if functional else "ORF"
    region = f"{seq_type}-REGION" if seq_type in ("V", "J", "D") else seq_type
    return f"OGRDB|{allele}|{species_label}|{func_str}|{region}||||||||||| | |"


# ── Validation ───────────────────────────────────────────────────────────────


def validate_species(labels: list[str], available: set[str] | None = None) -> None:
    """Raise ValueError for any species label not present in OGRDB.

    *available* — if given, validates against this set instead of hitting the
    OGRDB /species endpoint. Callers that already have the species list can
    pass it to avoid a redundant network round-trip.
    """
    known = frozenset(available) if available is not None else _supported_ogrdb_labels()
    unknown = [s for s in labels if s not in known]
    if unknown:
        raise ValueError(
            f"Unknown species in ogrdb config: {unknown}.\n"
            f"Available in OGRDB: {sorted(known)}"
        )


# ── Core download logic ──────────────────────────────────────────────────────


def fetch_species(
    species_label: str,
    version: str | int = "latest",
    strain: str | None = None,
    pinned_set_versions: dict[str, int] | None = None,
    nt_buckets: "Buckets | None" = None,
    allowed_loci: set[str] | None = None,
) -> tuple[Buckets, dict[str, int]]:
    """
    Fetch all germline sets for *species_label*, optionally filtered by *strain*.

    *version*           – version to use for all germline sets: an integer or
                          "latest".  OGRDB sets (e.g. IGH_VDJ, IGHC) each have
                          their own independent version history.
    *pinned_set_versions* – germline_set_name → pinned version, taking priority
                            over *version*.  Intended for reproducing a previous
                            build from a resolved config.

    Returns (buckets, resolved_set_versions) where resolved_set_versions maps
    germline_set_name → integer version actually used.
    """
    species_key = label_to_key(species_label)

    all_sp = list_ogrdb_species()
    sp_id = next((s["id"] for s in all_sp if s["label"] == species_label), None)
    if sp_id is None:
        warnings.warn(f"Species {species_label!r} not found in OGRDB.", stacklevel=2)
        return {}, {}

    all_sets = list_germline_sets(sp_id)

    # Strain enforcement: if any set has a non-empty subgroup, a strain is required.
    available_strains = sorted(
        {(m.get("species_subgroup") or "").strip() for m in all_sets} - {""}
    )
    if available_strains:
        if strain is None:
            warnings.warn(
                f"{species_label!r} has strain-specific germline sets in OGRDB. "
                f"Add 'strain:' to the config. "
                f"Available strains: {', '.join(available_strains)}",
                stacklevel=2,
            )
            return {}, {}
        if strain not in available_strains:
            raise ValueError(
                f"Strain {strain!r} not found for {species_label!r} in OGRDB.\n"
                f"Available strains: {', '.join(available_strains)}"
            )

    buckets: Buckets = {}
    resolved_set_versions: dict[str, int] = {}
    seen_loci: set[str] = set()

    for gset_meta in all_sets:
        locus = gset_meta.get("locus", "")
        chain = _LOCUS_CHAIN.get(locus[:3])
        if chain is None:
            continue

        if allowed_loci is not None and locus[:3] not in allowed_loci:
            continue

        # Apply strain filter against species_subgroup
        if strain is not None:
            subgroup = gset_meta.get("species_subgroup") or ""
            if subgroup != strain:
                continue

        gset_id = gset_meta["germline_set_id"]
        set_name = gset_meta.get("germline_set_name", gset_id)

        if pinned_set_versions and set_name in pinned_set_versions:
            set_ver = pinned_set_versions[set_name]
        elif str(version).lower() == "latest":
            available = get_germline_set_versions(gset_id)
            if not available:
                warnings.warn(
                    f"No versions found for {set_name}; skipping", stacklevel=2
                )
                continue
            set_ver = max(int(v) for v in available)
        else:
            set_ver = int(version)
            available = get_germline_set_versions(gset_id)
            available_int = {int(v) for v in available}
            if set_ver not in available_int:
                warnings.warn(
                    f"Version {set_ver} not available for {set_name} "
                    f"(available: {sorted(available_int)}); skipping",
                    stacklevel=2,
                )
                continue

        ver = str(set_ver)
        set_record_count = 0

        # Fetch the set JSON once; reuse for all gene types.
        try:
            data = get_germline_set(gset_id, ver)
        except Exception as e:
            warnings.warn(f"Could not fetch {gset_id} v{ver}: {e}", stacklevel=2)
            continue

        gs = data.get("GermlineSet", [{}])[0]
        allele_descs = gs.get("allele_descriptions", [])

        # Fetch gapped FASTA for V genes; sets without it will have no V genes recorded.
        gapped_nt: dict[str, str] = {}
        if any(a.get("sequence_type") == "V" for a in allele_descs):
            try:
                gapped_nt = _fetch_gapped_fasta(gset_id, ver)
            except Exception:
                warnings.warn(
                    f"No gapped FASTA for {set_name} v{set_ver}; V genes skipped",
                    stacklevel=2,
                )

        for gene_type in _GENE_TYPES:
            for allele in allele_descs:
                if allele.get("sequence_type") != gene_type:
                    continue
                label = allele["label"]
                functional = allele.get("functional", False)

                if gene_type == "V":
                    gapped = _lookup_gapped(gapped_nt, label)
                    if not gapped:
                        continue
                    aa_seq = _translate_gapped_nt(gapped)
                    if not aa_seq:
                        continue
                    header = _make_header(label, species_label, gene_type, functional)
                    buckets.setdefault((species_key, chain, gene_type), []).append(
                        (header, aa_seq)
                    )
                    if nt_buckets is not None:
                        ungapped_nt = gapped.replace(".", "").replace("-", "")
                        if ungapped_nt:
                            nt_buckets.setdefault(
                                (species_key, chain, gene_type), []
                            ).append((header, ungapped_nt))
                    set_record_count += 1
                elif gene_type == "D":
                    nt_seq = allele.get("coding_sequence", "")
                    if not nt_seq:
                        continue
                    if nt_buckets is not None:
                        d_header = _make_header(
                            label, species_label, gene_type, functional
                        )
                        nt_buckets.setdefault(
                            (species_key, chain, gene_type), []
                        ).append((d_header, nt_seq))
                    for allele_f, aa_seq in _d_six_frame(label, nt_seq):
                        header = _make_header(
                            allele_f, species_label, gene_type, functional
                        )
                        buckets.setdefault(
                            (species_key, chain, gene_type), []
                        ).append((header, aa_seq))
                        set_record_count += 1
                else:
                    nt_seq = allele.get("coding_sequence", "")
                    frame = _infer_frame(gene_type, allele.get("j_codon_frame"))
                    if not nt_seq:
                        continue
                    aa_seq = _translate(nt_seq, frame)
                    if not aa_seq:
                        continue
                    header = _make_header(label, species_label, gene_type, functional)
                    buckets.setdefault((species_key, chain, gene_type), []).append(
                        (header, aa_seq)
                    )
                    if nt_buckets is not None and gene_type == "J":
                        nt_buckets.setdefault(
                            (species_key, chain, gene_type), []
                        ).append((header, nt_seq))
                    set_record_count += 1

        if set_record_count == 0:
            warnings.warn(
                f"Skipping empty germline set: {set_name} v{set_ver}", stacklevel=2
            )
            continue

        resolved_set_versions[set_name] = set_ver
        seen_loci.add(locus)

    expected_ig = (
        allowed_loci if allowed_loci is not None else {"IGH", "IGK", "IGL"}
    ) & {"IGH", "IGK", "IGL"}
    missing_ig = expected_ig - seen_loci
    if missing_ig:
        strain_desc = f" (strain={strain})" if strain else ""
        print(
            f"  Warning: {species_label!r}{strain_desc} is missing IG loci in OGRDB: "
            f"{', '.join(sorted(missing_ig))}"
        )

    return buckets, resolved_set_versions


def _write_bucket_dir(
    buckets: Buckets,
    output_dir: str | Path | None,
    subdir: str,
) -> set[str]:
    """Append per-species per-chain FASTA records into ``<output_dir>/<subdir>/``.

    Returns the set of species keys that had at least one record written.
    """
    base = Path(output_dir) if output_dir else Path(__file__).parent
    outpath = base / subdir
    outpath.mkdir(parents=True, exist_ok=True)
    written: set[str] = set()
    for (species_key, chain, gene_type), records in buckets.items():
        fname = outpath / f"{species_key}_{chain}{gene_type}.fasta"
        with open(fname, "a") as f:
            for header, seq in records:
                print(f">{header}", file=f)
                print(seq, file=f)
        written.add(species_key)
    return written


def write_fastas(buckets: Buckets, output_dir: str | Path | None = None) -> set[str]:
    """Write per-species per-chain FASTA files from *buckets* to ``fasta/``.

    Returns the set of species keys that had at least one record written.
    """
    return _write_bucket_dir(buckets, output_dir, "fasta")


def write_fastas_nt(buckets: Buckets, output_dir: str | Path | None = None) -> None:
    """Write per-species per-chain NT FASTA files from *buckets* to ``fasta_nt/``."""
    _write_bucket_dir(buckets, output_dir, "fasta_nt")


def get_ogrdb_dataframe(
    species: list[Any] | None = None,
    version: str | int = "latest",
) -> object:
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

    rows = []
    for item in items_to_fetch:
        label, strain = _parse_species_item(item)
        if label is None:
            continue
        buckets, _ = fetch_species(label, version=version, strain=strain)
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
    output_dir: str | Path | None = None,
    nt_output_dir: str | Path | None = None,
    pre_resolved: dict[tuple[str, str | None], dict[str, int]] | None = None,
) -> tuple[set[str], dict[tuple[str, str | None], dict[str, int]]]:
    """
    *species*       – list of species items; each item may be:
                      - a plain label string: ``"Homo sapiens"``
                      - a dict with ``label`` + optional ``strains`` (string):
                        ``{"label": "Mus musculus", "strains": "C57BL/6"}``
                      - a dict with ``label`` + ``strains`` list (expanded into
                        one fetch per strain):
                        ``{"label": "Mus musculus", "strains": ["C57BL/6", "BALB/c"]}``
    *version*       – version for all germline sets: integer or "latest".
    *output_dir*    – root directory for fasta/ output.
    *nt_output_dir* – if provided, also write ungapped NT FASTA files to
                      fasta_nt/ relative to this directory.
    *pre_resolved*  – ``{(label, strain_or_None): {set_name: int}}`` from a
                      resolved config for exact reproducibility.

    Returns ``(written_species, per_entry_set_versions)`` where
    ``per_entry_set_versions`` maps ``(label, strain_or_None)`` →
    ``{set_name: actual_int_version}``.
    """
    species_items = _expand_species_items(species or [])
    labels_raw = [_parse_species_item(item)[0] for item in species_items]
    labels_str: list[str] = [l for l in labels_raw if l is not None]

    all_sp = list_ogrdb_species()
    if labels_str:
        validate_species(labels_str, available={s["label"] for s in all_sp})
    all_buckets: Buckets = {}
    all_nt_buckets: Buckets = {}
    per_entry_set_versions: dict[tuple[str, str | None], dict[str, int]] = {}

    if species_items:
        for item in species_items:
            label, strain = _parse_species_item(item)
            if label is None:
                continue
            strain_desc = f" (strain={strain})" if strain else ""
            print(f"  Fetching OGRDB: {label}{strain_desc}")
            pinned = (pre_resolved or {}).get((label, strain))
            loci = item.get("loci") if isinstance(item, dict) else None
            buckets, set_vers = fetch_species(
                label,
                version=version,
                strain=strain,
                pinned_set_versions=pinned,
                nt_buckets=all_nt_buckets if nt_output_dir is not None else None,
                allowed_loci=set(loci) if loci else None,
            )
            for k, v in buckets.items():
                all_buckets.setdefault(k, []).extend(v)
            if set_vers:
                per_entry_set_versions[(label, strain)] = set_vers
    else:
        for sp in all_sp:
            label_val = sp.get("label")
            if not isinstance(label_val, str):
                continue
            print(f"  Fetching OGRDB: {label_val}")
            pinned = (pre_resolved or {}).get((label_val, None))
            buckets, set_vers = fetch_species(
                label_val,
                version=version,
                pinned_set_versions=pinned,
                nt_buckets=all_nt_buckets if nt_output_dir is not None else None,
            )
            for k, v in buckets.items():
                all_buckets.setdefault(k, []).extend(v)
            if set_vers:
                per_entry_set_versions[(label_val, None)] = set_vers

    written_species = write_fastas(all_buckets, output_dir=output_dir)
    if nt_output_dir is not None and all_nt_buckets:
        write_fastas_nt(all_nt_buckets, output_dir=nt_output_dir)
    return written_species, per_entry_set_versions
