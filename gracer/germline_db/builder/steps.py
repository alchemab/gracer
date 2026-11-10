"""Planning and fetching the germline sources a validated config names,
then building the HMMs from them (build steps 1-4)."""

import json
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, NamedTuple

from gracer.germline_db.builder._common import _fail, _hash_file, _report
from gracer.germline_db.builder.config import _partial_mode
from gracer.loci import IG_LOCI

# Attribution reminders, emitted once per build for each upstream source that
# contributed records. OGRDB and IMGT (GENE-DB + V-QUEST; CC BY 4.0 since
# 1 July 2026) both require attribution, not commercial-use restrictions.
_OGRDB_ATTRIBUTION = (
    "[yellow]Please cite OGRDB in derivative works: https://ogrdb.airr-community.org[/yellow]"
)
_IMGT_ATTRIBUTION = (
    "[yellow]Please cite IMGT® in derivative works: "
    "https://www.imgt.org/about/CitingIMGT.php[/yellow]"
)


@contextmanager
def _fetch_errors(reachable_as: str, failed_as: str) -> Iterator[None]:
    """Translate a fetcher's exceptions into DatabaseError naming the source.

    ``reachable_as`` names the service in the network-unreachable message,
    ``failed_as`` in the generic one — V-QUEST spells those differently.
    Only source failures are translated: HTTP errors, and the RuntimeError
    a fetcher raises for a release it cannot use or a download that will not
    decompress. Anything else (a bug, a full disk while writing the fetched
    FASTAs) propagates unchanged rather than being reported as a failed
    download.
    """
    import requests

    try:
        yield
    except (requests.ConnectionError, requests.Timeout) as exc:
        _fail(
            f"Could not reach {reachable_as} ({exc.__class__.__name__}). "
            "Check your network connection and try again."
        )
    except json.JSONDecodeError:
        # requests' JSONDecodeError subclasses this one. Caught before
        # ValueError, which it also is, and whose bare message ("Expecting
        # value: line 1 column 1") names neither the source nor the cause.
        _fail(
            f"{failed_as} download failed: the server's reply was not the JSON "
            "listing expected. A proxy, firewall or captive portal answering in "
            "the source's place is the usual cause; check that the machine can "
            "reach github.com, then try again."
        )
    except ValueError as exc:
        _fail(str(exc))
    except (requests.RequestException, RuntimeError) as exc:
        _fail(f"{failed_as} download failed: {exc}")


class _CustomFasta(NamedTuple):
    path: Path  # absolute
    sequence_type: str | None  # "nt" / "aa"; None = detect per record
    sha256: str  # of the file as read for this build
    recorded_sha256: str | None  # what the config or lockfile pinned, if anything


class _SourcePlan(NamedTuple):
    """What a validated config asks the fetch step for."""

    genedb_entries: list[dict[str, Any]]  # each with a resolved version
    ogrdb_species: list[Any]
    ogrdb_version: Any
    vquest_species: list[Any]
    custom_fasta: list[_CustomFasta]
    exclude_pseudogenes: bool
    exclude_partial: str  # one of _imgt.PARTIAL_MODES


def _plan_custom_fasta(
    cfg: dict[str, Any],
    base_dir: Path,
    cli_custom_fasta: list[str],
    allow_mismatch: bool = False,
) -> list[_CustomFasta]:
    """Config entries (a path, or a mapping with 'path' and optional
    'sequence_type' and 'sha256') then --custom-fasta paths, which always
    auto-detect. Config paths resolve against *base_dir*, CLI ones against the
    working directory. Fails on a missing file, or on one whose content no
    longer matches the sha256 a lockfile recorded for it — caught here, before
    any download, rather than as an unexplained database hash mismatch.
    *allow_mismatch* turns that second failure into a warning, as it does the
    database hash check the changed file would then fail."""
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
            changed = (
                f"custom FASTA {path} has changed since the lockfile was written.\n"
                f"  expected {expected_sha}\n"
                f"  got      {sha}"
            )
            if not allow_mismatch:
                _fail(
                    f"{changed}\nTo build from the file as it is now, rerun with "
                    "--allow-mismatch (CLI) or allow_mismatch=True (Python); the "
                    "lockfile that build writes records the file's new hash."
                )
            _report(
                f"[yellow]Warning:[/yellow] {changed}\nBuilding from it anyway (allow_mismatch)."
            )
        planned.append(_CustomFasta(path, sequence_type, sha, expected_sha))
    return planned


def _plan_sources(
    cfg: dict[str, Any],
    base_dir: Path,
    cli_custom_fasta: list[str],
    allow_mismatch: bool = False,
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

    # v_quest entries take the global version the same way, so a pinned
    # v_quest.version (as every vnar preset build sets) is not silently "latest".
    vquest_species: list[dict[str, Any]] = []
    if v_quest_cfg.get("enabled", False):
        vquest_global = v_quest_cfg.get("version", "latest")
        for item in v_quest_cfg.get("species") or []:
            item = {"label": item} if isinstance(item, str) else dict(item)
            item["version"] = str(item.get("version") or vquest_global)
            vquest_species.append(item)

    custom_fasta = _plan_custom_fasta(cfg, base_dir, cli_custom_fasta, allow_mismatch)

    plan = _SourcePlan(
        genedb_entries=genedb_entries,
        ogrdb_species=(ogrdb_cfg.get("species") or []) if ogrdb_cfg.get("enabled", False) else [],
        ogrdb_version=ogrdb_cfg.get("version", "latest"),
        vquest_species=vquest_species,
        custom_fasta=custom_fasta,
        exclude_pseudogenes=filters_cfg.get("exclude_pseudogenes", True),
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
    ogrdb_set_versions: dict[tuple[str, str | None, tuple[str, ...] | None], dict[str, int]]
    vquest_entries: list[dict[str, Any]]


def _fetch_sources(plan: _SourcePlan, tmpdir: Path) -> _Fetched:
    """Step 1: write every source's germline FASTAs under *tmpdir*, higher
    priority sources first so they win on species overlap."""
    # Imported here rather than at module scope: they pull in Biopython, which
    # `db info` and `export_lockfile` never need.
    from gracer.germline_db.sources import genedb as fetch_genedb
    from gracer.germline_db.sources import ogrdb as fetch_ogrdb
    from gracer.germline_db.sources import vquest as fetch_vquest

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
    ogrdb_set_versions: dict[tuple[str, str | None, tuple[str, ...] | None], dict[str, int]] = {}
    remaining_ogrdb: list[Any] = [
        entry
        for entry in plan.ogrdb_species
        if fetch_genedb.normalise_species(
            entry.get("label", "") if isinstance(entry, dict) else entry
        )
        not in genedb_wrote_ig
    ]
    if remaining_ogrdb:
        _report("[bold cyan]\\[1b/5][/bold cyan] Downloading from OGRDB...")
        # Pinned set versions from a resolved config, keyed as ogrdb.main
        # groups its fetches: entries for one label and strain that differ
        # in loci pin different sets.
        pre_resolved: dict[tuple[str, str | None, tuple[str, ...] | None], dict[str, int]] = {}
        for item in fetch_ogrdb._expand_species_items(remaining_ogrdb):
            if isinstance(item, dict) and "set_versions" in item:
                label = item.get("label", "")
                loci = item.get("loci")
                if label:
                    key = (label, item.get("strains"), tuple(loci) if loci else None)
                    if key in pre_resolved and pre_resolved[key] != item["set_versions"]:
                        _fail(
                            f"ogrdb lists {fetch_ogrdb.describe_entry(*key)} twice, with "
                            f"different set_versions ({pre_resolved[key]} and "
                            f"{item['set_versions']}); keep one."
                        )
                    pre_resolved[key] = item["set_versions"]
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
    resolved_vquest_entries: list[dict[str, Any]] = []
    if plan.vquest_species:
        _report("[bold cyan]\\[1c/5][/bold cyan] Downloading from IMGT/V-QUEST reference...")
        genedb_written = {
            fetch_genedb.normalise_species(e["label"]) or "" for e in resolved_genedb_entries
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
        from gracer.exceptions import CustomFastaError
        from gracer.germline_db.sources.custom_fasta import process_custom_fasta

        _report("[bold cyan]\\[1d/5][/bold cyan] Processing custom FASTA files...")
        for custom in plan.custom_fasta:
            is_nt = None if custom.sequence_type is None else custom.sequence_type == "nt"
            try:
                process_custom_fasta(
                    file_path=custom.path,
                    output_dir=tmpdir,
                    is_nt=is_nt,
                    exclude_pseudogenes=plan.exclude_pseudogenes,
                    exclude_partial=plan.exclude_partial,
                )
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
    import pyhmmer

    from gracer.germline_db.alignments import formatting as format_alignments

    _report("[bold cyan]\\[2/5][/bold cyan] Formatting alignments...")
    alignments = format_alignments.main(
        work_dir=tmpdir,
        exclude_pseudogenes=plan.exclude_pseudogenes,
        exclude_partial=plan.exclude_partial,
    )

    _report("[bold cyan]\\[3/5][/bold cyan] Building HMM database...")
    # A config can be structurally valid yet yield no alignable V genes —
    # e.g. a custom FASTA holding only J-REGIONs, or a species/loci
    # combination with nothing left after the pseudogene/partial filters.
    if not alignments:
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
    alphabet = pyhmmer.easel.Alphabet.amino()
    background = pyhmmer.plan7.Background(alphabet)
    builder = pyhmmer.plan7.Builder(alphabet, architecture="hand")
    hmm_file_path = tmpdir / "hmms" / "germline.hmm"
    hmms = []
    for name, sequences in alignments.items():
        msa = pyhmmer.easel.TextMSA(
            name=name.encode(),
            sequences=[
                pyhmmer.easel.TextSequence(name=key.encode(), sequence=seq.replace(".", "-"))
                for key, seq in sequences.items()
            ],
        )
        # Every column is a match state: the IMGT positions (128, or 127 for K/L/B).
        msa.reference = "x" * len(next(iter(sequences.values())))
        hmm, _, _ = builder.build_msa(msa.digitize(alphabet), background)
        # Strip build-time metadata so the resulting HMM database is
        # byte-deterministic given identical inputs, so a rebuild from a
        # lockfile reproduces its hashes.
        hmm.creation_time = None
        hmm.command_line = None
        hmms.append(hmm)

    with open(hmm_file_path, "wb") as fh:
        for hmm in hmms:
            hmm.write(fh)

    _report("[bold cyan]\\[4/5][/bold cyan] Pressing HMM database...")
    pyhmmer.hmmer.hmmpress(hmms, str(hmm_file_path))
