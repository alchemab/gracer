"""Planning and fetching the germline sources a validated config names,
then building the HMMs from them (build steps 1-4)."""

import json
import math
import re
import struct
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, NamedTuple

from gracer.germline_db.builder._common import _fail, _hash_file, _report, _warn
from gracer.germline_db.builder.config import _partial_mode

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
        # OGRDB's listings come from its own server; GENE-DB's and V-QUEST's
        # from GitHub, which this used to name for all three.
        host = "ogrdb.airr-community.org" if failed_as == "OGRDB" else "github.com"
        _fail(
            f"{failed_as} download failed: the server's reply was not the JSON "
            "listing expected. A proxy, firewall or captive portal answering in "
            "the source's place is the usual cause; check that the machine can "
            f"reach {host}, then try again."
        )
    except ValueError as exc:
        _fail(str(exc))
    except requests.HTTPError as exc:
        _fail(f"{failed_as} download failed: {exc}{_github_hint(exc)}")
    except (requests.RequestException, RuntimeError) as exc:
        _fail(f"{failed_as} download failed: {exc}")


def _github_hint(exc: Any) -> str:
    """What to do about a GitHub API refusal: a bare 401 or 403 said nothing
    of the hourly limit or of GITHUB_TOKEN, the usual cause and the fix."""
    import os

    response = getattr(exc, "response", None)
    url = getattr(response, "url", "") or ""
    status = getattr(response, "status_code", None)
    if "api.github.com" not in url or status not in (401, 403, 429):
        return ""
    if status == 401:
        return "\nGitHub rejected GITHUB_TOKEN; check that it is valid, or unset it."
    token = (
        "GITHUB_TOKEN is set; it may lack access"
        if os.environ.get("GITHUB_TOKEN")
        else ("set GITHUB_TOKEN to a GitHub token (any, no scopes needed) for 5,000 an hour")
    )
    return (
        "\nGitHub's API allows 60 requests an hour without a token, shared by "
        f"everyone behind one IP address (a CI runner, a cluster); {token}. A pinned "
        "build that has run once is cached and makes no API call."
    )


class _CustomFasta(NamedTuple):
    path: Path  # absolute
    sequence_type: str | None  # "nt" / "aa"; None = detect per record
    sha256: str  # of the file as read for this build
    recorded_sha256: str | None  # what the config or lockfile pinned, if anything


class _SourcePlan(NamedTuple):
    """What a validated config asks the fetch step for."""

    genedb_entries: list[dict[str, Any]]  # each with a resolved version
    ogrdb_species: list[str | dict[str, Any]]  # a label, or an entry mapping
    ogrdb_version: str | int  # "latest" or a set number
    vquest_species: list[dict[str, Any]]  # each with a resolved version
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
        try:
            sha = _hash_file(path)
        except OSError as exc:
            _fail(f"cannot read custom_fasta {path}: {exc.strerror or exc}.")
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
            _warn(f"{changed}\nBuilding from it anyway (allow_mismatch).")
        planned.append(_CustomFasta(path, sequence_type, sha, expected_sha))
    return planned


def _pinned_entries(src_cfg: dict[str, Any]) -> list[dict[str, Any]]:
    """A gene_db or v_quest block's species entries, each with its own version
    or else the block's ('latest' when unset), so a pinned block version (as
    every preset sets) is not silently 'latest'; [] when the source is off.
    A ``loci`` list is kept, so TCR-only entries stay apart from IG ones; an
    empty one means every locus and is dropped."""
    if src_cfg.get("enabled") is False:
        return []
    default = src_cfg.get("version", "latest")
    entries = []
    for item in src_cfg.get("species") or []:
        entry = {"label": item} if isinstance(item, str) else dict(item)
        entry["version"] = str(entry.get("version") or default)
        if not entry.get("loci"):
            entry.pop("loci", None)
        entries.append(entry)
    return entries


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

    genedb_entries = _pinned_entries(gene_db_cfg)
    vquest_species = _pinned_entries(v_quest_cfg)

    custom_fasta = _plan_custom_fasta(cfg, base_dir, cli_custom_fasta, allow_mismatch)

    plan = _SourcePlan(
        genedb_entries=genedb_entries,
        ogrdb_species=[]
        if ogrdb_cfg.get("enabled") is False
        else list(ogrdb_cfg.get("species") or []),
        ogrdb_version=ogrdb_cfg.get("version", "latest"),
        vquest_species=vquest_species,
        custom_fasta=custom_fasta,
        exclude_pseudogenes=filters_cfg.get("exclude_pseudogenes", True),
        exclude_partial=_partial_mode(filters_cfg.get("exclude_partial", "5prime")),
    )
    if not (plan.genedb_entries or plan.ogrdb_species or plan.vquest_species or plan.custom_fasta):
        # Reached when every species request resolved to nothing (each is
        # warned about above) or a config's sections are all empty. It named
        # config keys, which a --species user never wrote.
        _fail(
            "nothing to build: the request names no species or locus that a source "
            "supplies (see any warnings above), and no custom FASTA."
        )
    return plan


class _Fetched(NamedTuple):
    """What each source actually contributed, pinned for the lockfile."""

    genedb_entries: list[dict[str, Any]]
    ogrdb_set_versions: dict[tuple[str, str | None, tuple[str, ...] | None], dict[str, int]]
    vquest_entries: list[dict[str, Any]]
    # (species key, chain) → the sources its germlines came from, for the
    # build summary: one remote source, plus "custom FASTA" when a file added to it.
    chain_sources: dict[tuple[str, str], list[str]] = {}


def _file_sizes(tmpdir: Path) -> dict[tuple[str, str], int]:
    """Bytes written so far per (species key, chain), amino-acid files only."""
    sizes: dict[tuple[str, str], int] = {}
    for path in (tmpdir / "fasta").glob("*.fasta"):
        species_key, _, suffix = path.stem.rpartition("_")
        if species_key and len(suffix) == 2:
            pair = (species_key, suffix[0])
            sizes[pair] = sizes.get(pair, 0) + path.stat().st_size
    return sizes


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
    # The filters apply to presets too, which said so nowhere.
    _report(
        f"Filters: exclude_pseudogenes {plan.exclude_pseudogenes}, "
        f"exclude_partial {plan.exclude_partial} (set under filters: in a build config)"
    )

    # Each species' chain comes from the highest-priority source that has
    # both V and J genes for it, GENE-DB → OGRDB → V-QUEST: a lower source
    # skips a (species, chain) a higher one wrote, and still fills the
    # chains it lacks (V-QUEST sheep IGH beside GENE-DB sheep IGK/IGL).
    # *supplied* is read back from the files written so far, so it holds
    # what the sources delivered, not what the config asked them for.
    supplied: dict[tuple[str, str], str] = {}
    # Who first wrote each chain's V genes, for the summary of a chain no
    # source supplied (V but no J), which showed its source as "unknown".
    wrote_v: dict[tuple[str, str], str] = {}

    def claim(source: str) -> None:
        for pair in fetch_genedb.buildable_chains(tmpdir):
            supplied.setdefault(pair, source)
        for species_key, chain, gene in fetch_genedb.written_genes(tmpdir):
            if gene == "V":
                wrote_v.setdefault((species_key, chain), source)

    # OGRDB's labels are checked before any download: an unknown one used to
    # fail only once the GENE-DB release (tens of MB) had been fetched.
    if plan.ogrdb_species:
        with _fetch_errors("OGRDB", "OGRDB"):
            labels = [fetch_ogrdb._parse_species_item(item)[0] for item in plan.ogrdb_species]
            fetch_ogrdb.validate_species(
                [label for label in labels if label],
                available={s["label"] for s in fetch_ogrdb.list_ogrdb_species()},
            )

    # ── Step 1a: GENE-DB (highest priority) ─────────────────────────────────
    resolved_genedb_entries: list[dict[str, Any]] = []
    if plan.genedb_entries:
        _report("[bold cyan]\\[1a/5][/bold cyan] Downloading from IMGT/GENE-DB...")
        with _fetch_errors("IMGT/GENE-DB", "IMGT/GENE-DB"):
            resolved_genedb_entries = fetch_genedb.main(
                species=plan.genedb_entries,
                output_dir=tmpdir,
                nt_output_dir=tmpdir,
            )
        claim("GENE-DB")

    # ── Step 1b: OGRDB ──────────────────────────────────────────────────────
    ogrdb_written: set[str] = set()
    ogrdb_set_versions: dict[tuple[str, str | None, tuple[str, ...] | None], dict[str, int]] = {}
    if plan.ogrdb_species:
        _report("[bold cyan]\\[1b/5][/bold cyan] Downloading from OGRDB...")
        # A resolved config's set_versions ride on the entries; ogrdb.main
        # reads them as it groups its fetches.
        with _fetch_errors("OGRDB", "OGRDB"):
            result = fetch_ogrdb.main(
                species=plan.ogrdb_species,
                version=plan.ogrdb_version,
                output_dir=tmpdir,
                nt_output_dir=tmpdir,
                supplied=supplied,
            )
        ogrdb_written, ogrdb_set_versions = result
        claim("OGRDB")

    # ── Step 1c: V-QUEST reference directory ────────────────────────────────
    # V-QUEST entries can be taxonomic groups covering many species, so the
    # chains already supplied are dropped from its records, not its entries.
    resolved_vquest_entries: list[dict[str, Any]] = []
    if plan.vquest_species:
        _report("[bold cyan]\\[1c/5][/bold cyan] Downloading from IMGT/V-QUEST reference...")
        with _fetch_errors("IMGT V-QUEST", "V-QUEST"):
            resolved_vquest_entries, _ = fetch_vquest.main(
                species=plan.vquest_species,
                output_dir=tmpdir,
                nt_output_dir=tmpdir,
                supplied=supplied,
            )
        claim("V-QUEST")

    # ── Step 1d: custom FASTA files ─────────────────────────────────────────
    before_custom = _file_sizes(tmpdir)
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

    # Only now, with every source written: a GENE-DB locus without V or J may
    # have been supplied by a lower-priority source or a custom FASTA.
    if plan.genedb_entries:
        fetch_genedb.warn_unbuildable(plan.genedb_entries, tmpdir)

    # ── Attribution reminders: one line per upstream source used ────────────
    # Deduped across gene_db + v_quest so a combined preset (e.g. antibody
    # + vnar) does not emit the IMGT line twice. Custom FASTA carries the
    # user's own provenance so no reminder is emitted for it.
    if ogrdb_written:
        _report(_OGRDB_ATTRIBUTION)
    if resolved_genedb_entries or resolved_vquest_entries:
        _report(_IMGT_ATTRIBUTION)

    chain_sources = {pair: [source] for pair, source in {**wrote_v, **supplied}.items()}
    if plan.custom_fasta:
        for pair, size in _file_sizes(tmpdir).items():
            if size != before_custom.get(pair, 0):
                chain_sources.setdefault(pair, []).append("custom FASTA")
    return _Fetched(
        resolved_genedb_entries, ogrdb_set_versions, resolved_vquest_entries, chain_sources
    )


def _set_portable_composition(hmm: Any) -> None:
    """Recompute *hmm*'s COMPO line in Python so it prints the same everywhere.

    HMMER computes it (``p7_hmm_SetComposition``) as a chain of float32
    multiply-adds, which arm64 builds fuse and x86_64 builds do not, so the
    printed value could differ in its 5th decimal between the two and fail a
    lockfile's ``hmm_sha256`` (one value in two of 19 models did, for the
    publication lockfile). Python floats are IEEE doubles with no fusing, so
    the same formula gives the same bits on every processor, within about 1e-6
    of HMMER's own value (COMPO feeds only the bias filter). The emissions and
    transitions it is computed from are bit-identical across platforms; how
    all of them are printed is :func:`_write_hmms`'s concern."""
    mm, mi, im, dm = 0, 1, 3, 5  # columns of HMMER's transition matrix
    t = [list(row) for row in hmm.transition_probabilities]
    match = [list(row) for row in hmm.match_emissions]
    insert = [list(row) for row in hmm.insert_emissions]
    m = hmm.M
    # Expected occupancy of each match and insert state (p7_hmm_CalculateOccupancy).
    mocc = [0.0] * (m + 1)
    mocc[1] = t[0][mi] + t[0][mm]
    for k in range(2, m + 1):
        prev = t[k - 1]
        mocc[k] = mocc[k - 1] * (prev[mm] + prev[mi]) + (1.0 - mocc[k - 1]) * prev[dm]
    iocc = [mocc[k] * t[k][mi] / t[k][im] if t[k][im] else 0.0 for k in range(m + 1)]
    iocc[0] = t[0][mi] / t[0][im] if t[0][im] else 0.0
    compo = [0.0] * len(match[0])
    for k in range(m + 1):
        for x in range(len(compo)):
            if k:
                compo[x] += mocc[k] * match[k][x]
            compo[x] += iocc[k] * insert[k][x]
    total = sum(compo)
    for x, value in enumerate(compo):
        hmm.composition[x] = value / total


# HMMER3/f lays out a model's probability lines as an 8-character prefix (the
# node number, "COMPO" or blanks) followed by one field per value.
_PROB_PREFIX = 8
_NUMBER = re.compile(r"\S+")


def _prob_field(p: float) -> str:
    """HMMER's printprob for *p*: ``*`` for 0, else -ln(p) to 5 decimals, with
    the logarithm correctly rounded to float32 rather than taken by the
    system ``logf``. glibc's ``logf`` is not correctly rounded, so it can land
    a value on the other side of a 5th-decimal boundary than macOS's does (3
    values of the all-species GENE-DB lockfile), and germline.hmm, with its
    hash, then differed between Linux and macOS. macOS's ``logf`` agreed
    with this on every one of the ~1.07 million values of the benchmark
    lockfiles, so the files those lockfiles describe are unchanged."""
    if p == 0.0:
        return "*"
    if p == 1.0:
        return "0.00000"
    (rounded,) = struct.unpack("f", struct.pack("f", -math.log(p)))  # to float32
    return f"{rounded:.5f}"


def _reprint(line: str, values: Any, hmm_name: str) -> str:
    """*line* with its first ``len(values)`` probability fields re-printed by
    _prob_field, the rest of it (MAP and consensus columns) kept as written.
    Each replaced field must be the one HMMER printed to within its last
    digit, so a layout this does not expect fails the build rather than
    writing other numbers into the file."""
    fields = list(_NUMBER.finditer(line, _PROB_PREFIX))[: len(values)]
    out = [line[:_PROB_PREFIX]]
    for match, p in zip(fields, values, strict=True):
        new = _prob_field(float(p))
        old = match.group()
        if not (old == new or (old != "*" != new and abs(float(old) - float(new)) < 1.5e-5)):
            _fail(
                f"the HMM text pyhmmer wrote for {hmm_name} is not laid out as gracer "
                f"expects (field {old!r} where {new!r} was due); was pyhmmer upgraded?"
            )
        out.append(f" {new:>8}")
    return "".join(out) + line[fields[-1].end() :]


def _write_hmms(hmms: list[Any], path: Path) -> None:
    """Write *hmms* as HMMER3 text with every probability printed by
    _prob_field, so the file is the same on every platform for the same
    models (the probabilities, composition and EFFN are bit-identical across
    the platforms tested; the E-value calibration can differ in its last bit
    but is printed to 4-5 decimals). pyhmmer writes the text; only the
    probability fields are re-printed."""
    import io

    buffer = io.BytesIO()
    for hmm in hmms:
        hmm.write(buffer)
    lines = buffer.getvalue().decode("ascii").split("\n")
    models = iter(hmms)
    i = 0
    while i < len(lines):
        if not lines[i].startswith("HMM "):
            i += 1
            continue
        hmm = next(models)
        name = str(hmm.name)
        match, insert = hmm.match_emissions, hmm.insert_emissions
        transitions = hmm.transition_probabilities
        i += 2  # the alphabet line and the transition header
        if lines[i].startswith("  COMPO"):
            lines[i] = _reprint(lines[i], hmm.composition, name)
            i += 1
        lines[i] = _reprint(lines[i], insert[0], name)
        lines[i + 1] = _reprint(lines[i + 1], transitions[0], name)
        i += 2
        for k in range(1, hmm.M + 1):
            lines[i] = _reprint(lines[i], match[k], name)
            lines[i + 1] = _reprint(lines[i + 1], insert[k], name)
            lines[i + 2] = _reprint(lines[i + 2], transitions[k], name)
            i += 3
    if next(models, None) is not None:
        _fail("the HMM text pyhmmer wrote holds fewer models than were built.")
    path.write_bytes("\n".join(lines).encode("ascii"))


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
        # database.json keeps every V allele read, HMM or not: with some, V
        # survived but no chain had a usable V and J both. A V-only custom
        # FASTA was told no V-REGION survived.
        db_json = tmpdir / "alignments" / "database.json"
        read_v = db_json.is_file() and any(
            json.loads(db_json.read_text(encoding="utf-8")).get("V", {}).values()
        )
        if read_v:
            _fail(
                "nothing to build HMMs from: V genes were read, but no species and "
                "chain has both a usable V and a usable J allele, and an HMM is built "
                "from the two together. The no-HMM warning above names each species "
                "and chain and which it lacks: add those genes (a custom FASTA needs "
                "J-REGION records too), or relax the filters if they removed them."
            )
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
        _set_portable_composition(hmm)
        hmms.append(hmm)

    _write_hmms(hmms, hmm_file_path)

    _report("[bold cyan]\\[4/5][/bold cyan] Pressing HMM database...")
    # Press the models read back from the text, not the in-memory ones: the
    # runtime loads the pressed copy, the lockfile's hmm_sha256 pins the text,
    # and only the text has its probabilities rounded (_write_hmms).
    with pyhmmer.plan7.HMMFile(hmm_file_path, db=False) as hmm_file:
        pyhmmer.hmmer.hmmpress(list(hmm_file), str(hmm_file_path))


def _summarise(tmpdir: Path, fetched: _Fetched) -> list[dict[str, Any]]:
    """What the staged database holds, per species and locus: where its
    germlines came from and how many V, J and D alleles survived the filters
    (a D gene once, not once per translated frame). Reported, and kept in
    build_info.yml for `gracer db info`."""
    import re

    from gracer.germline_db import label_to_key
    from gracer.loci import ALL_LOCI, CHAIN_TYPE_TO_LOCUS

    db = json.loads((tmpdir / "alignments" / "database.json").read_text(encoding="utf-8"))
    rows: list[dict[str, Any]] = []
    for chain, by_species in (db.get("V") or {}).items():
        for species, alleles in by_species.items():
            d_genes = (db.get("D") or {}).get(chain, {}).get(species, {})
            sources = fetched.chain_sources.get((label_to_key(species), chain), [])
            rows.append(
                {
                    "species": species,
                    "locus": CHAIN_TYPE_TO_LOCUS[chain],
                    "source": " + ".join(sources) or "unknown",
                    "V": len(alleles),
                    "J": len((db.get("J") or {}).get(chain, {}).get(species, {})),
                    "D": len({re.sub(r"_r?f\d$", "", name) for name in d_genes}),
                }
            )
    rows.sort(key=lambda r: (r["species"], ALL_LOCI.index(r["locus"])))
    _report_summary(rows)
    return rows


def _report_summary(rows: list[dict[str, Any]]) -> None:
    """The summary as an aligned table; a locus without J genes builds no HMM."""
    if not rows:
        return
    header = {
        "species": "Species",
        "locus": "Locus",
        "source": "Source",
        "V": "V",
        "J": "J",
        "D": "D",
    }
    widths = {k: max(len(str(r[k])) for r in [header, *rows]) for k in header}

    def line(row: dict[str, Any]) -> str:
        cells = [f"{row[k]!s:<{widths[k]}}" for k in ("species", "locus", "source")]
        cells += [f"{row[k]!s:>{widths[k]}}" for k in ("V", "J", "D")]
        return "  " + "  ".join(cells)

    _report("[bold]Database contents:[/bold]")
    _report(f"[bold]{line(header)}[/bold]")
    for row in rows:
        _report(line(row) + ("  [yellow]no J genes: no HMM[/yellow]" if not row["J"] else ""))
    _report_congeners(rows)


def _report_congeners(rows: list[dict[str, Any]]) -> None:
    """Note each locus that two species of one genus supply. Their germlines
    are close enough to compete for the same hits, which splits the `species`
    column between them and slows the scan (docs/build-config.md#presets);
    `gracer db add` makes such a build easy to reach by accident. Genus is
    the cheap test: species of different genera can be as close (human and
    gorilla), and are not caught."""
    by_genus: dict[tuple[str, str], list[str]] = {}
    for row in rows:
        genus = row["species"].split()[0]
        by_genus.setdefault((genus, row["locus"]), []).append(row["species"])
    for (genus, locus), species in sorted(by_genus.items()):
        if len(species) > 1:
            _report(
                f"  [yellow]Note:[/yellow] {' and '.join(species)} both supply {locus}. "
                "Species this close compete for the same hits, so the species column "
                "splits between them; read v_call_species, which compares every "
                "species' alleles."
            )
