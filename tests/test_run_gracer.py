from unittest.mock import patch

import numpy as np
import pytest
from _data import SEQUENCES_DIR, VH, VL, parse_fasta

from gracer import DatabaseError, GracerWarning, SequenceResult, available_species, number
from gracer.numbering import StateVector

_all_entries: list[tuple[str, str, str]] = []
for _fasta in sorted(SEQUENCES_DIR.glob("*.fasta")):
    for _header, _seq in parse_fasta(_fasta):
        _all_entries.append((_fasta.stem, _header, _seq))

SEQUENCES = [seq for _, _, seq in _all_entries]

_LYSOZYME_INDICES = [i for i, (stem, _, _) in enumerate(_all_entries) if stem == "human_lysozyme_c"]
_ANTIBODY_INDICES = [i for i in range(len(_all_entries)) if i not in set(_LYSOZYME_INDICES)]
_VL_INDICES = [i for i, (_, header, _) in enumerate(_all_entries) if header == "vl"]


@pytest.mark.parametrize("backend", ["hmmer", "nw"])
def test_run_gracer_corpus(backend):
    """One result per input; every antibody chain numbered, lysozyme not."""
    results = number(SEQUENCES, scheme="imgt", backend=backend)
    assert len(results) == len(SEQUENCES)
    assert all(isinstance(r, SequenceResult) for r in results)
    for i in _ANTIBODY_INDICES:
        stem, header, _ = _all_entries[i]
        assert len(results[i].domains) >= 1, (
            f"{stem} {header} should have at least one domain (backend={backend})"
        )
    for i in _LYSOZYME_INDICES:
        assert len(results[i].domains) == 0, (
            f"lysozyme should have no antibody domains (backend={backend})"
        )


@pytest.mark.parametrize("backend", ["hmmer", "nw"])
def test_vl_numbered_with_alpaca_in_species(backend):
    """
    Regression: in ANARCI, explicitly listing alpaca in species alongside other
    species silently prevented VL (kappa/lambda) sequences from being numbered.
    This test ensures gracer numbers VL sequences correctly whether or not alpaca
    is present in species.
    """
    assert _VL_INDICES, "no vl test sequences found"

    vl_sequences = [_all_entries[i][2] for i in _VL_INDICES]

    results_default = number(
        vl_sequences,
        scheme="imgt",
        assign_germline=True,
        backend=backend,
    )
    results_with_alpaca = number(
        vl_sequences,
        scheme="imgt",
        assign_germline=True,
        # Unknown species raise, so list those of the three the database holds.
        species=[
            s for s in ("Homo sapiens", "Mus musculus", "Vicugna pacos") if s in available_species()
        ],
        backend=backend,
    )

    for seq_idx, entry_idx in enumerate(_VL_INDICES):
        stem, header, _ = _all_entries[entry_idx]
        assert len(results_with_alpaca[seq_idx].domains) >= 1, (
            f"{stem} {header}: VL not numbered when alpaca is in species (backend={backend})"
        )
        assert len(results_with_alpaca[seq_idx].domains) == len(results_default[seq_idx].domains), (
            f"{stem} {header}: domain count differs when alpaca is in species (backend={backend})"
        )


@pytest.mark.parametrize("backend", ["hmmer", "nw"])
def test_pembrolizumab_vh_germline_call(backend):
    """Pembrolizumab VH is a well-characterised IGHV1-2 antibody; germline
    assignment against the human IG database should recover an IGHV1-2 allele
    with high (~80%) identity. Also guards the species-filter path — with
    ``species=["Homo sapiens"]`` the chain must classify as human H."""
    results = number(
        [VH],
        scheme="imgt",
        backend=backend,
        assign_germline=True,
        species=["Homo sapiens"],
    )
    assert len(results[0].domains) == 1
    d = results[0].domains[0]
    assert d.chain_type == "H"
    assert d.species == "Homo sapiens"

    v_hit = d.germlines["v_gene"]
    assert v_hit.gene.startswith("IGHV1-2"), (
        f"expected IGHV1-2 family (pembrolizumab germline), got {v_hit.gene!r} (backend={backend})"
    )
    # Empirically ~0.796 on both OGRDB and GENE-DB source; 0.75 leaves headroom
    # for a DB refresh without letting a nonsense identity drift through.
    assert v_hit.identity >= 0.75, (
        f"low v_identity {v_hit.identity:.3f} for pembrolizumab VH (backend={backend})"
    )


def test_species_filter_matches_whole_labels():
    """``species=`` selects by whole label. The HMM filter used to match HMM
    names by prefix, so ``species=["Homo"]`` scanned the Homo_sapiens HMMs on
    hmmer while the nw profiles selected nothing; a partial label is now an
    unknown species, rejected before any backend runs."""
    with pytest.raises(ValueError, match="Unknown species 'Homo'"):
        number([VH], species=["Homo"], ncpu=1)


def test_empty_sequence_list_returns_empty():
    results = number([])
    assert len(results) == 0


def test_degenerate_amino_acids_do_not_raise():
    # X (any), B (Asp/Asn), Z (Glu/Gln), J (Leu/Ile) are IUPAC codes supported by HMMER
    for seq in ["MKVSX", "EVQLVBSGG", "QVQLZESGG", "QVQLJESGG"]:
        results = number([seq])
        assert len(results) == 1
        assert isinstance(results[0], SequenceResult)


@pytest.mark.parametrize("backend", ["hmmer", "nw"])
def test_score_threshold_above_the_hit_drops_the_domain(backend):
    """A threshold just above VH's own score leaves it unnumbered; one just
    below keeps it, so the threshold is what removed the domain."""
    (numbered,) = number([VH], backend=backend, ncpu=1)
    assert numbered.domains
    score = numbered.top_score
    (above,) = number([VH], backend=backend, ncpu=1, score_threshold=score + 1)
    assert above.domains == []
    (below,) = number([VH], backend=backend, ncpu=1, score_threshold=score - 1)
    assert below.domains


def test_missing_hmm_database_raises_database_error():
    with patch(
        "gracer.numbering.hmm._get_hmms", side_effect=DatabaseError("HMM database not found")
    ):
        with pytest.raises(DatabaseError, match="HMM database not found"):
            number(SEQUENCES[:1], backend="hmmer")


@pytest.mark.parametrize("annotate_regions", [False, True])
def test_tsv_and_dataframe_share_columns(tmp_path, annotate_regions):
    """TSV header and DataFrame columns must stay in lock-step.

    Guards against schema drift between airr_tsv_output and to_dataframe.
    Both outputs are derived from the same SequenceResult objects and should
    expose identical column sets (meta + regions + numbered positions).
    """
    from gracer.output.writers import airr_tsv_output

    antibody_seqs = [SEQUENCES[i] for i in _ANTIBODY_INDICES[:5]]
    results = number(
        antibody_seqs,
        assign_germline=True,
        assign_d_gene=True,
        assign_c_gene=True,
        fill_fwr1=True,
    )

    tsv_path = tmp_path / "out.tsv"
    airr_tsv_output(
        results,
        str(tsv_path),
        annotate_regions=annotate_regions,
    )
    with tsv_path.open() as fh:
        tsv_cols = set(fh.readline().rstrip("\n").split("\t"))

    df_cols = set(results.to_pandas(annotate_regions=annotate_regions).columns)

    only_tsv = tsv_cols - df_cols
    only_df = df_cols - tsv_cols
    assert not only_tsv and not only_df, (
        f"column drift:\n  TSV-only: {sorted(only_tsv)}\n  DF-only:  {sorted(only_df)}"
    )


@pytest.mark.parametrize("backend", ["hmmer", "nw"])
@pytest.mark.parametrize("flag", ["assign_d_gene", "assign_c_gene", "fill_fwr1"])
def test_d_and_c_gene_flags_imply_assign_germline(backend, flag):
    """As on the CLI, asking for D or C genes or the FWR1 fill implies V/J
    assignment rather than being silently ignored without assign_germline=True."""
    antibody_seqs = [SEQUENCES[i] for i in _ANTIBODY_INDICES[:5]]
    implied = number(antibody_seqs, backend=backend, **{flag: True})
    explicit = number(antibody_seqs, backend=backend, assign_germline=True, **{flag: True})

    implied_germlines = [d.germlines for r in implied for d in r.domains]
    assert any(g.get("v_gene") for g in implied_germlines), "no V calls: flag was ignored"
    assert implied_germlines == [d.germlines for r in explicit for d in r.domains]


def test_tsv_output_preserves_late_appearing_position_columns(tmp_path):
    """Insertion positions (111A, 111B, 112A…) that appear in only a subset
    of sequences must survive to the output. Regression for a pyarrow
    from_pylist quirk where the schema was inferred from row 0 only.
    """
    import pandas as pd

    from gracer.output.writers import airr_tsv_output

    antibody_seqs = [SEQUENCES[i] for i in _ANTIBODY_INDICES]
    results = number(antibody_seqs, scheme="imgt")

    # Find a CDR3 insertion position present in some domains — the test is
    # only meaningful if the input mix actually contains one.
    insertion_keys: set[str] = set()
    for r in results._results:
        for d in r.domains:
            for (pos, ins), aa in d.numbering:
                if ins != " " and aa != "-":
                    insertion_keys.add(f"{pos}{ins}")
    assert insertion_keys, "test setup: no insertion positions produced by the antibody fixtures"

    out = tmp_path / "out.tsv"
    airr_tsv_output(
        results,
        str(out),
    )
    df = pd.read_csv(out, sep="\t", dtype=str, keep_default_na=False, na_values=[""])
    for key in insertion_keys:
        assert key in df.columns, f"insertion column {key!r} dropped from output"
        # And at least one row must carry a real residue there.
        has_real = df[key].fillna("-").ne("-").any()
        assert has_real, f"insertion column {key!r} has no real residues in output"


def test_effective_hmm_restrict_narrows_to_bucket():
    """Regression for the TCR silent-misclassification bug (score_threshold
    calibration doc, 2026-08-18): the pre-classifier used to only track H and
    KL buckets and structurally excluded TCR profiles from the HMMER narrowing
    step. Verify each bucket in CHAIN_BUCKETS is honoured, and that a
    prediction that intersects nothing in the user restrict falls back to the
    user restrict unchanged.
    """
    from gracer.numbering.profiles import CHAIN_BUCKETS
    from gracer.runner.workers import _scan_group

    assert set(CHAIN_BUCKETS) == {"H", "KL", "TR"}
    assert CHAIN_BUCKETS["TR"] == frozenset({"A", "B", "G", "D"})

    hs = frozenset({"Homo sapiens"})
    ig_and_tcr = frozenset({"H", "K", "L", "A", "B", "G", "D"})
    assert _scan_group(("H", hs), ig_and_tcr) == (frozenset({"H"}), hs)
    assert _scan_group(("KL", hs), ig_and_tcr) == (frozenset({"K", "L"}), hs)
    assert _scan_group(("TR", hs), ig_and_tcr) == (frozenset({"A", "B", "G", "D"}), hs)
    assert _scan_group(None, ig_and_tcr) == (ig_and_tcr, None)
    # A single-bucket restrict still narrows species.
    assert _scan_group(("H", hs), frozenset({"H"})) == (frozenset({"H"}), hs)

    # Bucket ∩ user is empty → fall back to user unchanged, every species
    # (rather than emit zero profiles). Prevents pre-classifier misfires from
    # silencing output.
    ig_only = frozenset({"H", "K", "L"})
    assert _scan_group(("TR", hs), ig_only) == (ig_only, None)


def test_empty_filter_warns_and_returns_zero_domains(recwarn):
    """Regression for the silent 0-domain bug: a valid restrict against a DB
    that lacks the requested chain used to return ``annotated=F`` with no
    signal. It warns on every such call, and only when the filter — not the
    DB — is at fault.
    """
    igh = (
        "EVQLVESGGGLVQPGGSLRLSCAASGFTFSSYAMSWVRQAPGKGLEWVSAISGSGGSTYYADSVKG"
        "RFTISRDNSKNTLYLQMNSLRAEDTAVYYCAKGPYNWNDGFDVWGQGTLVTVSS"
    )

    # The test database's mouse has TCR loci only: mouse x IGH is empty.
    for _ in range(2):
        with pytest.warns(GracerWarning, match="profile filter eliminated every HMM") as caught:
            results = number(
                [igh], species=["Mus musculus"], restrict=frozenset({"H"}), backend="nw"
            )
        assert len(results[0].domains) == 0
        assert "intersection is empty" in str(caught[0].message)

    # Valid restrict must not warn.
    recwarn.clear()
    results = number([igh], backend="nw")
    assert len(results[0].domains) == 1
    assert not [w for w in recwarn if "profile filter" in str(w.message)]


class TestRestrictAndSpeciesValidation:
    """Unknown chain types and species fail the call: they used to remove
    every profile and number nothing, with a notice shown once per process."""

    @pytest.mark.parametrize("restrict", [["h"], ["IGH"], ["igh"], (" H ",)])
    def test_restrict_reads_chain_codes_and_loci_in_any_case(self, restrict):
        results = number([VH], restrict=restrict, ncpu=1)
        assert results[0].chain_type == "H"

    @pytest.mark.parametrize("restrict", [["Z"], ["heavy"], ["H", "TRX"], [1]])
    def test_unknown_chain_type_raises(self, restrict):
        with pytest.raises(ValueError, match="Unknown chain type"):
            number([VH], restrict=restrict, ncpu=1)

    @pytest.mark.parametrize("species", [["homo sapiens"], ["Homo_sapiens"], ["HOMO  SAPIENS"]])
    def test_species_matched_case_insensitively(self, species):
        results = number([VH], species=species, ncpu=1)
        assert results[0].species == "Homo sapiens"

    def test_unknown_species_raises_before_reading_input(self, tmp_path):
        from gracer import annotate, stream

        with pytest.raises(ValueError, match="Unknown species 'Martian'"):
            number([VH], species=["Martian"], ncpu=1)
        with pytest.raises(ValueError, match="Unknown species"):
            stream([VH], species=["Martian"])
        with pytest.raises(ValueError, match="Unknown species"):
            annotate([VH], str(tmp_path / "out.tsv"), species=["Martian"])
        assert not (tmp_path / "out.tsv").exists()

    @pytest.mark.offline
    def test_species_filter_without_a_database_says_build_one(self, tmp_path, monkeypatch):
        """With no database, the species check used to report "Unknown
        species ... The germline database holds: ." instead."""
        from gracer import annotate, stream

        monkeypatch.setattr("gracer.runner.domains.available_species", lambda: [])
        species = ["Homo sapiens"]
        with pytest.raises(DatabaseError, match="gracer db build --preset"):
            number([VH], species=species, ncpu=1)
        with pytest.raises(DatabaseError, match="gracer db build --preset"):
            stream([VH], species=species)
        with pytest.raises(DatabaseError, match="gracer db build --preset"):
            annotate([VH], str(tmp_path / "out.tsv"), species=species)


class TestBatchSizeValidation:
    """A batch_size of 0 used to end the batch loop at once, so stream() and
    annotate() returned nothing for the whole input."""

    @pytest.mark.parametrize("batch_size", [0, -5, 2.5, True])
    def test_non_positive_or_non_int_batch_size_raises(self, batch_size, tmp_path):
        from gracer import annotate, stream

        with pytest.raises(ValueError, match="batch_size"):
            number([VH], batch_size=batch_size, backend="nw", ncpu=1)
        with pytest.raises(ValueError, match="batch_size"):
            stream([VH], batch_size=batch_size)
        with pytest.raises(ValueError, match="batch_size"):
            annotate([VH], str(tmp_path / "out.tsv"), batch_size=batch_size)


class TestNcpuValidation:
    """A negative ncpu used to pass straight through to the pool sizing and
    pyhmmer, and stream() accepted it without a word."""

    @pytest.mark.offline
    @pytest.mark.parametrize("ncpu", [-1, 2.5, True])
    def test_negative_or_non_int_ncpu_raises(self, ncpu, tmp_path):
        from gracer import annotate, stream

        with pytest.raises(ValueError, match="ncpu"):
            number([VH], ncpu=ncpu)
        with pytest.raises(ValueError, match="ncpu"):
            stream([VH], ncpu=ncpu)
        with pytest.raises(ValueError, match="ncpu"):
            annotate([VH], str(tmp_path / "out.tsv"), ncpu=ncpu)
        assert not (tmp_path / "out.tsv").exists()
        # An option mistake is reported before a missing input path.
        with pytest.raises(ValueError, match="ncpu"):
            number(tmp_path / "nope.fasta", ncpu=ncpu)

    @pytest.mark.parametrize("ncpu", [0, np.int64(2)], ids=["zero", "np.int64"])
    def test_zero_and_numpy_integers_are_accepted(self, ncpu):
        assert number([VH], ncpu=ncpu)[0].chain_type == "H"


class TestScoreThresholdValidation:
    """score_threshold was converted only once the input had been read:
    number() consumed a whole generator before failing with "could not
    convert string to float", which did not name the option, and stream()
    failed on the first next() rather than at the call."""

    @pytest.mark.offline
    @pytest.mark.parametrize("backend", ["hmmer", "nw"])
    @pytest.mark.parametrize("threshold", ["eighty", [80], True])
    def test_raises_before_any_input_is_read(self, backend, threshold, tmp_path):
        from gracer import annotate, stream

        read: list[str] = []

        def sequences():
            read.append(VH)
            yield VH

        with pytest.raises(ValueError, match="score_threshold must be a number"):
            number(sequences(), score_threshold=threshold, backend=backend, ncpu=1)
        with pytest.raises(ValueError, match="score_threshold must be a number"):
            stream(sequences(), score_threshold=threshold, backend=backend)
        with pytest.raises(ValueError, match="score_threshold must be a number"):
            annotate(
                sequences(), str(tmp_path / "out.tsv"), score_threshold=threshold, backend=backend
            )
        assert read == []
        assert not (tmp_path / "out.tsv").exists()

    @pytest.mark.parametrize("threshold", [80, np.float32(80.0), "80"])
    def test_numbers_and_numeric_strings_are_accepted(self, threshold):
        assert number([VH], score_threshold=threshold, ncpu=1)[0].chain_type == "H"


class TestMissingOutputDirectory:
    """Only the CLI checked the output directory, so an API caller learnt of a
    missing one when the file was opened, after the whole input had been
    numbered."""

    @pytest.mark.parametrize("suffix", [".tsv", ".parquet"])
    def test_annotate_fails_before_reading_input(self, tmp_path, suffix):
        from gracer import annotate

        read: list[str] = []

        def sequences():
            read.append(VH)
            yield VH

        outfile = tmp_path / "missing" / f"out{suffix}"
        with pytest.raises(FileNotFoundError, match="Output directory does not exist"):
            annotate(sequences(), str(outfile), ncpu=1)
        assert read == []

    def test_results_writer_fails_before_reading_results(self, tmp_path):
        from gracer.output.writers import airr_tsv_output

        read: list[object] = []

        def results():
            read.append(None)
            yield from number([VH], ncpu=1)

        with pytest.raises(FileNotFoundError, match="Output directory does not exist"):
            airr_tsv_output(results(), str(tmp_path / "missing" / "out.tsv"))
        assert read == []


def test_vnar_species_set_registered():
    """Sanity check: the guard's shark species set covers all 8 taxa carried by
    IMGT V-QUEST reference under Chondrichthyes/IG/. Guards against a preset
    that adds a new species without teaching the runtime scheme filter about it.
    """
    from gracer.runner.domains import _VNAR_SPECIES_LABELS

    expected = {
        "Ginglymostoma cirratum",
        "Carcharhinus leucas",
        "Carcharhinus plumbeus",
        "Heterodontus francisci",
        "Hydrolagus colliei",
        "Leucoraja erinacea",
        "Orectolobus maculatus",
        "Raja eglanteria",
    }
    assert _VNAR_SPECIES_LABELS == expected


_SHARK_QUERY = "ARQVQLVESGGGLVQPGGSLRLSCAASGFTFS"


def _fake_shark_alignment() -> tuple:
    """A hand-built alignment whose top hit is a shark species, in the
    ``(hit_table, state_vectors, details, top_score)`` shape run_hmmer returns.
    The state vector matches every residue to IMGT 1..n, so IMGT numbering of it
    runs to completion rather than failing on a malformed input."""
    state_vector = StateVector.from_pairs([((i + 1, "m"), i) for i in range(len(_SHARK_QUERY))])
    details = {
        "species": "Ginglymostoma cirratum",
        "chain_type": "H",
        "evalue": 1e-40,
        "bitscore": 200.0,
        "query_start": 0,
        "query_end": len(_SHARK_QUERY),
    }
    return ([], [state_vector], [details], 200.0)


@pytest.mark.parametrize("scheme", ["chothia", "kabat", "martin", "aho"])
def test_vnar_hits_are_left_out_of_non_imgt_schemes(scheme):
    """A domain whose top HMM hit resolves to a shark species has no position
    under a non-IMGT scheme (its CDR2 anchors are undefined for VNAR). It is
    left out and counted, like a domain the scheme declines, rather than
    failing the run: a human read with a large deletion can hit a VNAR
    profile. Bypasses HMM by feeding a hand-built alignment tuple.
    """
    from gracer.runner.domains import number_sequences_from_alignment

    (result,) = number_sequences_from_alignment(
        sequences=[("shark_query", _SHARK_QUERY)],
        alignments=[_fake_shark_alignment()],
        scheme=scheme,
    )
    assert result.domains == []
    assert result.unnumbered_domains == 1


@pytest.mark.parametrize("scheme", ["imgt", "chothia"])
def test_extract_regions_compact_matches_list_fallback(scheme):
    """The _CompactNumbering fast-path (bytes.translate) and the list-of-tuples
    fallback must produce identical region strings for every domain and scheme.
    Guards against off-by-one / gap-edge bugs when the two paths diverge.
    """
    from gracer.numbering.compact import _CompactNumbering
    from gracer.output.regions import extract_regions

    antibody_seqs = [SEQUENCES[i] for i in _ANTIBODY_INDICES[:5]]
    results = number(antibody_seqs, scheme=scheme)

    checked = 0
    for r in results:
        for d in r.domains:
            n = d.numbering
            if not isinstance(n, _CompactNumbering):
                continue
            fast = extract_regions(n, d.scheme, d.chain_type)
            slow = extract_regions(list(n), d.scheme, d.chain_type)
            assert fast == slow, f"fast/slow mismatch scheme={d.scheme} chain={d.chain_type}"
            checked += 1
    assert checked > 0, "no compact-numbered domains exercised"


def test_regions_memoized_on_domain():
    """DomainResult._regions() must cache: two calls return the same object."""
    antibody_seqs = [SEQUENCES[i] for i in _ANTIBODY_INDICES[:2]]
    results = number(antibody_seqs, scheme="imgt")
    checked = 0
    for r in results:
        for d in r.domains:
            a = d._regions()
            b = d._regions()
            assert a is b, "expected cached identity"
            checked += 1
    assert checked > 0


def test_contains_x_stop_codon_fast_path_matches_reference():
    """Bytes-membership fast path on _CompactNumbering must match the
    reified list-of-tuples reference for contains_x / stop_codon / productive.
    """
    from gracer.numbering.compact import _CompactNumbering

    antibody_seqs = [SEQUENCES[i] for i in _ANTIBODY_INDICES[:5]]
    results = number(antibody_seqs, scheme="imgt")
    checked = 0
    for r in results:
        for d in r.domains:
            if not isinstance(d.numbering, _CompactNumbering):
                continue
            reified = list(d.numbering)
            ref_contains_x = any(aa == "X" for _, aa in reified)
            ref_stop = any(aa == "*" for _, aa in reified)
            assert d.contains_x == ref_contains_x
            assert d.stop_codon == ref_stop
            assert d.productive == (not ref_stop)
            checked += 1
    assert checked > 0


def test_vnar_hits_accept_imgt_scheme():
    """Symmetric to the reject test: IMGT passes the guard for a shark top hit
    and the domain is numbered."""
    from gracer.runner.domains import number_sequences_from_alignment

    results = number_sequences_from_alignment(
        sequences=[("shark_query", _SHARK_QUERY)],
        alignments=[_fake_shark_alignment()],
        scheme="imgt",
    )
    assert len(results[0].domains) == 1
    domain = results[0].domains[0]
    assert domain.species == "Ginglymostoma cirratum"
    assert domain.scheme == "imgt"
    assert "".join(aa for _p, aa in domain.numbering if aa != "-") == _SHARK_QUERY


class TestRestrictDefaultFollowsScheme:
    """Chothia/Kabat/Martin define positions for IG only. Left unspecified,
    `restrict` narrows to IG under those schemes so an off-target TCR hit is
    skipped rather than failing the run — matching what the CLI has always
    done. An explicit TCR restrict under them raises, as the CLI does.
    """

    def test_imgt_and_aho_keep_every_chain(self):
        from gracer.runner.domains import _DEFAULT_ALLOW, _resolve_restrict

        for scheme in ("imgt", "aho"):
            assert _resolve_restrict(None, scheme) == _DEFAULT_ALLOW

    @pytest.mark.parametrize("scheme", ["chothia", "kabat", "martin"])
    def test_ig_only_schemes_narrow_to_ig(self, scheme):
        from gracer.runner.domains import _resolve_restrict

        assert set(_resolve_restrict(None, scheme)) == {"H", "K", "L"}

    def test_explicit_restrict_is_honoured(self):
        from gracer.runner.domains import _resolve_restrict

        assert _resolve_restrict({"H", "K"}, "chothia") == {"H", "K"}
        assert _resolve_restrict({"A", "H"}, "aho") == {"A", "H"}

    @pytest.mark.offline
    def test_explicit_tcr_restrict_raises_before_the_input_is_read(self, tmp_path):
        """It used to raise only when the TCR domain reached the scheme
        dispatch: after number() had read every input, on stream()'s first
        next(), and after annotate() had set up its writer."""
        from gracer import annotate, stream
        from gracer.exceptions import SchemeError

        def unread():
            raise AssertionError("input was read")
            yield

        tcr_chothia = {"restrict": ["A", "H"], "scheme": "chothia"}
        message = "TCR chains can only be numbered with IMGT or AHo schemes, not 'chothia'"
        with pytest.raises(SchemeError, match=message):
            number(unread(), **tcr_chothia)
        with pytest.raises(SchemeError, match=message):
            stream([VL], **tcr_chothia)
        out = tmp_path / "out.tsv"
        with pytest.raises(SchemeError, match=message):
            annotate(unread(), out, **tcr_chothia)
        assert not out.exists()

    def test_case_insensitive_scheme(self):
        from gracer.runner.domains import _resolve_restrict

        assert set(_resolve_restrict(None, "Chothia")) == {"H", "K", "L"}


class TestRestrictAcceptsAnyIterable:
    """`restrict` takes any array-like of chain letters. A list used to reach
    `_spans_buckets` and the igblast path unconverted and fail on `list &
    frozenset`; spanning several chain classes is the case that hit it. A bare
    string is refused rather than split into letters."""

    _VH = next(s for _, h, s in _all_entries if h == "vh")
    _VL = next(s for _, h, s in _all_entries if h == "vl")

    @pytest.mark.parametrize(
        "restrict",
        [
            {"H", "K", "L"},
            ["H", "K", "L"],
            ("H", "K", "L"),
            np.array(["H", "K", "L"]),
        ],
        ids=["set", "list", "tuple", "ndarray"],
    )
    def test_number_and_stream_accept_it(self, restrict):
        from gracer import stream

        seqs = [self._VH, self._VL]
        by_number = [r.chain_type for r in number(seqs, ncpu=1, restrict=restrict)]
        by_stream = [r.chain_type for r in stream(seqs, ncpu=1, restrict=restrict)]
        assert by_number == by_stream
        assert by_number[0] == "H" and by_number[1] in {"K", "L"}

    def test_list_still_filters(self):
        results = number([self._VH, self._VL], ncpu=1, restrict=["H"])
        assert results[0].chain_type == "H"
        assert not results[1].domains

    def test_resolved_to_frozenset(self):
        from gracer.runner.domains import _resolve_restrict

        assert _resolve_restrict(["A", "B"], "imgt") == frozenset({"A", "B"})
        assert isinstance(_resolve_restrict(["A"], "imgt"), frozenset)

    @pytest.mark.parametrize("restrict", ["H", "HKL", b"H"])
    def test_string_is_rejected(self, restrict):
        with pytest.raises(TypeError, match="not a string"):
            number([self._VH], ncpu=1, restrict=restrict)

    @pytest.mark.parametrize("restrict", [[], (), set()])
    def test_empty_is_rejected(self, restrict):
        """An empty set reads as "no filter" in the scan but drops every
        domain afterwards, so it is refused rather than returning nothing."""
        from gracer import stream

        with pytest.raises(ValueError, match="restrict is empty"):
            number([self._VH], ncpu=1, restrict=restrict)
        with pytest.raises(ValueError, match="restrict is empty"):
            stream([self._VH], ncpu=1, restrict=restrict)

    def test_bad_option_fails_before_the_input_is_read(self, tmp_path):
        with pytest.raises(ValueError, match="restrict is empty"):
            number(str(tmp_path / "missing.fasta"), ncpu=1, restrict=[])

    def test_an_iterator_is_read_once(self, tmp_path):
        """Options were resolved once to validate and again to run, so an
        iterator was empty by the second pass and every call raised."""
        from gracer import annotate, stream

        assert number([self._VH], ncpu=1, restrict=iter(["H"]))[0].chain_type == "H"
        assert next(stream([self._VH], ncpu=1, restrict=iter(["H"]))).chain_type == "H"
        out = tmp_path / "out.tsv"
        annotate([self._VH], out, ncpu=1, restrict=iter(["H"]))
        header, *rows = [line.split("\t") for line in out.read_text().splitlines()]
        assert [row[header.index("locus")] for row in rows] == ["IGH"]


class TestSpeciesArgument:
    _VH = TestRestrictAcceptsAnyIterable._VH

    @pytest.mark.parametrize("species", ["Homo sapiens", b"Homo sapiens"])
    def test_string_is_rejected(self, species):
        from gracer import stream

        with pytest.raises(TypeError, match="not a string"):
            number([self._VH], ncpu=1, species=species)
        with pytest.raises(TypeError, match="not a string"):
            stream([self._VH], ncpu=1, species=species)

    def test_list_is_accepted(self):
        (result,) = number([self._VH], ncpu=1, species=["Homo sapiens"])
        assert result.chain_type == "H"


class TestLocusMappingIsSharedNotCopied:
    """The locus/chain mapping lived in four modules; they must all be the one
    declaration in gracer.loci so adding a locus is a single edit."""

    def test_all_consumers_share_one_object(self):
        from gracer.annotation import igblast
        from gracer.germline_db.sources import genedb as fetch_genedb
        from gracer.germline_db.sources import ogrdb as fetch_ogrdb
        from gracer.loci import CHAIN_TYPE_TO_LOCUS, LOCUS_TO_CHAIN
        from gracer.output import rows

        assert rows.CHAIN_TYPE_TO_LOCUS is CHAIN_TYPE_TO_LOCUS
        for module in (igblast, fetch_genedb, fetch_ogrdb):
            assert module.LOCUS_TO_CHAIN is LOCUS_TO_CHAIN, module.__name__

    def test_mappings_are_inverses(self):
        from gracer.loci import CHAIN_TYPE_TO_LOCUS, LOCUS_TO_CHAIN

        assert {v: k for k, v in CHAIN_TYPE_TO_LOCUS.items()} == LOCUS_TO_CHAIN

    def test_chain_sets_partition_all_chains(self):
        from gracer.loci import ALL_CHAINS, CHAIN_TYPE_TO_LOCUS, IG_CHAINS, TCR_CHAINS

        assert IG_CHAINS | TCR_CHAINS == ALL_CHAINS
        assert not IG_CHAINS & TCR_CHAINS
        assert set(ALL_CHAINS) == set(CHAIN_TYPE_TO_LOCUS)


class TestPublicHelpersReplacePrivateReaches:
    def test_available_species_loads_and_returns(self):
        import gracer

        species = gracer.available_species()
        assert species and "Homo sapiens" in species

    def test_scheme_supports_species(self):
        import gracer

        assert gracer.scheme_supports_species("imgt", "Homo sapiens")
        assert gracer.scheme_supports_species("chothia", "Homo sapiens")
        assert gracer.scheme_supports_species("aho", "Homo sapiens")
        assert gracer.scheme_supports_species("imgt", "Ginglymostoma cirratum")
        assert gracer.scheme_supports_species("IMGT", "Ginglymostoma cirratum")
        # VNAR is IMGT-only: AHo handles TCR chains but not VNAR's deleted CDR2.
        for scheme in ("chothia", "chothia_legacy", "kabat", "martin", "aho"):
            assert not gracer.scheme_supports_species(scheme, "Ginglymostoma cirratum"), scheme
        # ...and IMGT CDRs: Phase 2 skips VNAR under another CDR definition.
        assert gracer.scheme_supports_species("imgt", "Ginglymostoma cirratum", "imgt")
        assert not gracer.scheme_supports_species("imgt", "Ginglymostoma cirratum", "kabat")
        assert gracer.scheme_supports_species("imgt", "Homo sapiens", "kabat")

    def test_locus_maps_are_public(self):
        import gracer

        assert gracer.CHAIN_TYPE_TO_LOCUS["H"] == "IGH"
        assert gracer.LOCUS_TO_CHAIN["TRB"] == "B"


def test_hmmer_worker_task_leaves_no_pyhmmer_garbage():
    """pyhmmer hits reference each other, so a scan leaves them as cyclic
    garbage holding C-side alignment memory. Pool workers collect rarely
    (_WORKER_GC_THRESHOLD0), and with array state vectors little else in a
    task triggers a collection, so the worker collects them itself; without
    that, ~20 MB a worker piled up."""
    import gc

    from _data import VH

    from gracer.runner.workers import _hmm_align_and_number_worker, _NumberOpts

    opts = _NumberOpts("imgt", frozenset({"H"}), False, False, False, None, False, None)
    args = ([(str(i), VH) for i in range(20)], [None] * 20, 80.0, opts, None)
    _hmm_align_and_number_worker(args)  # warm the HMM cache
    gc.collect()

    def live_hits() -> int:
        return sum(1 for o in gc.get_objects() if type(o).__name__ == "TopHits")

    before = live_hits()
    threshold = gc.get_threshold()
    gc.set_threshold(1_000_000)  # as in a worker: no collection mid-task
    try:
        _hmm_align_and_number_worker(args)
        after = live_hits()
    finally:
        gc.set_threshold(*threshold)
    assert after == before


class TestNumbaIsNotImportedEagerly:
    """numba costs ~44 MB resident — 44% of a fully-loaded pool worker — and
    the hmmer workers never call a numba path, because pre-classification runs
    in the parent. Keeping it out of the eager import graph saves ~395 MB at
    ncpu=10, so an accidental module-scope import is a real regression.
    """

    def _in_subprocess(self, code: str) -> str:
        import subprocess
        import sys
        from pathlib import Path

        root = Path(__file__).resolve().parent.parent
        r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=root)
        assert r.returncode == 0, r.stderr
        return r.stdout.strip()

    def test_worker_spawn_path_does_not_pull_numba(self):
        # What an hmmer pool worker runs at spawn.
        out = self._in_subprocess(
            "import sys\n"
            "from gracer.runner.workers import _hmm_pool_init\n"
            "_hmm_pool_init(frozenset({'H'}), None)\n"
            "print('numba' in sys.modules)"
        )
        assert out == "False", "the hmmer worker spawn path imported numba"

    def test_worker_spawn_path_does_not_pull_biopython(self):
        # Workers never parse FASTA; Biopython cost each ~50-90 ms of start-up.
        out = self._in_subprocess(
            "import sys\n"
            "import gracer.runner.workers, gracer.numbering.profile_nw\n"
            "print('Bio' in sys.modules)"
        )
        assert out == "False", "the worker import path pulled in Biopython"

    def test_single_bucket_hmmer_run_never_imports_numba(self):
        # End to end: restrict inside one chain bucket means no
        # pre-classification, so nothing on the path needs a numba kernel.
        out = self._in_subprocess(
            "import sys, gracer\n"
            "VH = ('QVQLVQSGVEVKKPGASVKVSCKASGYTFTNYYMYWVRQAPGQGLEWMGGINPSNGGTNFNE'\n"
            "      'KFKNRVTLTTDSSTTTAYMELKSLQFDDTAVYYCARRDYRFDMGFDYWGQGTTVTVSS')\n"
            "gracer.number([VH] * 20, ncpu=1, backend='hmmer', restrict={'H'},\n"
            "              species=['Homo sapiens'])\n"
            "print('numba' in sys.modules)"
        )
        assert out == "False", "a single-bucket hmmer run imported numba"

    def test_small_multi_bucket_hmmer_run_never_imports_numba(self):
        # Spanning buckets needs the ungapped pre-classifier; on a small batch
        # it scores in numpy, since importing numba and loading the kernel
        # would be most of the run's start-up. The FASTA input pins that
        # reading one does not import Biopython either.
        out = self._in_subprocess(
            "import sys, tempfile, gracer\n"
            "VH = ('QVQLVQSGVEVKKPGASVKVSCKASGYTFTNYYMYWVRQAPGQGLEWMGGINPSNGGTNFNE'\n"
            "      'KFKNRVTLTTDSSTTTAYMELKSLQFDDTAVYYCARRDYRFDMGFDYWGQGTTVTVSS')\n"
            "with tempfile.NamedTemporaryFile('w', suffix='.fasta', delete=False) as fh:\n"
            "    fh.write('>a\\n' + VH + '\\n')\n"
            "[r] = gracer.number(fh.name, ncpu=1, backend='hmmer')\n"
            "assert r.domains[0].chain_type == 'H'\n"
            "print('numba' in sys.modules, 'Bio' in sys.modules)"
        )
        assert out == "False False"

    def test_large_multi_bucket_hmmer_run_does_import_numba(self):
        # The converse, with the numpy budget at 0 standing in for a large batch.
        # Pinned so the guards above cannot pass by accidentally disabling
        # pre-classification.
        out = self._in_subprocess(
            "import sys, gracer\n"
            "import gracer.numbering.profiles as profiles\n"
            "profiles._NUMPY_PRECLASS_BUDGET_CELLS = 0\n"
            "VH = ('QVQLVQSGVEVKKPGASVKVSCKASGYTFTNYYMYWVRQAPGQGLEWMGGINPSNGGTNFNE'\n"
            "      'KFKNRVTLTTDSSTTTAYMELKSLQFDDTAVYYCARRDYRFDMGFDYWGQGTTVTVSS')\n"
            "gracer.number([VH] * 20, ncpu=1, backend='hmmer')\n"
            "print('numba' in sys.modules)"
        )
        assert out == "True"


# ── Last IMGT position of a domain ────────────────────────────────────────────

KAPPA_CONSTANT = (
    "RTVAAPSVFIFPPSDEQLKSGTASVVCLLNNFYPREAKVQWKVDNALQSGNSQESVTEQDSKDSTYSLSSTL"
    "TLSKADYEKHKVYACEVTHQGLSSPVTKSFNRGEC"
)


@pytest.mark.parametrize("species", [None, ["Homo sapiens"]])
def test_hmmer_light_chain_stops_at_127_before_its_constant_region(species):
    """Kappa FR4 ends at IMGT 127; the R after it starts the constant region.
    The hmm length was once looked up under the species *filter* instead of
    the hit's species, missed, fell back to 128, and the C-terminal extension
    then numbered that R as 128."""
    [result] = number([VL + KAPPA_CONSTANT], backend="hmmer", species=species, ncpu=1)
    positions = [p for (p, _), a in result.domains[0].numbering if a != "-"]
    assert max(positions) == 127
    assert result.domains[0].fwr4_aa.endswith("EIK")


def test_run_hmmer_keeps_every_hit_when_names_repeat():
    """hmmsearch (more CPUs than HMMs) reports hits by sequence name; with
    two sequences named alike, the first's hits went to the second."""
    from gracer.numbering import hmm

    ncpu = len(hmm._get_hmms(frozenset({"H"}), None)) + 1
    a, b = hmm.run_hmmer([("x", VH), ("x", VH)], restrict={"H"}, ncpu=ncpu)
    assert len(a[1]) == len(b[1]) == 1
    assert a[1][0] == b[1][0]


def test_hmm_length_is_the_most_common_j_length(monkeypatch):
    """Human TRG mixes J genes ending at 127 (TRGJ1, TRGJ2, TRGJP) and 128
    (TRGJP1/P2); padding to 128 would number the first constant-region
    residue of most TRG chains."""
    from gracer.numbering import hmm

    j_127 = "-" * 117 + "FGSGTTLVVT" + "-"
    j_128 = "-" * 117 + "FAEGTKLIVTS"
    monkeypatch.setitem(
        hmm.all_germlines,
        "J",
        {"G": {"Homo sapiens": {"TRGJ1*01": j_127, "TRGJ2*01": j_127, "TRGJP1*01": j_128}}},
    )
    assert hmm.get_hmm_length.__wrapped__("Homo sapiens", "G") == 127
    assert hmm.get_hmm_length.__wrapped__("Mus musculus", "G") == 128  # unknown: IMGT_N_STATES


def test_hmm_length_loads_the_database_before_caching(tmp_path):
    """A lookup before the germlines were loaded used to cache the 128
    fallback for the process; run in a fresh one to see the first call."""
    import os
    import subprocess
    import sys

    code = (
        "from gracer.numbering.hmm import get_hmm_length; "
        "print(get_hmm_length('Homo sapiens', 'K'))"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, env=os.environ, check=True
    )
    assert out.stdout.strip() == "127"


@pytest.mark.parametrize("leader", ["MGSSHHHHHHSSGLVPRGSH", "MKYLLPTAAAGLLLLAAQPAMA"])
def test_leader_before_a_full_length_vh_is_not_numbered(leader):
    """A His-tag or pelB leader before a complete VH: the domain still starts
    at IMGT 1 on the VH's first residue."""
    vh = parse_fasta(SEQUENCES_DIR / "pembrolizumab.fasta")[0][1]
    (d,) = number([leader + vh], ncpu=1)[0].domains
    assert d.start == len(leader)
    first = next((p, a) for p, a in d.numbering if a != "-")
    assert first == ((1, " "), vh[0])
