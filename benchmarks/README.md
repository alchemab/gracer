# Benchmarks

Everything used to measure GRACER against other numbering tools.

| Folder | What it answers | Entry point |
| --- | --- | --- |
| [performance/](performance/) | How fast, and how much memory, per tool | `python -m benchmarks.performance <command>` |
| [qualitative/](qualitative/) | Is the numbering / annotation right, and where do tools disagree | one script per analysis |
| [databases/](databases/) | Do OGRDB and IMGT/GENE-DB builds give the same V-gene calls (Supplementary Section S4) | `python benchmarks/databases/bench_ogrdb_vs_genedb.py` |

Each subfolder has its own README with the per-script details.

## Setup

```bash
uv sync --extra dev                        # or: pip install -e .
pip install -r benchmarks/requirements.txt # anarcii, immunum, antpack, matplotlib, psutil
conda install bioconda::anarci==2024.05.21 # ANARCI is not on PyPI
conda install bioconda::igblast            # optional: enables the igblastp rows
gracer db build --build-config benchmarks/lockfiles/publication.lock.yml --force  # the paper's database
```

Install gracer **editable**. A non-editable `pip install .` leaves a copy in
`site-packages` that shadows both the code and the germline database, so
benchmarks would silently measure an old build. Check with
`python -c "import gracer; print(gracer.__file__)"`.

### Germline databases

Every result in the paper comes from a database built from a lockfile in
[lockfiles/](lockfiles/), never from a preset or an unversioned release,
which change with gracer's pins and upstream. A lockfile records each source's
exact release and the database's hashes, so with the same gracer version
`gracer db build --build-config <lockfile>` rebuilds that database exactly, or
fails and says why. Scripts that build their own databases do so into their
results directory, never into the installed one.

| Lockfile | Database | Used for |
|---|---|---|
| [publication.lock.yml](lockfiles/publication.lock.yml) | Human IG and TR, mouse IG, alpaca IGH (GENE-DB 2026-09-14), Chondrichthyes IGH (V-QUEST 202631-1) | The installed database for every other result |
| [genedb_human_ig.lock.yml](lockfiles/genedb_human_ig.lock.yml) | Human IG, GENE-DB 2026-09-14, no partial filter | S4, Table S2 (`databases/bench_ogrdb_vs_genedb.py`) |
| [ogrdb_human.lock.yml](lockfiles/ogrdb_human.lock.yml) | Human IG, OGRDB IGH_VDJ v10, IGKappa_VJ v5, IGLambda_VJ v4, IGHC v1 | S4, Table S2; S3 `ogrdb` variant (`qualitative/junction_ii_sensitivity.py`) |
| [cross_species.lock.yml](lockfiles/cross_species.lock.yml) | 11 GENE-DB species, 2026-09-14 | S3 `multi` variant |
| [vertebrate_panel.lock.yml](lockfiles/vertebrate_panel.lock.yml) | The `vertebrate` preset as tested in S17 | S17, Tables S20–S21 (`qualitative/vertebrate_preset_mining.py`) |
| [genedb_all_species.lock.yml](lockfiles/genedb_all_species.lock.yml) | Every GENE-DB species with IG germlines, 2026-09-14 | S17 test domains and own-species control |
| [nucleotide_motif.lock.yml](lockfiles/nucleotide_motif.lock.yml) | The pre-zebrafish `vertebrate` preset (14 species, IG) plus human and mouse TR | S6 J-tail motif scan (`qualitative/nucleotide_input_eval.py motif`) |
| [species_call_ig.yml](lockfiles/species_call_ig.yml) | Human, mouse, rat, rabbit and rhesus IG, GENE-DB 2026-09-14 (build config) | Species of the V and J call (`qualitative/species_call_accuracy.py --db five`), not in the paper |
| [species_call_tr.yml](lockfiles/species_call_tr.yml) | Human and mouse TRA/TRB/TRG/TRD, GENE-DB 2026-09-14 (build config) | Species of the TCR V and J call (`qualitative/species_call_accuracy.py --db tcr`), not in the paper |
| [human_mouse_ig_tr.lock.yml](lockfiles/human_mouse_ig_tr.lock.yml) | Human and mouse IG and TR, GENE-DB 2026-09-14 | V/J call accuracy (`qualitative/germline_call_accuracy.py`), not in the paper |

Any tool that isn't installed is skipped with a warning. Its previously
recorded results are still plotted.

## Data

Datasets are registered in `DATASETS` in [utils.py](utils.py) and
downloaded into `benchmarks/data/` the first time they are used (see
`DOWNLOAD_URLS`). The folder is gitignored and can grow to several GB; delete
files to reclaim space.

The exact files the paper's results were computed on are archived at Zenodo,
[doi:10.5281/zenodo.24684813](https://doi.org/10.5281/zenodo.24684813), with
their source URLs and checksums. The sources publish no versioned releases, so
a fresh download may differ. To use the archive instead, unpack it over a
checkout from the repository root:

```bash
unzip gracer_benchmark_data.zip   # adds benchmarks/data/ and benchmarks/qualitative/results/data/
shasum -a 256 -c SHA256SUMS       # sha256sum -c SHA256SUMS on Linux
```

| Name | Source | Used by |
| --- | --- | --- |
| `oas_heavy`, `oas_kappa`, `oas_lambda` | OAS bulk (Bashford-Rogers 2013, Corcoran 2016) | speed (Supplementary Section S9), J frameshifts (S11), pre-filter check (S1) |
| `paired` | OAS paired, Jaffe 2022 (1287171) | Supplementary Sections S4, S8, S13, S16 |
| `ots_paired` | OTS paired TCR, Wang 2024 | Supplementary Section S14 |
| `plabdab_nano_vhh` | PLAbDab-nano | Supplementary Section S13 |
| `oas_camelid_heavy` | OAS bulk bactrian camel, Li 2017 | Supplementary Section S13 |
| `hiv_bulk_heavy` | OAS bulk HIV donors (3 studies, ~2.6M unique) | memory (Figure 2, Supplementary Section S10), J frameshifts (S11), long CDR3s (S12) |
| `therasabdab` | Thera-SAbDab therapeutics | multi-domain constructs (Supplementary Section S1), VHH negatives (S13), `profile` default |

Load datasets with the two loaders in `utils.py`:

- `load_sequences(dataset, n)` returns the first `n` sequences in file order.
  The qualitative scripts compare tools row by row, so this order is part of
  their results.
- `load_all_sequences(dataset)` returns every unique sequence. The performance
  suite samples from it. It is deduplicated because gracer deduplicates its
  input and the other tools don't, so repeated sequences would flatter gracer.

## Regression checks

The benchmarks also back up the test suite. `pytest` covers what is small and
fast, including the long-CDR3 bnAb and bovine ultralong cases in
`tests/test_long_cdr3_numbering.py`. The checks below need full datasets or
the comparison tools, so they only run when someone runs them. Run the rows
that match what you changed, and compare the output with the reference
listed.

| Change touches | Run | Unchanged looks like |
| --- | --- | --- |
| Anything in the pipeline | `pytest` | all green |
| HMM construction, junction tuning (`numbering/hmm.py`) | `qualitative/long_cdr3_failure_rate.py --outfile <scratch>.tsv` | failure counts at baseline / 0.93 / 0.95: paired_1287156 26 / 0 / 0 (Supplementary Section S3), oas_heavy 5,966 / 5,941 / 5,942 |
| | `qualitative/test_boost_neutrality.py` | 100% agreement below CDR3 20 aa bar a handful of sequences; disagreement concentrated in the ≥20 aa bucket |
| Numbering schemes, region boundaries | `qualitative/scheme_fidelity.py --json-out <scratch>.json --md-out <scratch>.md` | every scheme matches ANARCI on every shared position (Supplementary Section S2) |
| | `qualitative/germline_numbering_audit.py`, `qualitative/mutated_cdr2_audit.py` | CDR2 audit (not reported in the paper) |
| | `qualitative/cdr2_disagreement_audit.py` | per-tool match rates on the cross-tool CDR2 disagreement subset unchanged from the previous run |
| Germline calling (`annotation/germline.py`) | `qualitative/light_chain_vj_attribution.py` | light-chain identity attribution (not reported in the paper) |
| | `qualitative/germline_call_accuracy.py airrship` (and `genairr`, `real`) on both revisions | V and J gene and allele accuracy per band no lower than the previous revision's, and gracer's rows against igblastn's and igblastp's |
| | `qualitative/species_call_accuracy.py --db five`, `--db vertebrate` and `--db tcr`, each on both revisions (`--gracer-src <other checkout> --label <name>`, then `--compare <a> <b>`) | V and J call species with no `species` restriction no lower on any set; the only check that sees a change in how the V call weighs evidence across species, since every other germline benchmark restricts species. Five species (V, default reads): Thera-SAbDab humanised 75.5%, genetically human 97.0%, GenAIRR human IGH 98.0%, OAS heavy 99.2%, Greiff mouse 100%; vertebrate: PLAbDab VHH 99.9%, Thera-SAbDab humanised 93.1%; tcr: OTS human and mouse alpha and beta 100%. GenAIRR sets also report V and J gene accuracy; `joins<r>_*` sets (germline V+J joins of every species in the database, r% of V substituted) are 100% on vertebrate and ≥99% on five. `--backend nw` runs the other backend (within 0.1 points of hmmer). `--offset 5000 --n 10000` gives held-out repertoire reads for checking a threshold set on the default ones |
| | `qualitative/d_call_agreement.py --dataset <ds> --n <n> --label <name>` | D called on real / shuffled junctions, D2 real / shuffled, right gene and window where IgBLAST's D is ≥12 nt with ≤1 mismatch: oas_heavy n=20000 37.9% / 9.6%, 0.06% / 0%, 77.9%; paired n=10000 62.4% / 14.4%, 0.11% / 0%, 93.4%; ots_paired n=10000 25.6% / 11.9%, 0% / 0%, 97.6% |
| | `GRACER_DB_DIR=<OGRDB build> qualitative/c_tail_length.py --out <scratch>.csv` | human OGRDB IGHC: real C with 2 substitutions scores ≥0.90 at 20 residues (p1); missing isotype, non-C and out-of-register tails ≤0.50. With `--reads` on Jaffe 2022 runs 1279050, 1279054, 1279052 and 1287171 (47,286 heavy reads): right isotype for 100% at 5–20 residues and no wrong-isotype call; with the read's isotype removed, best identity ≤0.55 at 20, ≤0.67 at 15, ≤0.83 at 12 |
| | `qualitative/compare.py --datasets paired --n 10000 --outdir <scratch>`, then `visualize.py --data-dir <scratch>` | coverage and concordance (Supplementary Section S8) |
| Throughput or memory (runner, pools, writer) | `performance speed` / `memory --repeats 3` | same-session A/B against the previous revision, idle machine |
| Germline calling across species (`annotation/germline.py`) | `GRACER_DB_DIR=<multi-species db> PYTHONPATH=<checkout> python performance/tools/bench_gracer_germline.py --dataset oas_heavy --counts 20000 --species all --no-igblastp`, alternating revisions | same-session A/B; with `species` restricted (the default, `Homo sapiens`) no change |

Most qualitative scripts write straight into `qualitative/results/`, where
the published numbers live, and several have no output option. Copy
`results/` aside before re-running one, or restore it afterwards.

`profile` and cProfile show where time goes but not whether output
changed. For an identity check across two revisions, run
[performance/tools/output_identity.py](performance/tools/output_identity.py)
on both (`git worktree add`, each with its own editable install) and diff
the two JSON files; it hashes `number()` rows and the `annotate()` TSV bytes
over heavy, light, VHH and TCR inputs.

## Shared helpers ([utils.py](utils.py))

- `peak_memory_mb`: peak memory over the **whole process tree**, sampled by a
  separate process ([mem_sampler.py](mem_sampler.py)). gracer works in a
  spawned pool, so sampling the parent process alone reports it at a few MB
  when the real figure is near 2 GB. It returns the rise over a baseline and
  the baseline itself (`footprint_mb`, `baseline_mb`); their sum is the
  absolute peak. Quote footprint, not `rss_mb`: RSS
  drops pages the OS has compressed or swapped, and an in-process sampler
  thread starves while a tool such as AntPack holds the GIL.
- `numbering_str` / `parse_numbering`: the `pos:aa|pos:aa|…` numbering format
  every per-tool CSV uses.
- `region_from_pos_aa`, `IMGT_REGIONS`, `len_nogap`: region extraction and
  gap-free lengths, shared so that a table and the figure drawn from it count
  the same way.
- `chain_restrict`: the chain types each tool is allowed per dataset.

## Conventions

- **Run from the repository root.** Scripts resolve their own paths, so
  other directories work too, but the examples assume the root.
- **One tool per fresh interpreter** for timing and memory, so HMM databases,
  numba JIT caches and worker pools don't leak between tools. The performance
  suite does this for you.
- **Wall-clock time drifts ~30% with a laptop's thermal state.** Only
  same-session, alternating A/B comparisons mean anything. Memory is
  sensitive too: a busy machine starves gracer's pool and reads *low*. Use
  `--repeats 3` on an idle machine for numbers you intend to quote.
- **Results are merged, not overwritten.** A run over new counts or a subset
  of tools adds to the recorded JSON/CSV, so a quick small run won't erase
  the measurements behind a published table.
- Anything that starts a gracer pool (`ncpu > 1` on more than ~1,250
  sequences) must run from a script with an `if __name__ == "__main__":`
  guard, not from stdin or a heredoc.
