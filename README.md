# GRACER: Germline-Resolved Adaptive receptor Characterization Engine for Repertoires

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![CI](https://github.com/alchemab/gracer/actions/workflows/ci.yml/badge.svg)](https://github.com/alchemab/gracer/actions/workflows/ci.yml)
[![Python 3.12 | 3.13 | 3.14](https://img.shields.io/badge/python-3.12%20%7C%203.13%20%7C%203.14-blue.svg)](pyproject.toml)
[![mypy: strict](https://img.shields.io/badge/mypy-strict-blue.svg)](https://mypy.readthedocs.io/en/stable/command_line.html#cmdoption-mypy-strict)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)

Numbers antibody, TCR, camelid VHH and shark VNAR variable domains, calls their germline genes and writes AIRR-style output, in one pass.

Input is amino-acid sequences, or nucleotide reads with `--nucleotide`, which translates each read in its six frames and numbers the best one ([nucleotide input](docs/nucleotide-input.md)). The optional [IgBLAST backend](docs/igblast.md) (`--backend igblastn`) aligns nucleotides instead, for nucleotide identities and frameshift-aware calls, but does not number.

- **Numbering** in IMGT, Chothia, Kabat, Martin and AHo, with CDR/FWR regions under any of seven CDR definitions (IMGT, Kabat, Chothia, AbM, Contact, North, …), for every domain of a construct (scFv, bispecific, tandem)
- **Germline calls**: V and J (D and C optional) with identities, mismatches and per-position mutation lists, against a germline database you build from pinned IMGT/GENE-DB, OGRDB or IMGT/V-QUEST releases, or your own FASTA, and reproduce from a lockfile
- **AIRR rearrangement output** (amino-acid subset) as TSV, CSV or Parquet, or a pandas DataFrame; `--airr-strict` writes every required column so files pass AIRR validation
- **Fast, bounded memory**: ~27,000 sequences per second with HMMER3 and ~42,000 with the profile Needleman–Wunsch backend on a 10-core laptop, 32× and 51× faster than ANARCI ([benchmarks](docs/performance.md#benchmarks)); streaming keeps memory flat whatever the input size (a run adds under 1 GB at 10 cores, on top of the loaded models)
- **No external binaries**: HMMER3 runs in-process through [pyhmmer](https://pyhmmer.readthedocs.io); [NCBI IgBLAST](https://ncbi.github.io/igblast/) is an optional backend (installed separately; see [IgBLAST setup](docs/igblast.md#setup))
- **Structures and ML**: renumber PDB/mmCIF files, and encode numbered sequences or language-model embeddings on a common position axis

---

## Installation

```bash
git clone https://github.com/alchemab/gracer.git
cd gracer
pip install .        # Python 3.12 to 3.14
```

To follow the repository with `git pull`, install it editable instead (`pip install -e .`): a plain `pip install .` copies the code, so it keeps running the version from the day you installed until you reinstall. Set `GRACER_DB_DIR` (below) so the database lives outside the checkout.

gracer is not on PyPI. It runs on glibc Linux (x86_64 and arm64) and Apple-silicon macOS. Intel macOS and musl Linux (Alpine) have no numba wheels, so the install fails there. On Windows, use [WSL2](https://learn.microsoft.com/windows/wsl/install).

Then build a germline database, needed once per environment before numbering:

```bash
gracer db build --preset antibody                       # human IG (IGH, IGK, IGL) from IMGT/GENE-DB
gracer db build --preset tcr                            # human and mouse TCR
gracer db build --preset vhh                            # alpaca IGH
gracer db build --preset vnar                           # shark VNAR (IMGT scheme only)
gracer db build --preset vertebrate                     # an IG panel across vertebrate clades, for mixed-origin data
gracer db build --preset antibody --preset tcr --force  # combine presets; --force replaces an existing database
gracer db build --preset antibody --species "Rattus norvegicus"  # any species, from whichever source has it
gracer db add --species "Macaca mulatta"                # add to the installed database
```

Presets and species requests download a pinned [IMGT/GENE-DB](https://www.imgt.org/genedb/) or IMGT/V-QUEST release, or [OGRDB](https://ogrdb.airr-community.org)'s newest germline sets (the lockfile records which); `gracer db list-species` lists the species. For strains, pinned releases, filters or your own germlines, write a build config: see [Customising the build](docs/build-config.md).

The database lives inside the installed package and survives upgrades. To keep it elsewhere (a read-only install, or one database shared by several environments), set `GRACER_DB_DIR` wherever you build and wherever you run gracer:

```bash
export GRACER_DB_DIR=~/.local/share/gracer/db
```

`gracer validate` checks the install end to end. After a major gracer upgrade, gracer tells you how to rebuild the database from the same germline releases ([Upgrading gracer](docs/build-config.md#upgrading-gracer)).

### Docker

[Dockerfile](Dockerfile) and [docker-compose.yml](docker-compose.yml) build an image with the `antibody` database already built:

```bash
docker compose build
docker compose run --rm --user "$(id -u):$(id -g)" gracer annotate sequences.fasta --scheme chothia --assign-germline
```

`--user` writes the output as you; without it, files on the mounted directory are owned by root.

With `docker run`, add `--init` so `docker stop` ends gracer at once rather than after 10 seconds.

---

## Quick start

**Number sequences from a file:**

```bash
gracer annotate sequences.fasta                                  # FASTA (.fa/.fasta/.faa/.fna, optionally .gz)
gracer annotate repertoire.tsv                                   # AIRR TSV, CSV or Parquet with a sequence_aa column
gracer annotate table.csv --sequence-column heavy                # any other column name
gracer annotate sequences.fasta -s kabat -a -r -o numbered.csv   # Kabat, germline calls, regions, CSV output
cat sequences.fasta | gracer annotate -o - > out.tsv             # stdin to stdout
```

Output goes next to the input as `<input>_gracer_output.tsv` unless `--outfile` says otherwise; its extension picks the format (`.tsv`, `.csv`, either optionally `.gz`, or `.parquet`). See [Output format](docs/output-format.md) for the columns.

**Number sequences in Python:**

```python
from gracer import number

sequences = [
    "QVQLVQSGVEVKKPGASVKVSCKASGYTFTNYYMYWVRQAPGQGLEWMGGINPSNGGTNFNEKFKNRVTLTTDSSTTTAYMELKSLQFDDTAVYYCARRDYRFDMGFDYWGQGTTVTVSS",
    "DIEIVLTQSPATLSLSPGERATLSCRASKGVSTSGYSYLHWYQQKPGQAPRLLIYLASYLESGVPARFSGSGSGTDFTLTISSLEPEDFAVYYCQHSRDLPLTFGGGTKVEIK",
]

results = number(sequences, scheme="imgt", assign_germline=True, species=["Homo sapiens"])
print(results[0].v_call, results[0].cdr3_aa)
df = results.to_pandas()
```

**Renumber a structure (PDB / mmCIF):**

```bash
gracer renumber 1fvc.cif -s chothia -o 1fvc_chothia.pdb
```

**Share a reproducible germline database:**

```bash
gracer db export-lock                                  # writes gracer-build.lock.yml
gracer db build --build-config gracer-build.lock.yml   # rebuilds the identical database elsewhere
```

---

## Documentation

| Topic | File |
| --- | --- |
| CLI reference | [docs/cli-reference.md](docs/cli-reference.md) |
| Python API reference | [docs/python-api.md](docs/python-api.md) |
| Numbering schemes | [docs/numbering-schemes.md](docs/numbering-schemes.md) |
| Customising the build | [docs/build-config.md](docs/build-config.md) |
| Output format (AIRR TSV columns, conformance scope) | [docs/output-format.md](docs/output-format.md) |
| IgBLAST | [docs/igblast.md](docs/igblast.md) |
| Score thresholds | [docs/score_threshold_calibration.md](docs/score_threshold_calibration.md) |
| Performance and benchmarks | [docs/performance.md](docs/performance.md) |
| How it works | [docs/how_it_works.md](docs/how_it_works.md) |

---

## Support

GRACER is maintained by Alchemab Therapeutics as time permits, without a guaranteed level of support. We prioritise fixing bugs, especially ones that give wrong numbering or germline calls, and will also try to answer questions, improve the documentation and consider suggested features.

- Report a bug, ask a question or suggest a feature by [opening an issue](https://github.com/alchemab/gracer/issues) (preferred). For a bug, include `gracer --version`, the `gracer db info` output, the command and a sequence that shows the problem.
- Or email [aretas.gaspariunas@alchemab.com](mailto:aretas.gaspariunas@alchemab.com).
- Pull requests are welcome.

---

## Citing

If you publish results produced with GRACER, please cite the germline databases you built against:

- **IMGT/GENE-DB** (presets `antibody`, `tcr`, `vhh`, `vertebrate`): Giudicelli, V., Chaume, D. & Lefranc, M.-P. (2005). IMGT/GENE-DB: a comprehensive database for human and mouse immunoglobulin and T cell receptor genes. *Nucleic Acids Research*, 33(suppl_1), D256–D261. [https://doi.org/10.1093/nar/gki010](https://doi.org/10.1093/nar/gki010)
- **IMGT/V-QUEST reference directory** (presets `vnar`, `vertebrate`): Brochet, X., Lefranc, M.-P. & Giudicelli, V. (2008). IMGT/V-QUEST: the highly customized and integrated system for IG and TR standardized V-J and V-D-J sequence analysis. *Nucleic Acids Research*, 36(Web Server), W503–W508. [https://doi.org/10.1093/nar/gkn316](https://doi.org/10.1093/nar/gkn316)
- **OGRDB** (`ogrdb` source in a build config): Lees, W.D., Peres, A., Klein, V., Amos, N. *et al.* (2026). The current landscape of adaptive immune receptor genomic and repertoire data: OGRDB and VDJbase. *Nucleic Acids Research*, 54(D1), D932–D937. [https://doi.org/10.1093/nar/gkaf1094](https://doi.org/10.1093/nar/gkaf1094)

and the tools GRACER builds on:

- **ANARCI** (numbering-scheme rules): Dunbar, J. & Deane, C.M. (2016). ANARCI: antigen receptor numbering and receptor classification. *Bioinformatics*, 32(2), 298–300. [https://doi.org/10.1093/bioinformatics/btv552](https://doi.org/10.1093/bioinformatics/btv552)
- **HMMER** and **pyHMMER** (default `hmmer` backend): Eddy, S.R. (2011). Accelerated Profile HMM Searches. *PLOS Computational Biology*, 7(10), e1002195. [https://doi.org/10.1371/journal.pcbi.1002195](https://doi.org/10.1371/journal.pcbi.1002195); Larralde, M. & Zeller, G. (2023). pyHMMER: a Python library binding to HMMER for efficient sequence analysis. *Bioinformatics*, 39(5), btad214. [https://doi.org/10.1093/bioinformatics/btad214](https://doi.org/10.1093/bioinformatics/btad214)

---

## Acknowledgements

Germline sequences are fetched at build time from [OGRDB](https://ogrdb.airr-community.org) (Open Germline Receptor Database) and [IMGT/GENE-DB](https://www.imgt.org/genedb/), the latter via the [JamieHeather/genedb-releases](https://github.com/JamieHeather/genedb-releases) archive maintained by Jamie Heather. The `vnar` and `vertebrate` presets use shark FASTAs from the [IMGT/V-QUEST reference directory](https://www.imgt.org/download/V-QUEST/IMGT_V-QUEST_reference_directory/) via [aretasg/vquest-releases](https://github.com/aretasg/vquest-releases), a companion archive that mirrors V-QUEST weekly so historical releases stay pinnable. As of 1 July 2026, IMGT® is an [ELIXIR Core Data Resource](https://elixir-europe.org/platforms/data/core-data-resources) and its data are provided under the [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) licence to both public and private users. `gracer db build` prints an attribution reminder for each source it used; see [Citing](#citing) for the references.

GRACER began from the code of [ANARCI](https://github.com/oxpig/ANARCI) (Dunbar & Deane, 2016) at commit [79f6c57](https://github.com/oxpig/ANARCI/commit/79f6c575056dedef86cb8f405ebb039197923eec) and has since been heavily rewritten. The numbering-scheme rules (IMGT/Chothia/Kabat/Martin/AHo), CDR-junction insertion smoothing and HMM domain parsing are still adapted from it under BSD 3-Clause; per-file `Attribution:` docstrings in the source name the exact functions. See [LICENSE.ANARCI](LICENSE.ANARCI) for the upstream licence and copyright.

---

## Licence

GRACER is MIT-licensed. See [LICENSE](LICENSE). The parts adapted from ANARCI remain under BSD 3-Clause; see [LICENSE.ANARCI](LICENSE.ANARCI).
