<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/alchemab/gracer/master/docs/assets/gracer-logo-dark.svg">
    <img alt="GRACER" src="https://raw.githubusercontent.com/alchemab/gracer/master/docs/assets/gracer-logo.svg" width="360">
  </picture>
</p>

# GRACER: Germline-Resolved Adaptive receptor Characterization Engine for Repertoires

[![PyPI](https://img.shields.io/pypi/v/gracer.svg?logo=pypi&style=flat-square&maxAge=3600)](https://pypi.org/project/gracer/)
[![Bioconda](https://img.shields.io/conda/vn/bioconda/gracer.svg?logo=anaconda&label=bioconda&style=flat-square&maxAge=3600)](https://anaconda.org/bioconda/gracer)
[![bio.tools](https://img.shields.io/badge/bio.tools-gracer-blue.svg?style=flat-square)](https://bio.tools/gracer)
[![nf-core modules](https://img.shields.io/badge/nf--core-modules-24B064.svg?style=flat-square)](https://github.com/nf-core/modules/tree/master/modules/nf-core/gracer)
[![Python Versions](https://img.shields.io/pypi/pyversions/gracer.svg?logo=python&style=flat-square&maxAge=3600)](https://pypi.org/project/gracer/)
[![CI](https://img.shields.io/github/actions/workflow/status/alchemab/gracer/ci.yml?branch=master&logo=github&style=flat-square&maxAge=300&label=CI)](https://github.com/alchemab/gracer/actions/workflows/ci.yml)
[![Coverage](https://img.shields.io/codecov/c/gh/alchemab/gracer?logo=codecov&style=flat-square&maxAge=3600)](https://codecov.io/gh/alchemab/gracer)
[![License](https://img.shields.io/badge/license-MIT-blue.svg?style=flat-square)](LICENSE)
[![mypy: strict](https://img.shields.io/badge/mypy-strict-blue.svg?style=flat-square)](https://mypy.readthedocs.io/en/stable/command_line.html#cmdoption-mypy-strict)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json&style=flat-square)](https://github.com/astral-sh/ruff)
[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.24684485-blue.svg?style=flat-square)](https://doi.org/10.5281/zenodo.24684485)
[![Docs](https://img.shields.io/badge/docs-alchemab.github.io%2Fgracer-blue.svg?style=flat-square)](https://alchemab.github.io/gracer/)
[![Open in Colab](https://img.shields.io/badge/Open%20in-Colab-F9AB00.svg?logo=googlecolab&style=flat-square)](https://colab.research.google.com/github/alchemab/gracer/blob/master/examples/quickstart.ipynb)

Numbers antibody, TCR, camelid VHH and shark VNAR variable domains, calls their germline genes and writes AIRR-style output, in one pass. **Documentation: <https://alchemab.github.io/gracer/>**

Takes amino-acid or nucleotide sequences (`--nucleotide`, [nucleotide input](docs/nucleotide-input.md)).

- **Numbering** in IMGT, Chothia, Kabat, Martin and AHo, with CDR/FWR regions under any of seven CDR definitions (IMGT, Kabat, Chothia, legacy Chothia, AbM, Contact and North), for every domain of a construct (scFv, bispecific, tandem)
- **Germline calls with mutations**: V, J, D and C genes with identities and per-position mutations, against IMGT, OGRDB or your own germline database
- **Reproducible by design**: every result carries a record of the GRACER version, options and germline database that made it, so anyone can rebuild that exact database from the result alone, verified by hash ([how](#reproducing-a-result))
- **AIRR rearrangement output** as TSV, CSV or Parquet, or a pandas DataFrame; `--airr-strict` writes every required column so files pass AIRR validation
- **Ready for Change-O**: output from nucleotide sequences goes straight into [Change-O](docs/changeo.md), over ten times faster than IgBLAST
- **Fast at repertoire scale**: up to ~43,000 sequences per second on a 10-core laptop, 52× faster than ANARCI, in about 1 GB of memory whatever the input size ([benchmarks](docs/performance.md#benchmarks))
- **Nothing else to install**: HMMER runs inside Python through [pyhmmer](https://pyhmmer.readthedocs.io); [IgBLAST](docs/igblast.md) is optional
- **Structures and ML**: renumber PDB/mmCIF files, and encode numbered sequences or language-model embeddings on a common position axis

---

## Installation

```bash
pip install gracer                                 # Python 3.12 to 3.14
conda install -c conda-forge -c bioconda gracer   # or from Bioconda
```

GRACER runs on glibc Linux (x86_64 and arm64) and Apple-silicon macOS. Intel macOS and musl Linux (Alpine) have no numba wheels, so the install fails there. On Windows, use [WSL2](https://learn.microsoft.com/windows/wsl/install).

Then build a germline database, needed once per environment before numbering:

```bash
gracer db build --preset antibody                       # human IG (IGH, IGK, IGL) from IMGT/GENE-DB
gracer db build --preset tcr                            # human TCR (TRA, TRB, TRG, TRD)
gracer db build --preset vhh                            # alpaca IGH
gracer db build --preset vnar                           # shark VNAR (IMGT scheme only)
gracer db build --preset vertebrate                     # an IG panel across vertebrate clades, for mixed-origin data
gracer db build --preset antibody --preset tcr --force  # combine presets; --force replaces an existing database
gracer db build --preset antibody --species "Rattus norvegicus"  # any species, from whichever source has it
gracer db add --species "Macaca mulatta"                # add to the installed database
```

Presets and species requests download a pinned [IMGT/GENE-DB](https://www.imgt.org/genedb/) or IMGT/V-QUEST release, or [OGRDB](https://ogrdb.airr-community.org)'s newest germline sets (the lockfile records which); `gracer db list-species` lists the species. For strains, pinned releases, filters or your own germlines, write a build config: see [Customising the build](docs/build-config.md).

The database lives inside the installed package and survives upgrades. To keep it elsewhere (a read-only install, or one database shared by several environments), set `GRACER_DB_DIR` wherever you build and wherever you run GRACER:

```bash
export GRACER_DB_DIR=~/.local/share/gracer/db
```

`gracer validate` checks the install end to end. After a major GRACER upgrade, GRACER tells you how to rebuild the database from the same germline releases ([Upgrading GRACER](docs/build-config.md#upgrading-gracer)).

### Docker

Each release publishes an image to the GitHub Container Registry, tagged with the version and `latest`. The steps match a pip install's: install, build a database, run:

```bash
docker pull ghcr.io/alchemab/gracer
alias gracer='docker run --rm --user "$(id -u):$(id -g)" -v gracer-db:/db -v "$PWD":/data ghcr.io/alchemab/gracer'

gracer db build --preset antibody   # or any `gracer db` command above
gracer annotate sequences.fasta --scheme chothia --assign-germline
```

The database lives in the `gracer-db` volume, so it is kept between runs and through image upgrades, as with pip.

`-v "$PWD":/data` lets GRACER read and write files in the current directory. `--user` makes the output files yours rather than root's; keep the same `--user` for every run, since the database in the volume belongs to whoever built it.

`docker pull` again to update; for a reproducible setup, pin a release in both lines (`ghcr.io/alchemab/gracer:<version>`). To build the image yourself from a clone, run `docker build -t gracer .` and use `gracer` as the image name in the alias.

### Nextflow (nf-core)

Two [nf-core modules](https://github.com/nf-core/modules/tree/master/modules/nf-core/gracer) wrap GRACER for Nextflow pipelines: `gracer/dbbuild` builds a database and its lockfile, and `gracer/annotate` writes the AIRR table from that database.

```bash
nf-core modules install gracer/dbbuild
nf-core modules install gracer/annotate
```

---

## Quick start

To try GRACER without installing it, open the [quickstart notebook in Colab](https://colab.research.google.com/github/alchemab/gracer/blob/master/examples/quickstart.ipynb). It numbers therapeutic antibodies, an OAS repertoire from amino-acid and nucleotide sequences, and a PDB structure, and shows how to make the analysis reproducible with the database lockfile.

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

### Reproducing a result

Every output comes with a run record (`<outfile>.gracer.yml`) that doubles as a build config. Hand someone your results and they can rebuild the exact germline database behind them:

```bash
gracer db build --build-config results.tsv.gracer.yml   # same germlines, checked against the recorded hashes
```

See [Lockfiles](docs/build-config.md#lockfiles) for sharing a database on its own, offline rebuilds and upgrades.

---

## Documentation

The documentation is also published as a site: <https://alchemab.github.io/gracer/>.

| Topic | File |
| --- | --- |
| CLI reference | [docs/cli-reference.md](docs/cli-reference.md) |
| Python API reference | [docs/python-api.md](docs/python-api.md) |
| Numbering schemes | [docs/numbering-schemes.md](docs/numbering-schemes.md) |
| Customising the build | [docs/build-config.md](docs/build-config.md) |
| Output format (AIRR TSV columns, conformance scope) | [docs/output-format.md](docs/output-format.md) |
| IgBLAST | [docs/igblast.md](docs/igblast.md) |
| Using GRACER with Change-O | [docs/changeo.md](docs/changeo.md) |
| Score thresholds | [docs/score_threshold_calibration.md](docs/score_threshold_calibration.md) |
| Performance and benchmarks | [docs/performance.md](docs/performance.md) |
| How it works | [docs/how_it_works.md](docs/how_it_works.md) |

---

## Support

GRACER is maintained by Alchemab Therapeutics as time permits, without a guaranteed level of support. We prioritise fixing bugs, especially ones that give wrong numbering or germline calls, and will also try to answer questions, improve the documentation and consider suggested features.

- Report a bug, ask a question or suggest a feature by [opening an issue](https://github.com/alchemab/gracer/issues) (preferred). For a bug, include `gracer --version`, the `gracer db info` output, the command and a sequence that shows the problem.
- [Pull requests](https://github.com/alchemab/gracer/pulls) are welcome; see [CONTRIBUTING.md](CONTRIBUTING.md) for the development setup, including running the development version from a clone.

---

## Citing

If you use GRACER, please cite the preprint:

> Gaspariūnas, A., Zajdel, M., Revale, S., Ginn, J., Krasik, S., Armean, I.M., Brocks, D., Toboso-Navasa, A., Dobson, H. & Galson, J.D. GRACER: fast, reproducible HMM-based numbering of antibody and T-cell receptor sequences. *bioRxiv* (2026). <https://doi.org/10.64898/2026.11.30.770188>

To cite a specific release of the software, use its Zenodo DOI ([all versions](https://doi.org/10.5281/zenodo.24684485)).

Please also cite the germline databases you built against:

- [IMGT/GENE-DB](https://doi.org/10.1093/nar/gki010) (presets `antibody`, `tcr`, `vhh`, `vertebrate`): Giudicelli, V., Chaume, D. & Lefranc, M.-P. (2005). *Nucleic Acids Research* 33, D256–D261.
- [IMGT/V-QUEST](https://doi.org/10.1093/nar/gkn316) reference directory (presets `vnar`, `vertebrate`): Brochet, X., Lefranc, M.-P. & Giudicelli, V. (2008). *Nucleic Acids Research* 36, W503–W508.
- [OGRDB](https://doi.org/10.1093/nar/gkaf1094) (`ogrdb` source in a build config): Lees, W.D. *et al.* (2026). *Nucleic Acids Research* 54, D932–D937.

and the HMM tools behind both numbering backends and the database build:

- [HMMER](https://doi.org/10.1371/journal.pcbi.1002195): Eddy, S.R. (2011). *PLOS Computational Biology* 7, e1002195.
- [pyHMMER](https://doi.org/10.1093/bioinformatics/btad214): Larralde, M. & Zeller, G. (2023). *Bioinformatics* 39, btad214.

---

## Acknowledgements

Germline sequences are fetched at build time from [OGRDB](https://ogrdb.airr-community.org) (Open Germline Receptor Database) and [IMGT/GENE-DB](https://www.imgt.org/genedb/), the latter via the [JamieHeather/genedb-releases](https://github.com/JamieHeather/genedb-releases) archive maintained by Jamie Heather. The `vnar` and `vertebrate` presets use shark FASTAs from the [IMGT/V-QUEST reference directory](https://www.imgt.org/download/V-QUEST/IMGT_V-QUEST_reference_directory/) via [aretasg/vquest-releases](https://github.com/aretasg/vquest-releases), a companion archive that mirrors V-QUEST weekly so historical releases stay pinnable. As of 1 July 2026, IMGT® is an [ELIXIR Core Data Resource](https://elixir-europe.org/platforms/data/core-data-resources) and its data are provided under the [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) licence to both public and private users. `gracer db build` prints an attribution reminder for each source it used; see [Citing](#citing) for the references.

GRACER began from the code of [ANARCI](https://github.com/oxpig/ANARCI) ([Dunbar & Deane, 2016](https://doi.org/10.1093/bioinformatics/btv552)) at commit [79f6c57](https://github.com/oxpig/ANARCI/commit/79f6c575056dedef86cb8f405ebb039197923eec) and has since been rewritten; no ANARCI code remains. Where the scheme publications leave a choice open (gap orders for CDR lengths they never observed, where an insertion goes), GRACER keeps ANARCI's conventions, and ANARCI's numbering remains the reference GRACER's is tested against.

---

## Licence

GRACER is MIT-licensed. See [LICENSE](LICENSE).
