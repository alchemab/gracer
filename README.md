# GRACER: Germline-Resolved Adaptive receptor Characterization Engine for Repertoires

- **Declarative and versioned germline build pipeline**: driven by a single `build_config.yml`; downloads from IMGT/GENE-DB (default), OGRDB and the IMGT/V-QUEST reference directory, or takes your own FASTA
- **Build presets**: `gracer db build --preset {antibody,tcr,vhh,vnar,vertebrate}` for frictionless TCR, VHH, shark VNAR and mixed-species database builds without writing a config
- **AIRR-schema-conformant TSV (amino-acid subset)**: output follows the [AIRR Community rearrangement schema](https://docs.airr-community.org/en/stable/datarep/rearrangements.html) for the amino-acid-derivable fields. See [docs/output-format.md](docs/output-format.md#airr-conformance-note).
- **No external binaries**: HMM operations use [pyhmmer](https://pyhmmer.readthedocs.io); no HMMER3 or muscle installation required
- **Two alignment backends**: `hmmer` (the default; profile HMMs scanned with pyhmmer) and `nw` (a profile Needleman-Wunsch aligner over the same germline profiles, compiled with numba), which is faster. Both number multi-domain constructs such as scFvs
- **IgBLAST**: `--backend igblastp` (amino-acid input) and `--backend igblastn` (nucleotide input) route through [NCBI IgBLAST](https://ncbi.github.io/igblast/) for V/J/D assignment and FWR/CDR annotation in a single pass

---

## Installation

```bash
pip install gracer
```

After installing, build the germline HMM database (required before numbering):

```bash
gracer db build --preset antibody
```

The database lives inside the installed package and survives upgrades of gracer; each new environment starts without one. To keep it elsewhere (a read-only install, or one database shared by several environments), set `GRACER_DB_DIR` wherever you build and wherever you run gracer:

```bash
export GRACER_DB_DIR=~/.local/share/gracer/db
gracer db build --preset antibody
```

After a major gracer upgrade, gracer says so and gives the command that rebuilds the database from its own lockfile, with the same germline releases (see [Upgrading gracer](docs/build-config.md#upgrading-gracer)).

This downloads a pinned [IMGT/GENE-DB](https://www.imgt.org/genedb/) release (via the [JamieHeather/genedb-releases](https://github.com/JamieHeather/genedb-releases) archive) for *Homo sapiens* IG (IGH, IGK, IGL); add *Mus musculus* or other species with a build config. To use [OGRDB](https://ogrdb.airr-community.org) instead, for evidence-based curation and monotonic per-set version pinning, or the [IMGT/V-QUEST reference directory](https://www.imgt.org/download/V-QUEST/IMGT_V-QUEST_reference_directory/), for taxa GENE-DB does not carry (such as sharks), see [Customising the build](docs/build-config.md).

For TCR, VHH, or shark VNAR databases, use `--preset`:

```bash
gracer db build --preset tcr    # human + mouse TRA/B/G/D from IMGT/GENE-DB
gracer db build --preset vhh    # Vicugna pacos IGH from IMGT/GENE-DB
gracer db build --preset vnar   # Chondrichthyes IGH from IMGT/V-QUEST reference (imgt scheme only)
gracer db build --preset vertebrate   # IG panel across vertebrate clades, for mining mixed-origin data
gracer db build --preset antibody --preset tcr --preset vhh    # combined
```

See [Customising the build](docs/build-config.md) for full source/species control.

### Docker

[Dockerfile](Dockerfile) and [docker-compose.yml](docker-compose.yml) build the image and run `gracer db build --preset antibody` during the image build step:

```bash
docker compose build
docker compose run --rm gracer sequences.fasta --scheme chothia --assign-germline
```

---

## Quick start

**Number sequences from a file:**

```bash
gracer sequences.fasta                      # FASTA (.fa/.fasta/.faa/.fna, optionally .gz)
gracer repertoire.tsv                       # AIRR TSV, CSV or Parquet with a sequence_aa column
gracer table.csv --sequence-column heavy    # any other column name
cat sequences.fasta | gracer -o - > out.tsv # stdin to stdout
```

Output is written next to the input as `<input>_gracer_output.tsv` (AIRR-schema-conformant), e.g. `sequences_gracer_output.tsv`. Override with `--outfile`; the extension picks the format: `.tsv`, `.csv` (either optionally `.gz`) or `.parquet`.

**Number sequences in Python:**

```python
from gracer import number

sequences = [
    "QVQLVQSGVEVKKPGASVKVSCKASGYTFTNYYMYWVRQAPGQGLEWMGGINPSNGGTNFNEKFKNRVTLTTDSSTTTAYMELKSLQFDDTAVYYCARRDYRFDMGFDYWGQGTTVTVSS",
    "DIEIVLTQSPATLSLSPGERATLSCRASKGVSTSGYSYLHWYQQKPGQAPRLLIYLASYLESGVPARFSGSGSGTDFTLTISSLEPEDFAVYYCQHSRDLPLTFGGGTKVEIK",
]

results = number(sequences, scheme="imgt", assign_germline=True, assign_d_gene=True)
df = results.to_pandas()
```

**Renumber a structure (PDB / mmCIF) to Chothia, Kabat, IMGT, ...:**

```bash
gracer renumber 1fvc.cif -s chothia -o 1fvc_chothia.pdb
```

**Reproducible germline databases:**

```bash
# Export the lockfile of this database
gracer db export-lock

# Collaborators can reproduce the identical database with:
gracer db build --build-config gracer-build.lock.yml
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
| Performance, backends, and benchmark | [docs/performance.md](docs/performance.md) |
| How it works (internals) | [docs/how_it_works.md](docs/how_it_works.md) |

---

## References

- Eddy, S.R. (2011). Accelerated Profile HMM Searches. *PLOS Computational Biology*, 7(10), e1002195. [https://doi.org/10.1371/journal.pcbi.1002195](https://doi.org/10.1371/journal.pcbi.1002195)
- Dunbar, J. & Deane, C.M. (2016). ANARCI: antigen receptor numbering and receptor classification. *Bioinformatics*, 32(2), 298–300. [https://doi.org/10.1093/bioinformatics/btv552](https://doi.org/10.1093/bioinformatics/btv552)
- Lees, W.D., Peres, A., Klein, V., Amos, N. *et al.* (2026). The current landscape of adaptive immune receptor genomic and repertoire data: OGRDB and VDJbase. *Nucleic Acids Research*, 54(D1), D932–D937. [https://doi.org/10.1093/nar/gkaf1094](https://doi.org/10.1093/nar/gkaf1094)
- Larralde, M. & Zeller, G. (2023). pyHMMER: a Python library binding to HMMER for efficient sequence analysis. *Bioinformatics*, 39(5), btad214. [https://doi.org/10.1093/bioinformatics/btad214](https://doi.org/10.1093/bioinformatics/btad214)

---

## Acknowledgements

Germline sequences are fetched at build time from [OGRDB](https://ogrdb.airr-community.org) (Open Germline Receptor Database) and [IMGT/GENE-DB](https://www.imgt.org/genedb/) via the [JamieHeather/genedb-releases](https://github.com/JamieHeather/genedb-releases) archive maintained by Jamie Heather. The `vnar` preset uses shark FASTAs from the [IMGT/V-QUEST reference directory](https://www.imgt.org/download/V-QUEST/IMGT_V-QUEST_reference_directory/) via the [aretasg/vquest-releases](https://github.com/aretasg/vquest-releases) archive, a sibling that mirrors V-QUEST weekly so historical releases stay pinnable. As of 1 July 2026, IMGT® is an [ELIXIR Core Data Resource](https://elixir-europe.org/platforms/data/core-data-resources) and its data are provided under the CC BY-4.0 licence to both public and private users. Please cite the databases you build against; GRACER prints attribution reminders at the end of each `gracer db build`.

GRACER began from the code of [ANARCI](https://github.com/oxpig/ANARCI) (Dunbar & Deane, 2016) at commit [79f6c57](https://github.com/oxpig/ANARCI/commit/79f6c575056dedef86cb8f405ebb039197923eec) and has since been heavily rewritten. The numbering-scheme rules (IMGT/Chothia/Kabat/Martin/Aho), CDR-junction insertion smoothing and HMM domain parsing are still adapted from it under BSD 3-Clause; per-file `Attribution:` docstrings in the source name the exact functions. See [LICENSE.ANARCI](LICENSE.ANARCI) for the upstream licence and copyright.

---

## Licence

GRACER is BSD 3-Clause. See [LICENSE](LICENSE).
