![GRACER](assets/gracer-logo.svg#only-light){ width="360" }
![GRACER](assets/gracer-logo-dark.svg#only-dark){ width="360" }

# Germline-Resolved Adaptive receptor Characterization Engine for Repertoires

GRACER numbers antibody, TCR, camelid VHH and shark VNAR variable domains, calls their germline genes and writes AIRR-style output, in one pass.

- **Numbering** in IMGT, Chothia, Kabat, Martin and AHo, with CDR/FWR regions under seven CDR definitions, for every domain of a construct (scFv, bispecific, tandem).
- **Germline calls**: V and J (D and C optional), against a database built from pinned IMGT/GENE-DB, OGRDB or IMGT/V-QUEST releases, or your own FASTA, and reproducible from a lockfile.
- **AIRR rearrangement output** as TSV, CSV or Parquet, or a pandas DataFrame.
- **Fast, bounded memory**, with no external binaries: HMMER3 runs in-process through pyhmmer.
- **Structures**: renumber PDB/mmCIF files.

## Install

```bash
pip install gracer                    # Python 3.12 to 3.14
gracer db build --preset antibody     # once per environment: human IG germlines
```

gracer runs on glibc Linux (x86_64 and arm64) and Apple-silicon macOS; on Windows, use WSL2. Other presets (`tcr`, `vhh`, `vnar`, `vertebrate`), species and custom germlines are covered in [Customising the build](build-config.md).

## Quick start

```bash
gracer annotate sequences.fasta                                  # writes sequences_gracer_output.tsv
gracer annotate sequences.fasta -s kabat -a -r -o numbered.csv   # Kabat, germline calls, regions
gracer renumber 1fvc.cif -s chothia -o 1fvc_chothia.pdb          # renumber a structure
```

```python
from gracer import number

results = number(sequences, scheme="imgt", assign_germline=True, species=["Homo sapiens"])
df = results.to_pandas()
```

## Where next

| To | Read |
| --- | --- |
| See every command and option | [CLI reference](cli-reference.md) |
| Use gracer from Python | [Python API](python-api.md) |
| Choose a numbering scheme or CDR definition | [Numbering schemes](numbering-schemes.md) |
| Understand the output columns | [Output format](output-format.md) |
| Number nucleotide reads | [Nucleotide input](nucleotide-input.md) |
| Build a database for other species or germlines | [Customising the build](build-config.md) |
| Learn how the pipeline works | [How it works](how_it_works.md) |
| Compare speed and accuracy with other tools | [Performance](performance.md) |

## Citing

If you use GRACER, please cite the preprint:

> Gaspariūnas, A., Zajdel, M., Revale, S., Ginn, J., Krasik, S., Armean, I.M., Brocks, D., Toboso-Navasa, A., Dobson, H. & Galson, J.D. GRACER: fast, reproducible HMM-based numbering of antibody and T-cell receptor sequences. *bioRxiv* (2026). <https://doi.org/10.64898/2026.11.30.770188>

The [README](https://github.com/alchemab/gracer#citing) lists the germline databases and tools to cite alongside it.
