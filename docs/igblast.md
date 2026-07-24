# IgBLAST Engines

GRACER can route through [NCBI IgBLAST](https://ncbi.github.io/igblast/) instead of the HMM pipeline. IgBLAST performs V/J/D assignment and FWR/CDR annotation in a single pass and supports both amino-acid (`--backend igblastp`) and nucleotide (`--backend igblastn`) input.

## Prerequisites

1. Install [NCBI IgBLAST](https://ncbi.github.io/igblast/) and [NCBI BLAST+](https://blast.ncbi.nlm.nih.gov/doc/blast-help/downloadblastdata.html) so that `igblastp`, `igblastn`, and `makeblastdb` are on your PATH:

```sh
conda install bioconda::igblast==1.22.0 bioconda::blast==2.16.0
```

2. Build the databases — `gracer --build` automatically builds the IgBLAST BLAST databases alongside the HMM database when `makeblastdb` is available:

```bash
gracer --build
```

This produces two sets of BLAST databases inside the package data directory:

- `igblast/` — protein databases for `--backend igblastp`
- `igblast_nt/` — nucleotide databases for `--backend igblastn`

---

## Usage

```bash
# Amino-acid input
gracer sequences.faa --backend igblastp

# Nucleotide input
gracer sequences.fna --backend igblastn

# With region annotation and species restriction
gracer sequences.faa --backend igblastp --annotate-regions --restrict-species "Homo sapiens"
```

The Python API still exposes the two engines as separate boolean flags (see below); the single `--backend` value at the CLI simplifies the flag surface without touching the underlying calls.

```python
from gracer import run_gracer

# Amino-acid input via igblastp
results = run_gracer(aa_sequences, igblastp=True)

# Nucleotide input via igblastn
results = run_gracer(nt_sequences, igblastn=True)
```

---

## Differences from the HMM pipeline

| | HMM pipeline | igblastp | igblastn |
| --- | --- | --- | --- |
| Input | Amino acid | Amino acid | Nucleotide |
| Per-residue IMGT numbering | Yes | No | No |
| Multi-domain detection | Yes (hmmer backend) | No | No |
| Numbering schemes | All | — | — |
| FWR/CDR annotation | From IMGT positions | From IgBLAST auxiliary file | From IgBLAST auxiliary file |
| External binary required | No | `igblastp` | `igblastn` |
