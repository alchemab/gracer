# IgBLAST Engines

GRACER can route through [NCBI IgBLAST](https://ncbi.github.io/igblast/) instead of the HMM pipeline. IgBLAST performs V/J/D assignment and FWR/CDR annotation in a single pass and supports both amino-acid (`--backend igblastp`) and nucleotide (`--backend igblastn`) input.

## Prerequisites

1. Install [NCBI IgBLAST](https://ncbi.github.io/igblast/) and [NCBI BLAST+](https://blast.ncbi.nlm.nih.gov/doc/blast-help/downloadblastdata.html) so that `igblastp`, `igblastn`, and `makeblastdb` are on your PATH:

```sh
conda install bioconda::igblast==1.22.0 bioconda::blast==2.16.0
```

2. Build the databases — `gracer db build` automatically builds the IgBLAST BLAST databases alongside the HMM database when `makeblastdb` is available:

```bash
gracer db build --preset antibody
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
gracer sequences.faa --backend igblastp --regions --restrict-species "Homo sapiens"
```

The Python API still exposes the two engines as separate boolean flags (see below); the single `--backend` value at the CLI simplifies the flag surface without touching the underlying calls.

```python
from gracer import number

# Amino-acid input via igblastp
results = number(aa_sequences, backend="igblastp")

# Nucleotide input via igblastn
results = number(nt_sequences, backend="igblastn")
```

igblastn does not number. To number nucleotide reads, take IgBLAST's translation (`translation` on the result, the `sequence_aa` column in the output) and pass it to `hmmer` or `nw`:

```python
nt = number(nt_sequences, backend="igblastn")
aa = [(r.sequence_id, r.translation) for r in nt if r.translation]
results = number(aa, assign_germline=True)
```

The translation runs from the V start in the V frame to the end of the read, so a 5′ leader is dropped and a 3′ constant region is kept. A read with a frameshift translates out of frame past the indel and will usually not number.

---

## Differences from the HMM pipeline

| | HMM pipeline | igblastp | igblastn |
| --- | --- | --- | --- |
| Input | Amino acid | Amino acid | Nucleotide |
| Per-residue IMGT numbering | Yes | No | No |
| Multi-domain detection | Yes (hmmer backend) | No | No |
| Numbering schemes | All | — | — |
| FWR/CDR annotation | From IMGT positions | IgBLAST's own V annotation for `-organism`; no CDR3 | IgBLAST's own V annotation for `-organism`; CDR3, FWR4 and junction end from the J auxiliary file the build writes |
| External binary required | No | `igblastp` | `igblastn` |
