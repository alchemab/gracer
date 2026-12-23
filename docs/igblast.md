# IgBLAST Backends

GRACER can hand alignment to [NCBI IgBLAST](https://ncbi.github.io/igblast/) instead of its own HMM pipeline: `--backend igblastp` for amino-acid input and `--backend igblastn` for nucleotide input. IgBLAST calls germline genes and annotates regions in one pass, against the same germline database GRACER builds, and the output has the same AIRR columns as the other backends; `igblastn` adds IgBLAST's nucleotide alignments, CIGAR strings and junction ([output format](output-format.md#airr-conformance)). Use it when you want IgBLAST's calls, or nucleotide-level ones; for per-position numbering use `hmmer` or `nw`.

## Setup

1. Install IgBLAST and BLAST+ so that `igblastp`, `igblastn`, `makeblastdb` and `blastdb_aliastool` are on your PATH:

   ```bash
   conda install bioconda::igblast==1.22.0 bioconda::blast==2.16.0
   ```

   GRACER starts every BLAST+ and IgBLAST tool in a private empty directory, so a `<tool>.ini`, `.ncbirc` or `internal_data` in the directory you run from is never read. IgBLAST then finds its `internal_data` through `IGDATA`, which the bioconda package sets; with a manual install, set `IGDATA` to the IgBLAST directory that holds `internal_data`. The tools see only `PATH` (absolute entries), `HOME`, `TMPDIR`, the locale variables, `IGDATA`, `NCBI` and `NCBI_CONFIG_PATH` from your environment.

2. Build (or rebuild) the database with them on your PATH. `gracer db build` then also writes the BLAST databases: `igblast/` (protein, for `igblastp`) and `igblast_nt/` (nucleotide, for `igblastn`). For a database you already have, rebuild it from its own lockfile, which keeps everything it holds:

   ```bash
   gracer db export-lock installed.lock.yml
   gracer db build --build-config installed.lock.yml --force
   ```

   A first database is built as usual, e.g. `gracer db build --preset antibody`. (`--preset antibody --force` on an installed database replaces it with human IG alone.)

   To run IgBLAST yourself on these databases, for Change-O or another AIRR pipeline, see [Nucleotide germlines for other tools](build-config.md#nucleotide-germlines-for-other-tools). It covers the IMGT-gapped germline FASTA that every build writes beside them.

## Usage

```bash
gracer annotate sequences.faa --backend igblastp --restrict-species "Homo sapiens"
gracer annotate sequences.fna --backend igblastn --restrict-species "Homo sapiens"
```

```python
from gracer import number

results = number(aa_sequences, backend="igblastp", species=["Homo sapiens"])
results = number(nt_sequences, backend="igblastn", species=["Homo sapiens"])
```

**Pass the species.** With `--restrict-species` / `species=`, IgBLAST searches only that species' germlines, which is faster on a multi-species database and keeps every V, D and J call in that species. Without it, every species in the database competes. The species also sets IgBLAST's `-organism` (human, mouse, rat, rabbit, rhesus monkey; human otherwise). IgBLAST's time grows with the size of its germline database even when the search is restricted, so a database built for the species you analyse is fastest.

**Numbering nucleotide sequences.** `igblastn` does not number. `--nucleotide` on `hmmer` or `nw` numbers nucleotide sequences directly, translating each in its best frame ([nucleotide-input.md](nucleotide-input.md)); it needs no IgBLAST and handles multi-domain constructs, but numbers a frameshifted read in one frame. To number IgBLAST's own translation instead (`translation` on the result, `sequence_aa` in the output), pass it to `hmmer` or `nw`:

```python
nt = number(nt_sequences, backend="igblastn", species=["Homo sapiens"])
results = number([r.translation or "" for r in nt], assign_germline=True)
```

A sequence with no translation comes out as an unannotated row, so `results[i]` is still sequence `i`.

The translation runs from the V start, in the V frame, to the end of the sequence: a 5′ leader is dropped and a 3′ constant region kept. A sequence with a frameshift translates out of frame past the indel and will usually not number.

**Alignment ends.** GRACER runs `igblastn` with `-extend_align5end -extend_align3end`, which extend the V alignment to the germline's 5′ end and the J alignment to its 3′ end, as far as the read reaches. `igblastp` gets `-extend_align5end`; its J is a plain BLAST hit the flag does not reach, so GRACER extends that hit over the J germline's last residues itself, as far as the sequence reaches. IgBLAST's alignments are local, so without them a mismatch in the first or last codons, from somatic mutation or an allele the database lacks, ends the alignment early, and FR1 or FR4 loses those residues. On 1,600 productive full-length 10x contigs (`vdj_v1_hs_pbmc3`) this happened on 1.1% of heavy, 3.9% of kappa and 1.4% of lambda chains without the flags, more often the more mutated the V, and on none with them; calls, CDRs and junctions did not change. The flags move `v_sequence_start`, `v_germline_start`, `j_sequence_end`, `j_germline_end`, `sequence_alignment`, `germline_alignment`, the CIGARs, identities and mismatch counts to cover the extended ends, including a J alignment one nucleotide short of the codon split at the J–C splice, as on 2–11% of those contigs. `complete_vdj`, IgBLAST's flag for alignments reaching both germline ends, turned `T` on 68 of the sample's 2,059 contigs. On `igblastp`, with the same contigs' domains as protein, FR1 lost residues on 0.6–0.8% per locus and FR4 on up to 1.3% before, and on none after, with no V call or CDR3 changed; the J mismatch count still covers the BLAST alignment only.

**Region boundaries on `igblastn`.** IgBLAST places FWR1 to FWR3 from its own annotation of `-organism`'s V genes, which it ships for five species (human, mouse, rat, rabbit, rhesus monkey); GRACER passes `human` for every other species, whose boundaries then come from the closest human V. A build therefore also writes `igblast_nt/internal_data.ndm.imgt`, each V's FWR1–FWR3 from the database's own IMGT gapping, and `igblastn` runs with it as `-custom_internal_data`. On germline reads of every pig, cow, sheep and dog IG and TR V gene (1,759, as many reads), FWR1 to FWR3 all matched the V's IMGT gapping on 80–92% per species without it and on all with it (the file is that gapping, so this shows IgBLAST follows it), and the junction ran Cys 104 to Trp/Phe 118 on 1,744 without it and 1,758 with it. On 19,442 human 10x reads it changed the regions of 2, each with an indel in a CDR, and no call or junction. IgBLAST drops the J call, regions and junction of a V missing from the file, so the build writes it only when every V has an annotation, and otherwise says which do not; a database built before it runs as before until rebuilt.

**CDR3 on `igblastp`.** IgBLAST places CDR3 from the V germline's first CDR3 residues (IGHV's `AR`/`AK` at IMGT 105–106). When those are mutated or junctional, the protein V alignment stops at Cys 104 and IgBLAST reports no CDR3; GRACER then starts CDR3 after that Cys. This was 3.2% of 10x heavy chains (366 of 11,508, OAS Jaffe 1279051, as protein), which had come out with no CDR3, FWR4 or junction; the CDR3 so placed matched IgBLAST's nucleotide one on all but one. A V alignment that stops before Cys 104 still leaves CDR3 and FWR4 empty.

## Compared with the HMM backends

| | `hmmer` / `nw` | `igblastp` | `igblastn` |
| --- | --- | --- | --- |
| Input | Amino acid, or nucleotide with `--nucleotide` | Amino acid | Nucleotide |
| Per-position numbering, schemes | Yes, all five | No | No |
| Multi-domain constructs | Yes | No (one domain per sequence) | No |
| Germline calls | V, J, D, C | V, J | V, D, J, with nucleotide identities |
| Regions | From the numbering, any CDR definition | IgBLAST's V annotation for `-organism`; CDR3, FWR4 and junction from the J hit's W/F-G-x-G motif, ending at the J germline's end | IgBLAST's annotation; CDR3, FWR4 and junction from the J auxiliary file the build writes |
| Nucleotide AIRR fields | `sequence`, `rev_comp`, `junction` with `--nucleotide`; no alignments | None | `sequence`, `rev_comp`, `sequence_alignment`, `germline_alignment`, CIGARs and `junction`, from IgBLAST |
| Scores | Bit-score / NW score | BLAST bit-score and e-value of the V hit | IgBLAST's `v_score` and `v_support`: nucleotide bit-score and e-value of the V alignment |
| External binaries | None | `igblastp` | `igblastn` |

Options that act on numbering (`--scheme`, `--cdr-definition`, `--score-threshold`, `--fill-fwr1`, `--mutations`) are ignored by the igblast backends.
