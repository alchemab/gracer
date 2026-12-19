# Using GRACER with Change-O

[Change-O](https://changeo.readthedocs.io/) defines clones and builds germlines from IgBLAST output. It takes two things from outside: an IgBLAST database, and IMGT-gapped nucleotide germlines whose alleles match it. A GRACER build provides both, for any species it can build, from pinned releases recorded in a lockfile. GRACER then adds what Change-O does not do: amino-acid numbering of the same reads.

Numbering, IgBLAST and Change-O then all read one database: the same release, filters, gapping and allele names. References prepared separately, even from the same source, can differ in any of these, and then the two tools' germline calls for a read cannot be compared.

## 1. Build the database

```bash
gracer db build --species "Mus musculus"      # or --preset, --build-config
gracer db export-lock my-project.lock.yml     # rebuilds exactly this database later
gracer db info                                # prints the database directory
```

The build needs BLAST+ and IgBLAST on `PATH` for its IgBLAST databases ([setup](igblast.md#setup)). The database directory then holds:

- `igblast_nt/`: the IgBLAST databases (`V`, `D`, `J`), the J auxiliary file and the V region annotation (`internal_data.ndm.imgt`);
- `germlines/gracer/<Species>/` and `germlines/source/<Species>/`: the same alleles as IMGT-gapped FASTA, one file per locus and gene type ([Nucleotide germlines for other tools](build-config.md#nucleotide-germlines-for-other-tools)).

Use `germlines/gracer/`. It differs from `source/` only where the build re-gapped a V set whose source gapping moves the conserved Cys off IMGT 104, and MakeDb rejects every read of such a set: on a 10x mouse T-cell sample, 825 of 826 TRA contigs failed MakeDb with IMGT's gapping, against 19 with GRACER's, and 4 once ORF genes were kept (below). These are the 826 TRA contigs of sample 401-1 (`401-1_vdjt_filtered_contig.fasta`, the TRA rows of `401-1_vdjt_filtered_contig_annotations.csv`) in [Zenodo 10725980](https://doi.org/10.5281/zenodo.10725980), run through the commands in section 2 with GRACER 1.4.0, IgBLAST 1.22.0 and Change-O 1.3.5, against `gracer db build --species "Mus musculus"` (IMGT/GENE-DB 2026-09-14) and the same build with ORFs kept.

Two build choices matter for repertoires:

- **ORF genes.** The default filters drop IMGT's ORF and pseudogene alleles. Some ORFs do rearrange: mouse TRAJ7 was 15 of those 826 TRA contigs, and without it IgBLAST called TRDJ1 and found no junction. To keep them, set `exclude_pseudogenes: false` under `filters:` in a build config ([Writing a build config](build-config.md#writing-a-build-config)).
- **One species per database.** Run outside GRACER, IgBLAST searches every species in the database. Build a database for the species you analyse.

## 2. Annotate with IgBLAST and MakeDb

```bash
DB=/path/printed/by/gracer-db-info
SP=Mus_musculus
igblastn -germline_db_V $DB/igblast_nt/V -germline_db_D $DB/igblast_nt/D -germline_db_J $DB/igblast_nt/J \
    -auxiliary_data $DB/igblast_nt/auxiliary.txt -organism mouse -ig_seqtype TCR -domain_system imgt \
    -extend_align5end -extend_align3end -custom_internal_data $DB/igblast_nt/internal_data.ndm.imgt \
    -outfmt '7 std qseq sseq btop' -query reads.fasta -out reads.fmt7
MakeDb.py igblast -i reads.fmt7 -s reads.fasta -r $DB/germlines/gracer/$SP --extended
```

- `-ig_seqtype` is `Ig` for antibodies, `TCR` for T-cell receptors.
- `-organism` is one IgBLAST ships (human, mouse, rat, rabbit, rhesus_monkey). For another species, pass `human`, as GRACER's own `igblastn` backend does; MakeDb takes the IMGT gapping from the germline files, not from it.
- `-extend_align5end -extend_align3end` extend the V and J alignments to the germline's ends. IgBLAST's alignments are local, so a mismatch in a read's first or last codons otherwise ends them early, and FWR1 or FWR4 loses those bases; GRACER's own `igblastn` backend passes them too ([alignment ends](igblast.md#usage)). On the 826 TRA contigs above they restored FWR4's end on 8 of the 807 MakeDb passes and changed no call, junction or pass count; mutated antibody reads lose ends far more often.
- `-custom_internal_data` gives IgBLAST each V's FWR1–FWR3 from the database's IMGT gapping, in place of the closest V of `-organism`'s, which is human's for a species IgBLAST does not ship ([region boundaries](igblast.md#usage)). Drop it for a database built before GRACER wrote the file. On the 826 TRA contigs above it changed the pass and fail counts of neither gapping, and one field of the 807 passes: `locus` on a TRDV1/TRAJ45 contig, from TRA to TRD.
- IgBLAST finds its `internal_data` through `IGDATA`, which the bioconda package sets.

GRACER's IgBLAST database names each allele with its species (`Mus_musculus_TRAV1*01`). Change-O reads the allele name out of that and finds it in the species directory, so the output carries IMGT allele names.

Or skip IgBLAST and MakeDb: `gracer annotate --nucleotide` writes the same columns, IMGT-gapped as MakeDb writes them ([AIRR alignment fields](nucleotide-input.md#airr-alignment-fields)), about 20 times faster than igblastn:

```bash
gracer annotate reads.fasta --nucleotide --assign-germline --assign-d-gene --regions -o reads_db-pass.tsv
```

GRACER's file also carries the numbering and amino-acid columns, which Change-O passes through. Its `sequence_id` is each record's position ([joining output to input](output-format.md#joining-output-to-input)). Calls and boundaries come from GRACER, not IgBLAST, so the two routes can differ on a read: on 3,000 human reads they shared the first V and J allele on 2,902, and gave the same clones.

## 3. Clones and germlines

From here on, the files are ordinary Change-O output:

```bash
DefineClones.py -d reads_db-pass.tsv --act set --model ham --norm len --dist 0.1
CreateGermlines.py -d reads_db-pass_clone-pass.tsv -r $DB/germlines/gracer/$SP -g dmask --cloned
```

Pass CreateGermlines the same directory as MakeDb. Its germlines are rebuilt from IgBLAST's coordinates on the named allele, so a reference from another release, or from a database that is not the one IgBLAST searched, gives a wrong germline without an error.

## 4. Number the same reads

Change-O does not number residues. To add IMGT (or Kabat, Chothia, Martin, AHo) numbering, CDRs and amino-acid mutations, number the same FASTA with GRACER:

```bash
gracer annotate reads.fasta --nucleotide --regions --assign-germline --scheme imgt -o numbered.tsv
```

GRACER's `sequence_id` is each record's 0-based position in the input ([joining output to input](output-format.md#joining-output-to-input)); MakeDb's is the FASTA header. Join through the FASTA's record order:

```python
import pandas as pd

ids = [line[1:].split()[0] for line in open("reads.fasta") if line.startswith(">")]
numbered = pd.read_csv("numbered.tsv", sep="\t")
numbered["sequence_id"] = numbered["sequence_id"].map(dict(enumerate(ids)))
changeo = pd.read_csv("reads_db-pass_clone-pass_germ-pass.tsv", sep="\t")
merged = changeo.merge(numbered, on="sequence_id", how="left", suffixes=("", "_gracer"))
```

A read with two domains (an scFv) has two rows in `numbered.tsv`, one per `domain_idx`.

## Limits

- **OGRDB temporary labels.** Change-O reads allele names with a pattern that expects IMGT nomenclature and cannot read OGRDB's temporary labels, such as every mouse IGKV in the C57BL/6J set (`IGKV-32WP`). MakeDb fails those reads. Use GENE-DB or V-QUEST germlines for such loci.
- **Alleles left in their source gapping.** A few alleles fill an insertion column the re-gapping drops and keep their source gapping in `gracer/` too; the build names them. MakeDb fails their reads (mouse TRAV13D-3\*02 and TRAV13N-3\*01: 4 of the 826 TRA contigs above, with or without ORF genes).
- **No constant regions.** The build keeps no constant-region nucleotides, so there is no reference for isotype calls.

GRACER's own `--backend igblastn` output is not a substitute for MakeDb here: its `sequence_alignment` is IgBLAST's, which is not IMGT-gapped. Use `--nucleotide` on `hmmer`/`nw` instead (section 2).
