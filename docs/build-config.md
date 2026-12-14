# Customising the Build

`gracer db build` needs to be told which germlines to build, with any mix of:

```bash
gracer db build --preset antibody                  # a built-in preset (see below)
gracer db build --species "Rattus norvegicus"      # any species, from whichever source has it
gracer db build --build-config build_config.yml    # your own config, or an exported lockfile
gracer db build --custom-fasta my_germlines.fasta  # your own germlines only, no downloads
```

They combine into one database: `gracer db build --preset antibody --species "Rattus norvegicus"` builds human and rat. Running it with none of these is an error: there is no implicit default, and a `build_config.yml` in the working directory is not picked up, so the same command builds the same database from any directory. `--custom-fasta` on its own builds a database from your files alone.

At the end, the build prints what the database holds: per species and locus, the source its germlines came from and how many V, J and D alleles survived the filters. `gracer db info` shows the same table later. When two species of one genus supply the same locus (rhesus and cynomolgus IGH, say), it adds a note: species that close compete for the same hits (see `vertebrate` below), so read their calls from `v_call_species`.

**Contents**

- Choosing germlines: [presets](#presets), [discovering available species](#discovering-available-species), [requesting species](#requesting-species), [writing a build config](#writing-a-build-config), [germline sources](#germline-sources), [species labels and strains](#species-labels-and-strains), [germlines gapped outside the IMGT frame](#germlines-gapped-outside-the-imgt-frame), [custom FASTA files](#custom-fasta-files)
- Reproducing and maintaining a database: [pinning versions](#pinning-versions), [lockfiles](#lockfiles), [download cache](#download-cache), [database location](#database-location), [rebuilding](#rebuilding), [upgrading GRACER](#upgrading-gracer)

## Presets

Presets are repeatable; combine them to build one database covering several receptor classes.

| Preset | Source | Species | Loci |
| --- | --- | --- | --- |
| `antibody` | IMGT/GENE-DB | *Homo sapiens* | IGH, IGK, IGL |
| `tcr` | IMGT/GENE-DB | *Homo sapiens* | TRA, TRB, TRG, TRD |
| `vhh` | IMGT/GENE-DB | *Vicugna pacos* | IGH |
| `vnar` | IMGT/V-QUEST reference | Chondrichthyes (5 sharks, 2 skates, 1 ratfish) | IGH |
| `vertebrate` | IMGT/GENE-DB + V-QUEST reference | *Homo sapiens*, *Mus musculus*, *Oryctolagus cuniculus*, *Vicugna pacos*, *Gallus gallus*, *Oncorhynchus mykiss*, *Danio rerio*, Chondrichthyes | IG (IGH only for alpaca, the fish and shark; no IGK for chicken) |

```bash
gracer db build --preset tcr
gracer db build --preset antibody --preset tcr    # combine
```

Presets use the germline releases GRACER pins (see [Pinning versions](#pinning-versions)), so the same preset on the same GRACER version builds the same database. `gracer db info` shows the release each source resolved to. `--latest` fetches the newest upstream releases instead.

The build's [filters](#writing-a-build-config) apply to presets too: by default they drop pseudogenes and ORFs, and references IMGT flags partial at the 5′ end. The build output and `gracer db info` both show them. To change them, name the preset in a config with a `filters:` section (`presets: [antibody]` plus `filters:`); there are no command-line flags for them.

- `antibody` and `tcr` are human only, since each species added slows the scan and can split hits with its relatives (see `vertebrate` below). Add others with `--species`, e.g. mouse TCR: `gracer db add --species "Mus musculus" --loci TRA,TRB,TRG,TRD`. See [numbering-schemes.md](numbering-schemes.md) for TCR scheme constraints.
- `vhh` covers *Vicugna pacos* only, the one camelid with IGH V and J alleles in IMGT/GENE-DB.
- `vnar` covers the eight cartilaginous-fish taxa in the IMGT/V-QUEST reference (~108 IGHV alleles). Only nurse shark and wobbegong carry VNAR germlines; the other six (two requiem sharks, horn shark, two skates and a ratfish) carry conventional heavy-chain V genes with a CDR2 and number under every scheme. VNAR domains can only be numbered under IMGT: Chothia, Kabat, Martin and AHo positions are undefined for VNAR's deleted-CDR2 fold.
- `vertebrate` is for IG domains of mixed or unknown origin, such as PDB structures. Add `--preset tcr` for T-cell receptors.
  - **One or two species per clade** (primate, rodent, lagomorph, camelid, bird, teleost, shark); a species outside the panel numbers by homology to its nearest member.
  - **Why not every species:** closely related species compete for the same hits. In a build of every GENE-DB species only 37% of human heavy chains kept a human label (66% with this panel), and the unrestricted scan ran 8× slower than human-only (3.0× for this panel).
  - **Reading the species:** use the V call (`v_call` and `v_call_species`), which compares the alleles of every species in the database. `hmm_species` is only the best-scoring HMM, and alpaca IGHV3 often outscores human IGHV3 on human chains.

For a species no preset covers, request it (see [Requesting species](#requesting-species)). For strains, a particular source or release, or your own germlines, write a build config.

## Discovering available species

`gracer db list-species` prints the species and loci in OGRDB, IMGT/GENE-DB and the IMGT/V-QUEST reference (latest releases), with per-locus V/J/D allele counts. `gracer db list-species macaca` shows only labels containing "macaca", case ignored, and is quicker for it. Labels match exactly, case included: a label a source does not carry fails the build before any germline is downloaded, naming the closest labels it does. They are shown exactly as they go under `ogrdb.species[*].label`, `gene_db.species[*].label` and `v_quest.species[*].label`.

- V-QUEST labels are its directory names, so some are groups (`Chondrichthyes`, `Teleostei`, `Nonhuman primates`) rather than species.
- GENE-DB lists a strain row (`Bos taurus_Hereford`, that strain's alleles only) and a bare species row (`Mus musculus (+64 strains)`, its own records plus every strain's). Write the label without the `(+N strains)` note.
- OGRDB lists one row per species, counting what the bare label builds (`all 20` strains for *Mus musculus*), and one per strain, counting what `strains: [<strain>]` builds: that strain's sets plus the sets OGRDB files under no strain.
- Only buildable loci (at least one V and one J) are shown; a summary line counts the hidden entries. `gracer.list_ogrdb_available()`, `gracer.list_genedb_available()` and `gracer.list_vquest_available()` return everything, fragmentary entries included.

## Requesting species

Name a species and GRACER finds its germlines: for each locus, the first source, in the order IMGT/GENE-DB, OGRDB, V-QUEST reference, with both V and J genes for it. The build says where each locus came from before downloading anything:

```text
$ gracer db build --species "Ovis aries" --species "Macaca mulatta"
Resolving species:
  Ovis aries: IGH from V-QUEST; IGK, IGL, TRA, TRB, TRD from GENE-DB; no source has TRG
  Macaca mulatta: IGH, IGK, IGL, TRA, TRB, TRG, TRD from GENE-DB (OGRDB also has Macaca mulatta: add source: ogrdb to use it)
```

- GENE-DB comes first, for every species, because its IMGT allele names are the ones ANARCI, IgBLAST and the presets use. A locus comes from one source, never a mix, since the sources name the same alleles differently.
- `--source ogrdb` (or `source: ogrdb` in a config) tries that source first; loci it lacks still come from the others. OGRDB curates differently from IMGT and can have the larger set: for rhesus IGH it holds about four times as many V alleles as GENE-DB. When GENE-DB supplies a species OGRDB also has, the build says so.
- `--loci IGH,IGK` narrows every `--species` to those loci. Without it, a request takes every locus the sources have for the species, TCR included. A requested locus no source has is warned about.
- Labels match exactly, case included; `gracer db list-species` lists them. A label no source carries fails before any download, naming the closest labels any source has.
- A source counts as having a locus only if the build's filters (`exclude_pseudogenes`, `exclude_partial`) leave it V and J genes, so a locus whose GENE-DB alleles they would all drop goes to the next source.
- A request records its result, not itself: the lockfile lists each locus under the source it came from, at the release it resolved to, so a rebuild needs no resolving.

In a build config, requests go in a top-level `species:` list, beside `presets:`:

```yaml
presets: [antibody]
species:
  - "Rattus norvegicus"
  - label: "Macaca mulatta"
    source: ogrdb
  - label: "Ovis aries"
    loci: [IGH, IGK, IGL]
```

A request replaces whatever else the build names for that species (a preset's entry, a source section's): it says where its loci come from, so `--species "Homo sapiens" --loci IGH` builds human IGH only. `gracer db add` is the exception for what is already installed: there a request naming `loci` replaces only those loci, so `gracer db add --species "Ovis aries" --loci IGL` keeps the sheep IGH and IGK the database held.

## Writing a build config

`gracer db init-config` writes an annotated template to `./build_config.yml` (or the path you give it); `gracer.init_build_config()` does the same in Python. Edit it, then build with `gracer db build --build-config build_config.yml`. Without its comments, the template is:

```yaml
schema_version: 1
presets: [antibody]
species: []
filters:
  exclude_pseudogenes: true
  exclude_partial: 5prime
custom_fasta: []
```

`schema_version` is the version of this file's format, shared by build configs and lockfiles; it is neither GRACER's version nor the database's. This GRACER reads `1` and refuses any other value.

Its comments show the source sections (`gene_db:`, `ogrdb:`, `v_quest:`), for what presets and species requests cannot say: a strain, a particular source or release. A source section that lists species is on; `enabled: false` with species listed is an error rather than a silently skipped source. Presets, requests, source sections and custom FASTA all combine, and a config combines with `--preset`, `--species` and `--custom-fasta` on the command line.

The filters govern every germline the build keeps: the amino-acid germlines that numbering and V/D/J calls use, and the nucleotide germlines the `igblastn` database is built from. They are global, one setting for every source and custom FASTA file.

`exclude_pseudogenes` (default `true`) keeps a record whose IMGT functionality is `F`, `(F)` or `[F]`, and drops `P`, `ORF` and the rest. A custom FASTA record with an empty functionality field is kept: its functionality is unknown, which is not the same as non-functional. Every GENE-DB, V-QUEST and OGRDB record has the field.

`exclude_partial` reads IMGT's *partial* header field, so it applies to GENE-DB, V-QUEST and custom FASTA records that carry one (OGRDB sets have no such field):

| Value | Drops |
| --- | --- |
| `5prime` (default) | References IMGT flags partial at the 5′ end. They lack the start of FWR1, so they could take the V call from the full allele on reads missing FWR1 residues, and leave nothing for `--fill-fwr1` to fill from |
| `all` (or `true`) | Every partial reference, 3′-partial ones included. 3′-partial references only lack the end of FR3; dropping them removes most alpaca IGHV alleles (66 of 73 in GENE-DB 2026-09-14) |
| `none` (or `false`) | Nothing |

Whatever the value, a V reference that stops before IMGT 104 is dropped ([Germlines gapped outside the IMGT frame](#germlines-gapped-outside-the-imgt-frame)).

### Restricting chain types

The optional `loci:` key on a species entry limits which chain types are downloaded: `IGH`, `IGK`, `IGL`, `TRA`, `TRB`, `TRG`, `TRD`. Omitting it includes every locus the source has for the species, TCR included; OGRDB carries IG loci only. Camelid and shark records labelled IGK or IGL are dropped even when named, since those species have no light-chain loci and such records are mislabelled upstream. A requested label and locus that ends up without both V and J genes builds no HMM, and the build warns about it.

```yaml
- label: "Sus scrofa"
  loci: [IGH]                 # heavy chains only
- label: "Macaca mulatta"
  loci: [IGH, IGK, IGL]       # antibodies only, leaving out the TCR loci a bare label includes
```

## Germline sources

- **GENE-DB** (default): weekly snapshots of IMGT/GENE-DB archived at [JamieHeather/genedb-releases](https://github.com/JamieHeather/genedb-releases), one static file per release. Broad species coverage and the canonical IMGT allele names used by ANARCI, IgBLAST and other tools. GENE-DB stores C genes one exon per record, and GRACER takes the first exon only (IGH CH1, the IGK/IGL C-REGION, TR EX1), so a C-gene reference ends there. OGRDB's C genes are whole coding sequences. On a C tail longer than the first exon (a full-length heavy chain, say), `c_call` is scored over the first exon from GENE-DB and over the whole tail from OGRDB.
- **OGRDB**: the AIRR Community's [Open Germline Receptor Database](https://ogrdb.airr-community.org), evidence-based germline sets with monotonic per-set versions for exact pinning. Covers fewer species than GENE-DB, IG loci only: *Homo sapiens*, *Mus musculus*, *Macaca mulatta*, *Oncorhynchus mykiss* (IGH) and *Peromyscus leucopus* as of November 2026; `gracer db list-species` shows the current list. Agreement with GENE-DB on human V calls is ≥98%.
- **V-QUEST reference**: weekly snapshots of the [IMGT/V-QUEST reference directory](https://www.imgt.org/download/V-QUEST/IMGT_V-QUEST_reference_directory/) archived at [aretasg/vquest-releases](https://github.com/aretasg/vquest-releases). Per-species or per-group FASTAs covering taxa GENE-DB does not (Chondrichthyes, Teleostei, Nonhuman primates). IMGT publishes only the current release; the archive holds earlier ones from its first harvest on.

When several sources provide the same species, priority is **GENE-DB → OGRDB → V-QUEST**, decided per species and locus:

- Each locus comes from the highest-priority source that wrote both V and J genes for it; the lower sources skip it, and the build output says so.
- A lower source still supplies the loci a higher one lacks or was not asked for. GENE-DB has no sheep IGH V or J genes, so `gene_db: [{label: "Ovis aries"}]` with `v_quest: [{label: "Ovis aries"}]` builds GENE-DB sheep IGK and IGL plus V-QUEST sheep IGH (GENE-DB's lone sheep IGHD alleles give way to V-QUEST's, so each locus comes from one source). `gene_db: [{label: "Homo sapiens", loci: [TRA, TRB, TRG, TRD]}]` with `ogrdb: [{label: "Homo sapiens"}]` builds OGRDB human IG plus GENE-DB human TCR.
- To take a locus from a lower source when a higher one has it, leave it out of the higher source's `loci:`.
- Custom FASTA sits outside this order: its records are added to whatever species and locus they name, alongside a downloaded source's (see [Custom FASTA files](#custom-fasta-files)).

```yaml
ogrdb:
  version: latest
  species:
    - label: "Homo sapiens"
    - label: "Macaca mulatta"

gene_db:
  version: latest
  species:
    - label: "Oryctolagus cuniculus"
      loci: [IGH, IGK, IGL]
```

## Species labels and strains

**GENE-DB.** Labels are matched against IMGT's FASTA header field 3, where most alleles carry a strain (`Mus musculus_C57BL/6`, `Bos taurus_Hereford`). A bare species label (`Mus musculus`) selects every strain; `strains:` narrows it, as for OGRDB (`label: "Bos taurus"` with `strains: [Hereford]` is the label `Bos taurus_Hereford`, which also works written out). Subspecies are separate labels (`Mus musculus castaneus`), not included in the bare species. IMGT gives each allele one reference record, so merging strains never yields one allele name from two strains. If a config lists a bare species and one of its strains, a strain record is kept when either entry asks for its locus:

```yaml
gene_db:
  species:
    - label: "Bos taurus"            # IGK from every strain
      loci: [IGK]
    - label: "Bos taurus"            # plus Holstein IGH
      strains: [Holstein]
      loci: [IGH]
```

**OGRDB.** For species with strain-specific sets (*Mus musculus*), a bare label selects every strain, and a `strains:` key narrows it to the strains listed. An unknown strain name stops the build and lists the available ones.

```yaml
- label: "Mus musculus"
  strains:
    - "C57BL/6"
    - "C57BL/6J"
```

OGRDB files mouse heavy and light chains under different strain names (IGH under `C57BL/6`, IGK/IGL under `C57BL/6J`), so a single-strain entry usually covers only some loci; `gracer db list-species` shows which. The light-chain J genes filed under no strain (`IGKJ (all strains)`, `IGLJ (all strains)`) are always included. Strains are merged under the one species, and an allele several strains list with the same sequence is written once. OGRDB reuses a few temporary labels for different genes in different strains (`IGKV-YKPT` in C3H/HeJ and NZB/BlNJ); each is kept with its strain appended (`IGKV-YKPT_NZB-BlNJ`), the name `v_call` then reports.

## Germlines gapped outside the IMGT frame

The HMMs are trained on germlines gapped to IMGT positions 1–108, but not every source gaps them that way. IMGT/GENE-DB and the V-QUEST reference give some species an alignment column for every insertion any of its alleles carries, gapped in all the others, which moves the conserved Cys away from IMGT 23 and 104 (macaque, rat, horse, trout, zebrafish IGHV, among others); OGRDB places the macaque lambda FWR1 deletion at IMGT 20 instead of 10.

When most of a species/chain set's V alleles miss either conserved Cys, or (for IG chains) carry an internal framework gap outside IMGT's usual positions (10, 73, 81, 82), the build re-gaps that set and prints which sets it re-gapped:

- Each V is aligned to a fixed V-only seed HMM (`germline_db/seed_v.hmm`, human IMGT/GENE-DB) and numbered with the IMGT scheme, which places CDR gaps by IMGT's length rules.
- Residues in an insertion column have no IMGT position and are left out of that allele's germline.
- An allele whose IMGT gapping fills column 1 is not 5′-partial, so its first residue stays on IMGT 1 even when the seed's alignment starts a few residues in (rabbit IGHV's IMGT 1, a salmonid IGHV's leading Gly, an FR1 the human seed does not recognise). The residues before IMGT 11 are laid on columns 1–10 along the seed's path, deleting columns only when there are fewer residues than columns and inserting one only when there are more.
- Sets already in the IMGT frame, and VNAR germlines, keep their gapping.

The seed is fixed, so a lockfile rebuilds the same database whatever else it contains.

V references that stop before IMGT 104 are dropped from the HMM and the germline references (`format_v_genes` in [formatting.py](https://github.com/alchemab/gracer/blob/master/gracer/germline_db/alignments/formatting.py)), so they are never called. A read from one of them is called as the nearest complete allele, and the differences are reported as mutations. The build prints which alleles it dropped.

## Nucleotide germlines for other tools

Every build also writes the nucleotide V, D and J germlines it holds as plain FASTA, for tools that read an IMGT-gapped germline reference, such as [Change-O](https://changeo.readthedocs.io/). They are in the database directory (`gracer db info` prints its path), one directory per species:

```text
germlines/gracer/Homo_sapiens/IGHV.fasta  IGHD.fasta  IGHJ.fasta  IGKV.fasta  IGKJ.fasta ...
germlines/source/Homo_sapiens/...
```

- V genes are IMGT-gapped, with `...` for each empty IMGT codon. D and J genes are ungapped, as in IMGT's own files.
- They are the alleles `database.json` holds, after the same filters. Each V ungaps to the sequence in the `igblastn` database.
- Headers follow IMGT's layout, with the allele in the second field: `GENEDB|IGHV1-2*02|Homo sapiens|F|V-REGION|...`.
- A species has its own directory because species share allele names, and Change-O keys germlines by name alone.

The two trees differ only in how V genes are gapped:

- `gracer/` gaps each V as GRACER's own amino-acid germlines are. These differ from the source only in sets the build re-gapped ([above](#germlines-gapped-outside-the-imgt-frame)), and there they put the conserved Cys back at IMGT 104.
- `source/` keeps each V's gapping as its source published it.

Use `gracer/` unless you need to match another tool that reads the source's files. Change-O's MakeDb, for one, expects the conserved Cys at nucleotide 310. It rejects every read from a set whose source gapping moves it, such as mouse TRAV in IMGT/GENE-DB.

Some alleles keep their source gapping in `gracer/` too. The build names them. They fill an insertion column the re-gapping drops, so their codons do not fit. A V that two chains share (TRAVx/DVy, in TRA and TRD) is gapped as in TRA in both files.

With IgBLAST and Change-O, point `MakeDb` and `CreateGermlines` at the species' directory. GRACER's `igblastn` database prefixes each gene with its species (`Homo_sapiens_IGHV1-2*02`); Change-O reads the allele name from that and finds it in the directory:

```bash
DB=/path/from/gracer-db-info
igblastn -germline_db_V $DB/igblast_nt/V -germline_db_D $DB/igblast_nt/D -germline_db_J $DB/igblast_nt/J \
    -auxiliary_data $DB/igblast_nt/auxiliary.txt -organism human -ig_seqtype Ig -domain_system imgt \
    -outfmt '7 std qseq sseq btop' -query reads.fasta -out reads.fmt7
MakeDb.py igblast -i reads.fmt7 -s reads.fasta -r $DB/germlines/gracer/Homo_sapiens --extended
CreateGermlines.py -d reads_db-pass.tsv -r $DB/germlines/gracer/Homo_sapiens -g dmask
```

Change-O reads allele names with a pattern that expects IMGT nomenclature. It cannot read OGRDB's temporary labels, such as every mouse IGKV in the C57BL/6J set (`IGKV-32WP`): MakeDb leaves those reads without a V call and fails them. CreateGermlines has no option to take names as they are, so for those loci use GENE-DB or V-QUEST germlines with Change-O.

The files are rebuilt with the rest of the database. The lockfile does not hash them: they follow from the same pinned sources as `database.json`.

## Custom FASTA files

`custom_fasta` adds your own germlines, one entry per FASTA file. Use `sequence_type: nt` for nucleotide or `aa` for amino acid; omit it to auto-detect:

```yaml
custom_fasta:
  - path: my_germlines.fasta        # amino acid (default / auto-detected)
  - path: nt_germlines.fasta
    sequence_type: nt
```

- Records the build's `filters` remove (pseudogenes, partial references) are skipped before anything else is checked, so a file downloaded from IMGT can be used as it is.
- Sequences are IMGT-gapped (`.` for gaps; `-` is read as `.`). A V set gapped in another frame, as IMGT's own downloads are for cat, dog, macaque and rat, is repaired like a downloaded one ([Germlines gapped outside the IMGT frame](#germlines-gapped-outside-the-imgt-frame)).
- A V-REGION must be 80–130 residues once ungapped (shorter if flagged partial), which catches a nucleotide file read as protein or the reverse. After translation every residue must be one of the 20 amino acids (D genes may also carry `X`). A record with an `X`, `*` or ambiguity code, including an NT codon containing `N`, is left out with a warning that names it (IMGT's human IGHV1-2\*03 has one); the build fails only when no record in the file is usable.
- Nucleotide V, J and D genes also go into the igblastn database, as the downloaded sources' do; amino-acid ones serve igblastp only.
- A nucleotide D gene goes in as GENE-DB's do: translated in all six frames, of which D calls score the three forward ones and report the frame in `d_frame`. An amino-acid D gene is scored as given, and its calls have no `d_frame`.
- An IMGT strain suffix is dropped from the species (`Rattus norvegicus_BN/SsNHsdMCW` → `Rattus norvegicus`), as for GENE-DB downloads. A species spelled with underscores (`Homo_sapiens`, as in Immcantation's copies of IMGT) is kept as it is, and loses a strain after its second `_` (`Mus_musculus_C57BL/6` → `Mus_musculus`), but not a lower-case subspecies (`Canis_lupus_familiaris`). Species that differ only in case, spaces or underscores are one species: `Homo_sapiens` records join a downloaded `Homo sapiens`.
- A TRAVx/DVy V gene (IMGT's name for a TRAV gene that also rearranges in TRD) goes into both the TRA and the TRD references.
- Custom records are merged into the species and locus they name, after the downloaded sources, and the source column reads `GENE-DB + custom FASTA`. An allele already present under the same name is replaced by the custom record, last file last. If the two sequences differ, the build warns and names the allele; if they are the same, nothing changes. Records under a new name are added.
- Relative paths resolve against the directory holding the config file; paths passed with `--custom-fasta` resolve against the working directory.
- The lockfile records every custom FASTA the build used, `--custom-fasta` ones included, with its SHA-256. A rebuild checks each file against its hash before downloading anything and fails if one changed; rerun with `--allow-mismatch` to build from the edited file, and the lockfile that build writes records its new hash.

## Pinning versions

An entry that names no version gets the release this GRACER version pins, as presets do: GENE-DB and V-QUEST releases bumped with each GRACER release, so the same config on the same GRACER builds the same database. `--latest` (`latest=True`) resolves those entries to the newest release instead; an explicit version wins either way. OGRDB versions each germline set on its own, so an unversioned OGRDB entry takes each set's newest version; the lockfile records the set versions used.

- **OGRDB:** `version: N` fetches version N of every germline set; a set that has no version N is skipped with a warning.
- **GENE-DB:** a global `version: "YYYY-MM-DD"` snapshot, or a `version:` key on one species entry, which overrides the global one.
- A source block's `version:` also covers what a config's `presets:` list for that source; an entry's own `version:` still wins.
- **V-QUEST:** `"latest"`, an IMGT release string (`"202631-1"`) or an archive date (`"YYYY-MM-DD"`). Pins go back to the archive's first harvest.
- GENE-DB and V-QUEST also take the release's full directory name in its archive (`"2026-09-14_GENEDB_202637-7"`, `"2026-08-17_VQUEST_202631-1"`), which is what lockfiles record and what GRACER pins. A GENE-DB release pinned that way is found without asking GitHub; a V-QUEST one still takes one API call, to list the release's files, until that listing is in the [download cache](#download-cache); a date, an IMGT release string or `latest` takes one GitHub API call per source to look the directory up (GitHub allows 60 an hour without `GITHUB_TOKEN`).
- The releases GRACER pins are fetched at a fixed commit of their archive (`gracer/germline_db/sources/_pinned.py`), not from its `main` branch, so a release rewritten upstream is never picked up. Any other release (`--latest`, or another one named explicitly) comes from `main`; a lockfile rebuild of one still compares the database hashes it records.

```yaml
ogrdb:
  version: 9           # all sets at version 9
  species:
    - label: "Homo sapiens"

gene_db:
  version: "latest"
  species:
    - label: "Oryctolagus cuniculus"
      loci: [IGH, IGK]
    - label: "Rattus norvegicus_BN/SsNHsdMCW"
      loci: [IGK, IGL]
      version: "2024-06-02"   # this entry pinned to that snapshot; others use "latest"
```

## Lockfiles

Every build writes a lockfile next to the database. It records the release each source resolved to (`latest` becomes the release directory, such as `2026-09-14_GENEDB_202637-7`, or the OGRDB set version), the filters, each custom FASTA with its SHA-256, and SHA-256 hashes of the two files numbering reads: `hmm_sha256` for the HMMs and `database_sha256` for `database.json`, which holds every germline used for V/D/J calls. Export it, commit it, and rebuild from it anywhere:

```bash
gracer db export-lock                                    # → ./gracer-build.lock.yml
gracer db build --build-config gracer-build.lock.yml
```

```yaml
build_info:
  built_at: '2026-10-11T16:15:32Z'
  database_sha256: 6cb3da4478c02daabda0dc11b8717dfbe5ac293ab058f00fff74a4e69f8579bb
  gracer_version: 1.0.0
  hmm_sha256: 4700a924083f3f91aa63e204815e85ec06451981d06ff6fc790ff691653706f2
custom_fasta:
- path: germlines/cat.fasta
  sha256: 9f2c...
filters:
  exclude_partial: 5prime
  exclude_pseudogenes: true
gene_db:
  species:
  - label: Homo sapiens
    loci: [IGH, IGK, IGL]
    version: 2026-09-14_GENEDB_202637-7
ogrdb: {}
schema_version: 1
v_quest: {}
```

- `export-lock` writes custom FASTA paths relative to the lockfile when the files sit in its directory or below, so a lockfile committed beside its FASTA files works from any checkout; other paths stay absolute.
- A rebuild from a lockfile is hashed before it is installed, and a build that reproduces says so. If a hash differs, the build fails, leaves the installed database as it was, and names the cause:
  - a different GRACER version;
  - with matching versions, a custom FASTA or an upstream release that changed, or a different build under the same version number, such as a development checkout between releases;
  - only `hmm_sha256` differing, with `database_sha256` and the version matching: HMMER's E-value calibration came out a last digit apart on another platform, the lockfile's hash was edited, or the GRACER is a different build under the same version number. GRACER pins pyhmmer exactly and prints the HMM probabilities with a correctly rounded logarithm rather than the system maths library, so the same germlines through the same GRACER give the same file on macOS and Linux, arm64 and x86_64. The calibration (the `STATS` lines) is the exception: it can differ in its last bit between platforms, which rarely changes a printed digit.
  - only `hmm_sha256` differing, from a lockfile written on Linux by GRACER 1.2.0 or earlier: those versions printed the probabilities through the system `logf`, which on Linux can round a last digit differently, so such a lockfile may not reproduce on any platform. `--allow-mismatch` installs the build.

  `--allow-mismatch` (`allow_mismatch=True` in Python) installs the new build anyway; the lockfile it writes describes the new build.
- Older lockfiles: one without `database_sha256` is checked on `hmm_sha256` alone; one with `enabled:` keys (written before sources were switched on by listing species) is still read; one with a `schema_version` other than `1` is refused.
- In Python, `gracer.export_lockfile()` / `gracer.export_lockfile("custom/path.yml")` does the same as `gracer db export-lock`.
- Every `gracer annotate` output carries this lockfile in its run record (`<outfile>.gracer.yml`; see [Run record](output-format.md#run-record)), and `--build-config` takes that file as it is, ignoring its `run:` section, so the database behind a result rebuilds from the result alone.

## Download cache

Downloads that cannot change once published (a GENE-DB release, V-QUEST release files and their listing, an OGRDB germline set at a numbered version) are kept in `~/.cache/gracer` (`$XDG_CACHE_HOME/gracer` when that is set), so a rebuild reads them from disk. OGRDB's species and set lists do change, so they are fetched every build; the copy kept from the last build is used only when OGRDB cannot be reached, and the build says so.

- A rebuild from a lockfile, and a preset build, works offline once its releases are cached: build once on a machine with internet, then rebuild on compute nodes that have none, pointing them at the same cache with `GRACER_CACHE_DIR`.
- `GRACER_CACHE_DIR=/some/dir` keeps the cache elsewhere; `GRACER_CACHE_DIR=""` turns it off.
- The cache is safe to delete at any time; the next build downloads again. A GENE-DB release is about 1 MB there.

## Database location

The database is written inside the installed package, at `gracer/germline_db/database/`. It survives upgrades and reinstalls (pip and uv remove only the files a package installed), and each new environment starts without one. Set `GRACER_DB_DIR` to keep it elsewhere, for a read-only install or a database shared between environments; set it wherever you build and wherever you number:

```bash
export GRACER_DB_DIR=~/.local/share/gracer/db
gracer db build --preset antibody
```

A build fails before downloading anything when it cannot write to the directory (a system-wide install, a container running as another user), and suggests `GRACER_DB_DIR`.

A shared database should be writable only by whoever builds it: anyone who can write the directory can change what every run reads. Builds, and the first run in each process, warn when the directory is writable by its group or by all users.

## Rebuilding

**Combining or adding.** Several inputs named in one `gracer db build` (`--preset`, `--species`, `--build-config`, `--custom-fasta`) combine into one request, and the database built from it *replaces* the installed one, which needs `--force` when that was built from a different request. `gracer db add` instead *adds* to the installed database: it rebuilds from the database's own lockfile, at the releases pinned there, plus what you name, so nothing it held is lost.

- Rerunning the request the installed database was built from (the same presets, or its own lockfile) does nothing and succeeds, without downloading, taking the build lock or needing write access, so a script or job array can run the same `gracer db build` every time, including against a read-only database. It does check the installed HMM file and `database.json` against the lockfile's hashes first: if either was damaged or edited, the rerun rebuilds the database instead, with a warning. A `--species`, `--custom-fasta` or `--latest` request is resolved afresh, so it is not such a rerun: export the lockfile (`gracer db export-lock`) and rerun that.
- `gracer db add` adds to the installed database: `gracer db add --species "Rattus norvegicus"` rebuilds it from its own lockfile plus rat, so it keeps everything it held. A species it already holds is resolved afresh. In Python, `build_database(..., add=True)`.
- Otherwise a build replaces the installed database. A request other than the one it was built from needs `--force` (`force=True`); without it, the error names what the installed database holds. To replace an antibody database with one holding TCR too, name both: `gracer db build --preset antibody --preset tcr --force`.
- Without `--force`, a build whose result is identical to the installed database (same hashes), such as `db add` of a species it already holds, leaves it as it is. With `--force` it is reinstalled, which is how a database gets the IgBLAST databases once `makeblastdb` is on PATH (see [igblast.md](igblast.md)).
- One build at a time writes a database directory: a second build into the same directory, for example from a job array where every job builds on start-up, fails at once saying another build is running. The first installs a complete database. The lock is a file lock, so it has limits: on a network filesystem mounted without lock support (some Lustre and NFS setups) the build warns and runs unlocked, and a few such filesystems accept the lock without enforcing it. On shared cluster storage, run one build at a time.
- Do not rebuild a database while jobs are numbering with it: a running job keeps what it has loaded, but pool workers it starts later read the new files, so one run could mix two databases. To change a shared database, build into a new directory (`GRACER_DB_DIR`) and point new jobs at it.
- In Python, numbering after `build_database()` in the same process (a notebook) uses the new database.
- A build that replaces a database keeps the replaced database's lockfile in `<database dir>/history/`, named by when that database was built (`gracer-build.2026-10-13T09-41-02Z.lock.yml`; by when it was replaced if its lockfile has no date in that form), and prints the command that rebuilds it. Overwriting a database therefore never loses the record of the one earlier results came from. Rebuilding an identical database keeps nothing, and nothing is pruned (each file is a few KB). `gracer db info` shows how many there are. A kept lockfile rebuilds the old database exactly only while its pinned releases are still published and with the GRACER version that built it; otherwise the build reports the mismatch and needs `--allow-mismatch`.
- A failed build leaves the installed database as it was. The new one is swapped in by a few renames at the very end; if the process dies during them (a kill, a power cut), numbering, the igblast backends, `gracer validate`, `db info` and `db export-lock` refuse the half-swapped database until a build completes, rather than reading germlines or metadata from two builds. The next build first puts the previous database back, so it is kept if that build fails too.
- A build config is checked for keys GRACER does not read (`locus:` for `loci:`, say), which fail the build with the key they most resemble rather than being silently ignored.

## Upgrading GRACER

A database built by an older GRACER keeps working. When the major version differs (a 1.x database read by GRACER 2.x), each run issues a one-time warning, since a new major version may number or annotate differently with the same germlines. To rebuild with the running version from the same germline releases, use the database's own lockfile:

```bash
gracer db build --build-config <database dir>/gracer-build.lock.yml --force --allow-mismatch
```

The warning prints the full command. `--allow-mismatch` is part of it because a new GRACER is not expected to reproduce the old build's hashes; the build still reports whether it did. `gracer db info` shows the version a database was built with.
