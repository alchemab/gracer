# Customising the Build

`gracer db build` needs to be told which germlines to build, in one of three ways:

```bash
gracer db build --preset antibody                  # a built-in preset (see below)
gracer db build --build-config build_config.yml    # your own config, or an exported lockfile
gracer db build --custom-fasta my_germlines.fasta  # your own germlines only, no downloads
```

Running it with none of these is an error. There is no implicit default, and a `build_config.yml` in the working directory is not picked up, so the same command always builds the same database whatever directory you run it from. `--preset` and `--build-config` cannot be combined. `--custom-fasta` adds to either, and on its own builds a database from your files alone.

## Presets

For common receptor-class builds, `--preset` skips the YAML step. Presets are repeatable; combine them to build one database covering multiple modalities.

| Preset | Source | Species | Loci |
| --- | --- | --- | --- |
| `antibody` | IMGT/GENE-DB | *Homo sapiens* | IGH, IGK, IGL |
| `tcr` | IMGT/GENE-DB | *Homo sapiens*, *Mus musculus* | TRA, TRB, TRG, TRD |
| `vhh` | IMGT/GENE-DB | *Vicugna pacos* | IGH |
| `vnar` | IMGT/V-QUEST reference | Chondrichthyes (8 shark taxa) | IGH |
| `vertebrate` | IMGT/GENE-DB + V-QUEST reference | *Homo sapiens*, *Mus musculus*, *Oryctolagus cuniculus*, *Vicugna pacos*, *Gallus gallus*, *Oncorhynchus mykiss*, Chondrichthyes | IG (IGH only for alpaca, trout and shark; no IGK for chicken) |

```bash
gracer db build --preset tcr
gracer db build --preset vhh
gracer db build --preset vnar
gracer db build --preset antibody --preset tcr    # combine
```

`--preset` and `--build-config` are mutually exclusive. For anything a preset doesn't cover (other species, other strains, custom FASTA), use `build_config.yml`.

Note: `--preset vhh` covers only *Vicugna pacos* because it is the only camelid with IGH V+J alleles in IMGT/GENE-DB. `--preset tcr` covers only human and mouse for the same reason (see [numbering-schemes.md](numbering-schemes.md) for TCR chain-scheme constraints). `--preset vnar` covers all eight elasmobranch species carried by IMGT/V-QUEST reference (~108 IGHV alleles); shark VNAR domains can only be numbered under the IMGT scheme, because Chothia/Kabat/Martin/AHo positions are undefined for VNAR's deleted-CDR2 fold.

`--preset vertebrate` is for mining IG domains from data of mixed or unknown origin, such as structures from the PDB. It carries one or two species per clade (primate, rodent, lagomorph, camelid, bird, teleost, shark) rather than every species IMGT has: a species outside the panel numbers by homology to its nearest member. Every species is deliberately not on offer. Closely related species (great apes, lemur, horse, mink) compete for the same hits, and in a 132-HMM build of every GENE-DB species only 37% of human heavy chains kept a human label, against 66% here, while the unrestricted scan ran 8× slower than human-only (2.6× for this panel). Read a domain's species from its V call (`v_call` and its `call_species`), which compares the alleles of every species in the database. The `species` column is the best-scoring HMM, and alpaca IGHV3 often outscores human IGHV3 on human chains. Add `--preset tcr` to mine T-cell receptors as well. VNAR domains found this way can only be numbered under the IMGT scheme, as with `--preset vnar`.

## Discovering available species

`gracer db list-species` prints the species and loci exposed by OGRDB, IMGT/GENE-DB and the IMGT/V-QUEST reference (latest releases). Labels are shown exactly as they must appear under `ogrdb.species[*].label` / `gene_db.species[*].label` / `v_quest.species[*].label`. V-QUEST labels are its directory names, so some are taxonomic groups (`Chondrichthyes`, `Teleostei`, `Nonhuman primates`) rather than species. GENE-DB rows come in two kinds: a strain row (e.g. `Bos taurus_Hereford`) counts that strain's alleles only, and a bare species row (e.g. `Mus musculus (+64 strains)`) counts everything the bare label builds, which is its own records plus every strain's. Write the label without the `(+N strains)` note.

Each entry is annotated with per-locus `V/J/D` allele counts. The listing only shows loci that are **buildable** (V ≥ 1 and J ≥ 1); entries whose loci are all fragmentary (e.g. a strain with a single J allele) are hidden entirely, and a summary line reports how many were skipped. For OGRDB, one row is emitted per (species, strain), so you can see which mouse strains actually have a complete germline set. Use `gracer.list_ogrdb_available()` / `gracer.list_genedb_available()` / `gracer.list_vquest_available()` in Python if you need to inspect the fragmentary entries (for example, to combine V from one entry with J from another).

## Writing a build config

`gracer db init-config` writes an annotated template to `./build_config.yml` (or the path you give it). Edit it, then build with `gracer db build --build-config build_config.yml`. Without its comments, the template is:

```yaml
filters:
  exclude_pseudogenes: true
  exclude_partial: 5prime

gene_db:
  enabled: true
  version: latest
  species:
    - label: "Homo sapiens"
      loci: [IGH, IGK, IGL]
  # Additional species available in GENE-DB (add to species: above to include).
  # A bare species label pulls in all of its strains:
  #   - label: "Mus musculus"
  #     loci: [IGH, IGK, IGL]
  #   - label: "Rattus norvegicus"
  #     loci: [IGH, IGK, IGL]
  #   - label: "Oryctolagus cuniculus"
  #     loci: [IGH, IGK, IGL]
  #   - label: "Sus scrofa"
  #     loci: [IGH, IGK, IGL]
  #   - label: "Bos taurus"
  #     loci: [IGH, IGK, IGL]
  #   - label: "Vicugna pacos"
  #     loci: [IGH]

# Uncomment to add OGRDB alleles alongside (or instead of) GENE-DB.
# ogrdb:
#   enabled: true
#   version: latest
#   species:
#     - label: "Homo sapiens"
#     - label: "Mus musculus"
#       strains:
#         - "C57BL/6"
#         - "C57BL/6J"

custom_fasta: []
```

`exclude_partial` reads IMGT's *partial* header field, so it applies to GENE-DB, V-QUEST and custom FASTA records that carry one (OGRDB sets have no such field):

| Value | Drops |
| --- | --- |
| `5prime` (default) | References IMGT flags partial at the 5′ end. They lack the start of FWR1, so they could take the V call from the full allele on reads missing FWR1 residues, and leave nothing for `--fill-fwr1` to fill from |
| `all` (or `true`) | Every partial reference, 3′-partial ones included. 3′-partial references only lack the end of FR3; dropping them removes 66 of 73 alpaca IGHV alleles in GENE-DB 2026-09-14 |
| `none` (or `false`) | Nothing |

Before 2026-10, `exclude_partial` had no effect on GENE-DB, OGRDB and V-QUEST builds: the fetchers dropped the partial field when rewriting each record's header. A lockfile that says `true` now drops every partial reference, so it no longer rebuilds the database it was exported from; set `none` to reproduce such a build.

In Python:

```python
import gracer

gracer.init_build_config()  # → ./build_config.yml
gracer.init_build_config("custom/path.yml")  # custom destination
```

---

## Germline sources

**GENE-DB** (default): weekly snapshots of IMGT/GENE-DB archived at [JamieHeather/genedb-releases](https://github.com/JamieHeather/genedb-releases). Broad species coverage; canonical IMGT allele nomenclature familiar to users of ANARCI, IgBLAST, and other downstream tools. Fetched as a single static file per release from GitHub.

**OGRDB** (optional): [Open Germline Receptor Database](https://ogrdb.airr-community.org). AIRR-Community-stewarded, evidence-based germline sets with monotonic per-set version numbers ideal for exact pinning. Currently covers *Homo sapiens*, *Mus musculus*, and *Macaca mulatta*. Disabled by default (`enabled: false`); set `enabled: true` to activate. Enable when you need evidence-based inclusion criteria or per-set version pinning; concordance with GENE-DB on human V-gene calls is ≥98%, so for typical numbering work the two are effectively interchangeable.

**V-QUEST reference** (optional): weekly snapshots of the [IMGT/V-QUEST reference directory](https://www.imgt.org/download/V-QUEST/IMGT_V-QUEST_reference_directory/) archived at [aretasg/vquest-releases](https://github.com/aretasg/vquest-releases). Per-species/group per-locus FASTAs. Covers taxa that GENE-DB does not (Chondrichthyes / shark VNAR, Teleostei, Nonhuman_primates group, etc.). Disabled by default; set `enabled: true` to activate. IMGT itself publishes only the current V-QUEST release; the archive backfills historical releases starting from the date of its first automated harvest.

When multiple sources are active, tie-break priority on species overlap is **GENE-DB → OGRDB → V-QUEST → custom_fasta**: any species written by a higher-priority source is skipped by all lower-priority ones. Because OGRDB carries only IG loci, a GENE-DB entry that only requested TCR loci for a species does not block OGRDB IG for the same species, so a mixed build like `gene_db: [{label: "Homo sapiens", loci: [TRA, TRB, TRG, TRD]}]` + `ogrdb: [{label: "Homo sapiens"}]` cleanly composes into OGRDB human IG plus GENE-DB human TCR.

---

## Adding species only available in GENE-DB

GENE-DB species labels are matched against the IMGT FASTA header field 3, where IMGT labels most alleles with a strain (`Mus musculus_C57BL/6`, `Bos taurus_Hereford`). A bare species label such as `Mus musculus` selects all of its strains; a strain label such as `Bos taurus_Hereford` selects that strain only. Subspecies are separate labels (`Mus musculus castaneus`), and a bare species does not include them. Merging strains is safe: IMGT gives each allele one reference record, so the same allele name never comes from two strains. Use the optional `loci:` key to restrict which chain types are downloaded. A requested label and locus that ends up without both V and J genes builds no HMM, and the build warns about it.

```yaml
ogrdb:
  enabled: true
  version: latest
  species:
    - label: "Homo sapiens"
    - label: "Mus musculus"
      strains:
        - "C57BL/6"
        - "C57BL/6J"
    - label: "Macaca mulatta"

gene_db:
  enabled: true
  version: latest
  species:
    - label: "Oryctolagus cuniculus"
      loci: [IGH, IGK, IGL]
    - label: "Sus scrofa"
      loci: [IGH, IGK, IGL]
```

### Germlines gapped outside the IMGT frame

The HMMs are trained on germlines gapped to IMGT positions 1–108, but not every source gaps them that way. IMGT/GENE-DB and the V-QUEST reference give some species an alignment column for every insertion any of its alleles carries, gapped in all the others, which moves the conserved Cys away from IMGT 23 and 104 in every allele (in the 2026-09-14 release: macaque, orangutan, rat, cat, horse, mink, platypus, trout, salmon, zebrafish and grass carp IGHV, among others). OGRDB places the macaque lambda FWR1 deletion at IMGT 20 instead of 10.

When most of a species/chain set's V alleles miss either conserved Cys, or (for IG chains) carry an internal framework gap outside IMGT's usual positions (10, 73, 81, 82), the build re-gaps that set: each V is aligned to a fixed V-only seed HMM (`germline_db/seed_v.hmm`, human IMGT/GENE-DB) and numbered with the IMGT scheme, which places CDR gaps by IMGT's length rules. The build prints which sets it re-gapped. Residues an allele carries in an insertion column have no IMGT position and are left out of its germline. Sets already in the IMGT frame keep IMGT's gapping, and so do VNAR germlines. Because the seed is fixed, a lockfile rebuilds the same database whatever else it contains. Before this, such sets lost every V allele to the conserved-Cys check and built no HMM, so a lockfile that includes one of them now builds a different database.

---

## Custom FASTA files

In addition to OGRDB and GENE-DB, you can supply your own germline sequences via `custom_fasta`. Each entry is a path to a FASTA file. Use `sequence_type: nt` for nucleotide sequences or `sequence_type: aa` for amino acid; omit to auto-detect:

```yaml
custom_fasta:
  - path: my_germlines.fasta        # amino acid (default / auto-detected)
  - path: nt_germlines.fasta
    sequence_type: nt
```

The sequences must follow the IMGT alignment format (gaps represented as `.`; `-` is accepted and read as `.`). After translation, every residue must be one of the 20 amino acids (D genes may also carry `X`): the build fails on an `X`, `*` or ambiguity code, which includes an NT codon with an `N` in it, and names the alleles involved. Custom FASTA entries are processed after OGRDB and GENE-DB and are not de-duplicated against them. Use this for novel or proprietary germlines not present in either public database.

Relative paths resolve against the directory holding the config file, not the directory you run `gracer db build` from. Paths passed with `--custom-fasta` resolve against the working directory.

The lockfile records every custom FASTA the build used, including `--custom-fasta` ones, with its SHA-256. Rebuilding from the lockfile checks each file against its hash before downloading anything, and fails if a file has changed. To build from the edited file, delete its `sha256:` line.

---

## Strains

For species with strain-specific germline sets in OGRDB (currently *Mus musculus*), a bare label selects every strain, as it does for GENE-DB. A `strains:` key narrows the build to the strains listed. An unknown strain name is a hard error: the build stops and lists the available strains:

```yaml
# every strain
- label: "Mus musculus"

# single strain
- label: "Mus musculus"
  strains:
    - "C57BL/6"

# multiple strains, fetched together and merged
- label: "Mus musculus"
  strains:
    - "C57BL/6"
    - "C57BL/6J"
```

OGRDB files mouse heavy and light chains under different strain names (IGH under `C57BL/6`, IGK/IGL under `C57BL/6J`), so a single-strain entry usually covers only some loci; `gracer db list-species` shows which. The mouse light-chain J genes are in sets filed under no strain (`IGKJ (all strains)`, `IGLJ (all strains)`); these are always included, whatever strains you list.

The strains are merged under the one species. An allele several strains list with the same sequence is written once. OGRDB reuses a few temporary labels for different genes in different strains (`IGKV-YKPT` in C3H/HeJ and in NZB/BlNJ); each such allele is kept, with its strain appended to the name (`IGKV-YKPT_NZB-BlNJ`), and that is the name `v_call` reports.

For GENE-DB, strains are part of the label string (e.g. `"Bos taurus_Hereford"`), and no `strains:` key is used. A bare species label (`"Mus musculus"`) selects every strain. If a config lists both a bare species and one of its strains, a strain record is kept when either entry asks for its locus:

```yaml
gene_db:
  species:
    - label: "Bos taurus"            # IGK from every strain
      loci: [IGK]
    - label: "Bos taurus_Holstein"   # plus Holstein IGH
      loci: [IGH]
```

---

## Restricting chain types

The optional `loci:` key accepts a list of AIRR locus names and limits which chain types are downloaded. Supported values: `IGH`, `IGK`, `IGL`, `TRA`, `TRB`, `TRG`, `TRD`. Omitting `loci:` includes all available chains.

```yaml
- label: "Sus scrofa"
  loci: [IGH, IGK, IGL]       # IG only; skip TCR

- label: "Mustela putorius furo_sable"
  loci: [TRB]                 # TRB only from this strain
```

---

## Pinning versions

Use `version: N` under `ogrdb` to pin all germline sets to a specific integer version. Under `gene_db`, set a global `version: "YYYY-MM-DD"` snapshot, or override per entry with a `version:` key on individual species. A per-species `version:` always overrides the database-level `version:`.

```yaml
ogrdb:
  enabled: true
  version: 9           # all sets at version 9
  species:
    - label: "Homo sapiens"
    - label: "Mus musculus"
      strains:
        - "C57BL/6"

gene_db:
  enabled: true
  version: "latest"
  species:
    - label: "Oryctolagus cuniculus"
      loci: [IGH, IGK]
    - label: "Rattus norvegicus_BN/SsNHsdMCW"
      loci: [IGK, IGL]
      version: "2024-06-01"   # this entry pinned; others use global "latest"
```

For V-QUEST, `version:` accepts `"latest"`, an IMGT release string like `"202631-1"`, or an archive date `"YYYY-MM-DD"`; the resolved lockfile records the IMGT release string. Historical releases resolve against the [aretasg/vquest-releases](https://github.com/aretasg/vquest-releases) archive; pinning goes back to the archive's first automated harvest date. Live IMGT publishes only the current V-QUEST release, so any pin older than that would fail without the archive.

## Lockfiles

Every build writes a lockfile next to the database. It records the germline release each source actually resolved to (so `latest` becomes a date or set version), the filters, each custom FASTA with its SHA-256, and SHA-256 hashes of the two files numbering reads: `hmm_sha256` for the HMMs and `database_sha256` for `database.json`, which holds every germline sequence used for V/D/J calls. Export it, commit it, and rebuild from it anywhere:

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
  enabled: true
  species:
  - label: Homo sapiens
    loci: [IGH, IGK, IGL]
    version: '2026-09-14'
ogrdb:
  enabled: false
schema_version: 1
v_quest:
  enabled: false
```

`export-lock` writes custom FASTA paths relative to the lockfile when the files sit in the lockfile's directory or below it, so a lockfile committed beside its FASTA files works from any checkout. Other paths stay absolute.

A rebuild from a lockfile is hashed before it is installed. If either hash differs, the build fails and the installed database is left as it was. The error names the cause: a different gracer version, or (with matching versions) an upstream germline release that changed. To install the new build anyway, add `--allow-mismatch` (`allow_mismatch=True` in Python). The lockfile it writes describes the new build, so committing that file adopts it. Lockfiles written before `database_sha256` existed are checked on `hmm_sha256` alone. A lockfile with a `schema_version` newer than this gracer reads is refused.

In Python, `gracer.export_lockfile()` and `gracer.export_lockfile("custom/path.yml")` do the same as `gracer db export-lock`.


---

## Database location

The database is written inside the installed package, at `gracer/germline_db/database/`. It survives upgrades and reinstalls of gracer (pip and uv remove only the files a package installed), and each new environment starts without one: build it from a preset or a lockfile. Set `GRACER_DB_DIR` to keep it somewhere else, for a read-only install or to share one database between environments:

```bash
export GRACER_DB_DIR=~/.local/share/gracer/db
gracer db build --preset antibody
```

Every gracer command reads the variable, so set it wherever you build and wherever you number.

## Upgrading gracer

A database built by an older gracer keeps working after an upgrade. When the major version differs (a 1.x database read by gracer 2.x), every run prints a one-time notice, because a new major version may number or annotate differently with the same germlines. To rebuild with the running version from exactly the same germline releases, use the lockfile the database carries:

```bash
gracer db build --build-config <database dir>/gracer-build.lock.yml --force
```

The notice prints the full path. If the new build is byte-identical to the old one, it installs with a warning that the code reading it has changed. If it differs, the build stops and leaves the old database in place; add `--allow-mismatch` to install it anyway (the lockfile it writes then records the new build). `gracer db info` shows the version a database was built with.
