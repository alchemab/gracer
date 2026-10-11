# Customising the Build

The build is driven by `build_config.yml`, which controls germline sources, species, and versioning. Place a custom copy in your working directory and run `gracer db build`, or point to it explicitly with `gracer db build --build-config path/to/config.yml`.

## Presets

For common receptor-class builds, `--preset` skips the YAML step. Presets are repeatable; combine them to build one database covering multiple modalities.

| Preset | Source | Species | Loci |
| --- | --- | --- | --- |
| `antibody` | IMGT/GENE-DB | *Homo sapiens*, *Mus musculus* | IGH, IGK, IGL |
| `tcr` | IMGT/GENE-DB | *Homo sapiens*, *Mus musculus* | TRA, TRB, TRG, TRD |
| `vhh` | IMGT/GENE-DB | *Vicugna pacos* | IGH |
| `vnar` | IMGT/V-QUEST reference | Chondrichthyes (8 shark taxa) | IGH |

```bash
gracer db build --preset tcr
gracer db build --preset vhh
gracer db build --preset vnar
gracer db build --preset antibody --preset tcr    # combine
```

`--preset` and `--build-config` are mutually exclusive. For anything a preset doesn't cover (other species, other strains, custom FASTA), use `build_config.yml`.

Note: `--preset vhh` covers only *Vicugna pacos* because it is the only camelid with IGH V+J alleles in IMGT/GENE-DB. `--preset tcr` covers only human and mouse for the same reason (see [numbering-schemes.md](numbering-schemes.md) for TCR chain-scheme constraints). `--preset vnar` covers all eight elasmobranch species carried by IMGT/V-QUEST reference (~108 IGHV alleles); shark VNAR domains can only be numbered under the IMGT scheme — Chothia/Kabat/Martin/AHo positions are undefined for VNAR's deleted-CDR2 fold.

## Discovering available species

`gracer db list-species` prints the species and loci exposed by OGRDB, IMGT/GENE-DB and the IMGT/V-QUEST reference (latest releases). Labels are shown exactly as they must appear under `ogrdb.species[*].label` / `gene_db.species[*].label` / `v_quest.species[*].label`. V-QUEST labels are its directory names, so some are taxonomic groups (`Chondrichthyes`, `Teleostei`, `Nonhuman primates`) rather than species. GENE-DB rows come in two kinds: a strain row (e.g. `Bos taurus_Hereford`) counts that strain's alleles only, and a bare species row (e.g. `Mus musculus (+64 strains)`) counts everything the bare label builds, which is its own records plus every strain's. Write the label without the `(+N strains)` note.

Each entry is annotated with per-locus `V/J/D` allele counts. The listing only shows loci that are **buildable** (V ≥ 1 and J ≥ 1); entries whose loci are all fragmentary (e.g. a strain with a single J allele) are hidden entirely — a summary line reports how many were skipped. For OGRDB, one row is emitted per (species, strain), so you can see which mouse strains actually have a complete germline set. Use `gracer.list_ogrdb_available()` / `gracer.list_genedb_available()` / `gracer.list_vquest_available()` in Python if you need to inspect the fragmentary entries (for example, to combine V from one entry with J from another).

## Config resolution order

When you run `gracer db build`, the config is picked from the first source that resolves:

1. `--preset` — one or more built-in presets (highest priority).
2. `--build-config PATH` — explicit path to a YAML file.
3. `./build_config.yml` — a file named `build_config.yml` in the current working directory (picked up implicitly).
4. Package default — `default_build_config.yml` shipped with gracer (IMGT/GENE-DB: *Homo sapiens*, *Mus musculus*, IG loci only).

`--preset` and `--build-config` cannot be combined; passing both is a hard error. If a stray `build_config.yml` sits in your working directory, step 3 will silently take precedence over the package default — run from a clean directory or pass `--build-config` explicitly to avoid surprises.

## Default config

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
    - label: "Mus musculus"
      loci: [IGH, IGK, IGL]
  # Additional species available in GENE-DB (add to species: above to include).
  # A bare species label pulls in all of its strains:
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

To export a copy of the package default config:

```bash
gracer db save-config
```

This writes `gracer-build.lock.yml` in the current directory. Edit it and rebuild with:

```bash
gracer db build --build-config gracer-build.lock.yml
```

In Python:

```python
import gracer
gracer.save_build_config()                    # → ./gracer-build.lock.yml
gracer.save_build_config("custom/path.yml")   # custom destination
```

---

## Germline sources

**GENE-DB** (default) — weekly snapshots of IMGT/GENE-DB archived at [JamieHeather/genedb-releases](https://github.com/JamieHeather/genedb-releases). Broad species coverage; canonical IMGT allele nomenclature familiar to users of ANARCI, IgBLAST, and other downstream tools. Fetched as a single static file per release from GitHub.

**OGRDB** (optional) — [Open Germline Receptor Database](https://ogrdb.airr-community.org). AIRR-Community-stewarded, evidence-based germline sets with monotonic per-set version numbers ideal for exact pinning. Currently covers *Homo sapiens*, *Mus musculus*, and *Macaca mulatta*. Disabled by default (`enabled: false`); set `enabled: true` to activate. Enable when you need evidence-based inclusion criteria or per-set version pinning; concordance with GENE-DB on human V-gene calls is ≥98% (see [publication §3.5](../publication/publication_draft.md#35-imgtgene-db-and-ogrdb-agree-on-98-of-v-gene-calls)), so for typical numbering work the two are effectively interchangeable.

**V-QUEST reference** (optional) — weekly snapshots of the [IMGT/V-QUEST reference directory](https://www.imgt.org/download/V-QUEST/IMGT_V-QUEST_reference_directory/) archived at [aretasg/vquest-releases](https://github.com/aretasg/vquest-releases). Per-species/group per-locus FASTAs. Covers taxa that GENE-DB does not (Chondrichthyes / shark VNAR, Teleostei, Nonhuman_primates group, etc.). Disabled by default; set `enabled: true` to activate. IMGT itself publishes only the current V-QUEST release; the archive backfills historical releases starting from the date of its first automated harvest.

When multiple sources are active, tie-break priority on species overlap is **GENE-DB → OGRDB → V-QUEST → custom_fasta**: any species written by a higher-priority source is skipped by all lower-priority ones. Because OGRDB carries only IG loci, a GENE-DB entry that only requested TCR loci for a species does not block OGRDB IG for the same species — so a mixed build like `gene_db: [{label: "Homo sapiens", loci: [TRA, TRB, TRG, TRD]}]` + `ogrdb: [{label: "Homo sapiens"}]` cleanly composes into OGRDB human IG plus GENE-DB human TCR.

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

When most of a species/chain set's V alleles miss either conserved Cys, or (for IG chains) carry an internal framework gap outside IMGT's usual positions (10, 73, 81, 82), the build re-gaps that set: each V is aligned to a fixed V-only seed HMM (`build_database/seed_v.hmm`, human IMGT/GENE-DB) and numbered with the IMGT scheme, which places CDR gaps by IMGT's length rules. The build prints which sets it re-gapped. Residues an allele carries in an insertion column have no IMGT position and are left out of its germline. Sets already in the IMGT frame keep IMGT's gapping, and so do VNAR germlines. Because the seed is fixed, a lockfile rebuilds the same database whatever else it contains. Before this, such sets lost every V allele to the conserved-Cys check and built no HMM, so a lockfile that includes one of them now builds a different database.

---

## Custom FASTA files

In addition to OGRDB and GENE-DB, you can supply your own germline sequences via `custom_fasta`. Each entry is a path to a FASTA file. Use `sequence_type: nt` for nucleotide sequences or `sequence_type: aa` for amino acid; omit to auto-detect:

```yaml
custom_fasta:
  - path: my_germlines.fasta        # amino acid (default / auto-detected)
  - path: nt_germlines.fasta
    sequence_type: nt
```

The sequences must follow the IMGT alignment format (gaps represented as `.`). Custom FASTA entries are processed after OGRDB and GENE-DB and are not de-duplicated against them — use this for novel or proprietary germlines not present in either public database.

---

## Strains

For species with strain-specific germline sets in OGRDB (currently *Mus musculus*), a `strains:` key is required. Using an unknown strain name is a hard error — the build stops and lists the available strains:

```yaml
# single strain
- label: "Mus musculus"
  strains:
    - "C57BL/6"

# multiple strains — each is fetched independently and merged
- label: "Mus musculus"
  strains:
    - "C57BL/6"
    - "BALB/c"
```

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

For exact reproducibility, use `gracer db save-config` after a build. The exported `gracer-build.lock.yml` contains per-set pinned versions and the SHA-256 hash of the HMM database:

```yaml
build_info:
  gracer_version: 1.4.2
  built_at: 2026-04-22T10:15:00Z
  hmm_sha256: a3f9c2e1b8d47f3c...
ogrdb:
  species:
  - label: Homo sapiens
    set_versions:
      IGHC: 1
      IGH_VDJ: 9
      IGKappa_VJ: 4
      IGLambda_VJ: 3
  - label: Mus musculus
    strains: C57BL/6
    set_versions:
      C57BL/6 IGH: 5
```

For V-QUEST, `version:` accepts `"latest"`, an IMGT release string like `"202631-1"`, or an archive date `"YYYY-MM-DD"`; the resolved lockfile records the IMGT release string. Historical releases resolve against the [aretasg/vquest-releases](https://github.com/aretasg/vquest-releases) archive — pinning goes back to the archive's first automated harvest date. Live IMGT publishes only the current V-QUEST release, so any pin older than that would fail without the archive.
