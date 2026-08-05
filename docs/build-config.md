# Customising the Build

The build is driven by `build_config.yml`, which controls germline sources, species, and versioning. Place a custom copy in your working directory and run `gracer db build`, or point to it explicitly with `gracer db build --build-config path/to/config.yml`.

## Presets

For common receptor-class builds, `--preset` skips the YAML step. Presets are repeatable; combine them to build one database covering multiple modalities.

| Preset | Source | Species | Loci |
| --- | --- | --- | --- |
| `antibody` | IMGT/GENE-DB | *Homo sapiens*, *Mus musculus* | IGH, IGK, IGL |
| `tcr` | IMGT/GENE-DB | *Homo sapiens*, *Mus musculus* | TRA, TRB, TRG, TRD |
| `vhh` | IMGT/GENE-DB | *Vicugna pacos* | IGH |
| `vnar` | IMGT/V-QUEST reference (bundled) | Chondrichthyes (8 shark taxa) | IGH |

```bash
gracer db build --preset tcr
gracer db build --preset vhh
gracer db build --preset vnar
gracer db build --preset antibody --preset tcr    # combine
```

`--preset` and `--build-config` are mutually exclusive. For anything a preset doesn't cover (other species, other strains, custom FASTA), use `build_config.yml`.

Note: `--preset vhh` covers only *Vicugna pacos* because it is the only camelid with IGH V+J alleles in IMGT/GENE-DB. `--preset tcr` covers only human and mouse for the same reason (see [numbering-schemes.md](numbering-schemes.md) for TCR chain-scheme constraints). `--preset vnar` covers all eight elasmobranch species carried by IMGT/V-QUEST reference (~108 IGHV alleles); shark VNAR domains can only be numbered under the IMGT scheme — Chothia/Kabat/Martin/AHo positions are undefined for VNAR's deleted-CDR2 fold. Unlike the other presets, `vnar` reads its source FASTAs from a bundled copy under [gracer/build_database/data/vnar/](../gracer/build_database/data/vnar/) rather than fetching V-QUEST live — see [V-QUEST reproducibility](#reproducibility-caveat-for-v-quest-sourced-builds) below.

## Discovering available species

`gracer db list-species` prints the species and loci exposed by OGRDB and IMGT/GENE-DB (latest release). Labels are shown exactly as they must appear under `ogrdb.species[*].label` / `gene_db.species[*].label` — including any strain suffix for GENE-DB (e.g. `Bos taurus_Hereford`).

Each entry is annotated with per-locus `V/J/D` allele counts. The listing only shows loci that are **buildable** (V ≥ 1 and J ≥ 1); entries whose loci are all fragmentary (e.g. a strain with a single J allele) are hidden entirely — a summary line reports how many were skipped. For OGRDB, one row is emitted per (species, strain), so you can see which mouse strains actually have a complete germline set. Use `gracer.list_ogrdb_available()` / `gracer.list_genedb_available()` in Python if you need to inspect the fragmentary entries (for example, to combine V from one entry with J from another).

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
  exclude_partial: true

gene_db:
  enabled: true
  version: latest
  species:
    - label: "Homo sapiens"
      loci: [IGH, IGK, IGL]
    - label: "Mus musculus"
      loci: [IGH, IGK, IGL]
  # Additional species available in GENE-DB (add to species: above to include):
  #   - label: "Rattus norvegicus_BN; Sprague-Dawley"
  #     loci: [IGH]
  #   - label: "Rattus norvegicus_BN/SsNHsdMCW"
  #     loci: [IGK, IGL]
  #   - label: "Oryctolagus cuniculus"
  #     loci: [IGH, IGK]
  #   - label: "Oryctolagus cuniculus_Thorbecke inbred"
  #     loci: [IGL]
  #   - label: "Sus scrofa"
  #     loci: [IGH, IGK, IGL]
  #   - label: "Vicugna pacos"
  #     loci: [IGH]
  #   - label: "Bos taurus_Holstein"
  #     loci: [IGH]
  #   - label: "Bos taurus_Hereford"
  #     loci: [IGK, IGL]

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

**OGRDB** (optional) — [Open Germline Receptor Database](https://ogrdb.airr-community.org). AIRR-Community-stewarded, evidence-based germline sets with monotonic per-set version numbers ideal for exact pinning. Currently covers *Homo sapiens*, *Mus musculus*, and *Macaca mulatta*. Disabled by default (`enabled: false`); set `enabled: true` to activate. Enable when you need evidence-based inclusion criteria or per-set version pinning; concordance with GENE-DB on human V-gene calls is ≥98% (see [publication §3.5](publication_draft3.md#germline-database-choice-ogrdb-vs-imgtgene-db)), so for typical numbering work the two are effectively interchangeable.

**V-QUEST reference** (optional) — [IMGT/V-QUEST reference directory](https://www.imgt.org/download/V-QUEST/IMGT_V-QUEST_reference_directory/). Per-species/group per-locus FASTAs. Covers taxa that GENE-DB does not (Chondrichthyes / shark VNAR, Teleostei, Nonhuman_primates group, etc.). Disabled by default; set `enabled: true` to activate. Unlike GENE-DB, V-QUEST exposes only the current IMGT release — see the reproducibility caveat below. The `vnar` preset short-circuits this by reading from a bundled shark corpus (`v_quest.bundle: "vnar"`, resolved to [gracer/build_database/data/vnar/](../gracer/build_database/data/vnar/)) so its output is byte-deterministic across gracer installs regardless of the live V-QUEST release.

When multiple sources are active, tie-break priority on species overlap is **GENE-DB → OGRDB → V-QUEST → custom_fasta**: any species written by a higher-priority source is skipped by all lower-priority ones. Because OGRDB carries only IG loci, a GENE-DB entry that only requested TCR loci for a species does not block OGRDB IG for the same species — so a mixed build like `gene_db: [{label: "Homo sapiens", loci: [TRA, TRB, TRG, TRD]}]` + `ogrdb: [{label: "Homo sapiens"}]` cleanly composes into OGRDB human IG plus GENE-DB human TCR.

---

## Adding species only available in GENE-DB

GENE-DB species labels are matched **verbatim** against the IMGT FASTA header field 3. Strain suffixes are part of the label (e.g. `Bos taurus_Hereford`). Use the optional `loci:` key to restrict which chain types are downloaded.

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
      loci: [IGH, IGK]
    - label: "Oryctolagus cuniculus_Thorbecke inbred"
      loci: [IGL]
    - label: "Sus scrofa"
      loci: [IGH, IGK, IGL]
```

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

For GENE-DB, strains are part of the label string (e.g. `"Bos taurus_Hereford"`).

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

---

## Reproducibility caveat for V-QUEST-sourced builds

OGRDB and GENE-DB both expose historical releases, so a lockfile with pinned versions is sufficient to re-fetch identical source FASTAs at any later date and reproduce the build. **V-QUEST reference does not** — IMGT only publishes the current release, with no accessible archive of past release strings. The `v_quest.species[*].version` field in the lockfile therefore captures the release *at build time* for audit, but a live rebuild against a newer release will hard-fail if the pinned string no longer matches (or silently drift if pinned to `latest`).

The **`vnar` preset sidesteps this** by pointing at bundled FASTAs shipped inside the package (`v_quest.bundle: "vnar"` → [gracer/build_database/data/vnar/](../gracer/build_database/data/vnar/)) rather than fetching from IMGT at build time. The bundle's `SOURCE.txt` records the pinned release string; a rebuild with the same gracer version is byte-deterministic regardless of what IMGT is serving today. To bump the bundle to a newer V-QUEST release, run [scripts/refresh_vnar_bundle.py](../scripts/refresh_vnar_bundle.py) and commit the resulting FASTAs + `SOURCE.txt`.

For **custom** V-QUEST-sourced builds (species/groups outside the vnar bundle, configured via `build_config.yml` with `v_quest.enabled: true` and no `bundle:` key), the caveat still applies — those builds fetch live and inherit the no-historical-archive limitation. In that case:

If you need to reproduce a V-QUEST-sourced build after its release string has moved on, archive the built database directly rather than trying to re-fetch:

```bash
# 1. Locate the installed database directory.
DB_DIR=$(python -c "from gracer.cli.common import _DB_DIR; print(_DB_DIR)")

# 2. Archive everything: the HMM library + pressed indices + database.json +
#    lockfile + build_info hash. This is the fully-resolved artefact.
tar czf gracer-db-$(date +%Y%m%d).tar.gz -C "$(dirname "$DB_DIR")" "$(basename "$DB_DIR")"

# 3. To restore on another machine (same gracer version):
tar xzf gracer-db-YYYYMMDD.tar.gz -C "$(dirname "$DB_DIR")"
```

The archive is self-contained: the HMM SHA-256 in `build_info.yml` verifies the restored database is byte-identical to the original. This works for builds mixing any combination of sources — OGRDB, GENE-DB, V-QUEST, and custom FASTA — and is the recommended long-term reproducibility artefact for any custom V-QUEST-sourced build. The `--preset vnar` case does not need this workaround because it reads from the bundled shark corpus and reproduces byte-for-byte from the gracer install itself.
