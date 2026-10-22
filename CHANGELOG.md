# Changelog

User-facing changes to gracer. A change that moves numbering, germline calls or
the built database says so, since those decide whether a rebuilt database or a
re-run repertoire will differ.

## Unreleased

### Fixed

- `cdr_definition` is applied when germline assignment is on. Before, any of
  `assign_germline`, `assign_d_gene`, `assign_c_gene`, `fill_fwr1` or
  `mutations` left the region columns, `cdr*_aa`/`fwr*_aa` and `junction_aa`
  on the scheme's own CDR boundaries.
- A read that stops before the J region gets no J call. It used to get the
  first allowed J allele at identity 0, together with a `j_region_len`. The
  same applies to a V call when no V germline residue falls in the read's span.
- Lockfiles keep `loci` on OGRDB and V-QUEST entries. Before, a
  loci-restricted build could not be reproduced from its own lockfile.
- OGRDB fetch failures stop the build: a germline set or gapped FASTA that
  cannot be fetched, or an unknown species. Before, the build warned and
  installed a database without those genes.
- OGRDB mouse builds include the light-chain J genes. OGRDB files them in
  sets with no strain (`IGKJ (all strains)`, `IGLJ (all strains)`), which the
  strain filter skipped, so every mouse kappa and lambda build had V genes
  only. Builds that include OGRDB mouse change.
- A bare OGRDB `Mus musculus` takes every strain, as a bare GENE-DB label
  does, instead of stopping the build until `strains:` is given. Alleles
  several strains share are written once. A label OGRDB uses for different
  genes in different strains is kept for each, with the strain appended
  (`IGKV-YKPT_NZB-BlNJ`).
- A species and chain with no `*01` allele gets an HMM, built from one allele
  per gene. OGRDB mouse names alleles with temporary labels (`IGKV-YZJK`) that
  carry no number, so it had no HMM: mouse reads were aligned against other
  species' HMMs, and an OGRDB-only mouse build failed. Sets with a `*01` are
  unchanged; every preset builds byte-identical databases.
- An OGRDB allele missing from its set's gapped FASTA is skipped. Before, it
  could take the sequence of another allele of the same gene.
- A domain whose framework needs more than 52 insertion codes is left out and
  counted in `unnumbered_domains`. Before, it raised and stopped the whole run.
- A shark VNAR hit under a non-IMGT scheme or CDR definition is left out and
  counted in `unnumbered_domains`, with a one-time notice. Before, it raised
  `SchemeError` and stopped the whole run.
- igblastp rows report `productive` as empty, since igblastp has no reading
  frame. Before, it was always `F`, which contradicted `stop_codon`.
- igblast results parse species keys of any length (`Mus_musculus_castaneus`,
  `Chondrichthyes`), and `species` matches them exactly.
- igblastp places FWR4 with the J motifs used to gap the database, so J genes
  without W/F-G-x-G (TRGJP1 FAEG, shark G-x-G) no longer get FWR4 from their
  first residue.
- `align_embeddings` works on pandas before 2.2.
- If an earlier install's rollback failed partway, the next `db build`
  restores the previous database instead of deleting its backup.
- A corrupt `database.json` raises on every call. Before, it failed once and
  every later call ran with no germlines.

### Changed

- `species` given as a bare string, rather than a list, raises `TypeError`.
  `restrict=[]` raises `ValueError`. Both used to return no domains silently.
- `number()` checks its options before reading the input.
- `gracer.__version__` is available.
- Minimum versions are numpy 1.26 and pandas 2.1.1, the oldest releases with
  Python 3.12 wheels. CI tests the suite against the lowest allowed versions.
- The Docker image installs from `uv.lock`.

## 1.0.0

First release.
