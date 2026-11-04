# gracer/output/: AIRR output

Module-level guidance for `gracer/output/`, loaded alongside the root [AGENTS.md](../../AGENTS.md) when working in this directory.

- [gracer/output/](./): AIRR output (empty `__init__.py`, as for `runner/`). [regions.py](regions.py) holds the per-scheme CDR/FWR boundaries (`_REGION_DEFS`), the `cdr_definition` choices with their native schemes (`CDR_DEFINITIONS`; `runner/domains.py` numbers a domain a second time under that scheme to read its regions) and `extract_regions`; [rows.py](rows.py) builds one domain's AIRR metadata and the column bookkeeping; [columns.py](columns.py) holds the fixed schema, the column batches, and their TSV/CSV/Parquet/DataFrame serialisation; [parallel_writer.py](parallel_writer.py) is the one writer; [writers.py](writers.py) has the public `airr_*_output` and `to_dataframe` wrappers; [encoding.py](encoding.py) has `encode_positions`, the fixed-width ML encoding of a DataFrame's position columns.
