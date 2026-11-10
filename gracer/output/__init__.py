"""AIRR output: turning SequenceResults into rows, tables and files.

- regions.py          per-scheme CDR/FWR boundaries and ``extract_regions``
- rows.py             one domain's AIRR metadata and the column bookkeeping
- columns.py          the fixed schema, the column batches, and their
                      TSV/CSV/Parquet/DataFrame serialisation
- parallel_writer.py  the one writer for every file output
- writers.py          the public ``airr_*_output`` and ``to_dataframe`` wrappers
- encoding.py         ``encode_positions`` and ``align_embeddings``

Empty, like ``gracer.runner``: pool workers import what they need directly.
``to_dataframe``, ``encode_positions`` and ``align_embeddings`` are public on
``gracer``.
"""
