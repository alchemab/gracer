"""AIRR output: turning SequenceResults into rows, tables and files.

- regions.py          per-scheme CDR/FWR boundaries and ``extract_regions``
- rows.py             AIRR row dicts and the column-layout bookkeeping
- writers.py          the SequenceResult writers (``airr_*_output``) and
                      ``to_dataframe``
- parallel_writer.py  ``annotate``'s writer for rows built in pool workers

Empty, like ``gracer.runner``: pool workers import rows.py and
parallel_writer.py directly. ``to_dataframe`` is public on ``gracer``.
"""
