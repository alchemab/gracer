import logging, time, math
from itertools import islice
from multiprocessing import Pool

logging.basicConfig(level=logging.WARNING)

from airrnarci.airrnarci import number_sequences_from_alignment, _DEFAULT_ALLOW
from airrnarci.hmm import run_hmmer
import pandas as pd

df = pd.read_csv("ERR220445_Heavy_Bulk.csv.gz", skiprows=1,
                 usecols=["fwr1_aa","cdr1_aa","fwr2_aa","cdr2_aa","fwr3_aa","cdr3_aa","fwr4_aa"])
df = df.dropna()
all_seqs = df[["fwr1_aa","cdr1_aa","fwr2_aa","cdr2_aa","fwr3_aa","cdr3_aa","fwr4_aa"]].apply("".join, axis=1).drop_duplicates().tolist()

NCPU = 10
SCHEME = "imgt"
REPEATS = 3


def grouper(n, iterable):
    it = iter(iterable)
    while chunk := list(islice(it, n)):
        yield chunk


def _worker(args):
    seqs, alns, scheme, allow, ag, species = args
    return number_sequences_from_alignment(seqs, alns, scheme, allow, ag, species)


def median(lst):
    s = sorted(lst)
    return s[len(s) // 2]


if __name__ == "__main__":
    print(f"{'Count':>8}  {'single':>8}  {'pool':>8}  winner")
    print("-" * 45)

    for count in [10_000, 30_000, 50_000, 100_000]:
        named = [(str(i), s) for i, s in enumerate(all_seqs[:count])]
        alns = run_hmmer(named, ncpu=NCPU, hmm_database="germline", bit_score_threshold=80)

        t_single = []
        for _ in range(REPEATS):
            t0 = time.perf_counter()
            number_sequences_from_alignment(named, alns, SCHEME, _DEFAULT_ALLOW, False, None)
            t_single.append(time.perf_counter() - t0)

        t_pool = []
        for _ in range(REPEATS):
            chunksize = max(1, math.ceil(count / NCPU))
            seq_chunks = list(grouper(chunksize, named))
            aln_chunks = list(grouper(chunksize, alns))
            worker_args = [(sc, ac, SCHEME, _DEFAULT_ALLOW, False, None)
                           for sc, ac in zip(seq_chunks, aln_chunks)]
            t0 = time.perf_counter()
            with Pool(NCPU) as pool:
                pool.map(_worker, worker_args)
            t_pool.append(time.perf_counter() - t0)

        ms, mp = median(t_single), median(t_pool)
        winner = "pool" if mp < ms else "single"
        print(f"{count:>8,}  {ms:>7.2f}s  {mp:>7.2f}s  {winner}", flush=True)
