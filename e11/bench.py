"""Compare counting in clean processes on the same small corpus and vocabulary."""
import argparse
from collections import Counter
import hashlib
from itertools import islice
from time import perf_counter

from ruasr.language.ngram import NGramLM
from ruasr.storage.experiment import peak_rss
from .run import ROOT
from .train import count


def sentences():
    with (ROOT/"train.txt").open(encoding="utf8") as src:
        for i,line in enumerate(islice(src,100000)):
            if i % 2 == 0:
                yield line.split()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("method", choices=("existing","two"))
    args = parser.parse_args()
    start = perf_counter()
    if args.method == "existing":
        lm = NGramLM.train(sentences(), max_vocab=10000)
    else:
        freq = Counter(w for s in sentences() for w in s)
        keep = sorted(freq, key=lambda w:(freq[w],w))[-10000:]
        lm = count(sentences(), keep)
    print(args.method, perf_counter()-start, peak_rss(), [len(d) for d in lm.counts])
    digest = hashlib.sha256()
    for counts in lm.counts:
        for key in sorted(counts):
            digest.update(f"{key}={counts[key]}\n".encode())
    for s in islice(sentences(), 1000):
        digest.update(lm.sentence_logprob(s).hex().encode())
    print(digest.hexdigest())


if __name__ == "__main__":
    main()
