"""Second pass over a fixed vocabulary. No out-of-vocabulary n-grams in memory."""
from collections import Counter
import math
from time import perf_counter

from ruasr.language.arpa import BOS, EOS
from ruasr.language.ngram import NGramLM, LN10
from ruasr.phonetics.g2p import Lexicon
from ruasr.storage.experiment import peak_rss
from .run import BASE, ROOT


def vocabulary(size):
    return Lexicon.load(BASE/"lexicon.txt" if size == 44537 else ROOT/f"{size}.txt")


def count(sentences, vocab, *, reserve_unseen=False):
    # Same continuation counts as train(..., max_vocab=...) for its selected V.
    # A missing word interrupts all crossing grams, without joining neighbours.
    ids = {w:w for w in vocab}
    pairs, triples = set(), Counter()
    for sentence in sentences:
        if not sentence:
            continue
        a = b = BOS
        for word in [*sentence, EOS]:
            c = EOS if word == EOS else ids.get(word)
            if b is not None and c is not None:
                pairs.add((b,c))
                if a is not None:
                    triples[a,b,c] += 1
            a,b = b,c
    lm = NGramLM(3)
    lm.counts[1] = Counter((c,) for b,c in pairs)
    del pairs
    lm.counts[2] = Counter((b,c) for a,b,c in triples)
    lm.counts[3] = triples
    lm._finalize()
    # Reserve uniform KN mass also for retained words with no continuations.
    if reserve_unseen:
        lm._vsize = len(ids)+1
    return lm


def backoff(lm, h):
    k = len(h)+1
    total = lm._tot[k].get(h, 0)
    return math.log(lm.discount*lm._types[k][h]/total) if total else 0.


def write(lm, vocab, path):
    # Explicit prefix closure, including histories preceded by a filtered token.
    pairs = set(lm.counts[2])
    pairs.update(lm._tot[3])
    pairs.discard((BOS,BOS))
    triples = lm.counts[3]
    n3 = len(triples)-lm._types[3].get((BOS,BOS),0)
    with path.open("w", encoding="utf8") as f:
        print("\\data\\", file=f)
        for k,n in enumerate([len(vocab)+2, len(pairs), n3],1):
            print(f"ngram {k}={n}", file=f)
        print("\n\\1-grams:", file=f)
        for w in sorted([*vocab, BOS, EOS]):
            p = -99 if w == BOS else lm.logprob(w)/LN10
            bow = backoff(lm,(w,))
            if w == BOS:
                bow += backoff(lm,(BOS,BOS))
            print(f"{p:.10f}\t{w}\t{bow/LN10:.10f}", file=f)
        print("\n\\2-grams:", file=f)
        for a,b in sorted(pairs):
            p = lm.logprob(b,lm._hist_for((a,)))/LN10
            print(f"{p:.10f}\t{a} {b}\t{backoff(lm,(a,b))/LN10:.10f}", file=f)
        print("\n\\3-grams:", file=f)
        for a,b,c in triples:
            if a == b == BOS:
                continue
            print(f"{lm.logprob(c,(a,b))/LN10:.10f}\t{a} {b} {c}", file=f)
        print("\n\\end\\", file=f)


def train(size):
    start = perf_counter()
    vocab = vocabulary(size).words()
    with (ROOT/"train.txt").open(encoding="utf8") as f:
        lm = count((s.split() for s in f), vocab, reserve_unseen=True)
    path = ROOT/f"{size}.arpa"
    tmp = path.with_suffix(".tmp")
    write(lm, vocab, tmp)
    tmp.replace(path)
    print(size, [len(d) for d in lm.counts], peak_rss(), perf_counter()-start, flush=True)


if __name__ == "__main__":
    for size in (44537,50000,100000):
        train(size)
