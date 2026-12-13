"""Compare production search with exact Viterbi for fixed word strings."""
from itertools import product, groupby
import math
import hashlib
import numpy as np
from ruasr.acoustic.hmm import HMMBank
from ruasr.decoding.token_passing import StreamingDecoder
from ruasr.language.arpa import BOS, EOS
from ruasr.phonetics.context import expand_word, isolated
from ruasr.phonetics.g2p import normalize_text
from ruasr.training.alignment import compile_graph, viterbi
from ruasr.evaluation.metrics import cer, wer
from .common import errors, phones, summary


def language(m, cfg, words):
    h = (BOS,) * (m.lm.order-1)
    score = 0.
    for w in [*words, EOS]:
        if cfg.lm_scale:
            score += cfg.lm_scale*m.lm.logprob(w, h)
        h = h[1:]+(w,) if h else ()
    return score


def contexts(m, pron):
    a = m.acoustic
    return expand_word([a.phone_to_id[p] for p in pron], a.sil_id)


def pdf(m, ctx):
    return m.context_tree.lookup(ctx) if m.context_tree else m.acoustic.bank.pdf_ids[ctx[1]]


def components(m, cfg, words, spans):
    # Silence emissions and HMM costs are included in acoustic and transition.
    # "silence" is only the Bernoulli branch cost, including at both edges.
    taken = sum(s["word_index"] < 0 for s in spans)
    skip = len(words)+1-taken
    p = cfg.sil_prob
    parts = dict(acoustic=sum(s["acoustic"] for s in spans),
                 transition=sum(s["transition"] for s in spans),
                 lm=language(m, cfg, words), word_penalty=len(words)*cfg.word_penalty,
                 silence=(taken*math.log(p) if taken else 0.)+(skip*math.log1p(-p) if skip else 0.))
    return dict(components=parts, score=sum(parts.values()))


def describe(m, words, variants, frames):
    # frames contains (phone symbol, word number, state index) per frame.
    spans, t = [], 0
    a = m.acoustic
    for (symbol, wi, state), group in groupby(frames):
        entries = list(group)
        n = len(entries)
        mat = a.bank.transitions[a.phone_to_id[symbol]]
        if state == 0:
            spans.append(dict(phone=symbol, word_index=wi, begin=t*.01,
                              acoustic=0., transition=math.log(mat[0, 1])))
        s = spans[-1]
        k = state+1
        s["transition"] += math.log(mat[k, k+1]) + ((n-1)*math.log(mat[k, k]) if n > 1 else 0)
        t += n
        s.update(end=t*.01, duration=t*.01-s["begin"])
    labels = []
    for i, (w, v) in enumerate(zip(words, variants)):
        seq = [s for s in spans if s["word_index"] == i]
        labels.append(dict(word=w, variant=v+1, phones=[s["phone"] for s in seq],
                           begin=seq[0]["begin"], end=seq[-1]["end"]))
    return spans, labels


def detail(m, cfg, e, words, variants, frames, ids, expected):
    spans, labels = describe(m, words, variants, frames)
    for s in spans:
        i, j = round(s["begin"]*100), round(s["end"]*100)
        s["acoustic"] = float(e[np.arange(i, j), ids[i:j]].sum())
    result = components(m, cfg, words, spans)
    if getattr(m.lexicon, "weights", None):
        prior = sum(m.lexicon.log_weight(w,v) for w,v in zip(words,variants))
        result["components"]["pronunciation"] = prior
        result["score"] += prior
    if not math.isclose(result["score"], expected, rel_tol=1e-10, abs_tol=1e-6):
        raise ArithmeticError((result, expected))
    return dict(**result, words=labels, segments=spans)


def constrained(m, cfg, e, words, *, fixed=None):
    missing = [w for w in words if w not in m.lexicon]
    if missing or not words:
        return dict(available=not missing, reachable=False, oov=missing)
    am = m.acoustic
    best = None
    prons = [m.lexicon.prons[w] for w in words]
    for variants in product(*([fixed[i]] if fixed and i in fixed else range(len(p))
                              for i,p in enumerate(prons))):
        ctx = [isolated(am.sil_id)]
        seq = []
        for v, options in zip(variants, prons):
            start = len(ctx)
            ctx.extend(contexts(m, options[v]))
            seq.append(list(range(start, len(ctx))))
        bank = HMMBank(np.array([pdf(m, x) for x in ctx]), np.array([x[1] for x in ctx]),
                       am.bank.transitions)
        g = compile_graph(seq, 0, bank, cfg.sil_prob)
        path, score = viterbi(g, e[:, g.pid])
        if path is None:
            continue
        total = score + language(m, cfg, words)+len(words)*cfg.word_penalty
        if getattr(m.lexicon, "weights", None):
            total += sum(m.lexicon.log_weight(w,v) for w,v in zip(words,variants))
        if best is None or total > best["score"]:
            frames = [(am.phones[ctx[g.hmm[j]][1]], int(g.word[j]), int(j%3)) for j in path]
            best = detail(m, cfg, e, words, variants, frames, g.pid[path], total)
            best['states'] = (path % 3).tolist()
    return dict(available=True, reachable=best is not None, **(best or {}))


def recognize(m, cfg, e):
    dec = StreamingDecoder(m.tree, m.lm, cfg)
    dec.advance(e)
    return dec.finalize(), dec.stats


def analyze(m, cfg, e, reference, detailed=False):
    ref = normalize_text(reference)
    hyp, stats = recognize(m, cfg, e)
    text = " ".join(ref)
    rp = phones(text)
    hp = [p for word in hyp.words for p in m.lexicon.prons[word][0]]
    result = dict(text=text, hypothesis=hyp.text, reference_phones=rp, hypothesis_phones=hp,
                  frames=len(e), emissions_sha256=hashlib.sha256(np.ascontiguousarray(e)).hexdigest(),
                  reference_source="G2P", oov=[w for w in ref if w not in m.lexicon],
                  decoder_score=hyp.score if math.isfinite(hyp.score) else None,
                  ends=hyp.end_frames, dropped=stats["dropped"], CER=cer([text], [hyp.text]),
                  WER=wer([text], [hyp.text]), **errors(rp, hp))
    for name, sequence in (("reference_path", ref), ("hypothesis_path", hyp.words)):
        if sequence:
            result[name] = constrained(m, cfg, e, sequence)
    r, h = result.get("reference_path", {}), result.get("hypothesis_path", {})
    if r.get("reachable"):
        result["search_loss"] = r["score"] > hyp.score+1e-6
        if h.get("reachable"):
            result["reference_advantage"] = r["score"]-h["score"]
            result["delta"] = {k: v-h["components"][k] for k, v in r["components"].items()}
            if not math.isclose(sum(result["delta"].values()), result["reference_advantage"], abs_tol=1e-6):
                raise ArithmeticError("inconsistent forced alignment scores")
    if detailed and ref:
        result["forced_comparison"] = dict(
            status="OOV" if result["oov"] else "ok" if "delta" in result else "no_complete_path",
            scores={key: dict(reference=r["components"][key], hypothesis=h["components"][key],
                              difference=delta) for key, delta in result.get("delta", {}).items()})
    if h.get("reachable"):
        result["pruning_gap"] = h["score"]-hyp.score
    if hyp.words and (detailed or any(len(m.lexicon.prons[w]) > 1 for w in hyp.words)):
        from .trace import trace
        result["actual_path"] = trace(m, cfg, e, hyp)
        hp = [p for w in result["actual_path"]["words"] for p in w["phones"]]
        result.update(hypothesis_phones=hp, **errors(rp, hp))
        if r.get("reachable"):
            from .trace import first_loss
            result["reference_trace"] = first_loss(m, cfg, e, r)
    return result


def aggregate(rows):
    refs, hyps = [r["text"] for r in rows], [r["hypothesis"] for r in rows]
    known = [r for r in rows if not r["oov"]]
    return dict(records=len(rows), WER=wer(refs, hyps), CER=cer(refs, hyps),
                IV=len(known), IV_WER=wer([r["text"] for r in known], [r["hypothesis"] for r in known]),
                oov=sum(len(r["oov"]) for r in rows),
                search_losses=sum(bool(r.get("search_loss")) for r in rows),
                suboptimal_hyp_paths=sum(r.get("pruning_gap", 0) > 1e-6 for r in rows),
                **summary(rows))
