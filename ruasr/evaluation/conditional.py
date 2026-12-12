"""Likelihood of acoustic observations given fixed reference pronunciations."""
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from ruasr.acoustic.gmm import comp_loglik, logsumexp
from ruasr.audio.io import load_audio
from ruasr.clustering.tying import context_bank
from ruasr.features.frontend import FeatureExtractor
from ruasr.phonetics.context import encode_words, expand_words, isolated
from ruasr.phonetics.g2p import g2p_word, normalize_text
from ruasr.training.alignment import compile_graph, forward_backward


def _score(x, model, graph):
    ids, inv = np.unique(graph.pid, return_inverse=True)
    scores = comp_loglik(x, model.weights[ids], model.means[ids], model.vars[ids])
    return forward_backward(graph, logsumexp(scores)[:, inv])[0]


def _batch(args):
    examples, mono, tri, bank, sil, cfg, prior, pause = args
    fe = FeatureExtractor(cfg, prior)
    totals = np.zeros(2)
    frames = 0
    failed = []
    for uid, wav, words, ids in examples:
        x = fe.extract(load_audio(wav, cfg.sample_rate)).astype(np.float64)
        graphs = (compile_graph(words, mono.sil_id, mono.bank, pause),
                  compile_graph(ids, sil, bank, pause))
        scores = [_score(x, m, g) for m, g in zip((mono, tri), graphs)]
        if not np.isfinite(scores).all():
            failed.append(uid)
            continue
        totals += scores
        frames += len(x)
    return totals, frames, failed


def compare(rows, mono, tri, tree, cfg, prior, pause, jobs):
    if mono.phones != tri.phones or mono.dim != tri.dim:
        raise ValueError("incompatible acoustic models")
    phones = mono.phone_to_id
    silence = isolated(mono.sil_id)
    contexts = {silence}
    examples = []
    for u in rows:
        words = [[phones[p] for p in g2p_word(w)] for w in normalize_text(u.text)]
        expanded = expand_words(words, mono.sil_id)
        contexts.update(c for word in expanded for c in word)
        examples.append((u.id, u.wav, words, expanded))
    ids = {c: i for i, c in enumerate(sorted(contexts))}
    bank = context_bank(tri, tree, sorted(contexts))
    mapped = [(uid, wav, w, encode_words(ctx, ids)) for uid, wav, w, ctx in examples]
    tasks = [(mapped[i::jobs], mono, tri, bank, ids[silence], cfg, prior, pause)
             for i in range(min(jobs, len(rows)))]
    if jobs == 1:
        parts = [_batch(tasks[0])]
    else:
        with ProcessPoolExecutor(jobs) as pool:
            parts = list(pool.map(_batch, tasks))
    frames = sum(p[1] for p in parts)
    failed = [uid for _, _, errors in parts for uid in errors]
    if not frames:
        raise ValueError("no matched evaluation frames")
    base, tied = sum(p[0] for p in parts) / frames
    unseen = contexts - set(map(tuple, tri.contexts))
    return dict(utterances=len(rows) - len(failed), failed=failed, frames=frames, sil_prob=pause,
                unique_non_silence=len(contexts) - 1, unseen=len(unseen),
                mono_per_frame=float(base), tri_per_frame=float(tied), delta=float(tied - base))
