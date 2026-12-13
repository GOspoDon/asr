from dataclasses import replace, asdict
from collections import Counter
import numpy as np
from ruasr.audio.io import load_audio
from ruasr.data.kaldi import load_data_dir, read_kv
from ruasr.phonetics.g2p import Lexicon, normalize_text
from ruasr.runtime.model import ASRModel
from .common import model, dump, OUT, emissions
from .lexical import analyze, aggregate


def compare(name, data, limit, modes, output):
    m = model(name)
    rows = {key: [] for key in modes}
    for u in load_data_dir(data, need_text=True)[:limit]:
        e = emissions(m, load_audio(u.wav))
        for mode, changes in modes.items():
            r = analyze(m, replace(m.decoder_cfg, **changes), e, u.text)
            rows[mode].append(dict(id=u.id, **r))
        print(u.id, flush=True)
    for mode, results in rows.items():
        stats = aggregate(results)
        dump(dict(model=name, data=data, config=asdict(replace(m.decoder_cfg, **modes[mode])),
                  **stats, rows=results), OUT/f"{output}_{name}_{mode}.json")
        print(mode, {k: v for k, v in stats.items() if k != "confusion"})


SEARCH = dict(default={}, active=dict(max_active=1536), histories=dict(max_histories=16),
              ends=dict(max_word_ends=0), beam=dict(beam=500), penalty=dict(word_penalty=-15),
              no_lm=dict(lm_scale=0), wide=dict(max_active=2048, max_histories=16,
                                               max_word_ends=0, beam=500))


def controls(name):
    """Fixed natural subset + explicitly spliced repetition, identical across sizes."""
    m = model(name)
    data = {int(u.id.rsplit("-", 1)[1]): u for u in load_data_dir("data/dev")}
    examples = []
    for k in (28, 96, 230, 253, 775):
        u = data[k]
        examples.append((u.id, u.text, load_audio(u.wav)))
    x = examples[1][-1]
    examples.append(("splice096", "тнт тнт", np.r_[x, np.zeros(2400, np.float32), x]))
    freq = Counter(w for text in read_kv("data/train/text").values() for w in normalize_text(text))
    seeds = "звезды х д т тнт ок окей включи клаб включить".split()
    vocabulary = seeds + sorted(set(m.lexicon.words())-set(seeds), key=lambda w: (-freq[w], w))
    features = [(uid, text, emissions(m, x)) for uid, text, x in examples]
    for size in (10, 100, 1000):
        lex = Lexicon()
        for w in vocabulary[:size]:
            for pron in m.lexicon.prons[w]:
                lex.add(w, pron)
        assert len(lex) == size and all(w in lex for _, t, _ in examples for w in t.split())
        lex.save(OUT/f"{name}_{size}.txt")
        small = ASRModel(m.acoustic, lex, m.lm, m.feat_cfg, m.cmn_prior, m.decoder_cfg, m.context_tree)
        for label, scale in (("normal", m.decoder_cfg.lm_scale), ("off", 0)):
            cfg = replace(m.decoder_cfg, lm_scale=scale)
            rows = [dict(id=uid, **analyze(small, cfg, e, text)) for uid, text, e in features]
            stats = aggregate(rows)
            print(name, size, label, stats["WER"], [r["hypothesis"] for r in rows], flush=True)
            dump(dict(model=name, size=size, config=asdict(cfg), rows=rows, **stats),
                 OUT/f"control_{name}_{size}_{label}.json")


def pruning(name, data, limit):
    from .lexical import constrained
    from .trace import first_loss
    m = model(name)
    rows = {}
    for u in load_data_dir(data, need_text=True)[:limit]:
        ref = normalize_text(u.text)
        if any(w not in m.lexicon for w in ref):
            continue
        e = emissions(m, load_audio(u.wav))
        path = constrained(m, m.decoder_cfg, e, ref)
        rows[u.id] = (first_loss(m, m.decoder_cfg, e, path) if path["reachable"]
                      else dict(reason="unreachable"))
    dump(rows, OUT/f"pruning_{name}.json")
    print(Counter(r["reason"] for r in rows.values()))
