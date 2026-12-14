"""Командная строка:  python -m ruasr <команда> --help

Подготовка и обучение
  features   wav.scp -> NPY + index.tsv + frontend.json
  lexicon    слова (из транскрипций / текста / ЯМ) -> словарь произношений (G2P)
  lm         текстовый корпус -> языковая модель в формате ARPA
  train      обучить акустическую модель (acoustic.npz) по признакам и транскрипциям
  pack       положить в папку модели языковую модель и словарь для распознавания
Распознавание и оценка
  recognize  распознать WAV-файл(ы)
  live       распознавание в реальном времени: микрофон / файл / stdin
  evaluate   CER, WER, RTF на data-директории (wav.scp + text)
  tune       подобрать lm_scale / word_penalty
  devices    список микрофонов
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from typing import Iterable, List

import numpy as np

from ruasr.language.arpa import ArpaLM
from ruasr.audio.io import load_audio
from ruasr.config import DecoderConfig, FeatureConfig, TrainConfig, from_dict, to_dict
from ruasr.phonetics.g2p import Lexicon, all_phones, normalize_text, tokens_pronounceable
from ruasr.data.kaldi import load_data_dir, read_kv
from ruasr.evaluation.metrics import cer, wer


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def parse_list(s: str, typ=float):
    return [typ(x) for x in s.split(",") if x.strip()]


def sentences(texts, datas, yo_to_ye=False):
    """Stream normalized training sentences, retaining only the vocabulary."""
    bad = 0
    paths = [(p, False) for p in texts or []]
    paths.extend((os.path.join(d, "text"), True) for d in datas or [])
    for path, keyed in paths:
        with open(path, encoding="utf8") as lines:
            for line in lines:
                if keyed:
                    line = line.strip().partition(" ")[2]
                toks = normalize_text(line, yo_to_ye)
                if toks and tokens_pronounceable(toks):
                    yield [sys.intern(word) for word in toks]
                elif toks:
                    bad += 1
    if bad:
        log(f"Skipped {bad} invalid sentences")


# ============================================================================ подготовка и обучение
def cmd_features(a):
    from ruasr.data.corpus import extract_features
    utts = load_data_dir(a.data)
    extract_features(utts, a.out, FeatureConfig(), a.jobs, log, a.shard_mib, a.trust_cache)


def cmd_lexicon(a):
    words = {w for s in sentences(a.text, a.data, a.yo_to_ye) for w in s}
    if a.lm:
        lm = ArpaLM.load(a.lm)
        words |= set(lm.top_words(a.max_vocab) if a.max_vocab else lm.vocab())
    if not words:
        sys.exit("Нет слов: укажите --data, --text и/или --lm")
    from ruasr.phonetics.g2p import is_russian_word
    lex, bad = Lexicon.build([w for w in words if is_russian_word(w)], Lexicon.load(a.dict) if a.dict else None)
    lex.save(a.out)
    log(f"[словарь] слов: {len(lex)} -> {a.out}" + (f" (без произношения: {len(bad)})" if bad else ""))


def cmd_lm(a):
    from ruasr.language.ngram import NGramLM
    from itertools import chain
    stream = enumerate(sentences(a.text, a.data, a.yo_to_ye), 1)
    first = next(stream, None)
    if first is None:
        sys.exit("Нет предложений: укажите --text и/или --data")
    def counted():
        nonlocal count
        for count, sentence in chain([first], stream):
            yield sentence

    count = 0
    lm = NGramLM.train(counted(), order=a.order, min_count=a.min_count, max_vocab=a.max_vocab)
    lm.write_arpa(a.out)
    log(f"[ЯМ] предложений: {count}, слов в словаре: {len(lm.vocab())}, порядок {a.order} -> {a.out}")


def cmd_train(a):
    from ruasr.storage.feature_store import FeatureStore
    from ruasr.storage.acoustic_io import save_acoustic
    from ruasr.training.trainer import train_acoustic, frame_alignments
    from ruasr.storage.experiment import Experiment, identity
    utts = load_data_dir(a.data)
    store = FeatureStore.for_rows(a.feats,utts,trust_cache=a.trust_cache)
    source = store.source
    utts = [u for u in utts if u.text]
    feat_cfg, prior, feats = store.cfg, store.prior, store.refs
    lex = Lexicon.load(a.lexicon)
    phones = all_phones() + lex.extra_phones
    if len(set(phones)) != len(phones):
        raise ValueError("duplicate training phones")
    p2i = {p: i for i, p in enumerate(phones)}
    items, ids, no_feats, no_pron = [], [], 0, 0
    encoded = {(w,i): [p2i.get(p) for p in pron] for w, prons in lex.prons.items()
               for i,pron in enumerate(prons)}
    for u in utts:
        toks = normalize_text(u.text, a.yo_to_ye)
        if u.id not in feats:
            no_feats += 1
        elif not toks or not all(w in lex for w in toks):
            no_pron += 1
        else:
            seq = [encoded[key] for key in lex.selected(u.id,toks)]
            if any(None in pron for pron in seq):
                no_pron += 1
                continue
            ids.append(u.id)
            items.append((feats[u.id], seq))
    log(f"[данные] записей для обучения: {len(items)} (нет признаков: {no_feats}; нет произношения/цифры/латиница: {no_pron})")
    tcfg = TrainConfig(n_jobs=a.jobs, algorithm=a.algorithm, seed=a.seed)
    if a.mixtures:
        tcfg.mixtures = parse_list(a.mixtures, int)
    if a.iters:
        tcfg.iters = parse_list(a.iters, int)
    if len(tcfg.iters) != len(tcfg.mixtures):
        sys.exit("--iters и --mixtures должны быть одной длины")
    if (not tcfg.mixtures or any(n <= 0 or n & (n - 1) for n in tcfg.mixtures)
            or tcfg.mixtures != sorted(tcfg.mixtures) or min(tcfg.iters) < 1 or a.jobs < 1):
        raise ValueError("invalid mixture schedule, iteration count or jobs")
    os.makedirs(a.out, exist_ok=True)
    if (a.resume or a.phase != "all") and not a.experiment:
        raise ValueError("resume and phases require --experiment")
    run = None
    if a.experiment:
        inputs = identity(a.data, a.feats, a.lexicon, source, phones, a.yo_to_ye, trust_cache=a.trust_cache)
        run = Experiment(a.experiment, tcfg, feat_cfg, prior, inputs, a.resume)
    restored = run.restore() if run else None
    if a.phase == "flat" and restored:
        log(f"Flat start already complete (step {run.step})")
        return
    if a.phase == "em" and restored and run.step == sum(tcfg.iters):
        model = restored[0]
        save_acoustic(a.out, model, feat_cfg, prior)
    elif a.phase == "align":
        if not restored or run.step != sum(tcfg.iters):
            raise ValueError("alignment requires completed training")
        model = restored[0]
    else:
        model = train_acoustic(items, phones, feat_cfg.feat_dim, tcfg,
                               feat_cfg.frame_shift_ms / 1000.0, log, run.checkpoint if run else None,
                               restored, a.phase == "flat")
        if a.phase == "flat":
            return
        save_acoustic(a.out, model, feat_cfg, prior)
    if run and a.phase in ("all", "align"):
        run.alignments(frame_alignments(model, zip(ids, items), tcfg.sil_prob))
    if a.phase == "align":
        log(f"Alignments: {run.root / 'alignments'}")
        return
    log(f"[готово] acoustic.npz и config.json в {a.out}. Для распознавания добавьте ЯМ и словарь: "
        f"python -m ruasr pack --model {a.out} --lm lm.arpa.gz --lexicon lexicon.txt")


def cmd_pack(a):
    from ruasr.runtime.model import ASRModel, attach
    attach(a.model, a.lm, a.lexicon)
    m = ASRModel.load(a.model)
    log(f"[готово] модель {a.model} полная: {len(m.lexicon)} слов в словаре, ЯМ порядка {m.lm.order}")


# ============================================================================ распознавание
def _load(a):
    from ruasr.runtime.model import ASRModel
    model = ASRModel.load(a.model, lexicon_path=getattr(a, "lexicon", None))
    cfg = from_dict(DecoderConfig, to_dict(model.decoder_cfg))
    if getattr(a, "decoder", None):
        cfg = cfg.preset(a.decoder)
    for name in ("beam", "lm_scale", "word_penalty", "sil_prob", "max_active", "max_histories", "max_word_ends", "lookahead", "recombine_first"):
        v = getattr(a, name, None)
        if v is not None:
            setattr(cfg, name, v)
    if cfg.max_active < 0:
        raise ValueError("max-active must be nonnegative")
    if cfg.max_active == 0 and not getattr(a, "allow_unbounded", False):
        raise ValueError("Unlimited search requires --allow-unbounded")
    return model, cfg


def cmd_recognize(a):
    model, cfg = _load(a)
    rec = model.recognizer(cfg)
    n = int(rec.sample_rate * a.chunk_ms / 1000)
    for path in a.files:
        wav = load_audio(path, rec.sample_rate)
        rec.reset()
        last = ""
        for i in range(0, len(wav), n):
            rec.accept_waveform(wav[i:i + n])
            if a.partials:
                p = rec.partial()
                if p != last:
                    print(f"  … {p}", file=sys.stderr)
                    last = p
        res = rec.finalize()
        print(f"{path}\t{res.text}" + (f"\tRTF={res.rtf:.3f}" if a.rtf else ""))


def cmd_devices(a):
    from ruasr.audio.sources import list_input_devices
    for line in list_input_devices():
        print(line)


def cmd_live(a):
    from ruasr.audio.endpoint import Segmenter
    from ruasr.audio.sources import FileSource, MicrophoneSource, StdinSource
    model, cfg = _load(a)
    rec = model.recognizer(cfg)
    sr = rec.sample_rate
    if a.source == "mic":
        src = MicrophoneSource(a.device, sr, a.block_ms)
        log(f"Микрофон: {src.device_name} (захват {src.capture_sr} Гц). Говорите. Ctrl+C — выход.")
    elif a.source == "file":
        if not a.file:
            sys.exit("--source file требует --file путь.wav")
        src = FileSource(a.file, sr, a.block_ms, realtime=a.realtime)
    else:
        src = StdinSource(sr, a.block_ms)
    seg = Segmenter(sr, end_silence_s=a.end_silence, max_utt_s=a.max_utt)
    out_f = open(a.output, "a", encoding="utf-8") if a.output else None
    tty = sys.stdout.isatty()
    tot_audio = tot_proc = 0.0
    state = {"in": False, "last": ""}

    def finish():
        nonlocal tot_audio, tot_proc
        res = rec.finalize()
        tot_audio += res.audio_sec
        tot_proc += res.proc_sec
        if tty:
            sys.stdout.write("\r" + " " * 100 + "\r")
        if res.text:
            print(f"[{time.strftime('%H:%M:%S')}] {res.text}" + (f"   (RTF {res.rtf:.2f})" if a.rtf else ""), flush=True)
            if out_f:
                out_f.write(res.text + "\n")
                out_f.flush()
        rec.reset()
        state.update({"in": False, "last": ""})

    def handle(events):
        for ev, audio in events:
            if ev == "start":
                rec.reset()
                state["in"] = True
                rec.accept_waveform(audio)
            elif ev == "audio" and state["in"]:
                rec.accept_waveform(audio)
            elif ev == "end" and state["in"]:
                finish()

    try:
        for chunk in src:
            handle(seg.push(chunk))
            if state["in"] and tty and a.partials:
                p = rec.partial()
                if p != state["last"]:
                    sys.stdout.write("\r" + ("… " + p)[:99].ljust(100))
                    sys.stdout.flush()
                    state["last"] = p
        handle(seg.flush())
    except KeyboardInterrupt:
        handle(seg.flush())
    finally:
        src.close()
        if out_f:
            out_f.close()
    if tot_audio > 0:
        log(f"Итого: аудио {tot_audio:.1f} с, обработка {tot_proc:.1f} с, RTF = {tot_proc / tot_audio:.3f}")
    if a.source == "mic" and (src.dropped_blocks or src.overflows):
        log(f"Внимание: потеряно блоков {src.dropped_blocks}, переполнений входа {src.overflows} — система не успевает")


def _init_eval(model_dir, cfg, chunk_ms, lexicon=None):
    from ruasr.runtime.model import ASRModel
    global _eval_rec, _eval_chunk
    _eval_rec = ASRModel.load(model_dir, lexicon_path=lexicon).recognizer(cfg)
    _eval_chunk = chunk_ms


def _eval_one(wav):
    from ruasr.runtime.model import recognize_waveform
    return recognize_waveform(_eval_rec, load_audio(wav, _eval_rec.sample_rate), _eval_chunk)


def _evaluate_rows(model, cfg, a, utts):
    from concurrent.futures import ProcessPoolExecutor
    from ruasr.runtime.model import recognize_waveform
    if a.jobs == 1:
        rec = model.recognizer(cfg)
        for u in utts:
            yield recognize_waveform(rec, load_audio(u.wav, rec.sample_rate), a.chunk_ms)
    else:
        with ProcessPoolExecutor(a.jobs, initializer=_init_eval,
                                 initargs=(a.model, cfg, a.chunk_ms, getattr(a, "lexicon", None))) as pool:
            yield from pool.map(_eval_one, (u.wav for u in utts))


def cmd_evaluate(a):
    start = time.monotonic()
    model, cfg = _load(a)
    load_s = time.monotonic()-start
    utts = load_data_dir(a.data, need_text=True)
    if a.limit:
        utts = utts[:a.limit]
    refs, hyps, tot_a, tot_p = [], [], 0.0, 0.0
    stats = {}
    out = open(a.out, "w", encoding="utf-8") if a.out else None
    for i, (u, res) in enumerate(zip(utts, _evaluate_rows(model, cfg, a, utts))):
        ref = " ".join(normalize_text(u.text, a.yo_to_ye))
        refs.append(ref)
        hyps.append(res.text)
        tot_a += res.audio_sec
        tot_p += res.proc_sec
        for key, value in res.stats.items():
            previous = stats.get(key, 0)
            stats[key] = max(previous, value) if key.startswith("peak") or key == "nodes" else previous + value
        stats["unreachable"] = stats.get("unreachable", 0) + int(res.score == float("-inf"))
        if out:
            out.write(f"{u.id}\t{ref}\t{res.text}\n")
        if i < a.show:
            print(f"REF: {ref}\nHYP: {res.text}\n")
    if out:
        out.close()
    wall = time.monotonic()-start
    wall_rtf = wall/max(tot_a,1e-9)
    if a.metrics:
        from ruasr.config import save_json
        words = [w for ref in refs for w in ref.split()]
        missing = sum(w not in model.lexicon for w in words)
        save_json(a.metrics, dict(search=stats, decoder=to_dict(cfg), utterances=len(refs), cer=cer(refs, hyps), wer=wer(refs, hyps),
                                  jobs=a.jobs, wall_s=wall, wall_rtf=wall_rtf, parent_load_s=load_s,
                                  processing_rtf=tot_p/max(tot_a,1e-9),
                                  audio_s=tot_a, processing_s=tot_p, oov=missing / max(len(words), 1),
                                  words=len(words), unknown=missing,
                                  rtf=tot_p / max(tot_a, 1e-9)))
    print(f"Записей: {len(refs)}   аудио: {tot_a:.1f} с")
    print(f"CER = {100 * cer(refs, hyps):.2f}%    WER = {100 * wer(refs, hyps):.2f}%    "
          f"processing RTF = {tot_p/max(tot_a,1e-9):.3f}  wall RTF = {wall_rtf:.3f} (jobs={a.jobs})")


def _init_tune(path, grid):
    from ruasr.runtime.model import ASRModel
    from ruasr.decoding.token_passing import StreamingDecoder
    global _tune_model, _decoders
    _tune_model = ASRModel.load(path)
    _decoders = [StreamingDecoder(_tune_model.tree, _tune_model.lm, cfg) for cfg in grid]


def _tune_one(wav):
    from ruasr.features.frontend import FeatureExtractor
    model = _tune_model
    fe = FeatureExtractor(model.feat_cfg, model.cmn_prior)
    sr = model.feat_cfg.sample_rate
    x = load_audio(wav, sr)
    block = sr // 20
    # Match the runtime's fixed BLAS batches. Keep at most one recording.
    batches = [fe.accept(x[i:i+block]) for i in range(0, len(x), block)]
    batches.append(fe.flush())
    emissions = [model.scorer.log_likelihoods(f) for f in batches if len(f)]
    results = []
    for dec in _decoders:
        dec.reset()
        for e in emissions:
            dec.advance(e)
        results.append(dec.finalize().text)
    return results


def cmd_tune(a):
    from concurrent.futures import ProcessPoolExecutor
    from dataclasses import replace
    from itertools import product
    from ruasr.runtime.model import ASRModel
    from ruasr.storage.acoustic_io import write_model_config
    model = ASRModel.load(a.model)
    utts = load_data_dir(a.data, need_text=True)[:a.limit or None]
    refs = [" ".join(normalize_text(u.text, a.yo_to_ye)) for u in utts]
    if getattr(a,"decoder",None):
        model.decoder_cfg = model.decoder_cfg.preset(a.decoder)
    if model.decoder_cfg.max_active <= 0:
        raise ValueError("tune requires bounded search")
    beams = parse_list(a.beam) if a.beam else [model.decoder_cfg.beam]
    grid = [replace(model.decoder_cfg, beam=b, lm_scale=l, word_penalty=w)
            for b, l, w in product(beams, parse_list(a.lm_scale), parse_list(a.word_penalty))]
    if a.jobs == 1:
        _init_tune(a.model, grid)
        rows = [_tune_one(u.wav) for u in utts]
    else:
        with ProcessPoolExecutor(a.jobs, initializer=_init_tune, initargs=(a.model, grid)) as pool:
            rows = list(pool.map(_tune_one, (u.wav for u in utts)))
    best = None
    for cfg, hyps in zip(grid, zip(*rows)):
        c, w = cer(refs, hyps), wer(refs, hyps)
        print(f"beam={cfg.beam:g} lm_scale={cfg.lm_scale:g} word_penalty={cfg.word_penalty:g} "
              f"CER={100*c:.2f}% WER={100*w:.2f}%", flush=True)
        if best is None or (c, w) < best[:2]:
            best = c, w, cfg
    if best is None:
        raise ValueError("empty tuning grid or data")
    print(f"Лучшее по CER {100*best[0]:.2f}% {best[2]}")
    if a.save:
        write_model_config(a.model, model.feat_cfg, model.cmn_prior, best[2])


# ============================================================================ аргументы
def _decoder_args(p):
    p.add_argument("--lexicon", help="temporary pronunciation dictionary, without repacking")
    p.add_argument("--decoder", choices=("legacy", "e06"), help="e06: lookahead + recombination, 192/10/0")
    p.add_argument("--lookahead", action=argparse.BooleanOptionalAction)
    p.add_argument("--recombine-first", action=argparse.BooleanOptionalAction)
    p.add_argument("--beam", type=float)
    p.add_argument("--lm-scale", dest="lm_scale", type=float)
    p.add_argument("--word-penalty", dest="word_penalty", type=float)
    p.add_argument("--sil-prob", dest="sil_prob", type=float)
    p.add_argument("--max-active", type=int, help="active token limit, e06 default 192")
    p.add_argument("--allow-unbounded", action="store_true", help="permit unsafe --max-active 0 for tiny graphs")
    for name in ("max-histories", "max-word-ends"):
        p.add_argument("--"+name, type=int, help="0 disables the limit")


def _text_args(p):
    p.add_argument("--data", action="append", default=[], help="data-директория Kaldi (берутся транскрипции из text), можно несколько")
    p.add_argument("--text", action="append", default=[], help="текстовый файл (предложение в строке), можно несколько")
    p.add_argument("--yo-to-ye", action="store_true", help="заменять ё на е")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="ruasr", description="Локальное потоковое распознавание русской речи (GMM-HMM)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("features", help="wav.scp -> признаки NPY")
    p.add_argument("--data", required=True, help="data-директория Kaldi (wav.scp)")
    p.add_argument("--out", required=True, help="папка признаков")
    p.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    p.add_argument("--shard-mib", type=float, default=256)
    p.add_argument("--trust-cache",action="store_true")
    p.set_defaults(fn=cmd_features)

    p = sub.add_parser("lexicon", help="словарь произношений (G2P)")
    _text_args(p)
    p.add_argument("--lm", help="добавить слова из ЯМ (ARPA)")
    p.add_argument("--max-vocab", type=int, default=0, help="для --lm: взять N самых частых слов")
    p.add_argument("--dict", help="свои произношения «слово ф1 ф2 ...» (приоритетнее G2P)")
    p.add_argument("--out", required=True)
    p.set_defaults(fn=cmd_lexicon)

    p = sub.add_parser("lm", help="языковая модель (ARPA)")
    _text_args(p)
    p.add_argument("--order", type=int, default=3)
    p.add_argument("--min-count", type=int, default=1)
    p.add_argument("--max-vocab", type=int, default=0, help="оставить N самых частых слов (рекомендуется ≤20000)")
    p.add_argument("--out", required=True, help="файл .arpa или .arpa.gz")
    p.set_defaults(fn=cmd_lm)

    p = sub.add_parser("train", help="обучить акустическую модель")
    p.add_argument("--data", required=True, help="data-директория Kaldi (wav.scp, text)")
    p.add_argument("--feats", required=True, help="папка, созданная командой features")
    p.add_argument("--lexicon", required=True, help="словарь с произношениями всех слов транскрипций")
    p.add_argument("--out", required=True, help="папка модели")
    p.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    p.add_argument("--mixtures", help="расписание числа гауссиан, напр. 1,2,4,8,16")
    p.add_argument("--iters", help="итерации на этап, напр. 6,4,4,4,6")
    p.add_argument("--algorithm", choices=["viterbi", "baum-welch"], default="viterbi")
    p.add_argument("--yo-to-ye", action="store_true")
    p.add_argument("--experiment", help="новый каталог для checkpoints, истории и выравниваний")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--phase", choices=["all", "flat", "em", "align"], default="all")
    p.add_argument("--trust-cache",action="store_true")
    p.set_defaults(fn=cmd_train)

    p = sub.add_parser("pack", help="добавить в папку модели ЯМ и словарь")
    p.add_argument("--model", required=True)
    p.add_argument("--lm", help="файл ARPA")
    p.add_argument("--lexicon", help="словарь для распознавания (обычно слова из ЯМ)")
    p.set_defaults(fn=cmd_pack)

    p = sub.add_parser("recognize", help="распознать WAV-файл(ы)")
    p.add_argument("--model", required=True)
    p.add_argument("files", nargs="+")
    p.add_argument("--chunk-ms", type=float, default=100.0)
    p.add_argument("--partials", action="store_true")
    p.add_argument("--rtf", action="store_true")
    _decoder_args(p)
    p.set_defaults(fn=cmd_recognize)

    p = sub.add_parser("live", help="распознавание в реальном времени")
    p.add_argument("--model", required=True)
    p.add_argument("--source", choices=["mic", "file", "stdin"], default="mic")
    p.add_argument("--device", help="индекс или часть названия устройства (см. devices)")
    p.add_argument("--file")
    p.add_argument("--realtime", action="store_true", help="для файла: подавать в темпе реального времени")
    p.add_argument("--block-ms", type=float, default=100.0)
    p.add_argument("--end-silence", type=float, default=0.8, help="пауза (с), завершающая фразу")
    p.add_argument("--max-utt", type=float, default=30.0)
    p.add_argument("--no-partials", dest="partials", action="store_false")
    p.add_argument("--rtf", action="store_true")
    p.add_argument("--output", help="дописывать распознанные фразы в файл")
    _decoder_args(p)
    p.set_defaults(fn=cmd_live, partials=True)

    p = sub.add_parser("evaluate", help="CER / WER / RTF")
    p.add_argument("--model", required=True)
    p.add_argument("--data", required=True, help="data-директория Kaldi (wav.scp, text)")
    p.add_argument("--limit", type=int)
    p.add_argument("--show", type=int, default=5)
    p.add_argument("--out", help="TSV: utt-id, эталон, гипотеза")
    p.add_argument("--chunk-ms", type=float, default=100.0)
    p.add_argument("--yo-to-ye", action="store_true")
    _decoder_args(p)
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--metrics", help="файл метрик JSON")
    p.set_defaults(fn=cmd_evaluate)

    p = sub.add_parser("tune", help="подбор lm_scale / word_penalty")
    p.add_argument("--model", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--beam")
    p.add_argument("--decoder",choices=("legacy","e06"))
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--lm-scale", dest="lm_scale", default="4,7,10,14,20")
    p.add_argument("--word-penalty", dest="word_penalty", default="-20,-10,0,10,20")
    p.add_argument("--limit", type=int)
    p.add_argument("--save", action="store_true")
    p.add_argument("--yo-to-ye", action="store_true")
    p.set_defaults(fn=cmd_tune)

    p = sub.add_parser("devices", help="список микрофонов")
    p.set_defaults(fn=cmd_devices)

    args = ap.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
