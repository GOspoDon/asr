#!/usr/bin/env python3
"""Синтетический «игрушечный» корпус для проверки конвейера БЕЗ реальных записей (не часть пакета ruasr).

Каждой фонеме сопоставляется свой искусственный звук, слова озвучиваются по правилам G2P, добавляются паузы
и шум. Это НЕ речь: данные нужны, чтобы быстро убедиться, что features -> train -> evaluate работают и CER -> 0.
Результат — data-директории Kaldi (wav.scp, text, utt2spk):  OUT/train, OUT/dev  и OUT/lm_text.txt.

    python tools/make_toy_corpus.py --out /tmp/toy --n-train 200 --n-dev 30
"""
from __future__ import annotations

import os
import random
from typing import List, Tuple

import numpy as np

import argparse
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from ruasr.audio.io import write_wav  # noqa: E402
from ruasr.phonetics.g2p import g2p_word, phone_inventory  # noqa: E402
from ruasr.data.kaldi import Utt, write_data_dir  # noqa: E402

SR = 16000

_VERBS = {"включи": ["свет", "музыку", "радио", "телевизор"],
          "выключи": ["свет", "музыку", "радио", "телевизор"],
          "открой": ["окно", "дверь"],
          "закрой": ["окно", "дверь"]}
_PLACES = [("на", "кухне"), ("в", "комнате"), ("в", "спальне"), ("в", "ванной")]
_TAILS = [None, "пожалуйста", "сейчас"]

_VOWEL_FORMANTS = {"a": (700, 1200), "o": (500, 900), "u": (350, 800), "e": (550, 1800),
                   "i": (300, 2200), "y": (350, 1600)}


def random_sentence(rnd: random.Random) -> List[str]:
    verb = rnd.choice(list(_VERBS))
    words = [verb, rnd.choice(_VERBS[verb])]
    if rnd.random() < 0.7:
        words += list(rnd.choice(_PLACES))
    tail = rnd.choice(_TAILS)
    if tail:
        words.append(tail)
    return words


def _phone_spec(phone: str):
    """Детерминированные параметры «звука» фонемы."""
    idx = phone_inventory().index(phone)
    r = np.random.RandomState(1000 + idx * 7)
    base = phone[:-1] if phone.endswith("j") and len(phone) > 1 and phone not in ("j",) else phone
    if base in _VOWEL_FORMANTS:
        f1, f2 = _VOWEL_FORMANTS[base]
        return dict(voiced=True, centers=[(f1, 120), (f2, 180), (2700, 250)], dur=0.11, level=0.10)
    voiced = r.rand() < 0.45
    if voiced:
        f1, f2 = r.uniform(250, 900), r.uniform(1000, 2900)
        if phone.endswith("j") and phone != "j":
            f2 += 400
        return dict(voiced=True, centers=[(f1, 150), (f2, 250), (r.uniform(3000, 4500), 300)],
                    dur=0.08, level=0.05)
    c = r.uniform(1200, 6500)
    return dict(voiced=False, centers=[(c, r.uniform(300, 1200)), (min(c * 0.6 + 400, 7000), 400)],
                dur=0.09, level=0.035)


def _synth_phone(phone: str, rng: np.random.RandomState, f0: float, fscale: float, speed: float) -> np.ndarray:
    sp = _phone_spec(phone)
    n = max(int(sp["dur"] * speed * rng.uniform(0.85, 1.2) * SR), 400)
    if sp["voiced"]:
        src = np.zeros(n)
        pos, period = 0.0, SR / f0
        while pos < n:
            src[int(pos)] = 1.0
            pos += period * rng.uniform(0.98, 1.02)
        src += 0.03 * rng.randn(n)
    else:
        src = rng.randn(n)
    spec = np.fft.rfft(src)
    f = np.fft.rfftfreq(n, 1.0 / SR)
    env = np.full_like(f, 0.003)
    for c, bw in sp["centers"]:
        env += np.exp(-0.5 * ((f - c * fscale) / bw) ** 2)
    y = np.fft.irfft(spec * env, n)
    y *= sp["level"] / (np.sqrt(np.mean(y * y)) + 1e-9)
    ramp = int(0.01 * SR)
    win = np.ones(n)
    win[:ramp] = np.linspace(0, 1, ramp)
    win[-ramp:] = np.linspace(1, 0, ramp)
    return y * win


def synth_utterance(words: List[str], rng: np.random.RandomState) -> np.ndarray:
    f0, fscale, speed = rng.uniform(95, 145), rng.uniform(0.93, 1.07), rng.uniform(0.85, 1.15)
    parts = [np.zeros(int(rng.uniform(0.3, 0.6) * SR))]
    for wi, w in enumerate(words):
        if wi > 0:
            parts.append(np.zeros(int(rng.uniform(0.04, 0.12) * SR)))
        for ph in g2p_word(w):
            parts.append(_synth_phone(ph, rng, f0, fscale, speed))
    parts.append(np.zeros(int(rng.uniform(0.3, 0.6) * SR)))
    y = np.concatenate(parts)
    snr = rng.uniform(22, 32)
    sig_rms = np.sqrt(np.mean(y[y != 0] ** 2)) if np.any(y != 0) else 0.05
    y = y + rng.randn(len(y)) * sig_rms * 10 ** (-snr / 20)
    return (y / (np.abs(y).max() + 1e-9) * 0.6).astype(np.float32)


def make_toy_corpus(out_dir: str, n_train: int = 200, n_dev: int = 30, n_lm_sentences: int = 2000, seed: int = 0):
    os.makedirs(os.path.join(out_dir, "wav"), exist_ok=True)
    rnd, rng = random.Random(seed), np.random.RandomState(seed)
    for split, n in (("train", n_train), ("dev", n_dev)):
        utts = []
        for i in range(n):
            words = random_sentence(rnd)
            uid = f"{split}_{i:05d}"
            path = os.path.abspath(os.path.join(out_dir, "wav", uid + ".wav"))
            write_wav(path, synth_utterance(words, rng), SR)
            utts.append(Utt(uid, path, " ".join(words), spk=f"spk{i % 5}"))
        write_data_dir(os.path.join(out_dir, split), utts)
    with open(os.path.join(out_dir, "lm_text.txt"), "w", encoding="utf-8") as f:
        for _ in range(n_lm_sentences):
            f.write(" ".join(random_sentence(rnd)) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-train", type=int, default=200)
    ap.add_argument("--n-dev", type=int, default=30)
    ap.add_argument("--n-lm", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    make_toy_corpus(a.out, a.n_train, a.n_dev, a.n_lm, a.seed)
    print(f"Готово: {a.out}/train, {a.out}/dev, {a.out}/lm_text.txt")
