"""Данные в стандартной раскладке Kaldi (data-директория) и списки .scp.

    data/wav.scp    «utt-id путь/к/файлу.wav»            (обязательно)
    data/text       «utt-id слова транскрипции ...»       (нужно для обучения и оценки)
    data/utt2spk    «utt-id speaker-id»                   (необязательно; пишется при подготовке данных)
Строки wav.scp вида «sox ... |» (конвейеры) не поддерживаются — только пути к WAV.
    feats.scp       «utt-id путь/к/файлу.mfc»             (пути относительно папки списка)
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional


@dataclass
class Utt:
    id: str
    wav: Optional[str] = None
    text: Optional[str] = None
    spk: Optional[str] = None


def read_kv(path: str) -> Dict[str, str]:
    """«ключ значение...» по строке -> словарь (порядок сохраняется)."""
    out: Dict[str, str] = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line.strip():
                continue
            key, _, val = line.strip().partition(" ")
            out[key] = val.strip()
    return out


def _resolve(base: str, p: str) -> str:
    if os.path.isabs(p) or os.path.exists(p):
        return p
    return os.path.join(base, p)


def load_data_dir(path: str, need_text: bool = False) -> List[Utt]:
    wav_scp = os.path.join(path, "wav.scp")
    if not os.path.exists(wav_scp):
        raise FileNotFoundError(f"{wav_scp} не найден (ожидается data-директория Kaldi: wav.scp, text)")
    wavs = read_kv(wav_scp)
    text_p = os.path.join(path, "text")
    texts = read_kv(text_p) if os.path.exists(text_p) else {}
    if need_text and not texts:
        raise FileNotFoundError(f"{text_p} не найден: нужны транскрипции")
    utts = []
    for uid, w in wavs.items():
        if w.endswith("|"):
            raise ValueError(f"wav.scp: конвейер «{w}» не поддерживается; укажите путь к WAV (16 кГц, моно, PCM16)")
        if need_text and uid not in texts:
            continue
        utts.append(Utt(uid, _resolve(path, w), texts.get(uid)))
    return utts


def write_data_dir(path: str, utts: Iterable[Utt]) -> None:
    os.makedirs(path, exist_ok=True)
    utts = sorted(utts, key=lambda u: u.id)             # Kaldi требует сортировку по utt-id
    with open(os.path.join(path, "wav.scp"), "w", encoding="utf-8") as f:
        f.writelines(f"{u.id} {u.wav}\n" for u in utts)
    with open(os.path.join(path, "text"), "w", encoding="utf-8") as f:
        f.writelines(f"{u.id} {u.text}\n" for u in utts if u.text is not None)
    with open(os.path.join(path, "utt2spk"), "w", encoding="utf-8") as f:
        f.writelines(f"{u.id} {u.spk or u.id}\n" for u in utts)


def write_scp(path: str, items: Dict[str, str]) -> None:
    base = os.path.dirname(os.path.abspath(path))
    with open(path, "w", encoding="utf-8") as f:
        for k in sorted(items):
            f.write(f"{k} {os.path.relpath(items[k], base)}\n")


def read_scp(path: str) -> Dict[str, str]:
    base = os.path.dirname(os.path.abspath(path))
    return {k: _resolve(base, v) for k, v in read_kv(path).items()}
