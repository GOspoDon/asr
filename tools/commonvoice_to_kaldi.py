#!/usr/bin/env python3
"""Mozilla Common Voice (русский) -> data-директории Kaldi + WAV 16 кГц. Самостоятельный скрипт (stdlib + ffmpeg).

Ожидаемая структура распакованного архива:  <корень>/clips/*.mp3, train.tsv, dev.tsv, test.tsv,
validated_sentences.tsv (колонки path, sentence, client_id). Нужен ffmpeg в PATH.
Результат:  OUT/train, OUT/dev, OUT/test (wav.scp, text, utt2spk), OUT/wav/<split>/*.wav и OUT/lm_text.txt —
уникальные предложения Common Voice БЕЗ предложений dev/test (чтобы тест не «подсматривал» в языковую модель).
Тексты нормализуются: нижний регистр, без пунктуации; реплики с цифрами/латиницей пропускаются.

    python tools/commonvoice_to_kaldi.py --cv-dir cv --out data --max-train 5000 --max-dev 500 --max-test 500
"""
import argparse
import csv
import os
import random
import re
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor

csv.field_size_limit(min(sys.maxsize, 2 ** 31 - 1))
_PUNCT = re.compile(r"[^\w\s]|_", re.UNICODE)
_RU = re.compile(r"^[а-яё]+$")


def normalize(text):
    toks = _PUNCT.sub(" ", text.lower().replace("-", " ").replace("—", " ").replace("–", " ")).split()
    return toks if toks and all(_RU.match(t) for t in toks) else None


def find_root(path):
    for root, dirs, _ in os.walk(path):
        if "clips" in dirs:
            return root
    sys.exit(f"В {path} нет папки clips/. Распакуйте архив: tar -xzf <файл>.tar.gz -C {path}")


def read_tsv(path):
    with open(path, "r", encoding="utf-8", newline="") as f:     # QUOTE_NONE: в текстах бывают кавычки
        return list(csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE))


def convert(task):
    src, dst = task
    if os.path.exists(dst) and os.path.getsize(dst) > 44:
        return True
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    try:
        r = subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-i", src, "-ar", "16000", "-ac", "1",
                            "-c:a", "pcm_s16le", dst], capture_output=True)
    except FileNotFoundError:
        sys.exit("Не найден ffmpeg (winget install ffmpeg / brew install ffmpeg / sudo apt install ffmpeg)")
    return r.returncode == 0 and os.path.exists(dst)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cv-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-train", type=int, default=20000)
    ap.add_argument("--max-dev", type=int, default=1000)
    ap.add_argument("--max-test", type=int, default=1000)
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    root = find_root(a.cv_dir)
    rnd = random.Random(a.seed)
    held = set()
    for split in ("dev", "test"):
        p = os.path.join(root, f"{split}.tsv")
        if os.path.exists(p):
            held |= {" ".join(normalize(r.get("sentence", "")) or []) for r in read_tsv(p)}
    for split, lim in (("train", a.max_train), ("dev", a.max_dev), ("test", a.max_test)):
        tsv = os.path.join(root, f"{split}.tsv")
        if not os.path.exists(tsv) or lim == 0:
            continue
        rows = []
        for r in read_tsv(tsv):
            toks = normalize(r.get("sentence", ""))
            if toks and r.get("path"):
                rows.append((r["path"], " ".join(toks), r.get("client_id", "")[:12] or "spk"))
        rnd.shuffle(rows)
        rows = rows[:lim]
        tasks = [(os.path.join(root, "clips", p), os.path.abspath(os.path.join(
            a.out, "wav", split, os.path.splitext(os.path.basename(p))[0] + ".wav"))) for p, _, _ in rows]
        print(f"[{split}] {len(rows)} записей, конвертация MP3 -> WAV ...", flush=True)
        with ProcessPoolExecutor(a.jobs) as ex:
            ok = list(ex.map(convert, tasks, chunksize=16))
        d = os.path.join(a.out, split)
        os.makedirs(d, exist_ok=True)
        good = sorted((spk + "_" + os.path.splitext(os.path.basename(p))[0], dst, text, spk)
                      for (p, text, spk), (_, dst), g in zip(rows, tasks, ok) if g)
        with open(os.path.join(d, "wav.scp"), "w", encoding="utf-8") as f1, \
                open(os.path.join(d, "text"), "w", encoding="utf-8") as f2, \
                open(os.path.join(d, "utt2spk"), "w", encoding="utf-8") as f3:
            for uid, dst, text, spk in good:
                f1.write(f"{uid} {dst}\n"); f2.write(f"{uid} {text}\n"); f3.write(f"{uid} {spk}\n")
        print(f"[{split}] готово: {len(good)} -> {d}", flush=True)
    src = next((os.path.join(root, n) for n in ("validated_sentences.tsv", "validated.tsv")
                if os.path.exists(os.path.join(root, n))), None)
    if src:
        seen = set()
        with open(os.path.join(a.out, "lm_text.txt"), "w", encoding="utf-8") as f:
            for r in read_tsv(src):
                toks = normalize(r.get("sentence", ""))
                s = " ".join(toks) if toks else None
                if s and s not in held and s not in seen:
                    seen.add(s)
                    f.write(s + "\n")
        print(f"[ЯМ] {len(seen)} уникальных предложений (без dev/test) -> {a.out}/lm_text.txt")


if __name__ == "__main__":
    main()
