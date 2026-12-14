"""Private, resumable dev_general recording. Run from the repository root."""
import argparse
from hashlib import sha256
from pathlib import Path
import re

import numpy as np
from ruasr.phonetics.g2p import normalize_text


ROOT = Path("data/dev_general")
SECONDS = dict(word=4, forms=9, sentence=12, paragraph=38, free=60)
PROMPTS = [
    ("word", "очередь"), ("word", "тропинка"), ("word", "помощь"),
    ("forms", "тетрадь тетради тетрадью в тетрадях"),
    ("forms", "беру берёшь взяла возьмём"),
    ("forms", "мягкий мягче мягкими мягкость"),
    ("sentence", "В воскресенье мы собирались вместе испечь пирог."),
    ("sentence", "Ты помнишь, куда я положила ключи от велосипеда?"),
    ("sentence", "На другом берегу реки уже зажглись фонари."),
    ("paragraph", "По дороге с работы я зашёл в книжный магазин. Пока продавец искал "
     "нужный том, я разглядывал старую карту города. На месте нашей улицы там был сад."),
    ("paragraph", "Сначала дождь едва слышно стучал по крыше. Потом налетел ветер, "
     "и в комнате сразу стало темно. Мы закрыли окно и включили настольную лампу."),
    ("free", "Расскажите, как прошёл вчерашний день."),
    ("free", "Объясните, как приготовить любимое блюдо."),
]


def check(root):
    import soundfile as sf
    from e05.record import SR, indices

    wav, refs, speakers = indices(root)
    seen = set()
    total = 0
    for uid, path in wav.items():
        x, sr = sf.read(path, dtype="float32")
        key = sha256(x.tobytes()).digest()
        if (sr != SR or x.ndim != 1 or not np.isfinite(x).all() or not x.any()
                or key in seen or not normalize_text(refs[uid]) or not speakers[uid]):
            raise ValueError(uid)
        seen.add(key)
        total += len(x)
    print(len(wav), "utterances,", len(set(speakers.values())), "speakers,", total/SR, "seconds")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--speaker")
    parser.add_argument("--device", type=int)
    parser.add_argument("--pre-roll-ms", type=int, default=400)
    parser.add_argument("--redo", type=int)
    parser.add_argument("--seconds", type=float, help="override prompt duration")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--list", action="store_true")
    args = parser.parse_args()
    if args.list:
        for i, row in enumerate(PROMPTS, 1):
            print(i, *row)
        return
    if args.check:
        return check(ROOT)
    if not 0 <= args.pre_roll_ms <= 2000:
        parser.error("pre-roll must be between 0 and 2000 ms")
    if not re.fullmatch(r"[a-z0-9_-]+", args.speaker or ""):
        parser.error("use a stable pseudonym, e.g. --speaker s01")
    if args.redo is not None and not 1 <= args.redo <= len(PROMPTS):
        parser.error("unknown prompt")
    from e05.record import SR, accept, indices, take
    _, existing, _ = indices(ROOT)
    override = args.seconds
    if override is not None and not 0 < override <= 120:
        parser.error("seconds must be in (0,120]")
    for i, (category, prompt) in enumerate(PROMPTS, 1):
        uid = f"general-{args.speaker}-{category}-{i:03d}"
        if (args.redo is None and uid in existing) or args.redo not in (None, i):
            continue
        args.seconds = override or SECONDS[category]
        print(uid, args.seconds, "с", prompt)
        while True:
            if input("Enter — запись после READY, q — выйти ").strip() == "q":
                return
            x, meta = take(args)
            if meta["overflows"] or meta["dropped_blocks"] or not x.any():
                print("Пропуск кадров или пустая запись. Повторите.")
                continue
            import sounddevice as sd
            sd.play(x, SR, blocking=True)
            actual = input("Дословный текст, Enter — как в задании, / — повторить ").strip()
            if actual == "/" or (not actual and category == "free"):
                continue
            text = " ".join(normalize_text(actual or prompt))
            if text and input(f"{text} — сохранить [y]? ").strip() == "y":
                accept(ROOT, uid, text, args.speaker, x, dict(meta, category=category, prompt=i))
                break
    check(ROOT)


if __name__ == "__main__":
    main()
