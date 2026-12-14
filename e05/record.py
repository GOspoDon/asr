"""Interactive, unsegmented dev_mic recording. Accepted takes are immutable."""
import argparse
import json
from pathlib import Path
import re
from uuid import uuid4

import numpy as np
import soundfile as sf
from ruasr.audio.sources import MicrophoneSource
from ruasr.data.kaldi import read_kv
from ruasr.phonetics.g2p import normalize_text
from .common import phones, dump
from .live import timed, levels

SR = 16000
FILES = ("wav.scp", "text", "utt2spk")


def prompts(path):
    result = []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if line.strip() and not line.lstrip().startswith("#"):
            text = " ".join(normalize_text(line))
            if not text or not phones(text):
                raise ValueError(line)
            result.append(text)
    if not result:
        raise ValueError("empty prompt list")
    return result


def indices(root):
    tables = [read_kv(root/name) if (root/name).exists() else {} for name in FILES]
    if not tables[0].keys() == tables[1].keys() == tables[2].keys():
        raise ValueError("inconsistent dev_mic indices")
    return tables


def accept(root, uid, text, speaker, x, meta):
    wav, refs, speakers = indices(root)
    folder = root/"wav"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder/f"{uid}-{uuid4().hex}.wav"
    sf.write(path, x, SR, subtype="FLOAT")
    if not np.array_equal(sf.read(path, dtype="float32")[0], x):
        raise ValueError("WAV verification failed")
    dump(dict(id=uid, speaker=speaker, text=text, **meta), path.with_suffix(".json"))
    wav[uid], refs[uid], speakers[uid] = str(path.resolve()), text, speaker
    for name, table in zip(FILES, (wav, refs, speakers)):
        tmp = root/(name+".tmp")
        tmp.write_text("".join(f"{key} {table[key]}\n" for key in sorted(table)), encoding="utf8")
        tmp.replace(root/name)


def take(args):
    src = MicrophoneSource(args.device, SR, 50)
    meta = dict(device=src.device_name, capture_rate=src.capture_sr)

    def ready(count):
        meta["ready_sample"] = count
        print("READY — говорите", flush=True)

    chunks = [x.copy() for x in timed(src, SR, args.seconds, args.pre_roll_ms, ready)]
    if not chunks or "ready_sample" not in meta:
        raise RuntimeError("no microphone data")
    x = np.concatenate(chunks)
    meta.update(levels(x, SR), overflows=src.overflows, dropped_blocks=src.dropped_blocks)
    print(f"СТОП   {meta['seconds']:.2f} с   RMS {meta['rms']:.4f}   "
          f"peak {meta['peak']:.4f}   clipping {meta['clipped']}", flush=True)
    return x, meta


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--speaker", required=True, help="real speaker ID")
    parser.add_argument("--root", type=Path, default=Path("data/dev_mic"))
    parser.add_argument("--prompts", type=Path, default=Path(__file__).with_name("phrases.txt"))
    parser.add_argument("--device")
    parser.add_argument("--seconds", type=float, default=5.)
    parser.add_argument("--pre-roll-ms", type=int, default=400, choices=range(300, 501, 20))
    parser.add_argument("--redo", type=int, help="re-record just this 1-based line number")
    args = parser.parse_args()
    lines = prompts(args.prompts)
    if not re.fullmatch(r"[\w-]+", args.speaker) or not 0 < args.seconds <= 120:
        parser.error("invalid speaker or duration")
    if args.redo is not None and not 1 <= args.redo <= len(lines):
        parser.error("invalid prompt number")
    if args.root.resolve() in [Path("data", p).resolve() for p in ("train", "dev", "dev_small", "test")]:
        parser.error("choose a separate microphone directory")
    _, existing, _ = indices(args.root)
    for i, text in enumerate(lines, 1):
        uid = f"mic-{args.speaker}-{i:04d}"
        if args.redo is not None and args.redo != i:
            continue
        if uid in existing and args.redo is None:
            if existing[uid] != text:
                parser.error("prompt changed, use a different --root")
            continue
        while True:
            print(f"\n[{i}/{len(lines)}] {uid}   {text}")
            cmd = input("Enter — начать, дождитесь READY. s — пропуск, q — выход > ").strip().lower()
            if cmd == "q":
                return
            if cmd == "s":
                break
            if cmd:
                continue
            x, meta = take(args)
            if meta["overflows"] or meta["dropped_blocks"] or not meta["peak"]:
                print("Пропуски или пустой сигнал. Повторите запись.")
                continue
            while True:
                cmd = input("Enter — сохранить, p — слушать, r — заново, q — выход > ").strip().lower()
                if cmd == "p":
                    import sounddevice as sd
                    sd.play(x, SR, blocking=True)
                elif cmd in ("", "r", "q"):
                    break
            if cmd == "q":
                return
            if cmd == "r":
                continue
            accept(args.root, uid, text, args.speaker, x, meta)
            break


if __name__ == "__main__":
    main()
