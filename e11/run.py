"""Evaluate a frozen E06 recognizer, saving private resumable rows."""
import argparse
import json
from pathlib import Path
from time import perf_counter as clock

from ruasr.audio.io import load_audio
from ruasr.data.kaldi import load_data_dir
from ruasr.phonetics.g2p import normalize_text
from ruasr.runtime.model import ASRModel, recognize_waveform
from ruasr.storage.experiment import peak_rss, checksum
from ruasr.storage.feature_store import source_key

ROOT = Path("experiments/E11")
BASE = Path("models/E04_Golos100_tri")


SETS = ("dev_small", "dev_mic", "dev_general", "dev")


def inputs(arm, size):
    files = sorted(p for p in BASE.iterdir() if p.is_file())
    if arm != "base":
        files.append(ROOT/f"{size}.arpa")
    if size != 44537:
        files.append(ROOT/f"{size}.txt")
    sources = {}
    for ds in SETS:
        folder = Path("data")/ds
        if (folder/"text").exists():
            sources[ds] = source_key(load_data_dir(str(folder), need_text=True))
            files.append(folder/"text")
    return dict(audio=sources, files={p.as_posix():checksum(p) for p in files},
                preset="e06", mixture=.5 if arm == "mix" else None)


def check_run(arm, size, path):
    key = inputs(arm,size)
    record = path.with_suffix(".inputs.json")
    if record.exists():
        if json.loads(record.read_text(encoding="utf8")) != key:
            raise ValueError(f"{path} inputs changed, use a fresh experiment directory")
    elif path.exists():
        raise ValueError(f"unverified results: {path}")
    else:
        with record.open("x", encoding="utf8") as f:
            json.dump(key, f, indent=2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("arm", choices=["base", "text", "mix"])
    parser.add_argument("size", type=int, choices=[44537, 50000, 100000])
    a = parser.parse_args()
    name = f"{a.arm}-{a.size}"
    path = ROOT/(name+".jsonl")
    ROOT.mkdir(exist_ok=True, parents=True)
    # Do not let two processes append the same utterances during resume.
    import os
    with path.with_suffix(".lock").open("a+b") as lock:
        lock.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except (PermissionError, BlockingIOError):
            print(name, "already running")
            return
        evaluate(a, name, path)


def recognizer(a):
    start = clock()
    model = ASRModel.load(str(BASE), lexicon_path=None if a.size == 44537 else str(ROOT/f"{a.size}.txt"))
    if a.arm != "base":
        from .lm import language
        model.lm = language(model.lm, a.size, a.arm)
    loaded = clock()
    tree = model.tree
    built = clock()
    if a.arm == "mix":
        from .mix import MixedPreview
        tree._preview = MixedPreview(tree, model.lm, model.decoder_cfg.preset("e06").lm_scale)
    rec = model.recognizer(mode="e06")
    meta = dict(load=loaded-start, graph=built-loaded, nodes=len(tree.pdf)-1,
                init=clock()-built, peak=peak_rss())
    return rec, meta


def evaluate(a, name, path):
    check_run(a.arm, a.size, path)
    start = clock()
    rec, meta = recognizer(a)
    print(name, meta, flush=True)
    done = set()
    if path.exists():
        for line in path.read_text(encoding="utf8").splitlines():
            r = json.loads(line)
            done.add((r["set"], r["id"]))
    with path.open("a", encoding="utf8") as out:
        for ds in SETS:
            if not (Path("data")/ds/"text").exists():
                continue
            for i, u in enumerate(load_data_dir("data/"+ds, need_text=True)):
                if (ds, u.id) in done:
                    continue
                x = load_audio(u.wav, rec.sample_rate)
                result = recognize_waveform(rec, x)
                row = dict(id=u.id, set=ds, ref=" ".join(normalize_text(u.text)), hyp=result.text,
                           audio=result.audio_sec, proc=result.proc_sec, final=result.stats["final_s"],
                           block=result.stats["peak_block_s"], peak=peak_rss(),
                           failed=result.score == -float("inf"), meta=meta)
                print(json.dumps(row, ensure_ascii=False), file=out, flush=True)
                if i % 100 == 0:
                    print(name, ds, i, round(clock()-start), peak_rss(), flush=True)


if __name__ == "__main__":
    main()
