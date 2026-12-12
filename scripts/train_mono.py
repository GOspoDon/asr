"""Run one or more stages of the Golos CPU experiments."""
import argparse
import json
import os
from pathlib import Path
import sys
import time

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[name] = "1"

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from ruasr.cli.main import main as cli
from ruasr.config import load_json, save_json
from ruasr.data.kaldi import load_data_dir
from ruasr.storage.experiment import checksum
from ruasr.storage.feature_store import FeatureStore, source_key
from ruasr.phonetics.g2p import Lexicon, normalize_text
from ruasr.storage.acoustic_io import load_acoustic

STAGES = "check features lexicon flat em align lm pack evaluate".split()


def check(split, manifest):
    stats = manifest["splits"][split.name]
    for name in ("wav.scp", "text"):
        if checksum(split / name) != stats["index_sha256"][name]:
            raise ValueError(f"{split}/{name} changed since preparation")
    rows = load_data_dir(split, need_text=True)
    if len(rows) != stats["records"] or not all(Path(u.wav).is_file() for u in rows):
        raise ValueError(f"incomplete {split}")
    return rows


def verify_alignment(run, model, rows, feats, lex):
    """Check all exported states against the first pronunciation and training frames."""
    refs = FeatureStore(feats, source_key(rows)).refs
    pronunciations = Lexicon.load(lex).prons
    count = len(rows)
    acoustic = load_acoustic(model)[0]
    folder = run / "alignments"
    lines = (folder / "index.tsv").read_text(encoding="utf8").splitlines()[1:]
    frames = failed = 0
    if len(lines) != count:
        raise ValueError(f"expected {count} alignments, got {len(lines)}")
    phone_ids = acoustic.phone_to_id
    for row, line in zip(rows, lines):
        uid, filename, n = line.split("\t")
        if uid != row.id or (filename != "-" and int(n) != refs[uid].frames):
            raise ValueError(f"mismatched frame index {uid}")
        if filename == "-":
            failed += 1
            continue
        a = np.load(folder / filename, allow_pickle=False)
        if (a.shape != (int(n), 4) or a.dtype != np.int32 or not len(a)
                or (a[:, :3] < 0).any() or (a[:, 3] < -1).any()
                or not np.array_equal(a[:, 2], acoustic.bank.pdf_ids[a[:, 0], a[:, 1]])):
            raise ValueError(f"invalid alignment {uid}")
        # A run of repeated frames corresponds to one emitting position.
        starts = np.r_[True, (a[1:] != a[:-1]).any(axis=1)]
        states = a[starts]
        if len(states) % 3 or not np.array_equal(states[:, 1], np.arange(len(states)) % 3):
            raise ValueError(f"skipped emitting state {uid}")
        groups = states.reshape(-1, 3, 4)
        if (groups[:, :, [0, 3]] != groups[:, :1, [0, 3]]).any():
            raise ValueError(f"changed HMM inside a state chain {uid}")
        observed = [(h, w) for h, _, _, w in groups[:, 0] if w >= 0]
        expected = [(phone_ids[ph], w) for w, word in enumerate(normalize_text(row.text))
                    for ph in pronunciations[word][0]]
        if observed != expected or (a[a[:, 3] == -1, 0] != acoustic.sil_id).any():
            raise ValueError(f"incorrect word or phone sequence {uid}")
        frames += len(a)
    report = dict(utterances=len(lines), failed=failed, frames=frames)
    save_json(run / "alignment_stats.json", report)
    print(report, flush=True)
    if failed:
        raise ValueError("unreachable graphs, inspect alignments/index.tsv")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("experiment", choices=["E00", "E01"])
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--start", choices=STAGES, default="check")
    parser.add_argument("--end", choices=STAGES, default="evaluate")
    args = parser.parse_args()
    smoke = args.experiment == "E00"
    data = Path("data")
    train = data / ("smoke" if smoke else "train")
    dev = data / ("dev_small" if smoke else "dev")
    feats = Path("features") / train.name
    model = Path("models") / ("mono_smoke" if smoke else "mono_v1")
    run = Path("experiments") / args.experiment
    lex = run.parent / (args.experiment + "_lexicon.txt")
    lm = run.parent / (args.experiment + "_lm.arpa.gz")
    run.parent.mkdir(exist_ok=True)
    manifest = load_json(data / "golos_manifest.json")
    if manifest["seed"] != 42:
        raise ValueError("prepare Golos with seed 42")
    first, last = STAGES.index(args.start), STAGES.index(args.end)
    if first > last:
        parser.error("--start follows --end")
    if not smoke:
        e00 = Path("experiments/E00")
        if (not (e00 / "metrics.json").is_file()
                or load_json(e00 / "metrics.json")["utterances"] != manifest["splits"]["dev_small"]["records"]
                or load_json(e00 / "alignment_stats.json")["failed"]):
            parser.error("complete E00 first")
    if first <= STAGES.index("em") <= last and (run / "config.json").exists() and not args.resume:
        parser.error("existing experiment: use --resume")
    check_start = time.monotonic()
    rows = check(train, manifest)
    dev_rows = check(dev, manifest)
    if not all(u.id.startswith("golos-train-") for u in rows):
        raise ValueError("unexpected training IDs")
    commands = {
        "features": ["features", "--data", train, "--out", feats, "--jobs", 8],
        "lexicon": ["lexicon", "--data", train, "--out", lex],
        "lm": ["lm", "--data", train, "--out", lm],
        "pack": ["pack", "--model", model, "--lm", lm, "--lexicon", lex],
        "evaluate": ["evaluate", "--data", dev, "--model", model, "--metrics", run / "metrics.json",
                     "--out", run / "hypotheses.tsv", "--show", 1, "--jobs", 1 if smoke else 8],
    }
    for stage in STAGES[first:last + 1]:
        t = check_start if stage == "check" else time.monotonic()
        print(f"[{args.experiment}] {stage}", flush=True)
        if stage in ("flat", "em", "align"):
            command = ["train", "--phase", stage, "--data", train, "--feats", feats,
                       "--lexicon", lex, "--out", model, "--experiment", run, "--jobs", 8,
                       "--seed", 42, "--algorithm", "baum-welch",
                       "--mixtures", "1,2" if smoke else "1,2,4,8",
                       "--iters", "3,2" if smoke else "6,4,4,4"]
            if (run / "config.json").exists():
                command.append("--resume")
            cli(list(map(str, command)))
            if stage == "align":
                verify_alignment(run, model, rows, feats, lex)
        elif stage in commands:
            if stage == "evaluate":
                cli(["recognize", "--model", str(model), dev_rows[0].wav])
            cli(list(map(str, commands[stage])))
        elapsed = time.monotonic() - t
        with (run.parent / (args.experiment + "_timings.jsonl")).open("a", encoding="utf8") as f:
            f.write(json.dumps(dict(stage=stage, seconds=elapsed)) + "\n")
        print(f"{stage}: {elapsed:.2f} s", flush=True)


if __name__ == "__main__":
    main()
