"""Run one or more stages of the Golos CPU experiments."""
import argparse
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.recipe import recipe, configure_threads
if __name__ == "__main__" and len(sys.argv) > 1 and not sys.argv[1].startswith("-"):
    configure_threads(recipe(sys.argv[1], tri=False))

import numpy as np
from ruasr.storage.alignment import read_alignment
from ruasr.cli.main import main as cli
from ruasr.config import load_json, save_json
from ruasr.data.kaldi import load_data_dir
from ruasr.storage.experiment import checksum, peak_rss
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
    if len(rows) != stats["records"]:
        raise ValueError(f"incomplete {split}")
    source_key(rows)
    return rows


def verify_alignment(run, model, rows, feats, lex, trust_cache=False):
    """Check all exported states against frozen pronunciations and training frames."""
    refs = FeatureStore.for_rows(feats, rows, trust_cache=trust_cache).refs
    dictionary = Lexicon.load(lex)
    count = len(rows)
    acoustic = load_acoustic(model)[0]
    folder = run / "alignments"
    from ruasr.storage.triphone import alignment_index
    paths, alignment_hash = alignment_index(folder, rows, refs)
    frames = 0
    phone_ids = acoustic.phone_to_id
    for row in rows:
        uid = row.id
        n = refs[uid].frames
        a = read_alignment(paths[uid])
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
        expected = [(phone_ids[ph], w) for w, (word,v) in enumerate(dictionary.selected(uid,normalize_text(row.text)))
                    for ph in dictionary.prons[word][v]]
        if observed != expected or (a[a[:, 3] == -1, 0] != acoustic.sil_id).any():
            raise ValueError(f"incorrect word or phone sequence {uid}")
        frames += len(a)
    report = dict(utterances=count, alignment_sha256=alignment_hash, failed=0, frames=frames)
    save_json(run / "alignment_stats.json", report)
    print(report, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("experiment")
    parser.add_argument("--trust-cache", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--start", choices=STAGES, default="check")
    parser.add_argument("--end", choices=STAGES, default="evaluate")
    args = parser.parse_args()
    cfg = recipe(args.experiment)
    stage_cfg = cfg["mono"]
    train, dev = Path(cfg["data"]), Path(cfg["dev"])
    feats, model = Path(cfg["feature_store"]), Path(stage_cfg["model"])
    run = Path(stage_cfg["experiment"])
    lex, lm = Path(cfg["training_lexicon"]), Path(cfg["lm"])
    for directory in (run.parent, lex.parent, lm.parent):
        directory.mkdir(parents=True, exist_ok=True)
    manifest = load_json(cfg["manifest"])
    if "tar" in manifest:
        from scripts.prepare_golos_full import signature
        if signature(Path(manifest["tar"][0])) != manifest["tar"]:
            raise ValueError("archive changed since preparation")
    if manifest["seed"] != cfg["seed"]:
        raise ValueError("manifest seed mismatch")
    first, last = STAGES.index(args.start), STAGES.index(args.end)
    if first > last:
        parser.error("--start follows --end")
    if args.experiment == "E01":
        e00 = Path("experiments/E00")
        if (not (e00 / "metrics.json").is_file()
                or load_json(e00 / "metrics.json")["utterances"] != manifest["splits"]["dev_small"]["records"]
                or load_json(e00 / "alignment_stats.json")["failed"]):
            parser.error("complete E00 first")
    if first <= STAGES.index("em") <= last and (run / "config.json").exists() and not args.resume:
        parser.error("existing experiment: use --resume")
    check_start = time.monotonic()
    rows = check(train, manifest)
    dev_rows = check(dev, load_json("data/golos_manifest.json") if dev.parent == Path("data") else manifest)
    del rows
    commands = {
        "features": ["features", "--data", train, "--out", feats, "--jobs", cfg["jobs"]],
        "lexicon": ["lexicon", "--data", train, "--out", lex],
        "lm": ["lm", "--data", train, "--out", lm],
        "pack": ["pack", "--model", model, "--lm", lm, "--lexicon", cfg["decoding_lexicon"]],
        "evaluate": ["evaluate", "--data", dev, "--model", model, "--metrics", run / "metrics.json",
                     "--out", run / "hypotheses.tsv", "--show", 1, "--jobs", 1 if args.experiment == "E00" else cfg["jobs"]],
    }
    if args.trust_cache:
        commands["features"].append("--trust-cache")
    for stage in STAGES[first:last + 1]:
        t = check_start if stage == "check" else time.monotonic()
        print(f"[{args.experiment}] {stage}", flush=True)
        if stage in ("flat", "em", "align"):
            command = ["train", "--phase", stage, "--data", train, "--feats", feats,
                       "--lexicon", lex, "--out", model, "--experiment", run, "--jobs", cfg["jobs"],
                       "--seed", cfg["seed"], "--algorithm", cfg["algorithm"],
                       "--mixtures", ",".join(map(str, stage_cfg["mixtures"])),
                       "--iters", ",".join(map(str, stage_cfg["iterations"]))]
            if args.trust_cache:
                command.append("--trust-cache")
            if (run / "config.json").exists():
                command.append("--resume")
            cli(list(map(str, command)))
            if stage == "align":
                verify_alignment(run, model, load_data_dir(train, need_text=True), feats, lex, args.trust_cache)
        elif stage in commands:
            if stage == "evaluate":
                cli(["recognize", "--model", str(model), dev_rows[0].wav])
            if stage in ("lexicon", "lm"):
                artifact = Path(commands[stage][-1])
                stamp = artifact.with_name(artifact.name + ".source.json")
                input_hash = manifest["splits"][train.name]["index_sha256"]["text"]
                if cfg.get("external_" + stage):
                    if not artifact.is_file():
                        raise FileNotFoundError(artifact)
                elif args.resume and stamp.exists() and artifact.exists() and load_json(stamp) == {
                        "text": input_hash, "sha256": checksum(artifact)}:
                    print("Reusing", artifact)
                else:
                    cli(list(map(str, commands[stage])))
                    save_json(stamp, dict(text=input_hash, sha256=checksum(artifact)))
            else:
                cli(list(map(str, commands[stage])))
        elapsed = time.monotonic() - t
        with (run.parent / (Path(args.experiment).stem + "_timings.jsonl")).open("a", encoding="utf8") as f:
            f.write(json.dumps(dict(stage=stage, seconds=elapsed, peak_parent_bytes=peak_rss())) + "\n")
        print(f"{stage}: {elapsed:.2f} s", flush=True)


if __name__ == "__main__":
    main()
