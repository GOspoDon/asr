"""Prepare Golos Opus without per-record extraction."""
import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import gzip
import hashlib
import json
import math
from pathlib import Path
import random
import re
import shutil
import sys
import tarfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ruasr.phonetics.g2p import normalize_text, tokens_pronounceable, g2p_word
from ruasr.storage.experiment import checksum
from ruasr.storage.triphone import atomic_json

RAW = Path("data/raw/golos_full")
TARGETS = {"smoke": 1800, "100": 360000, "300": 1080000}


def unpack(raw):
    tar = raw / "golos.tar"
    if not tar.exists():
        tmp = tar.with_suffix(".partial")
        with gzip.open(raw / "golos_opus.tar.gz") as src, tmp.open("wb") as dst:
            shutil.copyfileobj(src, dst, 4 << 20)
        tmp.replace(tar)
    return tar.resolve()


def opus_info(b):
    # Ignore Ogg serial numbers, tags and page checksums in duplicate detection.
    if b[28:36] != b"OpusHead" or b[37] != 1:
        raise ValueError("invalid_opus")
    pos = 0
    h = hashlib.sha256()
    page = 0
    while pos < len(b):
        if b[pos:pos+4] != b"OggS":
            raise ValueError("invalid_ogg")
        end = pos + 27 + b[pos+26]
        size = sum(b[pos+27:end])
        if page >= 2:
            h.update(b[end:end+size])
        last = pos
        pos = end + size
        page += 1
    if pos != len(b) or page < 3 or not b[last+5] & 4:
        raise ValueError("truncated")
    samples = int.from_bytes(b[last+6:last+14], "little") - int.from_bytes(b[38:40], "little")
    return samples / 48000, h.hexdigest()


def scan(f, out):
    options = {"stream": True} if sys.version_info >= (3, 13) else {}
    with tarfile.open(fileobj=f, mode="r:", **options) as tar:
        for m in tar:
            if not options:
                tar.members.clear()
            if not m.isfile():
                continue
            if m.name.endswith(".opus"):
                raw = tar.extractfile(m).read()
                try:
                    seconds, key = opus_info(raw)
                except (IndexError, ValueError):
                    seconds, key = 0, "-"
                out.write(f"{m.name}\t{m.offset_data}\t{m.size}\t{seconds}\t{key}\n")
            else:
                print(m.name, m.size, flush=True)
                if m.name.endswith("manifest.jsonl"):
                    out.write(f"{m.name}\t{m.offset_data}\t{m.size}\t0\t-\n")


def index(tar):
    path = tar.with_suffix(".tsv")
    if not path.exists() or path.stat().st_mtime_ns < tar.stat().st_mtime_ns:
        tmp = path.with_suffix(".tmp")
        with tar.open("rb", buffering=4 << 20) as f, tmp.open("w", encoding="utf8") as out:
            scan(f, out)
        tmp.replace(path)
    return path


@lru_cache(maxsize=250000)
def phone_count(word):
    return len(g2p_word(word) or ())


def validate(row, prefix, audio, dev_text, hits, seen, hashes):
    uid, rel = row.get("id"), row.get("audio_filepath")
    if not isinstance(uid, str) or not re.fullmatch(r"[a-zA-Z0-9_-]+", uid):
        raise ValueError("invalid_id")
    if (not isinstance(rel, str) or rel.rsplit("/", 1)[-1] != uid + ".opus"
            or not re.fullmatch(r"(?:[\w-]+/)*[\w-]+\.opus", rel)):
        raise ValueError("invalid_path")
    name = prefix + "/" + rel
    if name.split("/")[1] not in ("crowd", "farfield"):
        raise ValueError("invalid_condition")
    if name not in audio:
        raise ValueError("missing_audio")
    offset, size, seconds, key = audio.pop(name)
    if seconds <= 0 or key == "-":
        raise ValueError("invalid_opus")
    if uid in seen or key in hashes:
        raise ValueError("duplicate_id" if uid in seen else "duplicate_audio")
    seen.add(uid)
    hashes.add(key)
    duration = row.get("duration")
    if (type(duration) not in (int, float) or not math.isfinite(duration) or duration <= 0
            or abs(duration - seconds) > .1):
        raise ValueError("duration_mismatch")
    if name in hits:
        raise ValueError("dev_audio")
    raw = row.get("text")
    words = normalize_text(raw) if isinstance(raw, str) else []
    if not words or not tokens_pronounceable(words):
        raise ValueError("invalid_transcription")
    text = " ".join(words)
    if text in dev_text:
        raise ValueError("dev_text")
    if prefix.startswith("train"):
        if not .33 <= seconds <= 30:
            raise ValueError("training_duration")
        lengths = [phone_count(w) for w in words]
        if not min(lengths) or 3 * sum(lengths) > int(seconds * 100) - 2:
            raise ValueError("unreachable_graph")
    speaker = row.get("speaker_id", row.get("speaker"))
    if speaker is not None and (not str(speaker) or len(str(speaker).split()) != 1):
        raise ValueError("invalid_speaker")
    return (uid, offset, size, seconds, text, name.split("/")[1],
            "" if speaker is None else str(speaker))


def collect(tar, idx, dev_text, hits, excluded):
    audio, manifests = {}, []
    with idx.open(encoding="utf8") as f:
        for line in f:
            name, offset, size, duration, key = line.rstrip().split("\t")
            if name.endswith("/manifest.jsonl"):
                manifests.append((name.rsplit("/", 1)[0], int(offset), int(size)))
            elif name in audio:
                raise ValueError("duplicate archive member " + name)
            else:
                audio[name] = offset, size, float(duration), key
    required = {f"{split}_opus/{kind}" for split in ("train", "test") for kind in ("crowd", "farfield")}
    combined = {"train_opus", "test_opus/crowd", "test_opus/farfield"}
    if {m[0] for m in manifests} not in (required, combined):
        raise ValueError(manifests)
    seen, hashes, reasons = set(), set(), Counter()
    result = {"train": [], "test": []}
    with tar.open("rb", buffering=2 << 20) as f:
        for prefix, start, size in sorted(manifests):  # reserve test first
            print(prefix, size, flush=True)
            f.seek(start)
            rows = result[prefix.split("_")[0]]
            while f.tell() < start + size:
                pos = f.tell()
                raw = f.readline(start + size - pos)
                if not raw:
                    raise ValueError("truncated manifest")
                row = {}
                try:
                    row = json.loads(raw)
                    if not isinstance(row, dict):
                        raise ValueError("invalid_record")
                    rows.append(validate(row, prefix, audio, dev_text, hits, seen, hashes))
                except ValueError as exc:
                    reason = "invalid_json" if isinstance(exc, json.JSONDecodeError) else str(exc)
                    reasons[reason] += 1
                    uid = row.get("id") if isinstance(row, dict) else None
                    excluded.write(f"{prefix}\t{pos}\t{uid}\t{reason}\n")
    for name in audio:
        excluded.write(f"{name}\t-\t-\tunmatched_audio\n")
    reasons["unmatched_audio"] = len(audio)
    return result, reasons


def sample(rows, seed):
    rng = random.Random(seed)
    groups = defaultdict(lambda: defaultdict(list))
    for row in rows:
        groups[row[5]][row[6]].append(row)
    streams = {}
    for kind, by_speaker in sorted(groups.items()):
        buckets = list(by_speaker.values())
        for bucket in buckets:
            rng.shuffle(bucket)
        if len(buckets) == 1:
            streams[kind] = iter(reversed(buckets[0]))
            continue
        stream = []
        while buckets:
            rng.shuffle(buckets)
            stream.extend(b.pop() for b in buckets)
            buckets = [b for b in buckets if b]
        streams[kind] = iter(stream)
    # Interleave conditions proportionally to their available recording counts.
    weights = Counter(row[5] for row in rows)
    taken = Counter()
    while streams:
        kind = min(streams, key=lambda k: taken[k] / weights[k])
        row = next(streams[kind], None)
        if row is None:
            del streams[kind]
        else:
            taken[kind] += 1
            yield row


def subsets(rows, seed, targets=TARGETS):
    chosen, seconds = [], 0
    stream = sample(rows, seed)
    for name, goal in targets.items():
        while seconds < goal:
            row = next(stream, None)
            if row is None:
                raise ValueError(f"insufficient audio for {name}: {seconds}")
            chosen.append(row)
            seconds += row[3]
        yield name, chosen.copy()


def publish(folder, tar, rows):
    folder.mkdir(parents=True, exist_ok=True)
    # Physical order makes the feature pass sequential on spinning disks.
    rows = sorted(rows, key=lambda r: int(r[1]))
    speakers = set()
    with (folder / "wav.scp").open("w", encoding="utf8") as wav, (
            folder / "text").open("w", encoding="utf8") as text, (
            folder / "metadata.tsv").open("w", encoding="utf8") as meta:
        meta.write("id\tseconds\tcondition\tspeaker\n")
        for uid, offset, size, seconds, sentence, kind, speaker in rows:
            wav.write(f"{uid} {tar}#{offset}:{size}.opus\n")
            text.write(f"{uid} {sentence}\n")
            meta.write(f"{uid}\t{seconds}\t{kind}\t{speaker}\n")
            if speaker:
                speakers.add(speaker)
    if speakers:
        with (folder / "utt2spk").open("w", encoding="utf8") as f:
            for uid, *_, speaker in rows:
                if speaker:
                    f.write(f"{uid} {speaker}\n")
    durations = [row[3] for row in rows]
    return dict(records=len(rows), seconds=sum(durations), min_s=min(durations), max_s=max(durations),
                conditions=Counter(r[5] for r in rows), speakers=len(speakers),
                index_sha256={p.name: checksum(p) for p in folder.iterdir()})


def signature(path):
    stat = path.stat()
    return [str(path.resolve()), stat.st_size, stat.st_mtime_ns]


def prepare(raw, out, dev, seed, jobs, targets=TARGETS, verify=False):
    from scripts.dev_overlap import screen
    from ruasr.data.kaldi import load_data_dir
    from ruasr.storage.feature_store import source_key
    if jobs < 1:
        raise ValueError("jobs must be positive")
    tar = (raw / "golos.tar").resolve() if verify else unpack(raw)
    manifest = out / "golos_manifest.json"
    dev_rows = load_data_dir(dev, need_text=True)
    inputs = dict(tar=signature(tar), dev=source_key(dev_rows), text=checksum(dev / "text"),
                  seed=seed, targets=targets)
    if manifest.exists():
        info = json.loads(manifest.read_text(encoding="utf8"))
        if any(info[k] != v for k, v in inputs.items()):
            raise ValueError("source or sampling changed, select a new output directory")
        for name, stats in info["splits"].items():
            for file, sha in stats["index_sha256"].items():
                if checksum(out / name / file) != sha:
                    raise ValueError(f"changed {name}/{file}")
        if checksum(out / "excluded.tsv") != info["excluded_sha256"]:
            raise ValueError("changed exclusions")
        return info
    if verify:
        raise FileNotFoundError(manifest)
    idx = index(tar)
    with idx.open(encoding="utf8") as lines:
        hits = screen(tar, lines, dev, jobs)
    return build(tar, idx, out, dev_rows, inputs, hits)


def build(tar, idx, out, dev_rows, inputs, hits):
    out.mkdir(parents=True, exist_ok=True)
    dev_text = {" ".join(normalize_text(u.text)) for u in dev_rows}
    with (out / "excluded.tsv").open("w", encoding="utf8") as f:
        rows, reasons = collect(tar, idx, dev_text, hits, f)
    print(reasons, flush=True)
    splits = {}
    for name, subset in subsets(rows["train"], inputs["seed"], inputs["targets"]):
        splits[name] = publish(out / name, tar, subset)
    for name, data in rows.items():
        splits[name] = publish(out / name, tar, data)
    info = dict(**inputs, splits=splits, exclusions=reasons, dev_audio_matches=len(hits),
                excluded_sha256=checksum(out / "excluded.tsv"),
                sampling="proportional conditions, shuffled speaker rounds, nested prefixes")
    atomic_json(out / "golos_manifest.json", info)
    return info


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=RAW)
    parser.add_argument("--out", type=Path, default=Path("data/golos_full"))
    parser.add_argument("--dev", type=Path, default=Path("data/dev"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    print(prepare(args.source, args.out, args.dev, args.seed, args.jobs, verify=args.verify))
