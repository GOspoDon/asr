"""Prepare the original Golos splits without decoding through Torch."""
import argparse
import hashlib
import io
import json
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ruasr.phonetics.g2p import normalize_text, tokens_pronounceable

REPO = "bond005/sberdevices_golos_10h_crowd"
REVISION = "e634b6b810e4d30c81b4c6d8262379fe8b9f708c"


PINNED_HASHES = {
    "02a8d822f70c3ce8eabe80206129d3b0890377f92d8715515cd40310dec4ac1e",
    "d87ed9f127c40ce6e873613041a15900cc0afc12e02f9a7aace02458878ffc42",
    "aeb01a81a6bbdeaa3078336fdb12c761c079950e95b1cd2369e385dcc80ec335",
    "67dda05d92e8a1bd4c8e5c74f7dd32d0e1689260b4b1f0ceb8e5fe2c9f5dce8b",
    "7f6f3d0ea002017947d6d87b79a3c3ce9de16b6674fe6a7f6e82d0da459e2e50",
    "5197b8fb3ad7d0d6f2a0204dc67f529982760f9b4776012c7ef2a8124a8dc7b3",
    "97987326be264f6c5ddfd424d4a09e1854d643ff4b50da6b682f9943151101ac",
}


def publish(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.read_bytes() == content:
        return
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(content)
    tmp.replace(path)


def write_split(root, split, rows):
    folder = root / split
    if any((folder / f).exists() for f in ("utt2spk", "spk2utt")):
        raise ValueError(f"unrelated speaker metadata in {folder}")
    rows = sorted(rows)
    for name, col in (("wav.scp", 1), ("text", 2)):
        publish(folder / name, "".join(f"{r[0]} {r[col]}\n" for r in rows).encode())
    return dict(records=len(rows), seconds=sum(r[3] for r in rows),
                min_s=min(r[3] for r in rows), max_s=max(r[3] for r in rows),
                repeated_texts=len(rows) - len(set(r[2] for r in rows)),
                index_sha256={f: hashlib.sha256((folder / f).read_bytes()).hexdigest()
                              for f in ("wav.scp", "text")})


def decode(raw):
    with sf.SoundFile(io.BytesIO(raw)) as audio:
        ext = {"WAV": ".wav", "FLAC": ".flac", "OGG": ".ogg"}.get(audio.format)
        if not ext or audio.channels != 1 or audio.samplerate <= 0:
            raise ValueError("unexpected_audio_format")
        sr = audio.samplerate
        samples = audio.read(dtype="float32")
        if not len(samples) or len(samples) != len(audio) or not np.isfinite(samples).all():
            raise ValueError("invalid_audio")
    return len(samples) / sr, (sr, hashlib.sha256(samples.tobytes()).hexdigest()), ext


def prepare(source, root, revision=None, seed=42):
    start = time.monotonic()
    files = sorted((source / "data").glob("*.parquet")) or sorted(source.glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No parquet in {source}")
    for split in ("train", "validation", "test"):
        names = [p.name for p in files if p.name.startswith(split + "-")]
        parts = [re.match(r".+?-(\d+)-of-(\d+)", name) for name in names]
        if not parts or any(not part or int(part[1]) != i or int(part[2]) != len(parts)
                            for i, part in enumerate(parts)):
            raise ValueError(f"missing or out-of-order shards for {split}")
    hashes, revisions = {}, set()
    for path in files:
        with path.open("rb") as f:
            hashes[path.name] = hashlib.file_digest(f, "sha256").hexdigest()
        meta = source / ".cache/huggingface/download" / (str(path.relative_to(source)) + ".metadata")
        if meta.exists():
            rev, etag = meta.read_text().splitlines()[:2]
            revisions.add(rev)
            if len(etag) == 64 and etag != hashes[path.name]:
                raise ValueError(f"corrupt parquet {path}")
    if len(revisions) > 1 or (revision and revisions and revision not in revisions):
        raise ValueError("mixed or unexpected dataset revisions")
    if not revisions and not revision and set(hashes.values()) == PINNED_HASHES:
        revision = REVISION
    if (revision == REVISION or REVISION in revisions) and set(hashes.values()) != PINNED_HASHES:
        raise ValueError("unexpected file hashes for pinned Golos revision")
    report = dict(source="https://huggingface.co/datasets/" + REPO, seed=seed,
                  revision=next(iter(revisions), revision or "unknown-local"),
                  parquet_sha256=hashes, splits={}, excluded=[])
    seen = {}
    for orig, split in (("train", "train"), ("validation", "dev"), ("test", "test")):
        rows, n = [], 0
        for path in files:
            if path.name.split("-")[0] != orig:
                continue
            for batch in pq.ParquetFile(path).iter_batches(batch_size=64):
                for record in batch.to_pylist():
                    uid = f"golos-{split}-{n:06d}"
                    n += 1
                    text = " ".join((record["transcription"] or "").split())
                    tokens = normalize_text(text)
                    raw = (record["audio"] or {}).get("bytes")
                    try:
                        if not raw:
                            raise ValueError("missing_audio")
                        duration, key, ext = decode(raw)
                        if not tokens or not tokens_pronounceable(tokens):
                            raise ValueError("invalid_transcription")
                        if key in seen:
                            raise ValueError("duplicate_audio")
                    except (ValueError, RuntimeError) as err:
                        reason = str(err) if isinstance(err, ValueError) else "unreadable_audio"
                        report["excluded"].append(dict(id=uid, reason=reason,
                            duplicate_of=seen[key] if reason == "duplicate_audio" else None))
                        continue
                    seen[key] = uid
                    wav = root.resolve() / "raw/golos_wav" / split / (uid + ext)
                    publish(wav, raw)
                    rows.append((uid, wav, text, duration))
        if not rows:
            raise ValueError(f"missing or empty split {orig}")
        stats = write_split(root, split, rows)
        report["splits"][split] = dict(stats, original=orig, input_rows=n)
        print(split, n, len(rows), stats["seconds"], flush=True)
        if split == "train":
            random.Random(seed).shuffle(rows)
            seconds, subset = 0, []
            for row in rows:
                subset.append(row)
                seconds += row[3]
                if seconds >= 1800:
                    break
            report["splits"]["smoke"] = write_split(root, "smoke", subset)
        if split == "dev":
            random.Random(seed).shuffle(rows)
            report["splits"]["dev_small"] = write_split(root, "dev_small", rows[:32])
    report["reasons"] = Counter(x["reason"] for x in report["excluded"])
    report["elapsed_s"] = time.monotonic() - start
    publish(root / "golos_manifest.json", json.dumps(report, indent=2, ensure_ascii=False).encode())
    print(report["reasons"], report["elapsed_s"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=Path("data/raw/golos10h"))
    parser.add_argument("--out", type=Path, default=Path("data"))
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--revision", help="full commit hash")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.download:
        from huggingface_hub import snapshot_download
        args.revision = args.revision or REVISION
        snapshot_download(REPO, repo_type="dataset", revision=args.revision, local_dir=args.source,
                          allow_patterns=["data/*.parquet", "README.md"])
    prepare(args.source, args.out, args.revision, args.seed)
