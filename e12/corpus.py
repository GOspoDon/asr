"""Prepare disjoint VoxForge Russian folds. Anonymous sessions are train-only."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
import random

import numpy as np
from ruasr.audio.io import load_audio
from ruasr.phonetics.g2p import all_phones,g2p_word,normalize_text
from ruasr.storage.experiment import checksum
from ruasr.storage.feature_store import source_key
from ruasr.data.kaldi import load_data_dir
from .source import RAW, DATA, SHA, save, read


def scan(session):
    user = (session/"etc/README").read_text(encoding="utf-8-sig",errors="replace").splitlines()[0].partition(":")[2]
    user = user.strip().casefold()
    speaker = "" if user in ("","anonymous","anon","unknown","n/a") else sha256(user.encode()).hexdigest()
    files = {f.stem:f for f in (session/"wav").glob("*.wav")}
    labels = {}
    for line in (session/"etc/PROMPTS").read_text(encoding="utf-8-sig").splitlines():
        if line.strip():
            key,text = line.split(maxsplit=1)
            key = key.split("/")[-1]
            if key in labels:
                raise ValueError(session)
            labels[key] = text
    for key,p in files.items():
        uid = "vf-"+sha256(str(p.relative_to(RAW)).encode()).hexdigest()[:20]
        words = normalize_text(labels.get(key,""))
        row = dict(id=uid,path=str(p.resolve()),speaker=speaker,text=" ".join(words))
        prons = [g2p_word(w) for w in words]
        if not words or not all(prons):
            yield dict(row,reason="transcript")
            continue
        x = load_audio(str(p))
        frames = 1+(len(x)-400)//160
        if not np.isfinite(x).all() or not x.any() or not max(30,3*sum(map(len,prons))+6)<=frames<=3000:
            yield dict(row,reason="audio_or_duration")
            continue
        yield dict(row,seconds=len(x)/16000,pcm=sha256(x.tobytes()).hexdigest(),
                   key=row["text"].replace("ё","е"))


def batch(session):
    return list(scan(session))


def split(rows):
    rng = random.Random(42)
    rows = sorted(rows,key=lambda r:r["id"])
    rng.shuffle(rows)
    freq = Counter(r["key"] for r in rows)
    by = defaultdict(list)
    for r in rows:
        by[r["speaker"]].append(r)
    speakers = defaultdict(set)
    for r in rows:
        if r["speaker"]:
            speakers[r["key"]].add(r["speaker"])
    prompts = sorted(speakers,key=lambda k:(-min(12,len(speakers[k])),freq[k]))
    used,pcm,held = set(),set(),set()
    result = dict(dev=[],test=[],train=[])
    for target in ("dev","test"):
        counts = Counter()
        for key in prompts:
            if key not in held and speakers[key]-used:
                counts[key] = 0
                if len(counts)==4:
                    break
        held.update(counts)
        candidates = [s for s in by if s and s not in used]
        candidates.sort(key=lambda s: -len({r["key"] for r in by[s]} & counts.keys())/len(by[s]))
        for s in candidates:
            taken = set()
            for r in by[s]:
                k = r["key"]
                if k in counts and counts[k]<5 and k not in taken and r["pcm"] not in pcm:
                    used.add(s)
                    result[target].append(r)
                    counts[k] += 1
                    taken.add(k)
                    pcm.add(r["pcm"])
    train = result["train"]
    for r in rows:
        if r["speaker"] in used or r["key"] in held or r["pcm"] in pcm:
            continue
        train.append(r)
        pcm.add(r["pcm"])
    return result


def write(name,rows):
    folder = DATA/name
    folder.mkdir(exist_ok=True,parents=True)
    stats = dict(records=len(rows),seconds=sum(r["seconds"] for r in rows),
                 speakers=len({r["speaker"] for r in rows if r["speaker"]}),
                 anonymous=sum(not r["speaker"] for r in rows),index_sha256={})
    for file,k in [("wav.scp","path"),("text","text"),("utt2spk","speaker")]:
        p = folder/file
        p.write_text("".join(f"{r['id']} {r[k]}\n" for r in rows if r[k]),encoding="utf8")
        stats["index_sha256"][file] = checksum(p)
    stats["source"] = source_key(load_data_dir(str(folder),need_text=True))
    return stats


def prepare():
    if len(all_phones())!=43:
        raise ValueError("unexpected inventory")
    sessions = sorted(f.parent.parent for f in (RAW/"E12/voxforge-ru").glob("*/etc/PROMPTS"))
    cache = DATA/"scan.json"
    if cache.exists():
        rows = read(cache)
    else:
        with ProcessPoolExecutor(8) as pool:
            rows = [r for part in pool.map(batch,sessions) for r in part]
        save(cache,rows)
    if len(rows)!=6412 or len(set(r["id"] for r in rows))!=len(rows):
        raise ValueError(f"source count {len(rows)}")
    selected = split([r for r in rows if "reason" not in r])
    for key in ["speaker","key","pcm"]:
        seen = set()
        for part in selected.values():
            values = {r[key] for r in part if r[key]}
            if not part or seen & values:
                raise ValueError("split overlap "+key)
            seen.update(values)
    names = {r["id"]:k for k,part in selected.items() for r in part}
    for r in rows:
        r["split"] = names.get(r["id"],"excluded")
        if r["split"]=="excluded":
            r.setdefault("reason","reserved_speaker_text_or_pcm")
    save(DATA/"records.json",rows)
    train = selected["train"]
    n = int(np.searchsorted(np.cumsum([r["seconds"] for r in train]),1800))+1
    selected.update(smoke=train[:n],check=selected["dev"][:8])
    stats = {k:write(k,part) for k,part in selected.items()}
    save(DATA/"manifest.json",dict(seed=42,sha256=SHA,splits=stats,
         excluded=Counter(r["reason"] for r in rows if "reason" in r)))
    print({k:(s["records"],round(s["seconds"]/3600,3),s["speakers"]) for k,s in stats.items()},flush=True)


def verify():
    m = read(DATA/"manifest.json")
    if m["sha256"]!=SHA:
        raise ValueError("archive")
    for name,s in m["splits"].items():
        folder = DATA/name
        if any(checksum(folder/p)!=v for p,v in s["index_sha256"].items()) or source_key(
                load_data_dir(str(folder),need_text=True))!=s["source"]:
            raise ValueError(name)
