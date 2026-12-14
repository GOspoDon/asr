"""Pinned Mozilla Data Collective VoxForge Russian distribution."""
import json
import os
from pathlib import Path
import shutil
import tarfile
import time
from urllib.request import Request, urlopen

from ruasr.storage.experiment import checksum

ROOT = Path("experiments/E12")
DATA = Path("data/E12")
RAW = Path("data/raw")
ID = "cmp2h1zvg00n0mp07wrjxow3l"
SIZE = 3795197539
SHA = "7372c6f8d067b8d1651995ad8306b673acaf2cde705ee51295152b96c93de557"


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf8")
    tmp.replace(path)


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def acquire():
    RAW.mkdir(exist_ok=True, parents=True)
    target = RAW/"voxforge-ru.tar.gz"
    token = os.environ.get("MDC_API_KEY")
    print("Looking for completed VoxForge Russian archive",flush=True)
    while True:
        for folder in (RAW, Path.home()/"Downloads"):
            for p in folder.glob("*voxforge*.tar.gz"):
                if p.stat().st_size == SIZE:
                    if checksum(p) != SHA:
                        raise ValueError(f"VoxForge SHA-256 mismatch: {p}")
                    return p
        if token and not list(RAW.glob("*voxforge*.part")):
            req = Request(f"https://mozilladatacollective.com/api/datasets/{ID}/download",
                          headers={"Authorization":"Bearer "+token}, method="POST")
            with urlopen(req, timeout=60) as response:
                url = json.load(response)["downloadUrl"]
            tmp = target.with_suffix(".partial")
            with urlopen(url, timeout=120) as stream, tmp.open("wb") as out:
                shutil.copyfileobj(stream,out,1024**2)
            if checksum(tmp) != SHA or tmp.stat().st_size != SIZE or target.exists():
                raise ValueError("invalid or conflicting download")
            tmp.rename(target)
            return target
        time.sleep(30)


def extract():
    marker = DATA/"source.json"
    if marker.is_file() and read(marker)["sha256"] == SHA:
        return
    archive = acquire()
    print("Verified",archive,flush=True)
    root = (RAW/"E12").resolve()
    names = set()
    with tarfile.open(archive, "r|gz", bufsize=1024**2) as tar:
        for item in tar:
            if not item.isfile():
                continue
            dst = (root/item.name).resolve()
            if not dst.is_relative_to(root) or dst in names:
                raise ValueError(item.name)
            names.add(dst)
            dst.parent.mkdir(parents=True,exist_ok=True)
            with tar.extractfile(item) as src, dst.open("wb") as out:
                shutil.copyfileobj(src,out)
    save(marker,dict(archive=str(archive),sha256=SHA,dataset=ID,license="GPL-3.0-or-later",files=len(names)))


if __name__ == "__main__":
    extract()
