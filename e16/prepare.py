"""Stage identical PCM for two separate MFA corpora. Run in ruasr's venv."""
import gzip
from contextlib import ExitStack
import json
from pathlib import Path
import shutil
import zipfile

import soundfile as sf
from ruasr.audio.io import load_audio
from ruasr.data.kaldi import load_data_dir
from ruasr.phonetics.g2p import normalize_text
from ruasr.storage.experiment import checksum

ROOT = Path("experiments/E16")
SOURCE = Path("E:/PID11/mfa-models-acoustic-russian_mfa-v3.1.0")
DICTIONARY = SOURCE/"dictionary/russian/mfa/russian_mfa.dict"
SPLITS = {"dev_mic":None, "dev_general":None, "dev_small":8}
ARMS = {"base-44537":"models/E04_Golos100_tri/lexicon.txt",
        "text-100000":"experiments/E11/100000.txt"}


def dictionaries(rows):
    keys = {"known": {w for r in rows for w in r["ref"].split()}}
    for arm,path in ARMS.items():
        with open(path, encoding="utf8") as f:
            keys[arm.split("-")[0]] = {line.split()[0] for line in f if line.strip()}
    with ExitStack() as stack, (ROOT/"russian.dict").open(encoding="utf8") as src:
        outputs = {k:stack.enter_context((ROOT/(k+".dict")).open("w",encoding="utf8"))
                   for k in keys}
        for line in src:
            if line.strip():
                word = line.split()[0]
                for k,vocab in keys.items():
                    if word == "<unk>" or word in vocab:
                        outputs[k].write(line)


def verify(path):
    with zipfile.ZipFile(path) as z:
        files = {Path(p).name:p for p in z.namelist()}
        if "meta.json" not in files:
            raise ValueError("missing MFA v3 metadata")
        meta = json.loads(z.read(files["meta.json"]))
        if meta.get("version") != "3.1.0" or not {"tree","final.mdl","phones.txt"} <= files.keys():
            raise ValueError("wrong release or incomplete acoustic model")
        return meta


def stage(name,x,text):
    if not name or Path(name).name != name or name in (".",".."):
        raise ValueError(name)
    for task in ("align","blind"):
        directory = ROOT/task
        directory.mkdir(parents=True,exist_ok=True)
        target = directory/(name+".wav")
        if task == "align":
            sf.write(target,x,16000,subtype="PCM_16")
            target.with_suffix(".lab").write_text(text,encoding="utf8")
        else:
            shutil.copyfile(ROOT/"align"/target.name,target)


def main():
    rows = []
    for ds,limit in SPLITS.items():
        for i,u in enumerate(load_data_dir("data/"+ds,need_text=True)[:limit]):
            key = f"clip{len(rows):04d}"
            x = load_audio(u.wav)
            text = " ".join(normalize_text(u.text))
            stage(key,x,text)
            rows.append(dict(key=key,dataset=ds,uid=u.id,ref=text,seconds=len(x)/16000))
    if {p.name for p in (ROOT/"blind").iterdir()} != {r["key"]+".wav" for r in rows}:
        raise ValueError("unexpected files in audio-only directory")
    (ROOT/"items.json").write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding="utf8")
    shutil.copyfile(DICTIONARY,ROOT/"russian.dict")
    dictionaries(rows)
    with gzip.open("models/E04_Golos100_tri/lm.arpa.gz","rb") as src, (ROOT/"golos.arpa").open("wb") as dst:
        shutil.copyfileobj(src,dst)
    print(len(rows),round(sum(r["seconds"] for r in rows),2),checksum(DICTIONARY))


if __name__ == "__main__":
    main()
