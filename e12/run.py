"""Run from the repository root with python -m e12.run --resume."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

for key in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","BLIS_NUM_THREADS"):
    os.environ[key] = "1"
os.environ.update(PYTHONUTF8="1", PYTHONUNBUFFERED="1")

from .source import ROOT, DATA, save, read, extract


def config(smoke):
    cfg = read(Path("configs/smoke.json" if smoke else "configs/Golos100.json"))
    name = "E12_smoke" if smoke else "E12"
    work = ROOT/name
    cfg.update(data=str(DATA/("smoke" if smoke else "train")),dev=str(DATA/"check"),
               manifest=str(DATA/"manifest.json"),feature_store="features/"+name,
               source_mono=str(work/"mono"),training_lexicon=str(work/"lexicon.txt"),
               decoding_lexicon=str(work/"lexicon.txt"),lm=str(work/"lm.arpa.gz"))
    for stage in ("mono","tri"):
        cfg[stage].update(model="models/"+name+"_"+stage,experiment=str(work/stage))
    if not smoke:
        cfg["tri"].update(max_leaves=2000,min_child=1000)
    return cfg


def command(*args):
    print(time.ctime(), *args, flush=True)
    subprocess.run([sys.executable,*map(str,args)],stdout=sys.stdout,stderr=subprocess.STDOUT,check=True)


def pipeline(resume):
    from . import corpus, score
    state = ROOT/"completed.json"
    if state.exists() and not resume:
        raise ValueError("use --resume")
    done = read(state) if state.exists() else {}

    def stage(name,fn,*args):
        if name in done:
            return
        start = time.monotonic()
        print(time.ctime(),"START",name,flush=True)
        fn(*args)
        done[name] = dict(seconds=time.monotonic()-start,finished=time.ctime())
        save(state,done)
        print(time.ctime(),"DONE",name,flush=True)

    stage("archive",extract)
    stage("prepare",corpus.prepare)
    corpus.verify()
    for smoke in (True,False):
        cfg = config(smoke)
        name = "smoke" if smoke else "train"
        path = ROOT/(name+".json")
        if path.exists() and read(path)!=cfg:
            raise ValueError("configuration changed")
        save(path,cfg)
        for part,first,last in [("features","check","features"),("mono","lexicon","lm")]:
            stage(name+"-"+part,command,"scripts/train_mono.py",path,"--resume","--start",first,"--end",last)
        stage(name+"-tri",command,"scripts/train_tri.py",path,"--resume","--end","save")
        stage(name+"-pack",command,"scripts/train_tri.py",path,"--resume","--start","pack","--end","pack")
        if smoke:
            metrics = ROOT/"smoke_metrics.json"
            stage("smoke-eval",command,"-m","ruasr","evaluate","--decoder","e06","--model",
                  cfg["tri"]["model"],"--data",cfg["dev"],"--metrics",metrics,"--show","0","--jobs","1")
            if read(metrics)["utterances"]!=read(DATA/"manifest.json")["splits"]["check"]["records"]:
                raise ValueError("incomplete smoke")
    stage("phones",command,"-m","e12.score","phones")
    for language in ("golos","text","own"):
        for arm in (["Vox"] if language=="own" else score.MODELS):
            stage(arm+"-"+language,command,"-m","e12.score",arm,language)
    stage("report",score.report)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume",action="store_true")
    args = parser.parse_args()
    ROOT.mkdir(exist_ok=True,parents=True)
    with (ROOT/"run.lock").open("a+b") as lock:
        lock.seek(0)
        if os.name=="nt":
            import msvcrt
            msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        else:
            import fcntl
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        sys.stdout = sys.stderr = (ROOT/"night.log").open("a",encoding="utf8",buffering=1)
        print(time.ctime(),"PID",os.getpid())
        try:
            pipeline(args.resume)
            print("COMPLETE",time.ctime())
        except Exception:
            traceback.print_exc()
            sys.exit(1)


if __name__=="__main__":
    main()
