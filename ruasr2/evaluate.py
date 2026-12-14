"""Dataset IO and diagnostics. No reference recognizer is imported here."""
import json
from pathlib import Path
import time

import numpy as np
import soundfile as sf


def audio(path):
    x,sr = sf.read(path,dtype='float32')
    if sr != 16000 or x.ndim != 1:
        raise ValueError('expected mono 16 kHz WAV')
    return np.clip(np.rint(x*32768),-32768,32767).astype('<i2')


def dataset(folder):
    folder = Path(folder)
    def table(name):
        return dict(line.split(maxsplit=1) for line in (folder/name).read_text(
            encoding='utf-8-sig').splitlines() if line.strip())
    refs = table('text')
    for key,path in table('wav.scp').items():
        if key == 'general-s01-free-012':
            continue  # invalid one-character transcript in E11
        p = Path(path)
        yield key,refs[key],audio(p if p.is_absolute() or not (folder/p).exists() else folder/p)


def edits(ref,hyp):
    row = [(j,0,0,j) for j in range(len(hyp)+1)]
    for i,a in enumerate(ref):
        prev,row = row,[(i+1,0,i+1,0)]
        for j,b in enumerate(hyp):
            if a == b:
                row.append(prev[j])
                continue
            choices = (prev[j],prev[j+1],row[-1])
            k = min(range(3),key=lambda k: choices[k][0])
            r = list(choices[k])
            r[0] += 1
            r[k+1] += 1
            row.append(tuple(r))
    return row[-1]


def summary(rows):
    words = chars = seconds = elapsed = singles = exact = 0
    errors = np.zeros(4,int)
    char_errors = 0
    delays = []
    for r in rows:
        a,b = [' '.join(r[k].lower().replace('ё','е').split()) for k in ('ref','hyp')]
        errors += edits(a.split(),b.split())
        char_errors += edits(a,b)[0]
        words += len(a.split())
        chars += len(a)
        seconds += r['seconds']
        elapsed += r['elapsed']
        if r['partial'] is not None:
            delays.append(r['partial'])
        if len(a.split()) == 1:
            singles += 1
            exact += int(a==b)
    print('N',len(rows),'WER CER',round(100*errors[0]/words,2),round(100*char_errors/chars,2),
          'SDI',*errors[1:],'exact',exact,singles,'RTF',round(elapsed/seconds,3),
          'partial audio s',np.median(delays) if delays else None,'count',len(delays),flush=True)


def evaluate(model, folder, out=None):
    from . import Stream
    stream = Stream(model, False)
    rows = []
    for key,ref,x in dataset(folder):
        start = time.perf_counter()
        first = None
        for i in range(0,len(x),1600):
            stream.accept(x[i:i+1600])
            if first is None and stream.partial():
                first = min(i+1600,len(x))/16000
        hyp = stream.flush()
        rows.append(dict(key=key,ref=ref,hyp=hyp,seconds=len(x)/16000,
                         elapsed=time.perf_counter()-start,partial=first))
    if out:
        Path(out).write_text(json.dumps(rows,ensure_ascii=False),encoding='utf8')
    summary(rows)

def stage(root):
    root = Path(root)
    root.mkdir(exist_ok=True,parents=True)
    for ds in ('dev_small','dev_mic','dev_general'):
        rows = []
        for i,(key,ref,x) in enumerate(dataset('data/'+ds)):
            name = ds+str(i)+'.pcm'
            (root/name).write_bytes(x.tobytes())
            rows.append(dict(key=key,ref=ref,seconds=len(x)/16000,pcm=name))
        (root/(ds+'.items')).write_text(json.dumps(rows,ensure_ascii=False),encoding='utf8')
