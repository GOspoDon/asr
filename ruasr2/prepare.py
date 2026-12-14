"""One-off OpenFst preparation, adapted from Vosk-Rust prep_small_graph.sh."""
from pathlib import Path
import hashlib
import json
import struct
import subprocess
import tempfile
import numpy as np
from .nnet import R, parse_components, parse_graph


def graph(path, out, disambig, limit):
    with path.open('rb') as f:
        head = f.read(65)
    if head[8:13] != b'const' or head[17:25] != b'standard':
        raise ValueError("need standard const FST")
    version, flags, _, start, n, m = struct.unpack_from('<iiQqqq', head, 25)
    if version != 2 or flags or path.stat().st_size != 65+n*20+m*16 or not 0 <= start < n:
        raise ValueError("unsupported const header")
    states = np.memmap(path, '<i4', 'r', offset=65, shape=(n,5))
    arcs = np.memmap(path, '<i4', 'r', offset=65+20*n, shape=(m,4))
    offsets = np.append(states[:,1], np.int32(m))
    if offsets[0] or not np.array_equal(np.diff(offsets),states[:,2]):
        raise ValueError("invalid arc ranges")
    np.save(out/'offsets', offsets)
    np.save(out/'final', states[:,0].view('f4'))
    a = np.lib.format.open_memmap(out/'arcs.npy','w+',dtype='<i4',shape=arcs.shape)
    a[:] = arcs
    for tid in disambig:
        a[a[:,0] == tid,0] = 0
    if a.min(axis=0)[[0,1,3]].min()<0 or a[:,0].max()>=limit or a[:,3].max()>=n:
        raise ValueError("invalid labels or targets")
    print(n, m, 'states/arcs')
    return start


def prepare(source, out, prepared=None):
    source, out = Path(source), Path(out)
    if out.resolve().is_relative_to(source.resolve()):
        raise ValueError("use a separate output directory")
    if (out/'model.json').exists():
        raise FileExistsError("already imported, choose a new directory")
    out.mkdir(parents=True,exist_ok=True)
    b = (source/'am/final.mdl').read_bytes()
    if hashlib.sha256(b).hexdigest() != '36d67b53dc90d96ea48097f9e17e7c5937689ad76cb8bed25091317bbaf25919':
        raise ValueError("only vosk-model-small-ru-0.22 is validated")
    comps,_ = parse_components(b)
    nodes = parse_graph(b)
    weights = {}
    for name,c in comps.items():
        for key,x in list(c.items()):
            if isinstance(x,np.ndarray):
                weights[name+'/'+key] = c.pop(key)
    np.savez(out/'weights.npz', **weights)
    r = R(b,b.index(b'<Tuples> ')+9)
    # This chain topology has two arcs per tuple, self-loop first.
    pdf,phone = [-1],[0]
    for _ in range(r.i32()):
        ph,state,fwd,loop = [r.i32() for _ in range(4)]
        pdf.extend([loop,fwd])
        phone.extend([ph,ph])
    if len(pdf)!=R(b,b.index(b'<LogProbs> ')+11).vector().size or max(pdf)!=2111:
        raise ValueError("unsupported transition model")
    np.savez(out/'transition.npz',pdf=np.int32(pdf),phone=np.int32(phone))
    cfg = dict(line[2:].split('=',1) for file in ('model','mfcc')
               for line in (source/f'conf/{file}.conf').read_text().splitlines()
               if line.startswith('--'))
    g = source/'graph'
    with tempfile.TemporaryDirectory() as tmp:
        t = Path(tmp)
        if prepared:
            t = Path(prepared)
        else:
            run = subprocess.check_call
            run(['fstsymbols','--save_osymbols='+str(t/'words'),g/'Gr.fst',t/'g0'])
            run(['fstsymbols','--clear_isymbols','--clear_osymbols',g/'Gr.fst',t/'g'])
            run(['fstcompose',g/'HCLr.fst',t/'g',t/'h'])
            run(['fstconvert','--fst_type=const',t/'h',t/'hc'])
        (out/'words.txt').write_bytes((t/'words').read_bytes())
        ids = map(int,(g/'disambig_tid.int').read_text().split())
        start = graph(t/'hc',out,ids,len(pdf))
    (out/'model.json').write_text(json.dumps(dict(start=start,config=cfg,
        nodes=nodes,components=comps,left=26,right=14),indent=2),encoding='utf8')
