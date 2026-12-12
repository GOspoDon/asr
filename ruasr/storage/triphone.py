"""Cross-check source artifacts and publish versioned context statistics."""
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from ruasr.clustering.statistics import Moments
from ruasr.clustering.tree import ContextTree
from ruasr.config import digest, load_json
from .acoustic_io import load_acoustic, save_acoustic
from .experiment import checksum


def atomic_json(path, obj):
    with NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf8", delete=False) as f:
        json.dump(obj, f, allow_nan=False, ensure_ascii=False, indent=2)
    Path(f.name).replace(path)


def alignment_index(folder, utterances, refs):
    index = folder / "index.tsv"
    rows = index.read_text(encoding="utf8").splitlines()
    if rows[0] != "utt_id\tfile\tnum_frames" or len(rows) - 1 != len(utterances):
        raise ValueError("incomplete alignment index")
    paths, hashes = {}, []
    for u, line in zip(utterances, rows[1:]):
        uid, name, n = line.split("\t")
        if (uid != u.id or int(n) != refs[uid].frames or not name.endswith(".npy")
                or Path(name).name != name):
            raise ValueError(f"invalid alignment for {u.id}")
        paths[uid] = folder / name
        hashes.append(checksum(paths[uid]))
    return paths, digest([checksum(index), hashes])


def save_moments(path, stats, contexts, source):
    with NamedTemporaryFile(dir=path.parent, delete=False) as f:
        np.savez(f, version=np.int32(1), metadata=np.array(json.dumps(source, sort_keys=True)),
                 contexts=contexts, occupancy=stats.occ, sum=stats.sums, sumsq=stats.sumsq)
    Path(f.name).replace(path)


def load_moments(path, contexts, source, dim):
    with np.load(path, allow_pickle=False) as z:
        if (z["version"].item() != 1 or json.loads(z["metadata"].item()) != source
                or not np.array_equal(z["contexts"], contexts)):
            raise ValueError("stale context statistics")
        stats = Moments(z["occupancy"], z["sum"], z["sumsq"])
    stats.validate(len(contexts), dim)
    return stats


def save_tied(root, model, cfg, prior, tree, questions):
    save_acoustic(root, model, cfg, prior)
    atomic_json(root / "questions.json", questions)
    atomic_json(root / "tree.json", tree)
    atomic_json(root / "tying.json", dict(version=1, tree=digest(tree),
                acoustic=checksum(root / "acoustic.npz")))


def load_tied(root, *, with_decoder=False):
    root = Path(root)
    meta = load_json(root / "tying.json")
    obj = load_json(root / "tree.json")
    if meta != dict(version=1, tree=digest(obj), acoustic=checksum(root / "acoustic.npz")):
        raise ValueError("tree and acoustic model do not match")
    tree = ContextTree(obj, load_json(root / "questions.json"))
    model, cfg, prior, decoder = load_acoustic(root)
    if (model.phones != tree.phones or tree.n_pdf != len(model.weights)
            or not np.array_equal(model.bank.pdf_ids, tree.mapping(model.contexts))
            or not np.array_equal(model.bank.transition_ids, model.contexts[:, 1])):
        raise ValueError("inconsistent context mappings")
    return (model, tree, cfg, prior) + ((decoder,) if with_decoder else ())
