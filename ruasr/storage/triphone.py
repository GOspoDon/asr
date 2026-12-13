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
    from .alignment import reference
    paths, hashes = {}, []
    previous = None
    with index.open(encoding="utf8") as rows:
        if next(rows, "").rstrip() != "utt_id\tfile\tnum_frames":
            raise ValueError("invalid alignment header")
        for u in utterances:
            uid, name, n = next(rows, "").strip().split("\t")
            if uid != u.id or int(n) != refs[uid].frames:
                raise ValueError(f"invalid alignment for {u.id}")
            ref = reference(folder, name, int(n))
            paths[uid] = ref
            if isinstance(ref, tuple):
                path, offset, count = ref
                if path != previous:
                    previous, expected = path, 0
                    hashes.append(checksum(path))
                if offset != expected:
                    raise ValueError(name)
                paths[uid] = previous, offset, count
                expected += count
            else:
                hashes.append(checksum(ref))
        if next(rows, None) is not None:
            raise ValueError("extra alignments")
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
