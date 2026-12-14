"""Versioned NumPy acoustic model and its frontend/decoder contract."""
import hashlib
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from ruasr.acoustic.gmm import AcousticModel
from ruasr.acoustic.hmm import HMMBank
from ruasr.config import digest, DecoderConfig, load_json, save_json, to_dict
from .manifest import frontend, parse_frontend

VERSION = 1


def _validate(arrays, phones):
    def get(name, dtype, ndim):
        a = arrays[name]
        if a.dtype != dtype or a.ndim != ndim or not a.size or not np.isfinite(a).all():
            raise ValueError(f"invalid {name}")
        return a

    if get("version", np.int32, 0).item() != VERSION:
        raise ValueError("unsupported acoustic version")
    if (len(set(phones)) != len(phones) or any(not p or p.split() != [p] for p in phones)
            or arrays["phones_sha256"].item() != digest(phones)):
        raise ValueError("invalid phone alphabet")
    mu = get("means", np.float32, 3)
    var = get("variances", np.float32, 3)
    w = get("weights", np.float32, 2)
    if (var.shape != mu.shape or w.shape != mu.shape[:2] or (var <= 0).any()
            or (w < 0).any() or not np.allclose(w.sum(1, dtype=float), 1, atol=1e-6, rtol=0)):
        raise ValueError("invalid GMM parameters")
    bank = HMMBank(get("hmm_pdf_ids", np.int32, 2), get("hmm_transition_ids", np.int32, 1),
                   get("transition_matrices", np.float32, 3))
    bank.check_reachable()
    ctx = get("hmm_contexts", np.int32, 2)
    if (bank.pdf_ids.max() >= len(w) or ctx.shape != (len(bank.pdf_ids), 3)
            or ctx.min() < -1 or ctx.max() >= len(phones) or ctx[:, 1].min() < 0
            or len(np.unique(ctx, axis=0)) != len(ctx)):
        raise ValueError("invalid context or PDF mapping")
    return bank, ctx, mu, var, w


def save_acoustic(root, model, cfg, prior, decoder=None):
    root = Path(root)
    root.mkdir(exist_ok=True, parents=True)
    data = frontend(cfg, prior)
    if cfg.feat_dim != model.dim:
        raise ValueError("frontend dimension mismatch")
    bank = model.bank
    arrays = dict(version=np.int32(VERSION), means=model.means.astype("f4"),
                  variances=model.vars.astype("f4"), weights=model.weights.astype("f4"),
                  transition_matrices=bank.transitions.astype("f4"),
                  phones_sha256=np.array(digest(model.phones)),
                  frontend_sha256=np.array(digest(data)))
    for key, ids in (("hmm_pdf_ids", bank.pdf_ids), ("hmm_transition_ids", bank.transition_ids),
                     ("hmm_contexts", model.contexts)):
        if ids.dtype.kind not in "iu" or ids.max() > 2**31 - 1 or ids.min() < -(2**31):
            raise ValueError(key)
        arrays[key] = ids.astype("i4")
    _validate(arrays, model.phones)
    with NamedTemporaryFile(dir=root, delete=False) as f:
        np.savez(f, **arrays)
    Path(f.name).replace(root / "acoustic.npz")
    (root / "phones.txt").write_text("\n".join(model.phones) + "\n", encoding="utf8")
    write_model_config(root, cfg, prior, decoder)


def _checksum(root):
    h = hashlib.sha256()
    with (root / "acoustic.npz").open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_model_config(root, cfg, prior, decoder=None):
    root = Path(root)
    save_json(root / "config.json", dict(version=VERSION, acoustic_sha256=_checksum(root),
              frontend=frontend(cfg, prior), decoder=to_dict(decoder or DecoderConfig())))


def load_acoustic(root):
    root = Path(root)
    meta = load_json(root / "config.json")
    if meta["version"] != VERSION or meta["acoustic_sha256"] != _checksum(root):
        raise ValueError("incompatible config or damaged model")
    cfg, prior = parse_frontend(meta["frontend"])
    decoder = DecoderConfig(**meta["decoder"])
    required = to_dict(decoder).keys() - {"max_active", "max_histories"}
    if (not required.issubset(meta["decoder"]) or not np.isfinite(list(meta["decoder"].values())).all()
            or decoder.beam <= 0 or not 0 <= decoder.sil_prob <= 1
            or any(type(k) is not int or k < 0 for k in (decoder.max_word_ends, decoder.max_active, decoder.max_histories))):
        raise ValueError("invalid decoder config")
    phones = (root / "phones.txt").read_text(encoding="utf8").splitlines()
    with np.load(root / "acoustic.npz", allow_pickle=False) as arrays:
        bank, ctx, mu, var, w = _validate(arrays, phones)
        if arrays["frontend_sha256"].item() != digest(meta["frontend"]) or cfg.feat_dim != mu.shape[2]:
            raise ValueError("incompatible frontend")
    model = AcousticModel(phones, cfg.feat_dim)
    model.means, model.vars, model.weights = (x.astype(float) for x in (mu, var, w))
    model.contexts = ctx
    # Remove float32 serialization error before further float64 training.
    a = bank.transitions.astype(float)
    a[:, :-1] /= a[:, :-1].sum(-1, keepdims=True)
    model.bank = HMMBank(bank.pdf_ids, bank.transition_ids, a)
    return model, cfg, prior, decoder
