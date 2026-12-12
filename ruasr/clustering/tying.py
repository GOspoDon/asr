"""Build the shared PDF bank. No GMM is allocated per context."""
import numpy as np

from ruasr.acoustic.gmm import AcousticModel
from ruasr.acoustic.hmm import HMMBank
from .tree import gaussian


def initialize(mono, contexts, stats, tree, floor, min_frames=5):
    if tree.phones != mono.phones:
        raise ValueError("alphabet mismatch")
    model = AcousticModel(mono.phones, mono.dim)
    model.contexts = np.asarray(contexts, dtype=np.int32)
    mapping = tree.mapping(contexts)
    model.bank = HMMBank(mapping, model.contexts[:, 1].copy(), mono.bank.transitions.copy())
    n = tree.n_pdf
    pooled = np.zeros((n, 1 + 2 * mono.dim), dtype=np.float64)
    np.add.at(pooled, mapping, np.concatenate((stats.occ[..., None], stats.sums, stats.sumsq), axis=2))
    model.weights = np.ones((n, 1))
    model.means = np.empty((n, 1, mono.dim))
    model.vars = np.empty_like(model.means)
    ok = pooled[:, 0] > min_frames
    mu, var, _ = gaussian(pooled[ok], floor)
    model.means[ok, 0], model.vars[ok, 0] = mu, var
    # Sparse or absent roots: match first two moments of the original mixture.
    for p, roots in enumerate(tree.roots):
        for state, root in enumerate(roots):
            pdf = tree.nodes[root].get("pdf")
            if pdf is None or ok[pdf]:
                continue
            src = mono.bank.pdf_ids[p, state]
            weights = mono.weights[src] / mono.weights[src].sum()
            means = mono.means[src]
            mean = weights @ means
            model.means[pdf, 0] = mean
            model.vars[pdf, 0] = np.maximum(weights @ (mono.vars[src] + (means - mean)**2), floor)
    return model, np.flatnonzero(~ok).tolist()


def context_bank(model, tree, contexts):
    """Compile mappings for arbitrary observed or unseen contexts without updating GMMs."""
    contexts = np.asarray(contexts, dtype=np.int32)
    return HMMBank(tree.mapping(contexts), contexts[:, 1].copy(), model.bank.transitions)
