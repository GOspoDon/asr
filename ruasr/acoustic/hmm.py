"""Left-to-right HMM inventory, independent of the GMM parameter bank."""
from dataclasses import dataclass

import numpy as np


def topology_mask(states):
    """Entry, emitting states with loops, exit (zero row)."""
    mask = np.eye(states + 2, k=1, dtype=bool)
    idx = np.arange(1, states + 1)
    mask[idx, idx] = True
    return mask


@dataclass
class HMMBank:
    pdf_ids: np.ndarray         # [H,S] references into the GMM bank
    transition_ids: np.ndarray  # [H] references into the matrix bank
    transitions: np.ndarray     # [K,S+2,S+2]

    def __post_init__(self):
        ids, tids, a = self.pdf_ids, self.transition_ids, self.transitions
        if ids.ndim != 2 or not ids.size or tids.shape != (len(ids),):
            raise ValueError("invalid HMM mapping shape")
        if any(x.dtype.kind not in "iu" or x.min() < 0 for x in (ids, tids)):
            raise ValueError("expected nonnegative integer IDs")
        mask = topology_mask(ids.shape[1])
        if a.ndim != 3 or a.shape[1:] != mask.shape or tids.max() >= len(a):
            raise ValueError("invalid matrix bank")
        if (not np.isfinite(a).all() or (a < 0).any() or a[:, ~mask].any()
                or not np.allclose(a[:, :-1].sum(-1), 1, atol=1e-7 if a.dtype == np.float32 else 1e-10, rtol=0)):
            raise ValueError("invalid transition probabilities")

    def check_reachable(self):
        # The only route to exit uses every forward arc.
        bad = np.argwhere(np.diagonal(self.transitions, offset=1, axis1=1, axis2=2) <= 0)
        if len(bad):
            matrix, state = bad[0]
            raise ValueError(f"unreachable HMM exit: matrix {matrix}, state {state}")

    @classmethod
    def monophone(cls, trans_self, states=3):
        loops = np.asarray(trans_self, dtype=float).reshape(-1, states)
        ids = np.arange(loops.size, dtype=np.int32).reshape(loops.shape)
        a = np.zeros((len(loops), states + 2, states + 2))
        a[:, 0, 1] = 1
        i = np.arange(1, states + 1)
        a[:, i, i], a[:, i, i + 1] = loops, 1 - loops
        return cls(ids, np.arange(len(loops), dtype=np.int32), a)
