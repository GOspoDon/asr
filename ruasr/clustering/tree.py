"""Best-first binary decision trees over pooled diagonal Gaussian moments."""
import heapq

import numpy as np

from ruasr.config import digest


def gaussian(rows, floor):
    """Rows are [count, sum[D], sumsq[D]]. Evaluate the constrained optimum."""
    count = rows[..., :1]
    sums, sumsq = np.split(rows[..., 1:], 2, axis=-1)
    mean = sums / count
    raw = np.maximum(sumsq / count - mean * mean, 0)
    var = np.maximum(raw, floor)
    ll = -0.5 * count[..., 0] * (np.log(2 * np.pi * var) + raw / var).sum(-1)
    return mean, var, ll


def best_split(rows, masks, floor, min_child, min_gain):
    total = rows.sum(axis=0)
    if total[0] < 2 * min_child:
        return None
    # Small fixed batches keep the BLAS summation order stable for near ties.
    yes = np.vstack([masks[:, i:i + 8].T @ rows for i in range(0, masks.shape[1], 8)])
    no = total - yes
    valid = np.flatnonzero((yes[:, 0] >= min_child) & (no[:, 0] >= min_child))
    if not len(valid):
        return None
    gains = (gaussian(yes[valid], floor)[2] + gaussian(no[valid], floor)[2]
             - gaussian(total, floor)[2])
    i = int(gains.argmax())
    if gains[i] <= min_gain:
        return None
    return float(gains[i]), int(valid[i])


def build_tree(contexts, stats, questions, max_leaves=1000, min_child=500, min_gain=1e-6,
               floor_ratio=0.02):
    phones = questions["phones"]
    if max_leaves < len(phones) * 3 or min_child < 1 or min_gain < 0 or floor_ratio <= 0:
        raise ValueError("invalid tree limits")
    stats.validate(len(contexts), stats.sums.shape[-1])
    moments = np.concatenate((stats.occ[..., None], stats.sums, stats.sumsq), axis=2)
    _, global_var, _ = gaussian(moments.sum(axis=(0, 1)), 1e-4)
    floor = floor_ratio * global_var
    masks = np.column_stack([np.isin(contexts[:, 0 if q["side"] == "left" else 2], q["ids"])
                             for q in questions["questions"]])
    nodes, roots, heap = [], [], []
    leaves = {}

    def add(indices, state, depth):
        node_id = len(nodes)
        rows = moments[indices, state]
        nodes.append(dict(depth=depth, occupancy=float(rows[:, 0].sum())))
        leaves[node_id] = (indices, state)
        split = best_split(rows, masks[indices], floor, min_child, min_gain)
        if split:
            gain, qid = split
            heapq.heappush(heap, (-gain, node_id, qid))
        return node_id

    for p in range(len(phones)):
        indices = np.flatnonzero(contexts[:, 1] == p)
        roots.append([add(indices, s, 0) for s in range(3)])
    while heap and len(leaves) < max_leaves:
        neg, node_id, qid = heapq.heappop(heap)
        indices, state = leaves.pop(node_id)
        yes = masks[indices, qid]
        node = nodes[node_id]
        depth = node["depth"] + 1
        node.update(question=qid, gain=-neg, yes=add(indices[yes], state, depth),
                    no=add(indices[~yes], state, depth))
    for pdf, node_id in enumerate(sorted(leaves)):
        nodes[node_id]["pdf"] = pdf
    return dict(version=1, mode="within-word", questions_sha256=digest(questions),
                roots=roots, nodes=nodes, variance_floor=floor.tolist(),
                limits=dict(max_leaves=max_leaves, min_child_occupancy=min_child,
                            min_gain=min_gain, floor_ratio=floor_ratio))


class ContextTree:
    def __init__(self, tree, questions):
        if (tree["version"] != 1 or tree["mode"] != "within-word" or questions["version"] != 1
                or questions["boundary"] != -1 or tree["questions_sha256"] != digest(questions)):
            raise ValueError("incompatible tree or questions")
        self.phones = questions["phones"]
        self.roots = tree["roots"]
        self.nodes = tree["nodes"]
        self.tests = [({"left": 0, "right": 2}[q["side"]], frozenset(q["ids"]))
                      for q in questions["questions"]]
        if len(self.roots) != len(self.phones) or any(len(row) != 3 for row in self.roots):
            raise ValueError("missing phone/state roots")
        seen, pdfs = set(), []
        todo = [i for row in self.roots for i in row]
        while todo:
            i = todo.pop()
            if i in seen or not 0 <= i < len(self.nodes):
                raise ValueError("cycle or invalid tree edge")
            seen.add(i)
            node = self.nodes[i]
            if "pdf" in node:
                pdfs.append(node["pdf"])
            else:
                if not 0 <= node["question"] < len(self.tests):
                    raise ValueError("unknown question")
                todo.extend([node["yes"], node["no"]])
        if len(seen) != len(self.nodes) or sorted(pdfs) != list(range(len(pdfs))):
            raise ValueError("invalid PDF numbering or unreachable node")
        self.n_pdf = len(pdfs)

    def lookup(self, context):
        left, center, right = context
        if not (0 <= center < len(self.phones) and -1 <= left < len(self.phones)
                and -1 <= right < len(self.phones)):
            raise ValueError("unknown phone ID")
        result = []
        for root in self.roots[center]:
            node = self.nodes[root]
            while "pdf" not in node:
                side, ids = self.tests[node["question"]]
                node = self.nodes[node["yes"] if context[side] in ids else node["no"]]
            result.append(node["pdf"])
        return result

    def mapping(self, contexts):
        return np.asarray([self.lookup(c) for c in contexts], dtype=np.int32)
