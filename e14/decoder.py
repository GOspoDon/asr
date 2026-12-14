"""Opt-in E14 final hypothesis, independent of the lexical token budget."""
from ruasr.decoding.token_passing import EOS, NEG, Hypothesis, StreamingDecoder


class EmptyDecoder(StreamingDecoder):
    def __init__(self, tree, lm, cfg):
        super().__init__(tree, lm, cfg)
        nodes = tree.pause_nodes
        self.sil_pdf = tuple(tree.pdf[j] for j in nodes)
        self.loops = tuple(next((c for k, _, c in tree.arcs[j] if j == k), NEG)
                           for j in nodes)
        self.forward = tuple(tree.forward[j] for j in nodes)

    def reset(self):
        super().reset()
        self.sil = None

    def _frame(self, e):
        # No return from this branch to the word trie. The normal search
        # already models leading, trailing and inter-word pauses.
        if self.sil is None:
            self.sil = [NEG]*len(self.sil_pdf)
            self.sil[0] = self.take + self.tree.pause[1] + e[self.sil_pdf[0]]
        else:
            for i in reversed(range(len(self.sil))):
                stay = self.sil[i]+self.loops[i]
                enter = self.sil[i-1]+self.forward[i-1] if i else NEG
                self.sil[i] = max(stay, enter)+e[self.sil_pdf[i]]
        super()._frame(e)

    def empty_score(self):
        boundary = self.skip if self.sil is None else self.sil[-1]+self.forward[-1]
        return boundary+self._lm(EOS, self.initial) if boundary != NEG else NEG

    def finalize(self):
        lexical = super().finalize()
        empty = self.empty_score()
        return Hypothesis(score=empty) if empty > lexical.score else lexical


def recognizer(model, cfg):
    rec = model.recognizer(cfg)
    rec.decoder = EmptyDecoder(model.tree, model.lm, cfg)
    return rec
