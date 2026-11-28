"""Combination of the CRF and the trigram HMM.

Both models produce posterior tag distributions for every token. The hybrid
takes, per token, the tag that maximises w * P_crf(t) + (1 - w) * P_hmm(t).
The weight w is chosen on a held-out part of the training data.
"""
from ..data import holdout
from ..metrics import accuracy
from .crf import CRFTagger
from .hmm import NgramHMM

WEIGHTS = (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)


def combine(crf_marg, hmm_marg, weight):
    out = []
    for cs, hs in zip(crf_marg, hmm_marg):
        out.append([max(c.keys() | h.keys(), key=lambda t: weight * c.get(t, 0.0) + (1 - weight) * h.get(t, 0.0))
                    for c, h in zip(cs, hs)])
    return out


class HybridTagger:
    def __init__(self, weight=None, crf_kwargs=None, hmm_kwargs=None):
        self.weight = weight
        self.crf_kwargs = crf_kwargs or {}
        self.hmm_kwargs = hmm_kwargs or {"order": 3, "unknown": "suffix"}

    def _models(self, sentences):
        return CRFTagger(**self.crf_kwargs).fit(sentences), NgramHMM(**self.hmm_kwargs).fit(sentences)

    def fit(self, sentences, seed=0):
        if self.weight is None:
            inner, dev = holdout(sentences, 0.1, seed)
            crf, hmm = self._models(inner)
            dw = [[w for w, _ in s] for s in dev]
            cm, hm = crf.marginals(dw), hmm.marginals(dw)
            self.weight = max(WEIGHTS, key=lambda w: accuracy(dev, combine(cm, hm, w)))
        self.crf, self.hmm = self._models(sentences)
        return self

    def predict(self, sents_words):
        return combine(self.crf.marginals(sents_words), self.hmm.marginals(sents_words), self.weight)
