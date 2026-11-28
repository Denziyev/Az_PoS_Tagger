"""Bigram / trigram HMM tagger in the style of TnT (Brants, 2000).

Transitions are smoothed with deleted interpolation of unigram, bigram and
trigram estimates. Known words use relative-frequency emissions P(w|t).
Unknown words use either one shared class built from singletons ("unk") or a
suffix model P(t|suffix) estimated from rare words by successive abstraction
("suffix"), which suits agglutinative languages much better.
"""
import collections
import math

import numpy as np

BOS = "<s>"


def logsumexp(a, axis):
    m = np.max(a, axis=axis, keepdims=True)
    m = np.where(np.isfinite(m), m, 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.log(np.sum(np.exp(a - m), axis=axis, keepdims=True)) + m
    return np.squeeze(out, axis=axis)


class NgramHMM:
    def __init__(self, order=3, unknown="suffix", max_suffix=5, rare_threshold=10):
        if order not in (2, 3) or unknown not in ("suffix", "unk"):
            raise ValueError("order must be 2 or 3, unknown 'suffix' or 'unk'")
        self.order = order
        self.unknown = unknown
        self.max_suffix = max_suffix
        self.rare_threshold = rare_threshold

    # -- training ---------------------------------------------------------
    def fit(self, sentences):
        self.tags = sorted({t for s in sentences for _, t in s})
        self.t2i = {t: i for i, t in enumerate(self.tags)}
        T = len(self.tags)

        uni, bi, tri = collections.Counter(), collections.Counter(), collections.Counter()
        word_tag = collections.defaultdict(collections.Counter)
        for s in sentences:
            seq = [BOS, BOS] + [t for _, t in s]
            for i in range(2, len(seq)):
                uni[seq[i]] += 1
                bi[seq[i - 1], seq[i]] += 1
                tri[seq[i - 2], seq[i - 1], seq[i]] += 1
            for w, t in s:
                word_tag[w.lower()][t] += 1
        n_tokens = sum(uni.values())
        ctx1, ctx2 = collections.Counter(), collections.Counter()
        for (a, _), c in bi.items():
            ctx1[a] += c
        for (a, b, _), c in tri.items():
            ctx2[a, b] += c

        self.lambdas = self._deleted_interpolation(uni, bi, tri, ctx1, ctx2, n_tokens)
        l1, l2, l3 = self.lambdas
        ext = [BOS] + self.tags  # alphabet for previous tags
        p_uni = np.array([uni[t] / n_tokens for t in self.tags])
        p_bi = np.array([[bi[a, c] / ctx1[a] if ctx1[a] else 0.0 for c in self.tags] for a in ext])
        if self.order == 2:
            trans = (l1 + l3) * p_uni[None, :] + l2 * p_bi
            self.log_trans = np.log(trans / trans.sum(1, keepdims=True) + 1e-12)  # (E, T)
        else:
            p_tri = np.zeros((len(ext), len(ext), T))
            for (a, b, c), n in tri.items():
                p_tri[ext.index(a), ext.index(b), self.t2i[c]] = n / ctx2[a, b]
            trans = l1 * p_uni[None, None, :] + l2 * p_bi[None, :, :] + l3 * p_tri
            self.log_trans = np.log(trans / trans.sum(2, keepdims=True) + 1e-12)  # (E, E, T)

        tag_count = np.array([uni[t] for t in self.tags], dtype=float)
        self.log_prior = np.log(tag_count / tag_count.sum())
        self.log_emit = {}
        for w, cnt in word_tag.items():
            v = np.full(T, -np.inf)
            for t, c in cnt.items():
                v[self.t2i[t]] = math.log(c / tag_count[self.t2i[t]])
            self.log_emit[w] = v

        if self.unknown == "unk":
            counts = np.zeros(T)
            for cnt in word_tag.values():
                if sum(cnt.values()) == 1:
                    for t, c in cnt.items():
                        counts[self.t2i[t]] += c
            self.log_unk = np.log((counts + 1e-6) / tag_count)
        else:
            self._fit_suffixes(word_tag)
        return self

    def _deleted_interpolation(self, uni, bi, tri, ctx1, ctx2, n_tokens):
        l = [0.0, 0.0, 0.0]
        for (a, b, c), n in tri.items():
            f3 = (n - 1) / (ctx2[a, b] - 1) if ctx2[a, b] > 1 else 0.0
            f2 = (bi[b, c] - 1) / (ctx1[b] - 1) if ctx1[b] > 1 else 0.0
            f1 = (uni[c] - 1) / (n_tokens - 1)
            cands = [f1, f2, f3] if self.order == 3 else [f1, f2]
            l[int(np.argmax(cands))] += n
        total = sum(l)
        return tuple(x / total for x in l)

    def _fit_suffixes(self, word_tag):
        T = len(self.tags)
        self.suffix_counts = collections.defaultdict(lambda: np.zeros(T))
        for w, cnt in word_tag.items():
            if sum(cnt.values()) > self.rare_threshold:
                continue
            for k in range(min(self.max_suffix, len(w)) + 1):
                key = w[len(w) - k:]
                for t, c in cnt.items():
                    self.suffix_counts[key][self.t2i[t]] += c
        self.suffix_counts = dict(self.suffix_counts)
        root = self.suffix_counts[""]
        self.theta = float(np.std(root / root.sum()))

    def _unknown(self, w):
        if self.unknown == "unk":
            return self.log_unk
        root = self.suffix_counts[""]
        p = root / root.sum()
        for k in range(1, min(self.max_suffix, len(w)) + 1):
            c = self.suffix_counts.get(w[len(w) - k:])
            if c is None:
                break
            p = (c / c.sum() + self.theta * p) / (1 + self.theta)
        return np.log(p + 1e-12) - self.log_prior  # Bayes: P(w|t) ~ P(t|suffix) / P(t)

    def _emissions(self, sent_words):
        return np.array([self.log_emit.get(w.lower()) if w.lower() in self.log_emit else self._unknown(w.lower())
                         for w in sent_words])

    # -- decoding ---------------------------------------------------------
    def predict(self, sents_words):
        return [[self.tags[i] for i in self._viterbi(self._emissions(s))] for s in sents_words]

    def _viterbi(self, em):
        n, T = em.shape
        lt = self.log_trans
        if self.order == 2:
            delta = lt[0] + em[0]
            back = []
            for i in range(1, n):
                scores = delta[:, None] + lt[1:]
                back.append(scores.argmax(0))
                delta = scores.max(0) + em[i]
            path = [int(delta.argmax())]
            for bp in reversed(back):
                path.append(int(bp[path[-1]]))
            return path[::-1]
        # trigram: states are (previous tag in ext, current tag)
        E = T + 1
        delta = np.full((E, T), -np.inf)
        delta[0] = lt[0, 0] + em[0]
        back = []
        for i in range(1, n):
            cand = delta[:, :, None] + lt[:, 1:, :]  # (prev-prev, prev, cur)
            best = cand.argmax(0)
            new = np.full((E, T), -np.inf)
            new[1:] = np.take_along_axis(cand, best[None], 0)[0] + em[i]
            bp = np.zeros((E, T), dtype=int)
            bp[1:] = best
            delta = new
            back.append(bp)
        prev, cur = np.unravel_index(int(delta.argmax()), delta.shape)
        path = [int(cur)]
        for bp in reversed(back):
            path.append(int(prev) - 1)
            prev = bp[prev, path[-2]]
        return path[::-1]

    def marginals(self, sents_words):
        """Posterior tag distributions per token (forward-backward)."""
        return [self._marginals(self._emissions(s)) for s in sents_words]

    def _marginals(self, em):
        n, T = em.shape
        lt = self.log_trans
        if self.order == 2:
            alpha = np.zeros((n, T))
            beta = np.zeros((n, T))
            alpha[0] = lt[0] + em[0]
            for i in range(1, n):
                alpha[i] = logsumexp(alpha[i - 1][:, None] + lt[1:], 0) + em[i]
            for i in range(n - 2, -1, -1):
                beta[i] = logsumexp(lt[1:] + em[i + 1][None] + beta[i + 1][None], 1)
            post = alpha + beta
        else:
            E = T + 1
            alpha = np.full((n, E, T), -np.inf)
            beta = np.full((n, E, T), -np.inf)
            alpha[0, 0] = lt[0, 0] + em[0]
            for i in range(1, n):
                alpha[i, 1:] = logsumexp(alpha[i - 1][:, :, None] + lt[:, 1:, :], 0) + em[i][None]
            beta[n - 1] = 0.0
            for i in range(n - 2, -1, -1):
                beta[i] = logsumexp(lt[:, 1:, :] + em[i + 1][None, None] + beta[i + 1][1:][None], 2)
            post = logsumexp(alpha + beta, 1)
        post = np.exp(post - logsumexp(post, 1)[:, None])
        return [dict(zip(self.tags, row.tolist())) for row in post]
