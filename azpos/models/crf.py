"""Linear-chain CRF with Azerbaijani-specific features.

Feature groups (each can be switched off for ablation):
  identity      lower-cased word
  shape         capitalisation, digits, punctuation, Roman numerals, stop words, length
  affix         last 1-4 characters, first 3 characters
  suffix_class  membership in hand-written suffix classes (plural, case, possessive, ...)
  char_ngram    character bigrams and trigrams
  lemma         rule-based lemma (longest known suffix stripped)
  context       identity/shape/affix/suffix/lemma features of the previous and next word
"""
import re

from sklearn_crfsuite import CRF

GROUPS = ("identity", "shape", "affix", "suffix_class", "char_ngram", "lemma", "context")

STOPWORDS = {"və", "bir", "bu", "o", "mən", "sən", "ki", "belə", "də", "heç", "ilə", "üçün"}

# Single-letter endings are left out on purpose: they match almost every word.
SUFFIX_CLASSES = {
    "plural": ["lar", "lər"],
    "case": ["ya", "yə", "da", "də", "ta", "tə", "dan", "dən", "tan", "tən", "la", "lə"],
    "possessive": ["ım", "im", "um", "üm", "ın", "in", "un", "ün", "ımız", "imiz", "umuz", "ümüz",
                   "nız", "niz", "nuz", "nüz", "ları", "ləri"],
    "adjective": ["lı", "li", "lu", "lü", "sız", "siz", "suz", "süz", "salı", "səli", "vari"],
    "adverb": ["ca", "cə", "casına", "cəsinə", "tək", "kimi", "ikən", "kən", "araq", "ərək", "ınca", "incə",
               "dək", "can"],
    "verb": ["maq", "mək", "ır", "ir", "ur", "ür", "ar", "ər", "dı", "di", "du", "dü", "tı", "ti", "tu", "tü",
             "mış", "miş", "muş", "müş", "acaq", "əcək", "sa", "sə", "malı", "məli", "maz", "məz", "an", "ən",
             "araq", "ərək", "ınca", "incə", "kən", "ikən"],
    "person": ["sən", "dir", "ik", "siniz", "lər", "əm"],
}
_ALL_SUFFIXES = sorted({s for v in SUFFIX_CLASSES.values() for s in v}, key=len, reverse=True)
_ROMAN = re.compile(r"M{0,4}(CM|CD|D?C{0,3})(XC|XL|L?X{0,3})(IX|IV|V?I{0,3})")
_PUNCT = re.compile(r"[.,!?;:\"'()\[\]–…\-]")


def lemmatize(word):
    lw = word.lower()
    for suf in _ALL_SUFFIXES:
        if lw.endswith(suf) and len(lw) > len(suf) + 2:
            return lw[:-len(suf)]
    return lw


def _word_feats(word, p, groups):
    lw = word.lower()
    f = {}
    if "identity" in groups:
        f[p + "w"] = lw
    if "shape" in groups:
        f[p + "title"] = word.istitle()
        f[p + "upper"] = word.isupper()
        f[p + "digit"] = word.isdigit()
        f[p + "punct"] = bool(_PUNCT.fullmatch(word))
        f[p + "roman"] = word.isupper() and bool(_ROMAN.fullmatch(word))
        f[p + "stop"] = lw in STOPWORDS
    if "affix" in groups:
        for k in range(1, 5):
            if len(lw) > k:
                f[p + f"suf{k}"] = lw[-k:]
        f[p + "pre3"] = lw[:3]
    if "suffix_class" in groups:
        for name, sufs in SUFFIX_CLASSES.items():
            if any(lw.endswith(s) for s in sufs):
                f[p + "class=" + name] = True
    if "lemma" in groups:
        f[p + "lemma"] = lemmatize(word)
    return f


def token_features(sent_words, i, groups=GROUPS):
    word = sent_words[i]
    lw = word.lower()
    f = {"bias": 1.0}
    f.update(_word_feats(word, "", groups))
    if "shape" in groups:
        f["title_inside"] = i > 0 and word.istitle()
        f["len"] = min(len(word), 12)
    if "char_ngram" in groups:
        for n in (2, 3):
            for j in range(len(lw) - n + 1):
                f[f"c{n}={lw[j:j + n]}"] = True
    if "context" in groups:
        if i > 0:
            f.update(_word_feats(sent_words[i - 1], "-1:", groups))
        else:
            f["BOS"] = True
        if i < len(sent_words) - 1:
            f.update(_word_feats(sent_words[i + 1], "+1:", groups))
        else:
            f["EOS"] = True
    return f


def sentence_features(sent_words, groups=GROUPS, extra=None):
    feats = [token_features(sent_words, i, groups) for i in range(len(sent_words))]
    if extra:
        for f, e in zip(feats, extra(sent_words)):
            f.update(e)
    return feats


class CRFTagger:
    """`extra` is an optional function words -> list of extra feature dicts."""

    def __init__(self, groups=GROUPS, c1=0.1, c2=0.1, max_iterations=100, extra=None):
        self.groups = tuple(groups)
        self.extra = extra
        self.crf = CRF(algorithm="lbfgs", c1=c1, c2=c2, max_iterations=max_iterations,
                       all_possible_transitions=True)

    def _X(self, sents_words):
        return [sentence_features(s, self.groups, self.extra) for s in sents_words]

    def fit(self, sentences):
        self.crf.fit(self._X([[w for w, _ in s] for s in sentences]), [[t for _, t in s] for s in sentences])
        return self

    def predict(self, sents_words):
        return self.crf.predict(self._X(sents_words))

    def marginals(self, sents_words):
        return self.crf.predict_marginals(self._X(sents_words))
