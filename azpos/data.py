"""Corpus loading, tokenisation and cross-validation splits."""
import os
import random
import re

import numpy as np
from sklearn.model_selection import KFold

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CORPUS_PATH = os.path.join(ROOT, "data", "az_pos.txt")

PUNCT_TAG = "Durğu_işarəsi"
_PUNCT = r"[.,!?;:\"'()«»…-]"
_TOKEN_RE = re.compile(r"\w+|" + _PUNCT, re.UNICODE)
_PUNCT_RE = re.compile(_PUNCT)


def tokenize(text):
    """Split raw text into word and punctuation tokens."""
    return _TOKEN_RE.findall(text)


def load_corpus(path=CORPUS_PATH):
    """Read the word/TAG corpus into a list of sentences [(word, tag), ...].

    Tokens such as "1501-ci/Say" are split into sub-tokens with the same tag;
    punctuation sub-tokens always receive the punctuation tag. A sentence ends
    at a "." token or at the end of a line.
    """
    sentences = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            sent = []
            for item in line.split():
                if "/" not in item:
                    continue
                word, tag = item.rsplit("/", 1)
                for sub in tokenize(word):
                    sent.append((sub, PUNCT_TAG if _PUNCT_RE.fullmatch(sub) else tag))
                if word == "." and sent:
                    sentences.append(sent)
                    sent = []
            if sent:
                sentences.append(sent)
    return sentences


def words(sent):
    return [w for w, _ in sent]


def tags(sent):
    return [t for _, t in sent]


def kfold(data, n_splits=5, seed=0):
    """Sentence-level k-fold CV. Yields (fold, train, test)."""
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for k, (tr, te) in enumerate(kf.split(np.arange(len(data)))):
        yield k, [data[i] for i in tr], [data[i] for i in te]


def split_labelled(train, fraction, seed):
    """Keep `fraction` of the sentences labelled; return (labelled, unlabelled)."""
    shuffled = train[:]
    random.Random(seed).shuffle(shuffled)
    n = max(1, int(len(shuffled) * fraction))
    return shuffled[:n], shuffled[n:]


def holdout(train, fraction=0.1, seed=0):
    """Split a training set into (inner_train, dev) for parameter tuning."""
    shuffled = train[:]
    random.Random(seed).shuffle(shuffled)
    n = len(shuffled) // int(round(1 / fraction))
    return shuffled[n:], shuffled[:n]
