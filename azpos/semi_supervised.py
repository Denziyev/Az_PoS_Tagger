"""Learning from unlabelled sentences.

self_train          classic self-training: label the unlabelled sentences with
                    the current model, add them to the training data, retrain.
                    Three selection rules are supported:
                      "all"          add every sentence
                      "sentence"     add a sentence only if every token has
                                     posterior >= threshold
                      "placeholder"  add every sentence, but tokens below the
                                     threshold get a PLACEHOLDER tag (the
                                     approach used in the original thesis code)

evidence_lexicon    evidence accumulation: collect the posterior distributions
                    of each word type over all its occurrences in unlabelled
                    text. A word seen at least `min_count` times whose averaged
                    distribution puts at least `threshold` of the mass on one
                    tag is added to a lexicon. Ambiguous words (e.g. "yaz",
                    noun or verb) stay out and are left to the context model.

lexicon_correct     use the lexicon at prediction time for tokens on which the
                    model itself is uncertain.
"""
import collections

from .data import words

PLACEHOLDER = "DUMMY_TAG"


def _best(dist):
    t = max(dist, key=dist.get)
    return t, dist[t]


def pseudo_label(model, unlabelled, rule, threshold):
    """Return (pseudo-labelled sentences, stats) for one round."""
    margs = model.marginals([words(s) for s in unlabelled])
    out, correct, labelled, placeholders, total = [], 0, 0, 0, 0
    for gold, dists in zip(unlabelled, margs):
        best = [_best(d) for d in dists]
        if rule == "sentence" and min(c for _, c in best) < threshold:
            continue
        sent = []
        for (w, gt), (t, c) in zip(gold, best):
            if rule == "placeholder" and c < threshold:
                t = PLACEHOLDER
                placeholders += 1
            else:
                labelled += 1
                correct += t == gt  # gold tags are used only for reporting
            sent.append((w, t))
            total += 1
        out.append(sent)
    stats = {"sentences": len(out), "precision": correct / labelled if labelled else float("nan"),
             "placeholder_rate": placeholders / total if total else 0.0}
    return out, stats


def self_train(make_model, labelled, unlabelled, test, rule="sentence", threshold=0.9, rounds=3, evaluate=None):
    """Run `rounds` rounds of self-training; returns per-round test scores and stats."""
    model = make_model().fit(labelled)
    scores = [evaluate(model, test)]
    stats = []
    for _ in range(rounds):
        pseudo, st = pseudo_label(model, unlabelled, rule, threshold)
        model = make_model().fit(labelled + pseudo)
        scores.append(evaluate(model, test))
        stats.append(st)
    return scores, stats


def evidence_lexicon(sentences, marginals, min_count=3, threshold=0.8):
    mass = collections.defaultdict(collections.Counter)
    seen = collections.Counter()
    for s, dists in zip(sentences, marginals):
        for (w, _), d in zip(s, dists):
            lw = w.lower()
            seen[lw] += 1
            mass[lw].update(d)
    lexicon = {}
    for w, n in seen.items():
        if n >= min_count:
            tag, m = mass[w].most_common(1)[0]
            if m / n >= threshold:
                lexicon[w] = tag
    return lexicon


def lexicon_correct(sents_words, marginals, lexicon, uncertain_below=0.7):
    """Replace uncertain predictions by the lexicon tag. Returns (tags, n_changed)."""
    out, changed = [], 0
    for ws, dists in zip(sents_words, marginals):
        row = []
        for w, d in zip(ws, dists):
            t, c = _best(d)
            if c < uncertain_below and w.lower() in lexicon:
                changed += lexicon[w.lower()] != t
                t = lexicon[w.lower()]
            row.append(t)
        out.append(row)
    return out, changed


def lexicon_precision(lexicon, sentences):
    """Share of occurrences of lexicon words whose gold tag equals the lexicon tag."""
    ok = n = 0
    for s in sentences:
        for w, t in s:
            tag = lexicon.get(w.lower())
            if tag is not None:
                n += 1
                ok += tag == t
    return ok / n if n else float("nan")
