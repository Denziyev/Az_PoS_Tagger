"""Run the experiments reported in the paper.

    python run.py models      # supervised models, significance tests, error analysis
    python run.py ablation    # CRF feature-group ablation
    python run.py selftrain   # self-training with 10/25/50% labelled data
    python run.py evidence    # evidence-accumulation lexicon
    python run.py report      # rebuild results/RESULTS.md from the JSON files
    python run.py all

All numbers are 5-fold cross-validation over sentences (seed 0).
"""
import argparse
import collections
import json
import os
import time

from azpos.data import load_corpus, kfold, split_labelled, words
from azpos.metrics import (accuracy, oov_split, mean_sd, mcnemar, paired_bootstrap, confusion, per_tag_f1)
from azpos.models import MostFrequentTag, NgramHMM, CRFTagger, HybridTagger
from azpos.models.crf import GROUPS
from azpos import semi_supervised as ss

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
FRACTIONS = (0.1, 0.25, 0.5)


def save(name, obj):
    os.makedirs(RESULTS, exist_ok=True)
    with open(os.path.join(RESULTS, name + ".json"), "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def load(name):
    path = os.path.join(RESULTS, name + ".json")
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


# ---------------------------------------------------------------- models
MODELS = {
    "Most frequent tag": lambda: MostFrequentTag(),
    "HMM bigram, UNK": lambda: NgramHMM(order=2, unknown="unk"),
    "HMM bigram, suffix": lambda: NgramHMM(order=2, unknown="suffix"),
    "HMM trigram, UNK": lambda: NgramHMM(order=3, unknown="unk"),
    "HMM trigram, suffix": lambda: NgramHMM(order=3, unknown="suffix"),
    "CRF": lambda: CRFTagger(),
    "Hybrid (CRF + HMM trigram)": lambda: HybridTagger(),
}


def run_models(data):
    scores = collections.defaultdict(lambda: collections.defaultdict(list))
    pooled_gold, pooled = [], collections.defaultdict(list)
    weights = []
    for k, train, test in kfold(data):
        tw = [words(s) for s in test]
        pooled_gold += test
        for name, make in MODELS.items():
            model = make()
            model = model.fit(train, seed=k) if isinstance(model, HybridTagger) else model.fit(train)
            if isinstance(model, HybridTagger):
                weights.append(model.weight)
            pred = [list(p) for p in model.predict(tw)]
            pooled[name].extend(pred)
            s = scores[name]
            s["accuracy"].append(accuracy(test, pred))
            s["accuracy_no_punct"].append(accuracy(test, pred, skip_punct=True))
            o = oov_split(train, test, pred)
            s["in_vocabulary"].append(o["iv"])
            s["out_of_vocabulary"].append(o["oov"])
            s["oov_rate"].append(o["oov_rate"])
            log(f"fold {k} {name:28s} {s['accuracy'][-1]:.4f}")
    out = {"models": {m: {k: mean_sd(v) for k, v in s.items()} for m, s in scores.items()},
           "hybrid_weights": weights}
    crf, hmm3, hyb = pooled["CRF"], pooled["HMM trigram, suffix"], pooled["Hybrid (CRF + HMM trigram)"]
    out["tests"] = {
        "CRF vs HMM trigram": {"mcnemar": mcnemar(pooled_gold, hmm3, crf),
                               "bootstrap": paired_bootstrap(pooled_gold, hmm3, crf)},
        "Hybrid vs CRF": {"mcnemar": mcnemar(pooled_gold, crf, hyb),
                          "bootstrap": paired_bootstrap(pooled_gold, crf, hyb)},
    }
    oracle = sum(gt in (a, b) for g, pa, pb in zip(pooled_gold, crf, hmm3) for (_, gt), a, b in zip(g, pa, pb))
    out["oracle_crf_or_hmm"] = oracle / sum(len(s) for s in pooled_gold)
    save("models", out)
    save("errors", error_analysis(pooled_gold, {"CRF": crf, "Hybrid": hyb}))
    return out


def error_analysis(gold, preds, n_examples=5):
    out = {}
    for name, pred in preds.items():
        conf = confusion(gold, pred)
        examples = collections.defaultdict(list)
        for g, p in zip(gold, pred):
            ws = words(g)
            for i, ((w, gt), pt) in enumerate(zip(g, p)):
                key = (gt, pt)
                if gt != pt and len(examples[key]) < n_examples:
                    ctx = " ".join(ws[max(0, i - 3):i] + [f"[{w}]"] + ws[i + 1:i + 4])
                    examples[key].append(ctx)
        out[name] = {
            "per_tag": per_tag_f1(gold, pred),
            "top_confusions": [{"gold": a, "pred": b, "count": c, "examples": examples[a, b]}
                               for (a, b), c in conf.most_common(12)],
        }
    return out


# -------------------------------------------------------------- ablation
def run_ablation(data):
    configs = {"all features": GROUPS}
    configs.update({f"- {g}": tuple(x for x in GROUPS if x != g) for g in GROUPS})
    res = collections.defaultdict(list)
    for k, train, test in kfold(data):
        tw = [words(s) for s in test]
        for name, groups in configs.items():
            res[name].append(accuracy(test, CRFTagger(groups=groups).fit(train).predict(tw)))
            log(f"fold {k} {name:16s} {res[name][-1]:.4f}")
    out = {n: mean_sd(v) for n, v in res.items()}
    for n in out:
        out[n]["delta"] = out[n]["mean"] - out["all features"]["mean"]
    save("ablation", out)
    return out


# ------------------------------------------------------------ self-training
SELF_TRAINING = {
    "CRF, all sentences": (lambda: CRFTagger(), "all", 0.0),
    "CRF, confident sentences (>=0.9)": (lambda: CRFTagger(), "sentence", 0.9),
    "CRF, placeholder tags (<0.8)": (lambda: CRFTagger(), "placeholder", 0.8),
    "HMM trigram, confident sentences (>=0.9)": (lambda: NgramHMM(), "sentence", 0.9),
}


def run_selftrain(data, rounds=3):
    res = {}
    for frac in FRACTIONS:
        for k, train, test in kfold(data):
            lab, unl = split_labelled(train, frac, seed=100 + k)
            tw = [words(s) for s in test]

            def evaluate(model, _test):
                return accuracy(test, model.predict(tw))

            for name, (make, rule, th) in SELF_TRAINING.items():
                acc, stats = ss.self_train(make, lab, unl, test, rule, th, rounds, evaluate)
                r = res.setdefault(f"{frac}|{name}", {"accuracy": [[] for _ in range(rounds + 1)], "stats": []})
                for i, a in enumerate(acc):
                    r["accuracy"][i].append(a)
                r["stats"].append(stats)
                log(f"{frac:.2f} fold {k} {name:42s} " + " -> ".join(f"{a:.4f}" for a in acc))
    out = {}
    for key, r in res.items():
        frac, name = key.split("|")
        rounds_stats = list(zip(*r["stats"]))
        out.setdefault(frac, {})[name] = {
            "accuracy_by_round": [mean_sd(v) for v in r["accuracy"]],
            "pseudo_label_precision": [sum(s["precision"] for s in rs) / len(rs) for rs in rounds_stats],
            "sentences_added": [sum(s["sentences"] for s in rs) / len(rs) for rs in rounds_stats],
            "placeholder_rate": [sum(s["placeholder_rate"] for s in rs) / len(rs) for rs in rounds_stats],
        }
    save("selftrain", out)
    return out


# ----------------------------------------------------------- evidence lexicon
def run_evidence(data, min_counts=(3, 6, 10), thresholds=(0.8, 0.9)):
    res = collections.defaultdict(lambda: collections.defaultdict(list))
    for frac in FRACTIONS:
        for k, train, test in kfold(data):
            lab, unl = split_labelled(train, frac, seed=100 + k)
            tw = [words(s) for s in test]
            crf = CRFTagger().fit(lab)
            m_unl = crf.marginals([words(s) for s in unl])
            m_test = crf.marginals(tw)
            base = accuracy(test, crf.predict(tw))
            vocab = {w.lower() for s in lab for w, _ in s}
            uncertain = [w.lower() for ws, ds in zip(tw, m_test) for w, d in zip(ws, ds) if max(d.values()) < 0.7]
            # how often do words unseen in the labelled data occur in the unlabelled data?
            new_counts = collections.Counter(w.lower() for s in unl for w, _ in s if w.lower() not in vocab)
            res[f"{frac}|_corpus"]["new_types"].append(len(new_counts))
            res[f"{frac}|_corpus"]["new_types_seen_once"].append(sum(c == 1 for c in new_counts.values()))
            for mc in min_counts:
                for th in thresholds:
                    lex = ss.evidence_lexicon(unl, m_unl, mc, th)
                    pred, changed = ss.lexicon_correct(tw, m_test, lex)
                    r = res[f"{frac}|n>={mc}, p>={th}"]
                    r["baseline"].append(base)
                    r["with_lexicon"].append(accuracy(test, pred))
                    r["gain"].append(accuracy(test, pred) - base)
                    r["lexicon_size"].append(len(lex))
                    r["lexicon_new_words"].append(sum(w not in vocab for w in lex))
                    r["lexicon_precision"].append(ss.lexicon_precision(lex, unl))
                    r["uncertain_tokens"].append(len(uncertain))
                    r["uncertain_covered"].append(sum(w in lex for w in uncertain))
                    r["changed_tokens"].append(changed)
            log(f"{frac:.2f} fold {k} done")
    out = {}
    for key, r in res.items():
        frac, setting = key.split("|")
        out.setdefault(frac, {})[setting] = {
            k: (mean_sd(v) if k in ("baseline", "with_lexicon", "gain") else sum(v) / len(v)) for k, v in r.items()}
        if "gain" in r:
            out[frac][setting]["folds_improved"] = sum(g > 0 for g in r["gain"])
    save("evidence", out)
    return out


# ----------------------------------------------------------------- report
def pct(x, sd=None):
    return f"{x * 100:.2f}" + (f" ± {sd * 100:.2f}" if sd is not None else "")


def report():
    lines = ["# Results", "", "5-fold cross-validation over 1,510 sentences (20,438 tokens, 13 tags). "
             "Values are mean ± standard deviation over folds, in %.", ""]
    m = load("models")
    if m:
        lines += ["## Supervised models", "",
                  "| Model | Accuracy | Without punctuation | In-vocabulary | Out-of-vocabulary |",
                  "|---|---|---|---|---|"]
        for name, s in m["models"].items():
            lines.append(f"| {name} | {pct(s['accuracy']['mean'], s['accuracy']['sd'])} | "
                         f"{pct(s['accuracy_no_punct']['mean'])} | {pct(s['in_vocabulary']['mean'])} | "
                         f"{pct(s['out_of_vocabulary']['mean'])} |")
        oov = next(iter(m["models"].values()))["oov_rate"]["mean"]
        lines += ["", f"Out-of-vocabulary rate: {pct(oov)}. Hybrid weight chosen on held-out data: "
                  f"{m['hybrid_weights']}. Oracle (CRF or HMM correct): {pct(m['oracle_crf_or_hmm'])}.", "",
                  "| Comparison | Accuracy gain | 95% CI (bootstrap) | McNemar p |", "|---|---|---|---|"]
        for name, t in m["tests"].items():
            b = t["bootstrap"]
            lines.append(f"| {name} | {b['delta'] * 100:+.2f} | [{b['ci95'][0] * 100:+.2f}, {b['ci95'][1] * 100:+.2f}] "
                         f"| {t['mcnemar']['p_value']:.1e} |")
        lines.append("")
    a = load("ablation")
    if a:
        lines += ["## CRF feature ablation", "", "| Features | Accuracy | Δ |", "|---|---|---|"]
        for name, s in a.items():
            lines.append(f"| {name} | {pct(s['mean'], s['sd'])} | {s['delta'] * 100:+.2f} |")
        lines.append("")
    st = load("selftrain")
    if st:
        lines += ["## Self-training (labelled fraction of each training fold)", "",
                  "| Labelled | Method | Round 0 | Round 1 | Round 2 | Round 3 | Pseudo-label precision |",
                  "|---|---|---|---|---|---|---|"]
        for frac, methods in st.items():
            for name, r in methods.items():
                accs = " | ".join(pct(x["mean"]) for x in r["accuracy_by_round"])
                prec = ", ".join(f"{p * 100:.1f}" for p in r["pseudo_label_precision"])
                lines.append(f"| {float(frac) * 100:.0f}% | {name} | {accs} | {prec} |")
        lines.append("")
    ev = load("evidence")
    if ev:
        lines += ["## Evidence-accumulation lexicon (uncertain tokens corrected)", "",
                  "| Labelled | Setting | Gain | Folds improved | Lexicon | New words | Lexicon precision | "
                  "Uncertain tokens covered |", "|---|---|---|---|---|---|---|---|"]
        for frac, settings in ev.items():
            c = settings.get("_corpus")
            for name, r in settings.items():
                if name == "_corpus":
                    continue
                lines.append(f"| {float(frac) * 100:.0f}% | {name} | {r['gain']['mean'] * 100:+.2f} | "
                             f"{r['folds_improved']}/5 | {r['lexicon_size']:.0f} | {r['lexicon_new_words']:.0f} | "
                             f"{pct(r['lexicon_precision'])} | {r['uncertain_covered']:.0f} / {r['uncertain_tokens']:.0f} |")
            if c:
                lines.append(f"| {float(frac) * 100:.0f}% | new word types in unlabelled data | "
                             f"{c['new_types']:.0f}, of which seen once: {c['new_types_seen_once']:.0f} | | | | | |")
        lines.append("")
    e = load("errors")
    if e:
        lines += ["## Most frequent errors (hybrid model)", "", "| Gold | Predicted | Count | Example |",
                  "|---|---|---|---|"]
        for c in e["Hybrid"]["top_confusions"][:8]:
            lines.append(f"| {c['gold']} | {c['pred']} | {c['count']} | {c['examples'][0] if c['examples'] else ''} |")
        lines.append("")
    with open(os.path.join(RESULTS, "RESULTS.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["models", "ablation", "selftrain", "evidence", "report", "all"])
    what = ap.parse_args().what
    data = load_corpus()
    log(f"{len(data)} sentences, {sum(len(s) for s in data)} tokens")
    if what in ("models", "all"):
        run_models(data)
    if what in ("ablation", "all"):
        run_ablation(data)
    if what in ("selftrain", "all"):
        run_selftrain(data)
    if what in ("evidence", "all"):
        run_evidence(data)
    report()
