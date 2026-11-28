"""Tag Azerbaijani text with a model trained on the full corpus.

    python tag.py "Mən sabah Bakıya gedəcəyəm."
    python tag.py --model hmm "Kitabı stolun üstünə qoydu."
    echo "Hava çox soyuqdur." | python tag.py
"""
import argparse
import sys

from azpos.data import load_corpus, tokenize
from azpos.models import CRFTagger, HybridTagger, NgramHMM


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("text", nargs="?", help="text to tag (default: read from stdin)")
    ap.add_argument("--model", choices=["hybrid", "crf", "hmm"], default="hybrid")
    ap.add_argument("--probs", action="store_true", help="also print the model's confidence")
    args = ap.parse_args()

    text = args.text if args.text is not None else sys.stdin.read()
    tokens = tokenize(text)
    if not tokens:
        return
    model = {"hybrid": HybridTagger, "crf": CRFTagger, "hmm": NgramHMM}[args.model]().fit(load_corpus())
    tags = model.predict([tokens])[0]
    if args.probs and args.model != "hybrid":
        dists = model.marginals([tokens])[0]
        for w, t, d in zip(tokens, tags, dists):
            print(f"{w}\t{t}\t{d[t]:.2f}")
    else:
        for w, t in zip(tokens, tags):
            print(f"{w}\t{t}")


if __name__ == "__main__":
    main()
