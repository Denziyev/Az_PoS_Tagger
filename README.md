# Az_PoS_Tagger

Part-of-speech tagging for **Azerbaijani**, an agglutinative, low-resource Turkic language.
The repository contains a POS-annotated corpus, HMM, CRF and hybrid taggers, experiments with learning
from unlabelled text, and the scripts that produce every number in the accompanying paper.

**Paper:** [Unknown Words Decide: Classical and Hybrid Part-of-Speech Tagging for Low-Resource Azerbaijani](paper/Danziyev_2026_Azerbaijani_POS_Tagging.pdf) (PDF)

## Main results

5-fold cross-validation over 1,510 sentences (20,438 tokens, 13 tags); mean ± sd, %.

| Model | Accuracy | Out-of-vocabulary tokens |
|---|---|---|
| Most frequent tag | 84.19 ± 0.93 | 55.45 |
| HMM trigram, one class for unknown words | 87.63 ± 0.63 | 69.28 |
| HMM trigram, suffix model for unknown words | 89.07 ± 0.31 | 75.15 |
| CRF | 90.92 ± 0.64 | 83.99 |
| **Hybrid (CRF + HMM trigram)** | **91.63 ± 0.53** | **84.54** |

* About a quarter (24.2%) of test tokens never occur in training. How a model handles them decides most
  of the differences above.
* The hybrid is better than the CRF by +0.71 points (95% bootstrap CI [+0.50, +0.93], McNemar p < 1e-9).
* Self-training on unlabelled sentences gives no reliable improvement; see `results/RESULTS.md` for the
  feature ablation, the self-training and evidence-accumulation experiments, and an error analysis.

## Usage

```bash
pip install -r requirements.txt
python tag.py "Mən sabah Bakıya gedəcəyəm."
python tag.py --model crf --probs "Kitabı stolun üstünə qoydu."
```

Reproduce the experiments (about 30 minutes on a laptop CPU):

```bash
python run.py all
```

This writes JSON files and a summary table to `results/`. Single parts can be run with
`python run.py models|ablation|selftrain|evidence`.

## Repository layout

| Path | Content |
|---|---|
| `azpos/data.py` | corpus loading, tokenisation, cross-validation splits |
| `azpos/models/hmm.py` | bigram/trigram HMM with deleted interpolation and a suffix model for unknown words |
| `azpos/models/crf.py` | CRF with Azerbaijani-specific features (suffix classes, character n-grams, lemma, context) |
| `azpos/models/hybrid.py` | combination of CRF and HMM posteriors, weight tuned on held-out data |
| `azpos/semi_supervised.py` | self-training and the evidence-accumulation lexicon |
| `azpos/metrics.py` | accuracy, OOV analysis, McNemar test, paired bootstrap, confusion counts |
| `run.py` | all experiments |
| `tag.py` | command-line tagger |
| `data/` | corpus, format and tagset description, data license |
| `paper/` | the paper (PDF) |

## Earlier version

The first version of this repository, written for my BSc thesis at the High Performance Computing Center of
Azerbaijan State Oil and Industry University (2025), is available in the git history. This version
re-implements the models and the evaluation from scratch.

## Author

Ilkin Danziyev, University of Turin — [github.com/Denziyev](https://github.com/Denziyev)
