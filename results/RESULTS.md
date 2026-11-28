# Results

5-fold cross-validation over 1,510 sentences (20,438 tokens, 13 tags). Values are mean ± standard deviation over folds, in %.

## Supervised models

| Model | Accuracy | Without punctuation | In-vocabulary | Out-of-vocabulary |
|---|---|---|---|---|
| Most frequent tag | 84.19 ± 0.93 | 81.18 | 93.37 | 55.45 |
| HMM bigram, UNK | 87.39 ± 0.66 | 84.99 | 93.48 | 68.36 |
| HMM bigram, suffix | 88.92 ± 0.44 | 86.82 | 93.41 | 74.87 |
| HMM trigram, UNK | 87.63 ± 0.63 | 85.28 | 93.50 | 69.28 |
| HMM trigram, suffix | 89.07 ± 0.31 | 86.99 | 93.52 | 75.15 |
| CRF | 90.92 ± 0.64 | 89.20 | 93.14 | 83.99 |
| Hybrid (CRF + HMM trigram) | 91.63 ± 0.53 | 90.04 | 93.89 | 84.54 |

Out-of-vocabulary rate: 24.24. Hybrid weight chosen on held-out data: [0.6, 0.7, 0.6, 0.6, 0.6]. Oracle (CRF or HMM correct): 93.80.

| Comparison | Accuracy gain | 95% CI (bootstrap) | McNemar p |
|---|---|---|---|
| CRF vs HMM trigram | +1.84 | [+1.45, +2.22] | 2.0e-21 |
| Hybrid vs CRF | +0.71 | [+0.50, +0.93] | 9.7e-11 |

## CRF feature ablation

| Features | Accuracy | Δ |
|---|---|---|
| all features | 90.92 ± 0.64 | +0.00 |
| - identity | 90.81 ± 0.60 | -0.11 |
| - shape | 90.96 ± 0.62 | +0.04 |
| - affix | 90.95 ± 0.69 | +0.03 |
| - suffix_class | 90.90 ± 0.61 | -0.03 |
| - char_ngram | 90.05 ± 0.59 | -0.87 |
| - lemma | 90.91 ± 0.72 | -0.01 |
| - context | 91.14 ± 0.45 | +0.21 |

## Self-training (labelled fraction of each training fold)

| Labelled | Method | Round 0 | Round 1 | Round 2 | Round 3 | Pseudo-label precision |
|---|---|---|---|---|---|---|
| 10% | CRF, all sentences | 80.82 | 81.07 | 81.08 | 81.09 | 81.6, 81.6, 81.6 |
| 10% | CRF, confident sentences (>=0.9) | 80.82 | 80.93 | 80.83 | 80.93 | 92.9, 92.3, 91.8 |
| 10% | CRF, placeholder tags (<0.8) | 80.82 | 67.74 | 67.35 | 67.08 | 91.4, 68.2, 67.7 |
| 10% | HMM trigram, confident sentences (>=0.9) | 77.39 | 77.42 | 77.29 | 77.27 | 88.9, 88.6, 88.6 |
| 25% | CRF, all sentences | 86.33 | 86.32 | 86.32 | 86.32 | 86.6, 86.6, 86.6 |
| 25% | CRF, confident sentences (>=0.9) | 86.33 | 86.27 | 86.22 | 86.22 | 95.7, 95.4, 95.3 |
| 25% | CRF, placeholder tags (<0.8) | 86.33 | 78.27 | 78.14 | 78.06 | 93.3, 77.7, 77.2 |
| 25% | HMM trigram, confident sentences (>=0.9) | 83.19 | 83.14 | 83.11 | 83.10 | 92.3, 92.0, 92.1 |
| 50% | CRF, all sentences | 88.90 | 89.05 | 89.02 | 89.02 | 89.0, 89.0, 89.0 |
| 50% | CRF, confident sentences (>=0.9) | 88.90 | 88.84 | 88.86 | 88.90 | 95.6, 95.3, 95.3 |
| 50% | CRF, placeholder tags (<0.8) | 88.90 | 85.38 | 85.28 | 85.21 | 94.3, 83.5, 83.3 |
| 50% | HMM trigram, confident sentences (>=0.9) | 86.31 | 86.28 | 86.28 | 86.28 | 94.2, 93.9, 93.8 |

## Evidence-accumulation lexicon (uncertain tokens corrected)

| Labelled | Setting | Gain | Folds improved | Lexicon | New words | Lexicon precision | Uncertain tokens covered |
|---|---|---|---|---|---|---|---|
| 10% | n>=3, p>=0.8 | +0.28 | 5/5 | 510 | 303 | 95.18 | 40 / 785 |
| 10% | n>=3, p>=0.9 | +0.18 | 4/5 | 370 | 224 | 97.13 | 9 / 785 |
| 10% | n>=6, p>=0.8 | +0.23 | 5/5 | 184 | 55 | 96.32 | 27 / 785 |
| 10% | n>=6, p>=0.9 | +0.17 | 4/5 | 126 | 37 | 97.85 | 5 / 785 |
| 10% | n>=10, p>=0.8 | +0.20 | 5/5 | 97 | 12 | 96.97 | 20 / 785 |
| 10% | n>=10, p>=0.9 | +0.15 | 4/5 | 68 | 8 | 98.34 | 3 / 785 |
| 10% | new word types in unlabelled data | 4761, of which seen once: 3554 | | | | | |
| 25% | n>=3, p>=0.8 | +0.14 | 4/5 | 505 | 170 | 96.21 | 38 / 526 |
| 25% | n>=3, p>=0.9 | +0.11 | 4/5 | 401 | 136 | 97.62 | 13 / 526 |
| 25% | n>=6, p>=0.8 | +0.13 | 5/5 | 184 | 15 | 97.01 | 26 / 526 |
| 25% | n>=6, p>=0.9 | +0.10 | 3/5 | 149 | 12 | 98.17 | 9 / 526 |
| 25% | n>=10, p>=0.8 | +0.11 | 4/5 | 94 | 2 | 97.36 | 17 / 526 |
| 25% | n>=10, p>=0.9 | +0.09 | 3/5 | 77 | 1 | 98.43 | 5 / 526 |
| 25% | new word types in unlabelled data | 3676, of which seen once: 2957 | | | | | |
| 50% | n>=3, p>=0.8 | +0.11 | 4/5 | 349 | 42 | 97.22 | 31 / 421 |
| 50% | n>=3, p>=0.9 | +0.05 | 3/5 | 297 | 34 | 98.30 | 12 / 421 |
| 50% | n>=6, p>=0.8 | +0.07 | 4/5 | 121 | 1 | 97.82 | 20 / 421 |
| 50% | n>=6, p>=0.9 | +0.04 | 3/5 | 106 | 1 | 98.64 | 8 / 421 |
| 50% | n>=10, p>=0.8 | +0.06 | 4/5 | 62 | 0 | 97.97 | 15 / 421 |
| 50% | n>=10, p>=0.9 | +0.04 | 3/5 | 56 | 0 | 98.71 | 7 / 421 |
| 50% | new word types in unlabelled data | 2198, of which seen once: 1930 | | | | | |

## Most frequent errors (hybrid model)

| Gold | Predicted | Count | Example |
|---|---|---|---|
| Sifət | Isim | 254 | Həramibaşı da [yuxarı] başda bir taxt |
| Fel | Isim | 162 | - aləmindi , [buyurun] yerinə yetirim . |
| Isim | Fel | 155 | geydim , qalxanımı [qoluma] keçirdim , çıxdım |
| Zərf | Isim | 137 | elədin ? Qız [yalvara] - yalvara dedi |
| Isim | Sifət | 109 | öpüb dedi : [Sevgilim] , düzün de |
| Ədat | Bağlayıcı | 97 | darıxma , ürəyini [də] sıxma , Allah |
| Isim | Zərf | 65 | Çəkilib pəncərənin [qabağında] bir küncdə durdular |
| Zərf | Sifət | 60 | yatmışdım , gecəyarısına [yaxın] birdən darvaza bərk |
