# Extension: a transformer on more Spanish data (Alejandro)

Bonus part of the makemore project. The model code is **Andrej Karpathy's reference `makemore.py`** (MIT licence,
copied unmodified as `makemore_karpathy.py`, licence in `LICENSE_makemore`). Our work here is the datasets, the
runs, the tracking and the analysis.

## Data (`data/`)
| File | Words | Source |
|---|---|---|
| names_es.txt | 6,268 | Spain INE first names (github.com/marcboquet/spanish-names), held by 100+ people |
| names_es_big.txt | 17,541 | INE names (20+ people, compound names split) + Argentina's historical first-names registry 1922–2015 (datos.gob.ar, 300+ registrations), accents and ñ kept |
| surnames_es.txt | 24,136 | Spain INE surnames (same repo) |
| names_huge_noaccent.txt / names_huge_accent.txt | 26,993 | INE (20+) + Argentina (20+ registrations); accents stripped, or restored where Argentina's registry spells them (50+ registrations) |

## Results (`results/results.json`; loss = cross-entropy, lower is better)
| Run | Data | Steps | Train | Test (best) |
|---|---|---|---|---|
| Bigram | 6,268 names | 4,000 | 2.587 | 2.596 |
| MLP | 6,268 names | 4,000 | 2.033 | 2.158 |
| Transformer (4 layers, 4 heads, 64 dims, 0.20M params) | 6,268 names | 4,000 | 1.680 | 2.163 (2.125) |
| MLP | 17,541 names | 8,000 | 2.118 | 2.164 |
| Transformer | 17,541 names | 8,000 | 1.817 | 2.092 (2.087) |
| Transformer | 24,136 surnames | 8,000 | 1.992 | 2.110 (2.103) |
| Transformer | 26,993 names, accents stripped | 10,000 | 1.887 | 2.031 |
| Transformer | 26,993 names, accents restored | 10,000 | 1.906 | 2.066 |

- On 6,268 names the transformer **overfits** (train 1.68 vs test 2.16, gap 0.48).
- With 3× the names the gap falls to 0.28 and the transformer beats the MLP (2.087 vs 2.164).
- Sample new names (top-k 5): arsemilia, anisela, salamar, elison, raidal, samua. Surnames: santabrian, caravila, arechan, mendren, moroza, casarru.

## Fair comparison (`compare_fair.py`, `results/fair_comparison.jsonl`)
Both models train on the same file and are scored on the same 80/10/10 split (David's `split_words`, seed 42). The MLP is
David's `makemore.py` unchanged (3-character context, 12,308 params); the transformer is Karpathy's (about 205k params,
best-dev checkpoint, test scored once). Loss = cross-entropy per character.

| Data | Words | MLP train / dev / test | Transformer train / dev / test |
|---|---|---|---|
| david_names_es_100plus.txt | 6,372 | 1.8836 / 2.1822 / 2.2078 | 1.869 / 2.1466 / 2.1561 |
| names_huge_noaccent.txt | 26,993 | 2.1233 / 2.1632 / 2.19 | 1.8667 / 2.0527 / 2.076 |
| david_names_es_20plus.txt | 16,623 | 2.0945 / 2.2056 / 2.2028 | 1.9066 / 2.1288 / 2.1308 |
| names_es_big.txt | 17,541 | 2.106 / 2.2188 / 2.2059 | 1.8792 / 2.1417 / 2.134 |

The MLP in Karpathy's script concatenates all 16 character slots; the MLP in our own `makemore.py` uses 3.

## Reproduce
`./run.sh` (needs `torch` and `tensorboard`). Run it from `extension/`. The fair comparison runs from the repo root:
`python3 extension/compare_fair.py extension/data/names_es.txt`.

## MLflow runs
The runs are exported to a separate store, `mlflow/mlflow_extension.db`, so David's `mlflow.db` stays untouched. From the repo root:
`mlflow ui --backend-store-uri sqlite:///extension/mlflow/mlflow_extension.db`.
Experiment `makemore-spanish-names` holds the six runs made with Karpathy's script (with model weights as artifacts) and
`fair-comparison` holds the eight fair-comparison runs, and `english-reproduction` the six English runs.

What every run records:
- **Parameters:** model type, data file and size, steps, batch size, learning rate, architecture (layers, heads, embedding size; for the MLP: context 3, embedding 10, hidden 200, BatchNorm), and how the split or checkpoint was chosen.
- **Metrics:** train and test loss (plus dev loss for the fair comparison), and the loss curve every 500 steps.
- **Artifacts:** the trained model's weights and biases (`.pt` state dict) for all 20 runs.
