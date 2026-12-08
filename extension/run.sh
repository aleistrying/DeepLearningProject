#!/usr/bin/env bash
# Reproduce the extension runs (CPU, ~5-15 min each). Needs: pip install torch tensorboard
set -e
cd "$(dirname "$0")"
run(){ python3 makemore_karpathy.py -i "data/$1" -o "runs/$2" --type "$3" --max-steps "$4" -n 0; }
run names_es.txt     es_bigram      bigram      4000
run names_es.txt     es_mlp         mlp         4000
run names_es.txt     es_transformer transformer 4000
run names_es_big.txt big_mlp        mlp         8000
run names_es_big.txt big_transformer transformer 8000
run surnames_es.txt  sur_transformer transformer 8000
run names_huge_noaccent.txt huge_noaccent transformer 10000
run names_huge_accent.txt   huge_accent   transformer 10000
# sample new names from a trained model:
python3 makemore_karpathy.py -i data/names_es_big.txt -o runs/big_transformer --type transformer --sample-only --top-k 5
