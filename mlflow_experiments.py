"""
Trains the makemore models and tracks every run with MLflow.
The functions come from makemore.py. Models are saved in models/, so
makemore_model.pt (the original) is not touched.

Usage (from this folder):
  pip install mlflow
  python prepare_names_es.py      # only once, creates the Spanish name files
  python mlflow_experiments.py
  mlflow ui --backend-store-uri sqlite:///mlflow.db    # then open http://127.0.0.1:5000
"""

import os
import torch
import mlflow
from makemore import build_vocab, build_dataset, split_words, build_model, train, evaluate, sample, save_model

# the runs: add a line here to try another configuration
runs = [
  dict(name='english',     data='names.txt'),
  dict(name='spanish_all', data='names_es.txt'),
  dict(name='spanish_100', data='names_es_100.txt'),
]

# default hyperparameters (same as makemore.py), a run can override any of them
defaults = dict(block_size=3, n_embd=10, n_hidden=200, max_steps=200000, batch_size=32, lr_decay_step=150000, seed=2147483647)

mlflow.set_tracking_uri('sqlite:///mlflow.db')
mlflow.set_experiment('makemore')
os.makedirs('models', exist_ok=True)

for run in runs:
  hp = {**defaults, **run}
  with mlflow.start_run(run_name=hp['name']):
    g = torch.Generator().manual_seed(hp['seed'])

    # data
    words = open(hp['data'], 'r', encoding='utf-8').read().splitlines()
    stoi, itos = build_vocab(words)
    train_words, dev_words, test_words = split_words(words)
    Xtr, Ytr = build_dataset(train_words, stoi, hp['block_size'])
    Xdev, Ydev = build_dataset(dev_words, stoi, hp['block_size'])
    Xte, Yte = build_dataset(test_words, stoi, hp['block_size'])

    # model
    config = dict(vocab_size=len(itos), block_size=hp['block_size'], n_embd=hp['n_embd'], n_hidden=hp['n_hidden'], n_layers=1, batchnorm=True)
    C, layers, parameters = build_model(**config, generator=g)

    mlflow.set_tag('data', hp['data']) # val/test losses are only comparable between runs with the same data
    mlflow.log_params({**hp, 'n_words': len(words), 'vocab_size': len(itos), 'n_parameters': sum(p.nelement() for p in parameters)})
    mlflow.log_metric('init_loss', evaluate(C, layers, Xdev, Ydev))

    # train
    print('---', hp['name'])
    lossi = train(C, layers, parameters, Xtr, Ytr, max_steps=hp['max_steps'], batch_size=hp['batch_size'], lr_decay_step=hp['lr_decay_step'], generator=g)

    # loss curve: average of every 1000 steps (lossi is in log10)
    curve = 10 ** torch.tensor(lossi)
    for i in range(0, len(curve), 1000):
      mlflow.log_metric('batch_loss', curve[i:i+1000].mean().item(), step=i)

    # evaluate
    losses = dict(train_loss=evaluate(C, layers, Xtr, Ytr), val_loss=evaluate(C, layers, Xdev, Ydev), test_loss=evaluate(C, layers, Xte, Yte))
    mlflow.log_metrics({**losses, 'train_val_gap': losses['val_loss'] - losses['train_loss']})
    print(losses)

    # save the model and some samples with the run
    path = f"models/{hp['name']}.pt"
    save_model(path, C, layers, config, stoi)
    mlflow.log_artifact(path)
    mlflow.log_text('\n'.join(sample(C, layers, itos, hp['block_size'], 30, generator=g)), 'samples.txt')
