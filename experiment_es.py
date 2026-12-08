"""
Experiment: the same model as makemore.py, trained on Spanish names.
It imports the functions from makemore.py and saves to its own file,
so the original model (makemore_model.pt) is not touched.

Usage:
  python prepare_names_es.py   # only once, creates the two name files
  python experiment_es.py
"""

import torch
from makemore import build_vocab, build_dataset, split_words, build_model, train, evaluate, sample, save_model

# which data to train on:
#   'names_es.txt'     -> 'makemore_es_model.pt'      (all names, 20+ people)
#   'names_es_100.txt' -> 'makemore_es_100_model.pt'  (only names with 100+ people)
data = 'names_es_100.txt'
out = 'makemore_es_100_model.pt'

# hyperparameters (same as makemore.py)
block_size = 3
n_embd = 10
n_hidden = 200
max_steps = 200000
batch_size = 32
g = torch.Generator().manual_seed(2147483647)

# read in all the words (utf-8 because of the ñ)
words = open(data, 'r', encoding='utf-8').read().splitlines()
stoi, itos = build_vocab(words)
vocab_size = len(itos)
print(len(words), 'words,', vocab_size, 'characters')

# build the dataset
train_words, dev_words, test_words = split_words(words)
Xtr, Ytr = build_dataset(train_words, stoi, block_size)    # 80%
Xdev, Ydev = build_dataset(dev_words, stoi, block_size)    # 10%
Xte, Yte = build_dataset(test_words, stoi, block_size)     # 10%
print(Xtr.shape, Xdev.shape, Xte.shape)

# build the model
config = dict(vocab_size=vocab_size, block_size=block_size, n_embd=n_embd, n_hidden=n_hidden, n_layers=1, batchnorm=True)
C, layers, parameters = build_model(**config, generator=g)
print(sum(p.nelement() for p in parameters), 'parameters')
print('loss at init', evaluate(C, layers, Xdev, Ydev), 'expected', torch.tensor(vocab_size).log().item())

# train
train(C, layers, parameters, Xtr, Ytr, max_steps=max_steps, batch_size=batch_size, lr_decay_step=150000, generator=g)

# evaluate
print('train', evaluate(C, layers, Xtr, Ytr))
print('val', evaluate(C, layers, Xdev, Ydev))
print('test', evaluate(C, layers, Xte, Yte))

save_model(out, C, layers, config, stoi)

# sample from the model, * marks names that are not in the dataset
known = set(words)
for name in sample(C, layers, itos, block_size, 30, generator=g):
  print(name, '' if name in known else '*')
