"""
makemore: character level language model that makes more names.
Final model of Karpathy's makemore lectures 1 to 3:
  3 chars of context -> embeddings C -> Linear -> BatchNorm -> Tanh -> Linear -> softmax

Usage:
  python makemore.py    # train 200k steps (a few minutes on CPU), save the model, sample 20 names

David Aponte Monroy c0967956
Alejandro Parparcén c0
"""

import random
import torch
import torch.nn.functional as F

# --------------- 1. LOAD DATA ---------------------------------------

def load_words(path='names.txt'):
  return open(path, 'r').read().splitlines()

# ------------- 2. BUILD THE VOCABULARY -------------------------------

def build_vocab(words):
  # build the vocabulary of characters and mappings to/from integers
  chars = sorted(list(set(''.join(words))))
  stoi = {s:i+1 for i,s in enumerate(chars)}
  stoi['.'] = 0
  itos = {i:s for s,i in stoi.items()}
  return stoi, itos

# ----------- 3. DATASET FOR THE MLP (3 Chars)---------------------------
# The bigram only sees one char. With 3 chars of context a table 
# would need 27^3 = 19,683 rows, so we switch to a neural net.

def build_dataset(words, stoi, block_size=3):
  X, Y = [], []
  for w in words:
    context = [0] * block_size
    for ch in w + '.':
      ix = stoi[ch]
      X.append(context)
      Y.append(ix)
      context = context[1:] + [ix] # crop and append
  X = torch.tensor(X)
  Y = torch.tensor(Y)
  return X, Y

def split_words(words, seed=42):
  # 80% train, 10% dev, 10% test (shuffles a copy, the original list is not touched)
  words = words[:]
  random.seed(seed)
  random.shuffle(words)
  n1 = int(0.8*len(words))
  n2 = int(0.9*len(words))
  return words[:n1], words[n1:n2], words[n2:]

# --------------------- 4. LAYERS ------------------------------- 

# Linear: x @ W + b. A unit gaussian input gives a unit gaussian output.
class Linear:

  def __init__(self, fan_in, fan_out, bias=True, generator=None):
    self.weight = torch.randn((fan_in, fan_out), generator=generator) / fan_in**0.5 # kaiming init
    self.bias = torch.zeros(fan_out) if bias else None

  def __call__(self, x):
    self.out = x @ self.weight
    if self.bias is not None:
      self.out += self.bias
    return self.out

  def parameters(self):
    return [self.weight] + ([] if self.bias is None else [self.bias])

# BatchNorm1d: normalize every neuron over the batch to mean 0 and std 1 
# then scale with `gamma` and shift with `beta` (both trained).
class BatchNorm1d:

  def __init__(self, dim, eps=1e-5, momentum=0.1):
    self.eps = eps
    self.momentum = momentum
    self.training = True
    # parameters (trained with backprop)
    self.gamma = torch.ones(dim)
    self.beta = torch.zeros(dim)
    # buffers (trained with a running 'momentum update')
    self.running_mean = torch.zeros(dim)
    self.running_var = torch.ones(dim)

  def __call__(self, x):
    # calculate the forward pass
    if self.training:
      xmean = x.mean(0, keepdim=True) # batch mean
      xvar = x.var(0, keepdim=True) # batch variance
    else:
      xmean = self.running_mean
      xvar = self.running_var
    xhat = (x - xmean) / torch.sqrt(xvar + self.eps) # normalize to unit variance
    self.out = self.gamma * xhat + self.beta
    # update the buffers
    if self.training:
      with torch.no_grad():
        self.running_mean = (1 - self.momentum) * self.running_mean + self.momentum * xmean
        self.running_var = (1 - self.momentum) * self.running_var + self.momentum * xvar
    return self.out

  def parameters(self):
    return [self.gamma, self.beta]

# Tanh Funtion
class Tanh:

  def __call__(self, x):
    self.out = torch.tanh(x)
    return self.out

  def parameters(self):
    return []

# --------------- 5. MODEL ---------------------------------------
# `build_model` stacks the layers: 
# `C` (embeddings) -> [Linear -> BatchNorm -> Tanh] x `n_layers` -> Linear.

def build_model(vocab_size=27, block_size=3, n_embd=10, n_hidden=200, n_layers=1, batchnorm=True, generator=None):
  C = torch.randn((vocab_size, n_embd), generator=generator)
  layers = []
  fan_in = n_embd * block_size
  for i in range(n_layers):
    layers += [Linear(fan_in, n_hidden, bias=not batchnorm, generator=generator)] # no bias before batchnorm
    if batchnorm:
      layers += [BatchNorm1d(n_hidden)]
    layers += [Tanh()]
    fan_in = n_hidden
  layers += [Linear(fan_in, vocab_size, generator=generator)]

  with torch.no_grad():
    # last layer: make less confident
    layers[-1].weight *= 0.1
    # all other layers: apply gain
    for layer in layers[:-1]:
      if isinstance(layer, Linear):
        layer.weight *= 5/3

  parameters = [C] + [p for layer in layers for p in layer.parameters()]
  for p in parameters:
    p.requires_grad = True
  return C, layers, parameters

def forward(C, layers, X):
  emb = C[X] # embed the characters into vectors
  x = emb.view(emb.shape[0], -1) # concatenate the vectors
  for layer in layers:
    x = layer(x)
  return x

# --------------- 6. TRAINING AND EVALUATION -------------------------
# `train`: minibatches of 32, `F.cross_entropy` (faster and numerically stable),
#  lr 0.1 and step decay to 0.01.

def set_training(layers, mode):
  # batchnorm uses the batch stats when training and the running stats when not
  for layer in layers:
    layer.training = mode

def train(C, layers, parameters, Xtr, Ytr, max_steps=200000, batch_size=32, lr_decay_step=150000, generator=None, verbose=True):
  set_training(layers, True)
  lossi = []
  for i in range(max_steps):

    # minibatch construct
    ix = torch.randint(0, Xtr.shape[0], (batch_size,), generator=generator)
    Xb, Yb = Xtr[ix], Ytr[ix] # batch X,Y

    # forward pass
    logits = forward(C, layers, Xb)
    loss = F.cross_entropy(logits, Yb) # loss function

    # backward pass
    for p in parameters:
      p.grad = None
    loss.backward()

    # update
    lr = 0.1 if i < lr_decay_step else 0.01 # step learning rate decay
    for p in parameters:
      p.data += -lr * p.grad

    # track stats
    if verbose and i % 10000 == 0: # print every once in a while
      print(f'{i:7d}/{max_steps:7d}: {loss.item():.4f}')
    lossi.append(loss.log10().item())

  set_training(layers, False)
  return lossi

@torch.no_grad() # this decorator disables gradient tracking
# This is a decorator that tells PyTorch not to track operations for gradient
#  computation during evaluation, which saves memory and reduces computational overhead.
def evaluate(C, layers, X, Y):
  set_training(layers, False)
  logits = forward(C, layers, X)
  loss = F.cross_entropy(logits, Y)
  return loss.item()

@torch.no_grad()
def sample(C, layers, itos, block_size=3, num_samples=20, generator=None):
  set_training(layers, False)
  out = []
  for _ in range(num_samples):
    word = []
    context = [0] * block_size # initialize with all 
    while True:
      logits = forward(C, layers, torch.tensor([context]))
      probs = F.softmax(logits, dim=1)
      ix = torch.multinomial(probs, num_samples=1, generator=generator).item()
      context = context[1:] + [ix]
      if ix == 0:
        break
      word.append(itos[ix])
    out.append(''.join(word))
  return out

# ---------- SAVE AND LOAD -----------------------------------


def save_model(path, C, layers, config, stoi):
  state = []
  for layer in layers:
    if isinstance(layer, Linear):
      state.append({'weight': layer.weight.data, 'bias': None if layer.bias is None else layer.bias.data})
    elif isinstance(layer, BatchNorm1d):
      state.append({'gamma': layer.gamma.data, 'beta': layer.beta.data,
                    'running_mean': layer.running_mean, 'running_var': layer.running_var})
    else:
      state.append({})
  torch.save({'C': C.data, 'layers': state, 'config': config, 'stoi': stoi}, path)

def load_model(path):
  ckpt = torch.load(path)
  config = ckpt['config']
  C, layers, parameters = build_model(**config)
  with torch.no_grad():
    C.copy_(ckpt['C'])
    for layer, s in zip(layers, ckpt['layers']):
      if isinstance(layer, Linear):
        layer.weight.copy_(s['weight'])
        if layer.bias is not None:
          layer.bias.copy_(s['bias'])
      elif isinstance(layer, BatchNorm1d):
        layer.gamma.copy_(s['gamma'])
        layer.beta.copy_(s['beta'])
        layer.running_mean = s['running_mean']
        layer.running_var = s['running_var']
  set_training(layers, False)
  stoi = ckpt['stoi']
  itos = {i:s for s,i in stoi.items()}
  return C, layers, parameters, config, stoi, itos

# -----------------------------------------------------------------------------

def main():
  # hyperparameters
  block_size = 3 # context length: how many characters do we take to predict the next one?
  n_embd = 10 # the dimensionality of the character embedding vectors
  n_hidden = 200 # the number of neurons in the hidden layer of the MLP
  max_steps = 200000
  batch_size = 32
  g = torch.Generator().manual_seed(2147483647) # for reproducibility

  # read in all the words
  words = load_words('names.txt')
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
  print(sum(p.nelement() for p in parameters)) # number of parameters in total

  # train
  lossi = train(C, layers, parameters, Xtr, Ytr, max_steps=max_steps, batch_size=batch_size, lr_decay_step=150000, generator=g)

  # evaluate
  print('train', evaluate(C, layers, Xtr, Ytr))
  print('val', evaluate(C, layers, Xdev, Ydev))
  print('test', evaluate(C, layers, Xte, Yte)) # only for the final report

  # save the model
  save_model('makemore_model.pt', C, layers, config, stoi)

  # sample from the model
  for name in sample(C, layers, itos, block_size, 20, generator=g):
    print(name)

if __name__ == '__main__':
  main()
