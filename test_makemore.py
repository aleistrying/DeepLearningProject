"""
Tests for makemore.py

Usage (from this folder, with the venv that has torch):
  python test_makemore.py            # all tests
  python -m unittest test_makemore -v

The tests in TestTrainedModel need the saved model: run `python makemore.py` first.
If makemore_model.pt does not exist they are skipped.

David Aponte Monroy c0967956
"""

import os
import unittest
import warnings
import torch
import torch.nn.functional as F

from makemore import (load_words, build_vocab, build_dataset, split_words,
                      Linear, BatchNorm1d, Tanh, build_model, forward, set_training,
                      train, evaluate, sample, save_model, load_model)

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, 'names.txt')
MODEL = os.path.join(HERE, 'makemore_model.pt')

words = load_words(DATA)
stoi, itos = build_vocab(words)
CONFIG = dict(vocab_size=27, block_size=3, n_embd=10, n_hidden=200, n_layers=1, batchnorm=True)


class TestData(unittest.TestCase):

  def test_words(self):
    self.assertEqual(len(words), 32033)
    self.assertEqual(min(len(w) for w in words), 2)
    self.assertEqual(max(len(w) for w in words), 15)

  def test_vocab(self):
    self.assertEqual(len(itos), 27)
    self.assertEqual(stoi['.'], 0)                      # special token is always 0
    self.assertEqual((stoi['a'], stoi['z']), (1, 26))
    self.assertTrue(all(itos[stoi[ch]] == ch for ch in stoi))   # stoi and itos are inverse

  def test_dataset_emma(self):
    X, Y = build_dataset(['emma'], stoi)
    self.assertEqual(X.shape, (5, 3))                    # 'emma' -> 5 examples
    self.assertEqual(X[0].tolist(), [0, 0, 0])           # ... -> e
    self.assertEqual(itos[Y[0].item()], 'e')
    self.assertEqual(''.join(itos[i] for i in X[-1].tolist()), 'mma')  # mma -> .
    self.assertEqual(Y[-1].item(), 0)

  def test_split(self):
    tr, dev, te = split_words(words)
    self.assertEqual((len(tr), len(dev), len(te)), (25626, 3203, 3204))   # 80 / 10 / 10
    self.assertEqual(sorted(tr + dev + te), sorted(words))  # nothing lost
    self.assertEqual(words[0], 'emma')                     # the original list is not shuffled
    X, _ = build_dataset(tr, stoi)
    Xd, _ = build_dataset(dev, stoi)
    Xt, _ = build_dataset(te, stoi)
    self.assertEqual(X.shape[0] + Xd.shape[0] + Xt.shape[0], 228146)   # one example per char + end


class TestLayers(unittest.TestCase):

  def setUp(self):
    self.g = torch.Generator().manual_seed(2147483647)
    self.x = torch.randn((1000, 100), generator=self.g)

  def test_linear_kaiming(self):
    lin = Linear(100, 200, generator=self.g)
    out = lin(self.x)
    self.assertEqual(out.shape, (1000, 200))
    self.assertAlmostEqual(out.std().item(), 1.0, delta=0.05)   # 1/sqrt(fan_in) keeps std ~1
    self.assertEqual(len(Linear(100, 200, bias=False).parameters()), 1)

  def test_batchnorm_train(self):
    bn = BatchNorm1d(100)
    out = bn(self.x * 5 + 3)                                     # badly scaled and shifted
    self.assertTrue(torch.allclose(out.mean(0), torch.zeros(100), atol=1e-5))
    self.assertTrue(torch.allclose(out.std(0), torch.ones(100), atol=1e-3))
    self.assertFalse(torch.equal(bn.running_mean, torch.zeros(1, 100)))  # buffers updated
    self.assertEqual(len(bn.parameters()), 2)                   # buffers are not parameters

  def test_batchnorm_eval_single_example(self):
    bn = BatchNorm1d(100)
    bn.training = False
    self.assertTrue(torch.isfinite(bn(self.x[:1])).all())       # running stats -> 1 example works
    bn.training = True
    with warnings.catch_warnings():
      warnings.simplefilter('ignore')                           # torch warns: variance of 1 example
      self.assertTrue(torch.isnan(bn(self.x[:1])).any())        # batch stats of 1 example -> nan

  def test_tanh_gradient(self):
    x = torch.tensor([0.0, 0.5, 3.0], requires_grad=True)
    Tanh()(x).sum().backward()
    self.assertTrue(torch.allclose(x.grad, 1 - torch.tanh(x.detach())**2))   # local grad 1 - t**2
    self.assertLess(x.grad[2].item(), 0.01)                     # saturated -> no gradient


class TestModel(unittest.TestCase):

  def setUp(self):
    self.g = torch.Generator().manual_seed(2147483647)
    self.C, self.layers, self.parameters = build_model(**CONFIG, generator=self.g)
    self.X, self.Y = build_dataset(words[:1000], stoi)

  def test_number_of_parameters(self):
    self.assertEqual(sum(p.nelement() for p in self.parameters), 12097)

  def test_shapes(self):
    logits = forward(self.C, self.layers, self.X[:32])
    self.assertEqual(logits.shape, (32, 27))

  def test_initial_loss(self):
    # not confident at init: loss ~ -log(1/27) = 3.29, not 27
    loss = F.cross_entropy(forward(self.C, self.layers, self.X), self.Y).item()
    self.assertAlmostEqual(loss, -torch.log(torch.tensor(1/27)).item(), delta=0.1)

  def test_no_bias_before_batchnorm(self):
    self.assertIsNone(self.layers[0].bias)
    self.assertIsInstance(self.layers[1], BatchNorm1d)

  def test_embedding_and_view(self):
    emb = self.C[self.X[:32]]
    self.assertTrue(torch.equal(F.one_hot(self.X[:32], 27).float() @ self.C, emb))     # indexing = one-hot @ C
    self.assertTrue(torch.equal(emb.view(32, -1), torch.cat(torch.unbind(emb, 1), 1)))  # view = concat

  def test_overfit_one_batch(self):
    C, layers, parameters = build_model(**{**CONFIG, 'batchnorm': False}, generator=self.g)
    Xb, Yb = self.X[:32], self.Y[:32]
    for _ in range(500):
      loss = F.cross_entropy(forward(C, layers, Xb), Yb)
      for p in parameters:
        p.grad = None
      loss.backward()
      for p in parameters:
        p.data += -0.1 * p.grad
    self.assertLess(loss.item(), 1.0)

  def test_training_lowers_loss(self):
    before = evaluate(self.C, self.layers, self.X, self.Y)
    train(self.C, self.layers, self.parameters, self.X, self.Y, max_steps=300, generator=self.g, verbose=False)
    after = evaluate(self.C, self.layers, self.X, self.Y)
    self.assertLess(after, before - 0.3)
    self.assertFalse(self.layers[1].training)              # train() leaves the model in eval mode

  def test_sample(self):
    names = sample(self.C, self.layers, itos, 3, 10, generator=torch.Generator().manual_seed(1))
    again = sample(self.C, self.layers, itos, 3, 10, generator=torch.Generator().manual_seed(1))
    self.assertEqual(names, again)                         # same seed -> same names
    self.assertTrue(all(set(n) <= set(stoi) - {'.'} for n in names))   # only letters

  def test_save_and_load(self):
    path = os.path.join(HERE, '_tmp_test_model.pt')
    try:
      train(self.C, self.layers, self.parameters, self.X, self.Y, max_steps=50, generator=self.g, verbose=False)
      save_model(path, self.C, self.layers, CONFIG, stoi)
      C2, layers2, _, config2, stoi2, _ = load_model(path)
      with torch.no_grad():
        set_training(self.layers, False)
        a = forward(self.C, self.layers, self.X[:100])
        b = forward(C2, layers2, self.X[:100])
      self.assertTrue(torch.allclose(a, b))                # same predictions after loading
      self.assertEqual((config2, stoi2), (CONFIG, stoi))
    finally:
      if os.path.exists(path):
        os.remove(path)


@unittest.skipUnless(os.path.exists(MODEL), 'no makemore_model.pt: run `python makemore.py` first')
class TestTrainedModel(unittest.TestCase):

  @classmethod
  def setUpClass(cls):
    cls.C, cls.layers, _, cls.config, _, cls.itos = load_model(MODEL)
    tr, dev, te = split_words(words)
    cls.Xtr, cls.Ytr = build_dataset(tr, stoi)
    cls.Xdev, cls.Ydev = build_dataset(dev, stoi)

  def test_beats_bigram(self):
    self.assertLess(evaluate(self.C, self.layers, self.Xdev, self.Ydev), 2.45)   # bigram loss

  def test_val_loss_like_lecture(self):
    self.assertLess(evaluate(self.C, self.layers, self.Xdev, self.Ydev), 2.2)    # lecture ~2.10

  def test_no_big_overfitting(self):
    gap = evaluate(self.C, self.layers, self.Xdev, self.Ydev) - evaluate(self.C, self.layers, self.Xtr, self.Ytr)
    self.assertLess(gap, 0.1)

  def test_samples_look_like_names(self):
    names = sample(self.C, self.layers, self.itos, self.config['block_size'], 200, generator=torch.Generator().manual_seed(0))
    lengths = [len(n) for n in names]
    self.assertTrue(3 <= sum(lengths) / len(lengths) <= 9)   # names in the data are ~6 chars on average
    self.assertLess(sum(n in words for n in names) / len(names), 0.9)   # it makes new names, not only copies


if __name__ == '__main__':
  unittest.main(verbosity=2)
