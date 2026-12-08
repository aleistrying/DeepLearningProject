"""Fair comparison: David's MLP (3-letter context, our own makemore.py) vs Karpathy's transformer,
trained on the SAME file and evaluated on the SAME train/dev/test split (David's split_words, seed 42, 80/10/10).

  python3 extension/compare_fair.py extension/data/names_es.txt [--steps 10000] [--device cuda]

MLP: David's code and hyperparameters unchanged (block_size 3, n_embd 10, n_hidden 200, BatchNorm, SGD 200k steps).
Transformer: makemore_karpathy.Transformer (4 layers, 4 heads, 64 dims), AdamW lr 5e-4, batch 32; dev loss every
500 steps, the best-dev checkpoint is kept and only that one is scored on test (test is used once).
Loss for both = mean cross-entropy per predicted character, end token included, over the whole split.
Results append to results/fair_comparison.jsonl and to MLflow (extension/mlflow/mlflow_extension.db, experiment "fair-comparison").
"""
import argparse, json, math, pathlib, sys, time
import torch, torch.nn.functional as F

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE))   # repo root: makemore.py; here: makemore_karpathy.py
import makemore as dv                      # David's implementation
import makemore_karpathy as kp             # Karpathy's reference (MIT)

ap = argparse.ArgumentParser(); ap.add_argument("data"); ap.add_argument("--steps", type=int, default=10000)
ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu"); ap.add_argument("--skip-mlp", action="store_true")
a = ap.parse_args()
path = pathlib.Path(a.data); words = [w for w in open(path, encoding="utf-8").read().splitlines() if w]
tr, dev, te = dv.split_words(words)
res = {"data": path.name, "n_words": len(words), "split": [len(tr), len(dev), len(te)]}
print(res, flush=True)

# ---- David's MLP, unchanged ---------------------------------------------------------------
if not a.skip_mlp:
    t0 = time.time(); g = torch.Generator().manual_seed(2147483647)
    stoi, itos = dv.build_vocab(words)
    X = {k: dv.build_dataset(v, stoi, 3) for k, v in (("tr", tr), ("dev", dev), ("te", te))}
    cfg = dict(vocab_size=len(itos), block_size=3, n_embd=10, n_hidden=200, n_layers=1, batchnorm=True)
    C, layers, params = dv.build_model(**cfg, generator=g)
    dv.train(C, layers, params, *X["tr"], max_steps=200000, batch_size=32, lr_decay_step=150000, generator=g, verbose=False)
    res["mlp"] = {k: round(dv.evaluate(C, layers, *X[s]), 4) for k, s in (("train", "tr"), ("dev", "dev"), ("test", "te"))}
    res["mlp"]["params"] = sum(p.nelement() for p in params); res["mlp"]["minutes"] = round((time.time() - t0) / 60, 1)
    print("MLP", res["mlp"], flush=True)

# ---- Karpathy's transformer, same split ---------------------------------------------------
t0 = time.time(); torch.manual_seed(3407)
chars = sorted(set("".join(words))); L = max(len(w) for w in words)
ds = {k: kp.CharDataset(v, chars, L) for k, v in (("tr", tr), ("dev", dev), ("te", te))}
dev_ = a.device
model = kp.Transformer(kp.ModelConfig(vocab_size=ds["tr"].get_vocab_size(), block_size=ds["tr"].get_output_length(),
                                      n_layer=4, n_head=4, n_embd=64, n_embd2=64)).to(dev_)
opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=0.01, betas=(0.9, 0.99), eps=1e-8)
def tensors(d):
    xs, ys = zip(*(d[i] for i in range(len(d)))); return torch.stack(xs).to(dev_), torch.stack(ys).to(dev_)
T = {k: tensors(v) for k, v in ds.items()}
@torch.no_grad()
def full_loss(k):   # mean per predicted character over the whole split (padding ignored)
    model.eval(); X, Y = T[k]; tot, n = 0.0, 0
    for i in range(0, len(X), 1000):
        logits, _ = model(X[i:i+1000]); y = Y[i:i+1000]
        tot += F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1), ignore_index=-1, reduction="sum").item()
        n += (y != -1).sum().item()
    model.train(); return tot / n
curve, best, best_state, best_step = [], math.inf, None, 0
Xtr, Ytr = T["tr"]
for step in range(1, a.steps + 1):
    ix = torch.randint(0, len(Xtr), (32,), device=dev_)
    _, loss = model(Xtr[ix], Ytr[ix]); opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
    if step % 500 == 0:
        d = full_loss("dev"); curve.append((step, round(full_loss("tr"), 4), round(d, 4)))
        if d < best: best, best_step, best_state = d, step, {k: v.clone() for k, v in model.state_dict().items()}
model.load_state_dict(best_state)
res["transformer"] = {"train": round(full_loss("tr"), 4), "dev": round(full_loss("dev"), 4), "test": round(full_loss("te"), 4),
                      "best_step": best_step, "steps": a.steps, "params": sum(p.numel() for p in model.parameters()),
                      "device": dev_, "minutes": round((time.time() - t0) / 60, 1)}
res["transformer_curve"] = curve
print("TRANSFORMER", res["transformer"], flush=True)
(HERE / "results").mkdir(exist_ok=True)
with open(HERE / "results" / "fair_comparison.jsonl", "a") as f: f.write(json.dumps(res) + "\n")
torch.save(best_state, HERE / "results" / f"transformer_{path.stem}.pt")

try:
    import mlflow
    mlflow.set_tracking_uri("sqlite:///" + str(HERE / "mlflow" / "mlflow_extension.db")); mlflow.set_experiment("fair-comparison")
    for name in ("mlp", "transformer"):
        if name not in res: continue
        with mlflow.start_run(run_name=f"{name}-{path.stem}"):
            mlflow.log_params({"model": name, "data": path.name, "n_words": len(words), "split": "david split_words seed 42 80/10/10"})
            mlflow.log_metrics({k: v for k, v in res[name].items() if k in ("train", "dev", "test")})
            if name == "transformer":
                for s, trl, dl in curve: mlflow.log_metric("train_loss", trl, step=s); mlflow.log_metric("dev_loss", dl, step=s)
except Exception as e:
    print("mlflow skipped:", e)
