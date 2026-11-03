"""Is the oracle identifiable at all? DEVELOPMENT DATA ONLY.

The audit run returned "too few evaluable isolates" at every threshold because
the reliance threshold tau fell below the measurement noise. This quantifies
that directly, and adds the stronger test: whether per-position reliance is
reproducible across two independently seeded models that are equally good.
"""
import sys, json, numpy as np
sys.path.insert(0, "src")
from pathlib import Path
from strandxai.step10b import data as D, models as Mo, metrics as M
from strandxai.step10b.cli import _load
from strandxai.step10d import pilot as P, audit as A

OUT = Path("results/step_10d"); SEED = 20261103
cohort, arrays, positions, masks = _load(Path("results/step_10b"))
y = cohort.y.astype(int); seq = arrays["sequence"]
dev = np.nonzero(cohort.mask("development"))[0]
countries = np.array([cohort.country[i] for i in dev])
held = ['Australia', 'Brazil', 'Peru', 'South Africa', 'Switzerland']
train_idx = np.array([i for i, c in zip(dev, countries) if c not in held])
evp = np.array([i for i, c in zip(dev, countries) if c in held])
rng = np.random.default_rng(SEED)
eval_idx = evp[np.sort(rng.choice(len(evp), 300, replace=False))]
perm = np.random.default_rng(SEED).permutation(seq.shape[1])
L = np.sort(perm[160:320])
X = seq[eval_idx]

import torch
device = "cuda" if torch.cuda.is_available() else "cpu"
models, preds = [], []
for s in (SEED, SEED + 1):
    cfg = Mo.CNNConfig(rc_augment=True, seed=s, epochs=12)
    m, _, _ = Mo.train_cnn(cfg, seq[train_idx], y[train_idx], seq[eval_idx], y[eval_idx], device=device)
    models.append(m)
    pr = Mo.predict_cnn(m, X, device=device, batch_size=512)
    preds.append(pr)
    print(f"seed {s}: AUROC {M.auroc(y[eval_idx], pr):.4f}", flush=True)

def reliance(model):
    f = lambda s: Mo.predict_cnn(model, s, device=device, batch_size=512)
    return (P.occlusion_matrix(f, X, L, mode="mask") + P.occlusion_matrix(f, X, L, mode="sub")) / 2.0

R = [reliance(m) for m in models]
r1, r2 = R[0].ravel(), R[1].ravel()

# dropout instability on model 1
def stoch(model, s):
    model.train()
    out = np.empty(len(s))
    with torch.no_grad():
        for i in range(0, len(s), 512):
            x = Mo.onehot(s[i:i+512]).to(device)
            out[i:i+512] = torch.sigmoid(model(x).squeeze(-1)).cpu().numpy()
    model.eval(); return out
sub_pos = L[np.linspace(0, len(L)-1, 40).astype(int)]
draws = np.zeros((8, len(X), len(sub_pos)))
for k in range(8):
    b = stoch(models[0], X)
    for j, p in enumerate(sub_pos):
        alt = X.copy(); alt[:, p] = 4
        draws[k, :, j] = np.abs(stoch(models[0], alt) - b)
dropout_sd = float(np.median(draws.std(axis=0)))

res = {"held_out_countries": held, "n_isolates": int(len(X)), "n_label_positions": int(len(L)),
       "auroc_seed_a": M.auroc(y[eval_idx], preds[0]), "auroc_seed_b": M.auroc(y[eval_idx], preds[1]),
       "reliance_distribution": {
           "median": float(np.median(r1)), "mean": float(r1.mean()),
           "p75": float(np.percentile(r1, 75)), "p90": float(np.percentile(r1, 90)),
           "p99": float(np.percentile(r1, 99)), "max": float(r1.max())},
       "dropout_instability_sd_median": dropout_sd,
       "seed_to_seed": {
           "spearman_position_level": P.spearman(r1, r2),
           "pearson_position_level": float(np.corrcoef(r1, r2)[0, 1]),
           "median_abs_difference": float(np.median(np.abs(r1 - r2))),
           "median_reliance": float(np.median(r1)),
           "difference_exceeds_signal": bool(np.median(np.abs(r1 - r2)) > np.median(r1))},
       "fraction_above_noise": {
           "1x_dropout_sd": float((r1 > dropout_sd).mean()),
           "2x_dropout_sd": float((r1 > 2 * dropout_sd).mean()),
           "1x_seed_difference": float((r1 > np.median(np.abs(r1 - r2))).mean())},
       }
# per-isolate agreement of the induced labels across seeds
for q in (0.70, 0.80, 0.90):
    tau1 = float(np.quantile(r1, q)); tau2 = float(np.quantile(r2, q))
    l1, l2 = (R[0] > tau1).astype(int), (R[1] > tau2).astype(int)
    agree = float((l1 == l2).mean())
    both = (l1 & l2).sum(); union = (l1 | l2).sum()
    res.setdefault("label_reproducibility", {})[str(q)] = {
        "tau_seed_a": tau1, "tau_seed_b": tau2,
        "label_agreement": agree,
        "jaccard_of_positive_labels": float(both / union) if union else float("nan"),
        "positive_rate_a": float(l1.mean()), "positive_rate_b": float(l2.mean())}
json.dump(M.json_safe(res), open(OUT / "identifiability.json", "w"), indent=2, allow_nan=False)
print(json.dumps(M.json_safe(res), indent=1), flush=True)
