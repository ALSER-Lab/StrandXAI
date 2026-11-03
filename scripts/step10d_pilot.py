"""Step 10D headroom pilot runner. DEVELOPMENT DATA ONLY."""
import sys, json, time, numpy as np
sys.path.insert(0, "src")
from pathlib import Path
from strandxai.step10b import data as D, models as Mo, metrics as M
from strandxai.step10b.cli import _load
from strandxai.step10d import oracle as O, pilot as P

OUT = Path("results/step_10d"); OUT.mkdir(parents=True, exist_ok=True)
SEED = 20260901
N_ISOLATES, N_POS = 500, 160

cohort, arrays, positions, masks = _load(Path("results/step_10b"))
y = cohort.y.astype(int); seq = arrays["sequence"]
dev = np.nonzero(cohort.mask("development"))[0]
countries = np.array([cohort.country[i] for i in dev])
uniq = sorted(set(countries))
rng = np.random.default_rng(SEED)
held = sorted(rng.choice(uniq, size=3, replace=False).tolist())
train_idx = np.array([i for i, c in zip(dev, countries) if c not in held])
pool = np.array([i for i, c in zip(dev, countries) if c in held])
pick = rng.choice(len(pool), size=min(N_ISOLATES, len(pool)), replace=False)
eval_idx = pool[np.sort(pick)]
print(f"held-out development countries: {held}", flush=True)
print(f"train {len(train_idx)}  pilot-eval {len(eval_idx)}  (sealed test NEVER read)", flush=True)

split = O.split_positions(seq.shape[1], seed=SEED, n_scoring=N_POS, n_label=N_POS)
assert np.intersect1d(split.scoring, split.label).size == 0
print(f"positions: {N_POS} scoring / {N_POS} label, disjoint", flush=True)

import torch
device = "cuda" if torch.cuda.is_available() else "cpu"
cfg = Mo.CNNConfig(rc_augment=True, seed=SEED, epochs=12)
t0 = time.time()
model, _, _ = Mo.train_cnn(cfg, seq[train_idx], y[train_idx], seq[eval_idx], y[eval_idx], device=device)
print(f"trained in {time.time()-t0:.0f}s", flush=True)

def predict(s): return Mo.predict_cnn(model, s, device=device, batch_size=512)
X = seq[eval_idx]
p0 = predict(X)
print(f"pilot AUROC {M.auroc(y[eval_idx], p0):.4f}", flush=True)

t0 = time.time()
rel_L = (P.occlusion_matrix(predict, X, split.label, mode="mask")
         + P.occlusion_matrix(predict, X, split.label, mode="sub")) / 2.0
rel_S = (P.occlusion_matrix(predict, X, split.scoring, mode="mask")
         + P.occlusion_matrix(predict, X, split.scoring, mode="sub")) / 2.0
print(f"interventions in {time.time()-t0:.0f}s", flush=True)

# tau from TRAINING isolates only
tr_sample = train_idx[rng.choice(len(train_idx), size=200, replace=False)]
rel_train = P.occlusion_matrix(predict, seq[tr_sample], split.label, mode="mask")
taus = {q: O.reliance_threshold(rel_train.ravel(), q) for q in (0.70, 0.80, 0.90)}
print("tau (from training isolates):", {k: round(v, 6) for k, v in taus.items()}, flush=True)

# attributions: input x gradient on the one-hot input
def attributions(s):
    out = np.zeros((len(s), seq.shape[1]))
    model.eval()
    for i in range(0, len(s), 128):
        x = Mo.onehot(s[i:i+128]).to(device).requires_grad_(True)
        logit = model(x).squeeze(-1).sum()
        g, = torch.autograd.grad(logit, x)
        out[i:i+128] = (g * x).detach().sum(1).abs().cpu().numpy()
    return out
A = attributions(X)

results = {"held_out_countries": held, "n_eval": int(len(eval_idx)),
           "pilot_auroc": M.auroc(y[eval_idx], p0), "taus": taus, "by_tau": {}}
grp = np.array([cohort.country[i] for i in eval_idx])

for q, tau in taus.items():
    lab = (rel_L > tau).astype(int)
    errs, keep = [], []
    for k in range(len(eval_idx)):
        e = O.explanation_error(lab[k], A[k][split.label], seed=k)
        if e["evaluable"]:
            errs.append(e["error"]); keep.append(k)
    keep = np.array(keep); errs = np.array(errs)
    if len(keep) < 30:
        results["by_tau"][str(q)] = {"evaluable": int(len(keep)), "note": "too few evaluable isolates"}
        continue
    feats = {
        "confidence":        -np.abs(p0[keep] - 0.5),
        "rc_disagreement":   -np.abs(p0[keep] - Mo.predict_cnn(model, X[keep], device=device, reverse_complement=True)),
        "occlusion_on_S":     rel_S[keep].mean(axis=1),
    }
    aS = A[keep][:, split.scoring]
    pS = aS / np.clip(aS.sum(1, keepdims=True), 1e-12, None)
    feats["attribution_entropy"] = (pS * np.log(np.clip(pS, 1e-12, None))).sum(1)  # negative entropy
    feats["random"] = np.random.default_rng(SEED).random(len(keep))
    entry = {"evaluable_isolates": int(len(keep)),
             "not_evaluable": int(len(eval_idx) - len(keep)),
             "mean_error": float(errs.mean()), "sd_error": float(errs.std()),
             "label_positive_rate": float(lab[keep].mean()),
             "effective_sample_size": P.effective_sample_size(grp[keep], 1.0),
             "features": {}}
    for name, f in feats.items():
        rc = P.risk_coverage(f, errs)
        entry["features"][name] = {"spearman_with_error": P.spearman(f, errs),
                                   "aurc": rc["aurc"], "risk_at_50": rc["risk"][4],
                                   "risk_at_80": rc["risk"][7]}
    entry["paired_vs_random"] = {
        name: P.cluster_bootstrap_aurc_difference(f, feats["random"], errs, grp[keep], n_boot=400)
        for name, f in feats.items() if name != "random"}
    entry["headroom_test"] = {
        "spearman_reliance_S_vs_L": P.spearman(rel_S[keep].mean(1), rel_L[keep].mean(1)),
        "interpretation": "high correlation means occlusion on S nearly solves the task by "
                          "construction, leaving little room for a new algorithm"}
    results["by_tau"][str(q)] = entry
    print(f"tau q={q}: evaluable {len(keep)}  mean_error {errs.mean():.4f}", flush=True)
    for n, v in entry["features"].items():
        print(f"    {n:<22} rho {v['spearman_with_error']:+.3f}  AURC {v['aurc']:.4f}", flush=True)

json.dump(M.json_safe(results), open(OUT / "headroom_pilot.json", "w"), indent=2, allow_nan=False)
print("wrote results/step_10d/headroom_pilot.json", flush=True)
