"""Step 10D independent audit. DEVELOPMENT DATA ONLY; fresh protocol.

Separate exploratory experiment. The original pre-registered pilot
(results/step_10d/headroom_pilot.json) is preserved unchanged; this uses a new
seed, different held-out countries and a new frozen protocol. The sealed
Step 10B test partition is never read.
"""
import sys, json, time, numpy as np
sys.path.insert(0, "src")
from pathlib import Path
from strandxai.step10b import data as D, models as Mo, metrics as M
from strandxai.step10b.cli import _load
from strandxai.step10d import oracle as O, pilot as P, audit as A

OUT = Path("results/step_10d"); OUT.mkdir(parents=True, exist_ok=True)
SEED = 20261103                 # fresh seed, distinct from the original pilot
ORIGINAL_HELDOUT = {"Spain", "Sweden", "United Kingdom"}
N_POS, N_EVAL, NOISE_PASSES = 160, 800, 8

cohort, arrays, positions, masks = _load(Path("results/step_10b"))
y = cohort.y.astype(int); seq = arrays["sequence"]
dev = np.nonzero(cohort.mask("development"))[0]
countries = np.array([cohort.country[i] for i in dev])
pool_c = sorted(set(countries) - ORIGINAL_HELDOUT)
rng = np.random.default_rng(SEED)
held = sorted(rng.choice(pool_c, size=5, replace=False).tolist())
train_idx = np.array([i for i, c in zip(dev, countries) if c not in held])
evpool = np.array([i for i, c in zip(dev, countries) if c in held])
pick = rng.choice(len(evpool), size=min(N_EVAL, len(evpool)), replace=False)
eval_idx = evpool[np.sort(pick)]
grp = np.array([cohort.country[i] for i in eval_idx])
print(f"FRESH held-out countries (disjoint from the original pilot): {held}", flush=True)
print(f"train {len(train_idx)}  eval {len(eval_idx)}  clusters {len(set(grp))}", flush=True)

# three disjoint position sets: scoring, label, and a global-sensitivity probe
perm = np.random.default_rng(SEED).permutation(seq.shape[1])
S, L, G = np.sort(perm[:N_POS]), np.sort(perm[N_POS:2*N_POS]), np.sort(perm[2*N_POS:3*N_POS])
assert len(set(S) & set(L)) == 0 and len(set(S) & set(G)) == 0 and len(set(L) & set(G)) == 0
print(f"positions S/L/G = {len(S)}/{len(L)}/{len(G)}, mutually disjoint", flush=True)

import torch
device = "cuda" if torch.cuda.is_available() else "cpu"
cfg = Mo.CNNConfig(rc_augment=True, seed=SEED, epochs=12)
model, _, _ = Mo.train_cnn(cfg, seq[train_idx], y[train_idx], seq[eval_idx], y[eval_idx], device=device)
def predict(s): return Mo.predict_cnn(model, s, device=device, batch_size=512)
X = seq[eval_idx]; p0 = predict(X)
print(f"audit AUROC {M.auroc(y[eval_idx], p0):.4f}", flush=True)

t0 = time.time()
rel = {}
for name, pos in (("S", S), ("L", L), ("G", G)):
    rel[name] = (P.occlusion_matrix(predict, X, pos, mode="mask")
                 + P.occlusion_matrix(predict, X, pos, mode="sub")) / 2.0
print(f"interventions {time.time()-t0:.0f}s", flush=True)

# --- 3. position-level NOT EVALUABLE, from stochastic forward passes -----
def predict_stochastic(s):
    model.train()                      # dropout active
    out = np.empty(len(s))
    with torch.no_grad():
        for i in range(0, len(s), 512):
            x = Mo.onehot(s[i:i+512]).to(device)
            out[i:i+512] = torch.sigmoid(model(x).squeeze(-1)).cpu().numpy()
    model.eval()
    return out

sub_iso = np.arange(min(200, len(X)))
sub_pos = L[np.linspace(0, len(L)-1, 40).astype(int)]
draws = np.zeros((NOISE_PASSES, len(sub_iso), len(sub_pos)))
for k in range(NOISE_PASSES):
    base = predict_stochastic(X[sub_iso])
    for j, p in enumerate(sub_pos):
        alt = X[sub_iso].copy(); alt[:, p] = 4
        draws[k, :, j] = np.abs(predict_stochastic(alt) - base)
noise_sd = draws.std(axis=0)                       # per isolate x position
noise_level = float(np.median(noise_sd))
print(f"reliance noise SD (median over sampled isolate x position): {noise_level:.6f}", flush=True)

# --- explanations: several, to create spread in explanation quality -----
def grads(s, mode):
    out = np.zeros((len(s), seq.shape[1])); model.eval()
    for i in range(0, len(s), 128):
        x = Mo.onehot(s[i:i+128]).to(device).requires_grad_(True)
        logit = model(x).squeeze(-1).sum()
        g, = torch.autograd.grad(logit, x)
        out[i:i+128] = ((g * x) if mode == "ixg" else g).detach().sum(1).abs().cpu().numpy()
    return out
rng2 = np.random.default_rng(SEED + 1)
EXPL = {"input_x_gradient": grads(X, "ixg"), "saliency": grads(X, "sal"),
        "random": rng2.random((len(X), seq.shape[1]))}
EXPL["shuffled_ixg"] = EXPL["input_x_gradient"][rng2.permutation(len(X))]

rel_train = P.occlusion_matrix(predict, seq[train_idx[rng.choice(len(train_idx), 200, replace=False)]],
                               L, mode="mask")
res = {"protocol": "fresh exploratory audit; original pre-registered pilot preserved",
       "seed": SEED, "held_out_countries": held, "n_eval": int(len(eval_idx)),
       "n_clusters": int(len(set(grp))), "audit_auroc": M.auroc(y[eval_idx], p0),
       "noise_sd_median": noise_level, "by_tau": {}}

for q in (0.70, 0.80, 0.90):
    tau = O.reliance_threshold(rel_train.ravel(), q)
    lab_all = (rel["L"] > tau).astype(int)
    ev_mask = rel["L"] > 2.0 * noise_level            # position-level NOT EVALUABLE
    entry = {"tau": tau,
             "positions_total": int(lab_all.size),
             "positions_evaluable": int(ev_mask.sum()),
             "positions_not_evaluable": int((~ev_mask).sum()),
             "fraction_not_evaluable": float((~ev_mask).mean()),
             "explanations": {}}
    # per-isolate error for each explanation, over EVALUABLE label positions only
    errs = {}
    keep = None
    for ename, Amat in EXPL.items():
        e_list, k_list = [], []
        for i in range(len(X)):
            m = ev_mask[i]
            if m.sum() < 10:
                continue
            r = O.explanation_error(lab_all[i][m], Amat[i][L][m], seed=i)
            if r["evaluable"]:
                e_list.append(r["error"]); k_list.append(i)
        errs[ename] = (np.array(k_list), np.array(e_list))
    common = set.intersection(*[set(k.tolist()) for k, _ in errs.values()]) if errs else set()
    common = np.array(sorted(common))
    entry["isolates_evaluable"] = int(len(common))
    if len(common) < 50:
        entry["note"] = "too few evaluable isolates"
        res["by_tau"][str(q)] = entry; continue
    for ename, (k, e) in errs.items():
        sel = np.isin(k, common)
        entry["explanations"][ename] = A.error_spread(e[sel])
    idx = common
    err_ixg = errs["input_x_gradient"][1][np.isin(errs["input_x_gradient"][0], common)]
    entry["icc_of_error"] = A.intracluster_correlation(err_ixg, grp[idx])
    gsens = rel["G"][idx].mean(1)
    entry["headroom_reanalysis"] = {
        "rho_meanS_meanL": P.spearman(rel["S"][idx].mean(1), rel["L"][idx].mean(1)),
        "rho_meanS_meanL_partial_given_global_probe":
            A.partial_spearman(rel["S"][idx].mean(1), rel["L"][idx].mean(1), gsens),
        "rho_meanS_meanL_partial_given_confidence":
            A.partial_spearman(rel["S"][idx].mean(1), rel["L"][idx].mean(1),
                               -np.abs(p0[idx] - 0.5)),
        "rho_globalprobe_meanL": P.spearman(gsens, rel["L"][idx].mean(1)),
        "note": "a correlation between two mean-reliance summaries is not evidence that "
                "occlusion-on-S predicts explanation error; that is tested below"}
    feats = {"confidence": -np.abs(p0[idx] - 0.5),
             "rc_disagreement": -np.abs(p0[idx] - Mo.predict_cnn(model, X[idx], device=device,
                                                                 reverse_complement=True)),
             "occlusion_on_S": rel["S"][idx].mean(1),
             "global_probe_G": gsens,
             "random": np.random.default_rng(SEED + 2).random(len(idx))}
    aS = EXPL["input_x_gradient"][idx][:, S]
    pS = aS / np.clip(aS.sum(1, keepdims=True), 1e-12, None)
    feats["attribution_entropy"] = (pS * np.log(np.clip(pS, 1e-12, None))).sum(1)
    entry["features_vs_error"] = {n: A.best_oriented(f, err_ixg) for n, f in feats.items()}
    entry["paired_vs_random"] = {
        n: P.cluster_bootstrap_aurc_difference(
            (f if A.best_oriented(f, err_ixg)["chosen"] == "as_is" else -f),
            feats["random"], err_ixg, grp[idx], n_boot=500)
        for n, f in feats.items() if n != "random"}
    res["by_tau"][str(q)] = entry
    print(f"tau={q}: evaluable isolates {len(common)}  NOT-EVAL positions "
          f"{entry['fraction_not_evaluable']:.1%}  ICC {entry['icc_of_error']['icc']:.3f}", flush=True)
    for n, v in entry["features_vs_error"].items():
        print(f"    {n:<22} rho {v['spearman_with_error']:+.3f}  AURC({v['chosen']}) {v['aurc']:.4f}", flush=True)

json.dump(M.json_safe(res), open(OUT / "audit_experiment.json", "w"), indent=2, allow_nan=False)
print("wrote results/step_10d/audit_experiment.json", flush=True)
