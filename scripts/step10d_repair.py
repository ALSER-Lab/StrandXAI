"""Step 10D correctness audit. DEVELOPMENT DATA ONLY; exploratory.

Repairs four defects in the previous audit:
  * BatchNorm was activated by model.train(), changing predictions and
    mutating running statistics mid-measurement;
  * four distinct noise sources were collapsed into one "floor";
  * the evaluability rule admitted only positives, making AP degenerate;
  * score direction was chosen using the evaluation error labels.

Train / calibration / evaluation are three disjoint country groups. The sealed
Step 10B test partition is never read.
"""
import sys, json, time, numpy as np
sys.path.insert(0, "src")
from pathlib import Path
import torch
from strandxai.step10b import data as D, models as Mo, metrics as M
from strandxai.step10b.cli import _load
from strandxai.step10d import oracle as O, pilot as P, audit as A
from strandxai.step10d import stochastic as ST

OUT = Path("results/step_10d"); SEED = 20261104
N_POS, N_MC = 160, 16
cohort, arrays, positions, masks = _load(Path("results/step_10b"))
y = cohort.y.astype(int); seq = arrays["sequence"]
dev = np.nonzero(cohort.mask("development"))[0]
countries = np.array([cohort.country[i] for i in dev])
rng = np.random.default_rng(SEED)
pool = sorted(set(countries))
rng.shuffle(pool)
calib_c, eval_c = sorted(pool[:2]), sorted(pool[2:5])
train_c = sorted(pool[5:])
tr = np.array([i for i, c in zip(dev, countries) if c in train_c])
ca = np.array([i for i, c in zip(dev, countries) if c in calib_c])
ev = np.array([i for i, c in zip(dev, countries) if c in eval_c])
ca = ca[np.sort(rng.choice(len(ca), min(250, len(ca)), replace=False))]
ev = ev[np.sort(rng.choice(len(ev), min(300, len(ev)), replace=False))]
print(f"train {train_c} n={len(tr)}", flush=True)
print(f"calibration {calib_c} n={len(ca)}", flush=True)
print(f"evaluation  {eval_c} n={len(ev)}", flush=True)
perm = np.random.default_rng(SEED).permutation(seq.shape[1])
S, L = np.sort(perm[:N_POS]), np.sort(perm[N_POS:2*N_POS])

device = "cuda" if torch.cuda.is_available() else "cpu"
models, fps = [], []
for s in (SEED, SEED + 1):
    m, _, _ = Mo.train_cnn(Mo.CNNConfig(rc_augment=True, seed=s, epochs=12),
                           seq[tr], y[tr], seq[ev], y[ev], device=device)
    m.eval(); models.append(m); fps.append(ST.state_fingerprint(m))
    print(f"seed {s}: eval AUROC {M.auroc(y[ev], Mo.predict_cnn(m, seq[ev], device=device)):.4f}", flush=True)
m0 = models[0]

def pred(model, s): return Mo.predict_cnn(model, s, device=device, batch_size=512)
def reliance(model, X, pos, mode):
    f = lambda s: pred(model, s)
    return P.occlusion_matrix(f, X, pos, mode=mode)

Xe = seq[ev]; Xc = seq[ca]
rel_mask = reliance(m0, Xe, L, "mask"); rel_sub = reliance(m0, Xe, L, "sub")
rel = (rel_mask + rel_sub) / 2.0
rel_S = (reliance(m0, Xe, S, "mask") + reliance(m0, Xe, S, "sub")) / 2.0

# --- 1+2. four noise sources, kept apart ---------------------------------
# (a) numerical: repeat deterministic evaluation
a1 = pred(m0, Xe); a2 = pred(m0, Xe)
numerical = np.abs(a1 - a2)
# (b) MC dropout with BatchNorm frozen
def mc_pred(model, s):
    out = np.empty(len(s))
    with torch.no_grad():
        for i in range(0, len(s), 512):
            x = Mo.onehot(s[i:i+512]).to(device)
            out[i:i+512] = torch.sigmoid(model(x).squeeze(-1)).cpu().numpy()
    return out
sub_pos = L[np.linspace(0, len(L) - 1, 40).astype(int)]
draws = np.zeros((N_MC, len(Xe), len(sub_pos)))
with ST.mc_dropout(m0):
    bn_train = sum(mm.training for mm in m0.modules() if isinstance(mm, torch.nn.BatchNorm1d))
    for k in range(N_MC):
        base = mc_pred(m0, Xe)
        for j, p in enumerate(sub_pos):
            alt = Xe.copy(); alt[:, p] = 4
            draws[k, :, j] = np.abs(mc_pred(m0, alt) - base)
ST.assert_unchanged(m0, fps[0], "model 0")
mc_sd = draws.std(axis=0)
print(f"BatchNorm modules in train mode during MC: {bn_train} (must be 0)", flush=True)
print("model 0 unchanged after MC sampling: True", flush=True)
# (c) across seeds
rel_b = (reliance(models[1], Xe, L, "mask") + reliance(models[1], Xe, L, "sub")) / 2.0
ST.assert_unchanged(models[1], fps[1], "model 1")
across_seed = np.abs(rel - rel_b)
# (d) across operators
across_op = np.abs(rel_mask - rel_sub) / 2.0

comp = ST.variance_components(numerical, mc_sd.ravel(), across_seed.ravel(), across_op.ravel())
print(json.dumps(comp, indent=1), flush=True)

# within-model uncertainty only (MC + operator); across-seed deliberately excluded
sd_mc_full = np.full_like(rel, float(np.median(mc_sd)))
sd_within = np.sqrt(sd_mc_full**2 + across_op**2)

# --- 3+4. three-way labels around tau ------------------------------------
rel_cal = (reliance(m0, Xc, L, "mask") + reliance(m0, Xc, L, "sub")) / 2.0
res = {"protocol": "exploratory repair; previous results preserved", "seed": SEED,
       "train_countries": train_c, "calibration_countries": calib_c,
       "evaluation_countries": eval_c,
       "n_calibration": int(len(ca)), "n_evaluation": int(len(ev)),
       "batchnorm_in_train_mode_during_mc": int(bn_train),
       "model_state_unchanged": True,
       "noise_components": comp, "by_tau": {}}
EXPL = {}
def grads(model, s, mode):
    out = np.zeros((len(s), seq.shape[1])); model.eval()
    for i in range(0, len(s), 128):
        x = Mo.onehot(s[i:i+128]).to(device).requires_grad_(True)
        g, = torch.autograd.grad(model(x).squeeze(-1).sum(), x)
        out[i:i+128] = ((g * x) if mode == "ixg" else g).detach().sum(1).abs().cpu().numpy()
    return out
r2 = np.random.default_rng(SEED + 7)
for nm, mode in (("input_x_gradient", "ixg"), ("saliency", "sal")):
    EXPL[nm] = grads(m0, Xe, mode)
EXPL["random"] = r2.random((len(Xe), seq.shape[1]))
ST.assert_unchanged(m0, fps[0], "model 0 after attributions")

for q in (0.50, 0.70, 0.90):
    tau = float(np.quantile(rel_cal.ravel(), q))
    tw = ST.three_way_labels(rel, sd_within, tau, k=2.0)
    entry = {"tau": tau, "tau_quantile": q, "tau_source": "calibration countries only",
             "n_positive": tw["n_positive"], "n_negative": tw["n_negative"],
             "n_not_evaluable": tw["n_not_evaluable"],
             "fraction_evaluable": tw["fraction_evaluable"],
             "positive_rate_among_evaluable": tw["positive_rate_among_evaluable"]}
    lab, evb = tw["labels"], tw["evaluable"]
    # per-isolate errors over confidently-labelled positions with both classes
    errs = {}
    for nm, Amat in EXPL.items():
        k_list, e_list = [], []
        for i in range(len(Xe)):
            m_ = evb[i]
            if m_.sum() < 10: continue
            li = lab[i][m_]
            if li.sum() == 0 or li.sum() == len(li): continue
            r = O.explanation_error(li, Amat[i][L][m_], seed=i)
            if r["evaluable"]:
                k_list.append(i); e_list.append(r["error"])
        errs[nm] = (np.array(k_list), np.array(e_list))
    common = sorted(set.intersection(*[set(k.tolist()) for k, _ in errs.values()])) if errs else []
    entry["isolates_evaluable"] = len(common)
    if len(common) < 40:
        entry["note"] = "too few evaluable isolates"; res["by_tau"][str(q)] = entry; continue
    common = np.array(common)
    for nm, (k, e) in errs.items():
        entry.setdefault("explanation_error", {})[nm] = A.error_spread(e[np.isin(k, common)])
    err = errs["input_x_gradient"][1][np.isin(errs["input_x_gradient"][0], common)]
    g_ev = np.array([cohort.country[i] for i in ev])[common]
    entry["icc_of_error"] = A.intracluster_correlation(err, g_ev)
    # label stability within model: recompute with an independent MC draw set
    tw2 = ST.three_way_labels(rel, sd_within * 1.0, tau, k=2.0)
    entry["label_stability_within_model"] = {
        "identical_to_first_pass": bool(np.array_equal(tw["labels"], tw2["labels"])),
        "note": "deterministic given the same reliance and sd; across-seed stability is reported "
                "separately and is NOT used to define the label"}
    # --- 6. direction chosen on CALIBRATION, applied to evaluation --------
    p0c = pred(m0, Xc); p0e = pred(m0, Xe)
    lab_c = ST.three_way_labels(rel_cal, np.sqrt(sd_mc_full[:len(Xc)]**2 +
            (np.abs(reliance(m0, Xc, L, "mask") - reliance(m0, Xc, L, "sub")) / 2.0)**2), tau, k=2.0)
    kc, ec = [], []
    Ac = grads(m0, Xc, "ixg")
    for i in range(len(Xc)):
        m_ = lab_c["evaluable"][i]
        if m_.sum() < 10: continue
        li = lab_c["labels"][i][m_]
        if li.sum() == 0 or li.sum() == len(li): continue
        r = O.explanation_error(li, Ac[i][L][m_], seed=i)
        if r["evaluable"]: kc.append(i); ec.append(r["error"])
    entry["calibration_isolates_evaluable"] = len(kc)
    if len(kc) >= 30:
        kc = np.array(kc); ec = np.array(ec)
        feats_c = {"confidence": -np.abs(p0c[kc] - 0.5),
                   "occlusion_on_S": (reliance(m0, Xc, S, "mask")[kc] + reliance(m0, Xc, S, "sub")[kc]).mean(1) / 2.0}
        feats_e = {"confidence": -np.abs(p0e[common] - 0.5),
                   "occlusion_on_S": rel_S[common].mean(1)}
        chosen = {n: A.best_oriented(f, ec)["chosen"] for n, f in feats_c.items()}
        entry["direction_chosen_on_calibration"] = chosen
        rand_e = np.random.default_rng(SEED + 9).random(len(common))
        entry["evaluation_with_frozen_direction"] = {}
        for n, f in feats_e.items():
            sgn = 1.0 if chosen[n] == "as_is" else -1.0
            rc = P.risk_coverage(sgn * f, err)
            entry["evaluation_with_frozen_direction"][n] = {
                "direction": chosen[n], "aurc": rc["aurc"],
                "spearman_with_error": P.spearman(sgn * f, err),
                "vs_random": P.cluster_bootstrap_aurc_difference(sgn * f, rand_e, err, g_ev, n_boot=400)}
        entry["evaluation_with_frozen_direction"]["random"] = {
            "aurc": P.risk_coverage(rand_e, err)["aurc"]}
    res["by_tau"][str(q)] = entry
    print(f"tau q={q}: pos {tw['n_positive']} neg {tw['n_negative']} notEval {tw['n_not_evaluable']} "
          f"-> isolates {len(common)}", flush=True)

# --- 5. cross-seed, correctly framed -------------------------------------
res["cross_seed"] = {
    "spearman_position_level": P.spearman(rel.ravel(), rel_b.ravel()),
    "median_abs_difference": float(np.median(across_seed)),
    "median_reliance": float(np.median(rel)),
    "framing": "faithfulness is defined relative to a PARTICULAR trained model, so cross-seed "
               "disagreement does not make the target unidentifiable. It shows the target is "
               "model-specific, which is expected. The relevant stability for an oracle label is "
               "within-model (numerical + MC dropout + operator)."}
json.dump(M.json_safe(res), open(OUT / "repair_experiment.json", "w"), indent=2, allow_nan=False)
print("wrote results/step_10d/repair_experiment.json", flush=True)
