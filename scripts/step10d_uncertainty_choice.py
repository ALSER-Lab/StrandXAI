"""Does a non-degenerate oracle exist under ANY of the four uncertainty sources?

The repair run used MC-dropout SD as the within-model uncertainty and produced
zero confident negatives. That is a structural consequence, not a tuning
problem: a confident negative needs reliance + k*sd < tau, and reliance >= 0,
so if k*sd >= tau no negative can ever exist. The question is therefore which
uncertainty an oracle defined on a DETERMINISTIC model should use.
"""
import sys, json, numpy as np
sys.path.insert(0, "src")
from pathlib import Path
import torch
from strandxai.step10b import models as Mo, metrics as M
from strandxai.step10b.cli import _load
from strandxai.step10d import oracle as O, pilot as P, audit as A, stochastic as ST

OUT = Path("results/step_10d"); SEED = 20261104; N_POS, N_MC = 160, 16
cohort, arrays, positions, masks = _load(Path("results/step_10b"))
y = cohort.y.astype(int); seq = arrays["sequence"]
dev = np.nonzero(cohort.mask("development"))[0]
countries = np.array([cohort.country[i] for i in dev])
rng = np.random.default_rng(SEED); pool = sorted(set(countries)); rng.shuffle(pool)
calib_c, eval_c, train_c = sorted(pool[:2]), sorted(pool[2:5]), sorted(pool[5:])
tr = np.array([i for i, c in zip(dev, countries) if c in train_c])
ca = np.array([i for i, c in zip(dev, countries) if c in calib_c])
ev = np.array([i for i, c in zip(dev, countries) if c in eval_c])
ca = ca[np.sort(rng.choice(len(ca), 250, replace=False))]
ev = ev[np.sort(rng.choice(len(ev), 300, replace=False))]
perm = np.random.default_rng(SEED).permutation(seq.shape[1])
L = np.sort(perm[N_POS:2*N_POS])
device = "cuda" if torch.cuda.is_available() else "cpu"
m, _, _ = Mo.train_cnn(Mo.CNNConfig(rc_augment=True, seed=SEED, epochs=12),
                       seq[tr], y[tr], seq[ev], y[ev], device=device)
m.eval(); fp = ST.state_fingerprint(m)
Xe, Xc = seq[ev], seq[ca]
f = lambda s: Mo.predict_cnn(m, s, device=device, batch_size=512)
rm, rs = P.occlusion_matrix(f, Xe, L, mode="mask"), P.occlusion_matrix(f, Xe, L, mode="sub")
rel = (rm + rs) / 2.0
cm, cs_ = P.occlusion_matrix(f, Xc, L, mode="mask"), P.occlusion_matrix(f, Xc, L, mode="sub")
rel_c = (cm + cs_) / 2.0
op_sd = np.abs(rm - rs) / 2.0

def mcp(s):
    out = np.empty(len(s))
    with torch.no_grad():
        for i in range(0, len(s), 512):
            out[i:i+512] = torch.sigmoid(m(Mo.onehot(s[i:i+512]).to(device)).squeeze(-1)).cpu().numpy()
    return out
sub_pos = L[np.linspace(0, len(L)-1, 40).astype(int)]
draws = np.zeros((N_MC, len(Xe), len(sub_pos)))
with ST.mc_dropout(m):
    for k in range(N_MC):
        b = mcp(Xe)
        for j, p in enumerate(sub_pos):
            alt = Xe.copy(); alt[:, p] = 4
            draws[k, :, j] = np.abs(mcp(alt) - b)
ST.assert_unchanged(m, fp)
mc_sd_med = float(np.median(draws.std(axis=0)))

def grads(s):
    out = np.zeros((len(s), seq.shape[1]))
    for i in range(0, len(s), 128):
        x = Mo.onehot(s[i:i+128]).to(device).requires_grad_(True)
        g, = torch.autograd.grad(m(x).squeeze(-1).sum(), x)
        out[i:i+128] = (g * x).detach().sum(1).abs().cpu().numpy()
    return out
Ae, Ac = grads(Xe), grads(Xc)
ST.assert_unchanged(m, fp)

SOURCES = {
    "numerical_only": np.zeros_like(rel),
    "operator_only": op_sd,
    "mc_dropout_only": np.full_like(rel, mc_sd_med),
    "operator_plus_mc": np.sqrt(op_sd**2 + mc_sd_med**2),
}
res = {"seed": SEED, "train_countries": train_c, "calibration_countries": calib_c,
       "evaluation_countries": eval_c, "n_eval": int(len(ev)),
       "median_reliance": float(np.median(rel)), "mc_dropout_sd_median": mc_sd_med,
       "operator_sd_median": float(np.median(op_sd)),
       "rationale": "the oracle is defined on a deterministic model; numerical noise is exactly "
                    "zero, so the only intrinsic uncertainty is the choice of intervention "
                    "operator. MC-dropout measures a different model's uncertainty.",
       "by_source": {}}
g_ev = np.array([cohort.country[i] for i in ev])
rand = np.random.default_rng(SEED + 3).random(len(ev))
for sname, sd in SOURCES.items():
    entry = {"sd_median": float(np.median(sd)), "by_tau": {}}
    for q in (0.5, 0.7, 0.9):
        tau = float(np.quantile(rel_c.ravel(), q))
        tw = ST.three_way_labels(rel, sd, tau, k=2.0)
        rec = {"tau": tau, "n_positive": tw["n_positive"], "n_negative": tw["n_negative"],
               "n_not_evaluable": tw["n_not_evaluable"],
               "fraction_evaluable": tw["fraction_evaluable"],
               "confident_negatives_possible": bool(tw["n_negative"] > 0)}
        lab, evb = tw["labels"], tw["evaluable"]
        ks, es = [], []
        for i in range(len(Xe)):
            msk = evb[i]
            if msk.sum() < 10: continue
            li = lab[i][msk]
            if li.sum() in (0, len(li)): continue
            r = O.explanation_error(li, Ae[i][L][msk], seed=i)
            if r["evaluable"]: ks.append(i); es.append(r["error"])
        rec["isolates_evaluable"] = len(ks)
        if len(ks) >= 40:
            ks, es = np.array(ks), np.array(es)
            rec["error_spread"] = A.error_spread(es)
            rec["icc"] = A.intracluster_correlation(es, g_ev[ks])
            # direction from calibration only
            twc = ST.three_way_labels(rel_c, (np.abs(cm - cs_) / 2.0) if sname == "operator_only"
                                      else np.full_like(rel_c, float(np.median(sd))), tau, k=2.0)
            kc, ec = [], []
            for i in range(len(Xc)):
                msk = twc["evaluable"][i]
                if msk.sum() < 10: continue
                li = twc["labels"][i][msk]
                if li.sum() in (0, len(li)): continue
                r = O.explanation_error(li, Ac[i][L][msk], seed=i)
                if r["evaluable"]: kc.append(i); ec.append(r["error"])
            if len(kc) >= 30:
                kc, ec = np.array(kc), np.array(ec)
                pc = Mo.predict_cnn(m, Xc, device=device); pe = Mo.predict_cnn(m, Xe, device=device)
                dirn = A.best_oriented(-np.abs(pc[kc] - 0.5), ec)["chosen"]
                sgn = 1.0 if dirn == "as_is" else -1.0
                fe = sgn * (-np.abs(pe[ks] - 0.5))
                rec["confidence_baseline"] = {
                    "direction_from_calibration": dirn,
                    "aurc": P.risk_coverage(fe, es)["aurc"],
                    "random_aurc": P.risk_coverage(rand[ks], es)["aurc"],
                    "vs_random": P.cluster_bootstrap_aurc_difference(fe, rand[ks], es, g_ev[ks], n_boot=400)}
        entry["by_tau"][str(q)] = rec
    res["by_source"][sname] = entry
    print(f"{sname}: sd {np.median(sd):.6f}", flush=True)
    for q, r in entry["by_tau"].items():
        print(f"   tau q={q}: pos {r['n_positive']} neg {r['n_negative']} "
              f"negatives_possible={r['confident_negatives_possible']} isolates {r['isolates_evaluable']}", flush=True)
json.dump(M.json_safe(res), open(OUT / "uncertainty_choice.json", "w"), indent=2, allow_nan=False)
print("wrote results/step_10d/uncertainty_choice.json", flush=True)
