"""Step 10D protocol experiment. DEVELOPMENT DATA ONLY; exploratory.

Leave-one-country-out cross-fitting over all 11 development countries. For
each fold the model is trained on 10 countries and the protocol parameters
(tau, score direction) are fitted on a calibration country drawn from those
10; the held-out country is scored once per fold.

The sealed Step 10B test partition is never read. StrandGuard is not built.
"""
import sys, json, time, numpy as np
sys.path.insert(0, "src")
from pathlib import Path
import torch
from strandxai.step10b import models as Mo, metrics as M
from strandxai.step10b.cli import _load
from strandxai.step10d import oracle as O, pilot as P, audit as A, stochastic as ST
from strandxai.step10d import estimand as E

OUT = Path("results/step_10d"); SEED = 20261105
N_POS, N_ISO = 160, 80
cohort, arrays, positions, masks = _load(Path("results/step_10b"))
y = cohort.y.astype(int); seq = arrays["sequence"]
dev = np.nonzero(cohort.mask("development"))[0]
countries = np.array([cohort.country[i] for i in dev])
uniq = sorted(set(countries))
perm = np.random.default_rng(SEED).permutation(seq.shape[1])
S, L = np.sort(perm[:N_POS]), np.sort(perm[N_POS:2*N_POS])
device = "cuda" if torch.cuda.is_available() else "cpu"
n_freq = float((seq == 4).mean())

def reliance_ops(model, X, pos):
    """One reliance matrix per intervention operator. The operator defines the estimand."""
    f = lambda s: Mo.predict_cnn(model, s, device=device, batch_size=512)
    base = f(X)
    out = {}
    m_ = np.zeros((len(X), len(pos)))
    for j, p in enumerate(pos):
        alt = X.copy(); alt[:, p] = 4
        m_[:, j] = np.abs(f(alt) - base)
    out["mask_N"] = m_
    acc = np.zeros((len(X), len(pos))); cnt = np.zeros((len(X), len(pos)))
    for b in range(4):
        for j, p in enumerate(pos):
            alt = X.copy()
            keep = X[:, p] != b
            if not keep.any(): continue
            alt[:, p] = b
            d = np.abs(f(alt) - base)
            acc[:, j] += np.where(keep, d, 0.0); cnt[:, j] += keep
    out["substitute"] = np.divide(acc, np.maximum(cnt, 1))
    return out, base

folds, ladder_all, ood_all = [], [], []
rng = np.random.default_rng(SEED)
t0 = time.time()
for held in uniq:
    tr_c = [c for c in uniq if c != held]
    cal_c = tr_c[int(rng.integers(len(tr_c)))]
    fit_c = [c for c in tr_c if c != cal_c]
    tr = np.array([i for i, c in zip(dev, countries) if c in fit_c])
    ca = np.array([i for i, c in zip(dev, countries) if c == cal_c])
    ev = np.array([i for i, c in zip(dev, countries) if c == held])
    if len(ev) < 30 or len(ca) < 30: 
        folds.append({"country": held, "note": "too few isolates"}); continue
    ca = ca[np.sort(rng.choice(len(ca), min(N_ISO, len(ca)), replace=False))]
    ev = ev[np.sort(rng.choice(len(ev), min(N_ISO, len(ev)), replace=False))]
    model, _, _ = Mo.train_cnn(Mo.CNNConfig(rc_augment=True, seed=SEED, epochs=12),
                               seq[tr], y[tr], seq[ev], y[ev], device=device)
    model.eval(); fp = ST.state_fingerprint(model)
    Xe, Xc = seq[ev], seq[ca]
    rel_e, base_e = reliance_ops(model, Xe, L)
    rel_c, _ = reliance_ops(model, Xc, L)
    relS_e, _ = reliance_ops(model, Xe, S)
    ST.assert_unchanged(model, fp)
    # OOD check on the two operators
    f = lambda s: Mo.predict_cnn(model, s, device=device, batch_size=512)
    pm = Xe.copy(); pm[:, L[0]] = 4
    ps = Xe.copy(); ps[:, L[0]] = (Xe[:, L[0]] + 1) % 4
    ood_all.append(E.ood_report(base_e, {"mask_N": f(pm), "substitute": f(ps)}, n_freq))
    # tau from CALIBRATION country only, on the pooled operator reliances
    tau = float(np.quantile(np.concatenate([v.ravel() for v in rel_c.values()]), 0.70))
    cons = E.operator_consensus_labels(rel_e, tau)
    lab, evb = cons["labels"], cons["evaluable"]
    def grads(s, mode):
        o = np.zeros((len(s), seq.shape[1]))
        for i in range(0, len(s), 128):
            x = Mo.onehot(s[i:i+128]).to(device).requires_grad_(True)
            g, = torch.autograd.grad(model(x).squeeze(-1).sum(), x)
            o[i:i+128] = ((g * x) if mode == "ixg" else g).detach().sum(1).abs().cpu().numpy()
        return o
    Ae = {"input_x_gradient": grads(Xe, "ixg"), "saliency": grads(Xe, "sal")}
    ST.assert_unchanged(model, fp)
    r2 = np.random.default_rng(SEED + 11)
    keep, errs = [], {k: [] for k in list(Ae) + ["very_strong","strong","medium","weak","random","anti"]}
    for i in range(len(Xe)):
        msk = evb[i]
        if msk.sum() < 10: continue
        li = lab[i][msk]
        if li.sum() in (0, len(li)): continue
        ql = E.quality_ladder(li, r2)
        ok = True; row = {}
        for nm, Amat in Ae.items():
            r = O.explanation_error(li, Amat[i][L][msk], seed=i)
            if not r["evaluable"]: ok = False; break
            row[nm] = r["error"]
        if not ok: continue
        for nm, v in ql.items():
            r = O.explanation_error(li, v, seed=i)
            row[nm] = r["error"] if r["evaluable"] else np.nan
        keep.append(i)
        for nm, v in row.items(): errs[nm].append(v)
    rec = {"country": held, "calibration_country": cal_c, "tau": tau,
           "n_eval": int(len(ev)), "isolates_evaluable": len(keep),
           "n_positive": cons["n_positive"], "n_negative": cons["n_negative"],
           "n_not_evaluable": cons["n_not_evaluable"],
           "fraction_evaluable": cons["fraction_evaluable"],
           "operator_rank_agreement": P.spearman(rel_e["mask_N"].ravel(), rel_e["substitute"].ravel())}
    if len(keep) >= 20:
        keep = np.array(keep)
        rec["mean_error"] = {k: float(np.nanmean(v)) for k, v in errs.items() if len(v)}
        ladder_all.append({k: float(np.nanmean(v)) for k, v in errs.items() if len(v)})
        e_ixg = np.array(errs["input_x_gradient"])
        pe = Mo.predict_cnn(model, Xe, device=device)[keep]
        feats = {"confidence": -np.abs(pe - 0.5),
                 "occlusion_on_S": np.mean([v[keep].mean(1) for v in relS_e.values()], axis=0),
                 "random": np.random.default_rng(SEED + 5).random(len(keep))}
        # direction fitted on the CALIBRATION country
        relS_c, _ = reliance_ops(model, Xc, S)
        cons_c = E.operator_consensus_labels(rel_c, tau)
        kc, ec = [], []
        Ac = grads(Xc, "ixg")
        for i in range(len(Xc)):
            msk = cons_c["evaluable"][i]
            if msk.sum() < 10: continue
            li = cons_c["labels"][i][msk]
            if li.sum() in (0, len(li)): continue
            r = O.explanation_error(li, Ac[i][L][msk], seed=i)
            if r["evaluable"]: kc.append(i); ec.append(r["error"])
        rec["calibration_isolates"] = len(kc)
        if len(kc) >= 15:
            kc, ec = np.array(kc), np.array(ec)
            pc = Mo.predict_cnn(model, Xc, device=device)[kc]
            fc = {"confidence": -np.abs(pc - 0.5),
                  "occlusion_on_S": np.mean([v[kc].mean(1) for v in relS_c.values()], axis=0)}
            rec["directions"] = {n: A.best_oriented(v, ec)["chosen"] for n, v in fc.items()}
            rec["aurc"] = {}
            for n, v in feats.items():
                sgn = 1.0 if rec.get("directions", {}).get(n, "as_is") == "as_is" else -1.0
                rec["aurc"][n] = P.risk_coverage(sgn * v, e_ixg)["aurc"]
    folds.append(rec)
    print(f"{held}: evaluable {rec.get('isolates_evaluable',0)} "
          f"opRank {rec['operator_rank_agreement']:+.3f} fracEval {rec['fraction_evaluable']:.3f}", flush=True)

res = {"seed": SEED, "design": "leave-one-country-out over 11 development countries",
       "n_token_frequency": n_freq, "folds": folds,
       "ood": {"mean_abs_shift_mask_N": float(np.mean([o["by_operator"]["mask_N"]["mean_abs_shift"] for o in ood_all])),
               "mean_abs_shift_substitute": float(np.mean([o["by_operator"]["substitute"]["mean_abs_shift"] for o in ood_all])),
               "ratio": None}}
res["ood"]["ratio"] = res["ood"]["mean_abs_shift_mask_N"] / max(res["ood"]["mean_abs_shift_substitute"], 1e-12)
if ladder_all:
    agg = {k: float(np.nanmean([d[k] for d in ladder_all if k in d])) for k in ladder_all[0]}
    res["quality_ladder"] = {"mean_error_by_level": agg,
                             "ordering": E.ladder_is_ordered(agg)}
    res["real_methods_on_ladder"] = {k: agg[k] for k in ("input_x_gradient", "saliency") if k in agg}
good = [f for f in folds if "aurc" in f]
if good:
    for n in ("confidence", "occlusion_on_S", "random"):
        vals = [f["aurc"][n] for f in good if n in f["aurc"]]
        res.setdefault("aurc_across_folds", {})[n] = {
            "mean": float(np.mean(vals)), "sd": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
            "n_folds": len(vals)}
    cv = [f["aurc"]["confidence"] - f["aurc"]["random"] for f in good]
    ov = [f["aurc"]["occlusion_on_S"] - f["aurc"]["random"] for f in good]
    res["paired_fold_differences"] = {
        "confidence_minus_random": {"mean": float(np.mean(cv)), "sd": float(np.std(cv, ddof=1)) if len(cv)>1 else 0.0,
                                     "n": len(cv), "all_negative": bool(all(v < 0 for v in cv))},
        "occlusion_minus_random": {"mean": float(np.mean(ov)), "sd": float(np.std(ov, ddof=1)) if len(ov)>1 else 0.0,
                                    "n": len(ov), "all_negative": bool(all(v < 0 for v in ov))}}
json.dump(M.json_safe(res), open(OUT / "protocol_experiment.json", "w"), indent=2, allow_nan=False)
print(f"done in {time.time()-t0:.0f}s; wrote protocol_experiment.json", flush=True)
