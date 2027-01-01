"""Belief-GLM-HMM, its ablations and paired tests (development mice only). Put in phase2/code.

python run_ablations.py            main run
python run_ablations.py --all-only skip the sensitivity run for now
python run_ablations.py --pilot    a random third of the mice, for a first look only
python run_ablations.py --quick    smoke test, numbers are NOT reportable
"""
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import wilcoxon

import fast
import models as M
from data import ROOT, load_dev
from run_cv import SEED, folds, hmm_inputs, loglik

fast.install()
QUICK = "--quick" in sys.argv
RESTARTS, GEM_ITERS = (1, 3) if QUICK else (6, 100)
PILOT = "--pilot" in sys.argv
OUT = ROOT / "results" / ("ablations" + ("_pilot" if PILOT else "") + ("_quick" if QUICK else ""))
MODELS = ["hybrid", "glmhmm2", "belief", "belief_A", "belief_B"]
PAIRS = [(a, b) for a in ("belief", "belief_A", "belief_B") for b in ("hybrid", "glmhmm2")]
PAIRS += [("belief", "belief_A"), ("belief", "belief_B"), ("glmhmm2", "hybrid")]


def inputs(d, theta, use):
    return np.concatenate([M.contrast_onehot(d), M.prior_inputs(d, theta, use)], -1)


def fit_belief(tr, use, seed, start=None, iters=GEM_ITERS):
    """Generalised EM: states, weights AND recursion parameters are learned together."""
    if start is None:
        theta, _ = M.fit_prior_model(tr, use)                    # starting point only
        P = M.Packed(tr, inputs(tr, theta, use))
        m = M.fit_glmhmm(P, 2, restarts=RESTARTS, seed=seed, n_iter=20 if QUICK else 300)
    else:                                                        # warm start (bootstrap)
        theta, m = start[0].copy(), start[1]
        P = M.Packed(tr, inputs(tr, theta, use))
    W, pi, A = m["W"].copy(), m["pi"], m["A"]
    free = [i for i, c in enumerate("AAB") if c in use]
    old = -np.inf
    for _ in range(iters):
        gamma, xi, ll = M.e_step(P, M.emission_loglik(P, W), pi, A)
        obj = ll - M.RIDGE / 2 * (W ** 2).sum() + np.log(A).sum() + np.log(pi).sum()
        if obj - old < 1e-6 * abs(obj):
            break
        old = obj
        pi = gamma[:, 0].sum(0) + 1
        pi /= pi.sum()
        A = xi + 1
        A /= A.sum(1, keepdims=True)
        g = gamma[P.mask]
        W = np.stack([M.fit_logistic(P.X, P.y, g[:, k], W[k], max_iter=4)[0] for k in range(2)])

        def neg_q(x):                                            # gamma fixed, recursions redone
            th = theta.copy()
            th[free] = x
            P.X = inputs(tr, th, use)[tr.scored]
            return -(g * M.emission_loglik(P, W)).sum()

        x0 = theta[free]
        simplex = np.vstack([x0, x0 + .2 * np.eye(len(x0))])
        r = minimize(neg_q, x0, method="Nelder-Mead",
                     options={"maxfev": 40, "initial_simplex": simplex})
        theta[free] = r.x
        P.X = inputs(tr, theta, use)[tr.scored]
    return theta, {"W": W, "pi": pi, "A": A}


def run(job):
    subset, f, tr_idx, te_idx = job
    ckpt = OUT / f"fold_{subset}_{f}.pkl"
    if ckpt.exists():                                            # finished before a disconnect
        return pd.read_pickle(ckpt)
    d = load_dev()
    tr, te = d.subset(tr_idx), d.subset(te_idx)
    pred, par = {}, {"subset": subset, "fold": f}

    theta, w = M.fit_prior_model(tr, "AB")                       # K = 1
    pred["hybrid"] = M.expit(inputs(te, theta, "AB")[te.scored] @ w)

    m = M.fit_glmhmm(M.Packed(tr, hmm_inputs(tr)), 2, restarts=RESTARTS, seed=SEED + f,
                     n_iter=20 if QUICK else 300)                # lags instead of priors
    pred["glmhmm2"] = M.predict_glmhmm(M.Packed(te, hmm_inputs(te)), m)

    for name, use in [("belief", "AB"), ("belief_A", "A"), ("belief_B", "B")]:
        theta, m = fit_belief(tr, use, SEED + f)
        pred[name] = M.predict_glmhmm(M.Packed(te, inputs(te, theta, use)), m)
        par[name] = {"a_rew": float(M.expit(theta[0])), "a_unrew": float(M.expit(theta[1])),
                     "h": float(.5 * M.expit(theta[2])), "W": m["W"].tolist(), "A": m["A"].tolist()}
    subj = np.repeat(te.subject, te.scored.sum(1))
    rows = pd.DataFrame({"mouse": subj, **{k: loglik(te.choice[te.scored], v) for k, v in pred.items()}})
    pd.to_pickle((subset, rows, par), ckpt)
    return subset, rows, par


def paired_tests(rows):
    mouse = rows.groupby("mouse")[MODELS].mean()                 # one value per mouse
    rng, out = np.random.default_rng(0), []
    for a, b in PAIRS:
        x = (mouse[a] - mouse[b]).to_numpy() / np.log(2)
        boot = x[rng.integers(0, len(x), (10000, len(x)))].mean(1)
        out.append({"a": a, "b": b, "n_mice": len(x), "diff_bits": x.mean(),
                    "lo": np.quantile(boot, .025), "hi": np.quantile(boot, .975),
                    "mice_better": (x > 0).mean(), "p": wilcoxon(x).pvalue})
    t = pd.DataFrame(out)
    o = np.argsort(t["p"].to_numpy())                            # Holm step-down
    t.loc[o, "p_holm"] = np.maximum.accumulate(t["p"].to_numpy()[o] * np.arange(len(o), 0, -1)).clip(max=1)
    return t


def main():
    d = load_dev()
    OUT.mkdir(parents=True, exist_ok=True)
    perf = (d.reward * d.valid).sum(1) / d.valid.sum(1)          # same definition as Phase 1
    keep = {"all": np.ones(len(d.eid), bool), "no_lowperf": perf >= .7}
    if "--all-only" in sys.argv:
        del keep["no_lowperf"]
    if PILOT:                                                    # whole mice, never cut sessions
        mice = np.unique(d.subject)
        chosen = np.random.default_rng(0).choice(mice, len(mice) // 3, replace=False)
        keep = {s: k & np.isin(d.subject, chosen) for s, k in keep.items()}
    print("low-performance sessions removed:", int((perf < .7).sum()))
    # folds are made once on ALL sessions, so every mouse stays in the same fold
    jobs = [(s, f, tr[k[tr]], te[k[te]]) for s, k in keep.items() for f, (tr, te) in enumerate(folds(d))
            if k[tr].any() and k[te].any()]                      # tiny samples can empty a fold
    with ProcessPoolExecutor(os.cpu_count()) as pool:
        done = list(pool.map(run, jobs))
    (OUT / "params.json").write_text(json.dumps([p for _, _, p in done], indent=1))
    for s in keep:
        rows = pd.concat([r for name, r, _ in done if name == s])
        t = paired_tests(rows)
        t.to_csv(OUT / f"paired_tests_{s}.csv", index=False)
        rows.groupby("mouse")[MODELS].mean().to_csv(OUT / f"per_mouse_ll_{s}.csv")
        print(f"\n== {s} ==\n", rows[MODELS].mean().round(4).to_string(), "\n", t.round(4).to_string())


if __name__ == "__main__":
    main()
