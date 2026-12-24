"""5-fold cross-validation grouped by mouse for all baselines (development mice only).

Everything that is learned or tuned (weights, learning rates, hazard, number of lags,
number of states) uses the training mice of the fold. Writes results/cv_predictions.npz
(out-of-fold P(right) per scored trial) and results/cv_params.json.
"""
import json
import os
from concurrent.futures import ProcessPoolExecutor

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
import numpy as np
from sklearn.model_selection import GroupKFold

import models as M
from data import ROOT, load_dev

N_FOLDS, SEED = 5, 0
LAGS = [1, 3, 5, 10, 15]
STATES = [2, 3]


def loglik(y, p):
    return np.log(np.where(y == 1, p, 1 - p))


def folds(d):
    idx = np.arange(len(d.eid))
    return list(GroupKFold(N_FOLDS).split(idx, groups=d.subject))


def hmm_inputs(d):
    """Ashwood-style inputs: stimulus, bias (inside the one-hot), previous choice x outcome."""
    return np.concatenate([M.contrast_onehot(d), M.lagged(d, 1)], -1)


def logistic_predict(tr, te, make):
    w, _ = M.fit_logistic(make(tr)[tr.scored], tr.choice[tr.scored])
    return M.expit(make(te)[te.scored] @ w), w


def run_fold(job):
    f, tr_idx, te_idx = job
    d = load_dev()
    tr, te = d.subset(tr_idx), d.subset(te_idx)
    rng = np.random.default_rng(SEED + f)
    mice = np.unique(tr.subject)
    val_mice = rng.choice(mice, len(mice) // 5, replace=False)      # inner validation mice
    inner_val = np.isin(tr.subject, val_mice)
    fit, val = tr.subset(~inner_val), tr.subset(inner_val)
    y_val = val.choice[val.scored]
    pred, par = {}, {"fold": f, "train_mice": len(mice), "val_mice": len(np.unique(te.subject))}

    pred["contrast"], w = logistic_predict(tr, te, M.contrast_onehot)
    pred["lag1"], w = logistic_predict(tr, te, hmm_inputs)
    par["lag1_w"] = w.tolist()

    def with_lags(n):
        return lambda x: np.concatenate([M.contrast_onehot(x), M.lagged(x, n)], -1)
    par["lag_inner_ll"] = {n: float(loglik(y_val, logistic_predict(fit, val, with_lags(n))[0]).mean())
                           for n in LAGS}
    par["n_lags"] = max(par["lag_inner_ll"], key=par["lag_inner_ll"].get)
    pred["lagN"], w = logistic_predict(tr, te, with_lags(par["n_lags"]))
    par["lagN_w"] = w.tolist()

    for name, use in [("bayes", "B"), ("kernel", "A"), ("hybrid", "AB")]:
        theta, w = M.fit_prior_model(tr, use)
        X = np.concatenate([M.contrast_onehot(te), M.prior_inputs(te, theta, use)], -1)
        pred[name] = M.expit(X[te.scored] @ w)
        par[name] = {"a_rew": float(M.expit(theta[0])), "a_unrew": float(M.expit(theta[1])),
                     "h": float(.5 * M.expit(theta[2])), "w": w.tolist()}

    P_fit, P_val = M.Packed(fit, hmm_inputs(fit)), M.Packed(val, hmm_inputs(val))
    P_tr, P_te = M.Packed(tr, hmm_inputs(tr)), M.Packed(te, hmm_inputs(te))
    par["hmm_inner_ll"] = {}
    for K in STATES:
        inner = M.fit_glmhmm(P_fit, K, restarts=3, seed=SEED + f)
        par["hmm_inner_ll"][K] = float(loglik(y_val, M.predict_glmhmm(P_val, inner)).mean())
        m = M.fit_glmhmm(P_tr, K, restarts=6, seed=SEED + f)
        pred[f"glmhmm{K}"] = M.predict_glmhmm(P_te, m)
        gamma, _, _ = M.e_step(P_te, M.emission_loglik(P_te, m["W"]), m["pi"], m["A"])
        pred[f"gamma{K}"] = gamma[P_te.mask]
        par[f"glmhmm{K}"] = {"W": m["W"].tolist(), "A": m["A"].tolist(), "pi": m["pi"].tolist(),
                             "iterations": len(m["trace"]), "restarts": np.array(m["restart_objectives"]).tolist()}
    return te_idx, pred, par


def main():
    d = load_dev()
    jobs = [(f, tr, te) for f, (tr, te) in enumerate(folds(d))]
    with ProcessPoolExecutor(N_FOLDS) as pool:
        done = list(pool.map(run_fold, jobs))
    out = {}
    fold = np.zeros(d.scored.shape, int)
    for f, (te, pred, _) in enumerate(done):
        fold[te] = f
        mask = np.zeros_like(d.scored)
        mask[te] = d.scored[te]
        for k, v in pred.items():
            full = out.setdefault(k, np.full(d.scored.shape + v.shape[1:], np.nan))
            full[mask] = v
    out = {k: v[d.scored] for k, v in out.items()}
    np.savez_compressed(ROOT / "results" / "cv_predictions.npz", fold=fold[d.scored], **out)
    (ROOT / "results" / "cv_params.json").write_text(json.dumps([p for _, _, p in done], indent=1))
    y = d.choice[d.scored]
    for k, v in out.items():
        if v.ndim == 1:
            print(f"{k:10s} {loglik(y, v).mean():.4f}")


if __name__ == "__main__":
    main()
