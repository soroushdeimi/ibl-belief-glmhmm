"""Parameter recovery: can the weights of the two priors be told apart at all?

Choices are simulated from a two-state model with KNOWN weights on the real stimulus
sequences, then refitted with EM. Two fits per data set: learning rates and hazard known,
or estimated first with the single-state hybrid (as one would do on real data).
Writes results/synthetic_recovery.csv.
"""
import os
from concurrent.futures import ProcessPoolExecutor

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
import numpy as np
import pandas as pd

import models as M
from data import ROOT, load_dev

THETA = np.array([M.logit(.10), M.logit(.25), M.logit(.04)])     # a_rew, a_unrew, h = 0.02
A = np.array([[.98, .02], [.02, .98]])
STIM = np.array([-3.2, -2.3, -1.4, -.8, 0, .8, 1.4, 2.3, 3.2])
# condition: (stimulus gain, bias, beta_Bayes, beta_kernel) for each state
CONDITIONS = {
    "H1: state-dependent": [(1.3, 0, 1.0, .3), (.4, 0, 0., 1.0)],
    "kernel only": [(1.3, 0, 0., .5), (.4, 0, 0., 1.0)],
    "equal weights": [(1.3, 0, .5, .5), (.4, 0, .5, .5)],
    "kernel only, side-biased states": [(1., -1.2, 0., .7), (1., 1.2, 0., .7)],
}
SIZES, REPS = [60, 330], 8


def simulate(d, states, rng):
    S, T = d.stim.shape
    g, b, bB, bA = np.array(states).T
    a_rew, a_unrew, h = M.expit(THETA[0]), M.expit(THETA[1]), .5 * M.expit(THETA[2])
    LB = M.logit(M.bayes_filter(d.stim, h))
    z = rng.integers(0, 2, S)
    pi = np.full(S, .5)
    choice, reward = np.empty((S, T)), np.empty((S, T))
    for t in range(T):
        eta = g[z] * STIM[d.level[:, t]] + b[z] + bB[z] * LB[:, t] + bA[z] * M.logit(pi)
        c = (rng.random(S) < M.expit(eta)).astype(float)
        r = (c == d.stim[:, t]).astype(float)
        choice[:, t], reward[:, t] = c, r
        pi = pi + np.where(r == 1, a_rew, a_unrew) * (c - pi)
        z = np.where(rng.random(S) < A[z, z], z, 1 - z)
    out = d.subset(np.arange(S))
    out.choice, out.reward = choice, reward
    out.scored = d.valid & (np.abs(d.block - .5) > .1)
    return out


def order(W):
    """Match fitted states to the truth: by stimulus gain, or by bias if gains are equal."""
    gain = W[:, 8] - W[:, 0]
    return gain, W[:, 4]


def one(job):
    name, size, rep = job
    rng = np.random.default_rng([rep, size, list(CONDITIONS).index(name)])
    d = load_dev()
    d = d.subset(rng.choice(len(d.eid), size, replace=False))
    truth = CONDITIONS[name]
    sim = simulate(d, truth, rng)
    rows = []
    theta_hat, w1 = M.fit_prior_model(sim, "AB")
    for mode, theta in [("known", THETA), ("estimated", theta_hat)]:
        X = np.concatenate([M.contrast_onehot(sim), M.prior_inputs(sim, theta, "AB")], -1)
        m = M.fit_glmhmm(M.Packed(sim, X), 2, restarts=2, seed=rep)
        gain, bias = order(m["W"])
        idx = np.argsort(bias) if truth[0][0] == truth[1][0] else np.argsort(-gain)
        for k, j in enumerate(idx):
            rows.append({"condition": name, "sessions": size, "rep": rep, "recursion": mode, "state": k + 1,
                         "true_bayes": truth[k][2], "true_kernel": truth[k][3],
                         "fit_bayes": m["W"][j, 9], "fit_kernel": m["W"][j, 10],
                         "a_rew": M.expit(theta[0]), "a_unrew": M.expit(theta[1]),
                         "h": .5 * M.expit(theta[2]), "stay": m["A"][j, j],
                         "single_bayes": w1[9], "single_kernel": w1[10]})
    return rows


def main():
    jobs = [(c, s, r) for s in SIZES[::-1] for c in CONDITIONS for r in range(REPS)]
    with ProcessPoolExecutor(8) as pool:
        rows = [r for rs in pool.map(one, jobs) for r in rs]
    df = pd.DataFrame(rows)
    df.to_csv(ROOT / "results" / "synthetic_recovery.csv", index=False)
    print(df.groupby(["condition", "sessions", "recursion", "state"])[
        ["true_bayes", "fit_bayes", "true_kernel", "fit_kernel", "a_rew", "a_unrew", "h"]].mean().round(2).to_string())


if __name__ == "__main__":
    main()
