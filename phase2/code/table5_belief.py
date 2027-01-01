"""Table 5 for the Belief-GLM-HMM, mouse bootstrap and a draft paragraph. Put in phase2/code.

python table5_belief.py             5 folds + full fit + 200 bootstrap refits
python table5_belief.py --boot=50   fewer refits (first look)
python table5_belief.py --quick     smoke test, numbers are NOT reportable
"""
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from run_ablations import QUICK, fit_belief, inputs          # also sets threads and fast loops
import models as M
from data import ROOT, load_dev
from run_cv import SEED, folds

N_BOOT = next((int(a.split("=")[1]) for a in sys.argv if a.startswith("--boot=")), 4 if QUICK else 200)
OUT = ROOT / "results" / ("table5_quick" if QUICK else "table5")
COLS = ["bias", "gain", "beta_B", "beta_A", "occupancy", "stay", "corr_block"]


def align(W, ref):
    """State order that best matches the reference weights, so labels mean the same in every fit."""
    return [0, 1] if ((W - ref) ** 2).sum() <= ((W[::-1] - ref) ** 2).sum() else [1, 0]


def weights(W):
    return {"bias": W[:, 4], "gain": W[:, 8] - W[:, 0], "beta_B": W[:, 9], "beta_A": W[:, 10]}


def cached(name, make):
    f = OUT / f"{name}.pkl"
    if f.exists():
        return pd.read_pickle(f)
    out = make()
    pd.to_pickle(out, f)
    return out


def fold_job(job):
    f, tr, te = job

    def make():
        d = load_dev()
        theta, m = fit_belief(d.subset(tr), "AB", SEED + f)
        t = d.subset(te)
        P = M.Packed(t, inputs(t, theta, "AB"))
        gamma = M.e_step(P, M.emission_loglik(P, m["W"]), m["pi"], m["A"])[0][P.mask]  # as in Phase 2
        right = (t.block[t.scored] < .5).astype(float)
        return {"W": m["W"], "A": m["A"], "occupancy": gamma.mean(0),
                "corr_block": np.array([np.corrcoef(gamma[:, k], right)[0, 1] for k in range(2)])}
    return cached(f"fold{f}", make)


def boot_job(job):
    b, start = job

    def make():
        d = load_dev()
        mice = np.unique(d.subject)
        draw = np.random.default_rng(1000 + b).choice(mice, len(mice))
        idx = np.concatenate([np.flatnonzero(d.subject == s) for s in draw])
        _, m = fit_belief(d.subset(idx), "AB", SEED, start=start, iters=2 if QUICK else 40)
        return weights(m["W"][align(m["W"], start[1]["W"])])
    return cached(f"boot{b}", make)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    d = load_dev()
    theta, full = cached("full", lambda: fit_belief(d, "AB", SEED))
    order = np.argsort(full["W"][:, 4])                        # state 1 = lower bias, as in Phase 2
    full = {"W": full["W"][order], "pi": full["pi"][order], "A": full["A"][order][:, order]}

    with ProcessPoolExecutor(os.cpu_count()) as pool:
        fold = list(pool.map(fold_job, [(f, tr, te) for f, (tr, te) in enumerate(folds(d))]))
        boot = list(pool.map(boot_job, [(b, (theta, full)) for b in range(N_BOOT)]))

    rows = []
    for f, r in enumerate(fold):
        o = align(r["W"], full["W"])
        v = weights(r["W"][o]) | {"stay": np.diag(r["A"])[o], "occupancy": r["occupancy"][o],
                                  "corr_block": r["corr_block"][o]}
        rows += [{"model": "Belief-GLM-HMM", "fold": f, "state": k + 1, **{c: v[c][k] for c in COLS}}
                 for k in range(2)]
    old = pd.read_csv(ROOT / "results" / "glmhmm_states.csv").query("K == 2")
    old = old.rename(columns={"bias_c0": "bias", "stim_gain": "gain"}).assign(model="GLM-HMM (Phase 2)")
    both = pd.concat([pd.DataFrame(rows), old])
    table = both.groupby(["model", "state"])[[c for c in COLS if c in both]].agg(["mean", "std"])
    table.to_csv(OUT / "table5.csv")
    print(table.round(2).T.to_string())

    est = weights(full["W"])
    B = {k: np.array([x[k] for x in boot]) for k in est}
    hi_k = int(np.argmax(est["gain"]))                          # candidate engaged state
    lo_k = 1 - hi_k
    stats = {f"beta_B - beta_A, state {k + 1}": (est["beta_B"][k] - est["beta_A"][k], B["beta_B"][:, k] - B["beta_A"][:, k])
             for k in (0, 1)}
    for name, key in [("gain", "gain"), ("beta_B", "beta_B")]:
        stats[f"{name}, higher-gain minus other"] = (est[key][hi_k] - est[key][lo_k], B[key][:, hi_k] - B[key][:, lo_k])
    stats["abs bias, higher-gain minus other"] = (abs(est["bias"][hi_k]) - abs(est["bias"][lo_k]),
                                                   abs(B["bias"][:, hi_k]) - abs(B["bias"][:, lo_k]))
    ci = pd.DataFrame([{"quantity": n, "estimate": e, "lo": np.quantile(x, .025), "hi": np.quantile(x, .975),
                        "share_above_0": (x > 0).mean()} for n, (e, x) in stats.items()])
    ci.to_csv(OUT / "bootstrap.csv", index=False)
    print(ci.round(3).to_string(index=False))

    q = ci.set_index("quantity")

    def say(n):
        r = q.loc[n]
        return f"{r.estimate:+.2f} [95% CI {r.lo:+.2f}, {r.hi:+.2f}]"
    gain, bayes, bias = (q.loc[n] for n in ("gain, higher-gain minus other", "beta_B, higher-gain minus other",
                                            "abs bias, higher-gain minus other"))
    if gain.lo > 0 and bias.hi < 0 and bayes.lo > 0:
        verdict = "Yes: one state has higher stimulus gain, less side bias and a larger Bayes weight."
    elif gain.lo > 0 and bias.hi < 0:
        verdict = ("Partly: an engaged-like state (higher gain, less bias) remains, "
                   "but we cannot show that its Bayes weight is larger.")
    else:
        verdict = "No: the data do not show a state with both higher stimulus gain and less side bias."
    text = (f"{verdict} State {hi_k + 1} minus state {lo_k + 1}: stimulus gain {say('gain, higher-gain minus other')}, "
            f"absolute bias {say('abs bias, higher-gain minus other')}, Bayes weight {say('beta_B, higher-gain minus other')}. "
            f"Bayes minus kernel weight is {say('beta_B - beta_A, state 1')} in state 1 and "
            f"{say('beta_B - beta_A, state 2')} in state 2. Intervals come from {N_BOOT} refits on resampled "
            "development mice. Parameter recovery for the joint fit has not yet been checked.\n")
    (OUT / "paragraph.md").write_text(text)
    print("\n" + text)


if __name__ == "__main__":
    main()
