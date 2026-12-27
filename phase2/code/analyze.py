"""Tables, paired tests and figures from results/cv_predictions.npz and synthetic_recovery.csv."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

import models as M
from data import LEVELS, ROOT, load_dev

RES, FIG = ROOT / "results", ROOT / "figures"
NAMES = {"contrast": "contrast only", "bayes": "Bayes filter", "kernel": "action kernel",
         "hybrid": "single-state hybrid", "lag1": "lag-1 GLM (K=1)", "lagN": "lag-n GLM",
         "glmhmm2": "GLM-HMM (K=2)", "glmhmm3": "GLM-HMM (K=3)"}
PAIRS = [("hybrid", "kernel"), ("hybrid", "bayes"), ("glmhmm2", "lag1"), ("glmhmm3", "glmhmm2"),
         ("glmhmm2", "hybrid"), ("glmhmm3", "hybrid"), ("lagN", "hybrid"), ("glmhmm3", "lagN")]
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})


def main():
    d, z = load_dev(), np.load(RES / "cv_predictions.npz")
    s = d.scored
    y = d.choice[s]
    sess = np.broadcast_to(np.arange(len(d.eid))[:, None], s.shape)[s]
    df = pd.DataFrame({"mouse": d.subject[sess], "sess": sess, "fold": z["fold"], "y": y,
                       "c": LEVELS[d.level[s]], "since": d.since_switch[s],
                       "block_right": (d.block[s] < .5).astype(int), "rt": d.rt[s]})
    for k in NAMES:
        df["ll_" + k] = np.log(np.where(y == 1, z[k], 1 - z[k]))
        df["br_" + k] = (y - z[k]) ** 2
        df["ac_" + k] = (z[k] > .5) == y
    low, post = df["c"].abs() <= .0625, df["since"] < 10

    rows = []
    for k, name in NAMES.items():
        f = df.groupby("fold")["ll_" + k].mean()
        rows.append({"model": name, "ll": df["ll_" + k].mean(), "fold_sd": f.std(ddof=1),
                     "bits_vs_contrast": (df["ll_" + k] - df["ll_contrast"]).mean() / np.log(2),
                     "ll_low": df.loc[low, "ll_" + k].mean(), "ll_post": df.loc[post, "ll_" + k].mean(),
                     "brier": df["br_" + k].mean(), "acc": df["ac_" + k].mean() * 100})
    table = pd.DataFrame(rows)
    table.to_csv(RES / "baseline_table.csv", index=False)
    print(table.round(4).to_string())

    # paired differences: one value per mouse, bootstrap over mice, Wilcoxon + Holm
    mouse = df.groupby("mouse")[["ll_" + k for k in NAMES]].mean()
    rng, tests = np.random.default_rng(0), []
    for a, b in PAIRS:
        x = (mouse["ll_" + a] - mouse["ll_" + b]).to_numpy() / np.log(2)
        boot = x[rng.integers(0, len(x), (5000, len(x)))].mean(1)
        tests.append({"a": NAMES[a], "b": NAMES[b], "diff_bits": x.mean(), "lo": np.quantile(boot, .025),
                      "hi": np.quantile(boot, .975), "mice_better": (x > 0).mean(), "p": wilcoxon(x).pvalue})
    tests = pd.DataFrame(tests)
    o = np.argsort(tests["p"].to_numpy())
    adj = np.maximum.accumulate(tests["p"].to_numpy()[o] * np.arange(len(o), 0, -1)).clip(max=1)
    tests.loc[o, "p_holm"] = adj
    tests.to_csv(RES / "paired_tests.csv", index=False)
    print(tests.to_string(float_format=lambda v: f"{v:.4g}"))

    # what do the GLM-HMM states mean? weights and their relation to the hidden block
    par = json.loads((RES / "cv_params.json").read_text())
    out = []
    for K in (2, 3):
        g = z[f"gamma{K}"]
        for p in par:
            W, A = np.array(p[f"glmhmm{K}"]["W"]), np.array(p[f"glmhmm{K}"]["A"])
            m = df["fold"].to_numpy() == p["fold"]
            for r, k in enumerate(np.argsort(W[:, 4])):
                fast = df["rt"].to_numpy()[m] < .08
                out.append({"K": K, "fold": p["fold"], "state": r + 1, "bias_c0": W[k, 4],
                            "stim_gain": W[k, 8] - W[k, 0], "rew_lag1": W[k, 9], "unrew_lag1": W[k, 10],
                            "stay": A[k, k], "occupancy": g[m, k].mean(),
                            "corr_block": np.corrcoef(g[m, k], df["block_right"].to_numpy()[m])[0, 1],
                            "fast_moves": (g[m, k] * fast).sum() / g[m, k].sum()})
    st = pd.DataFrame(out)
    st.to_csv(RES / "glmhmm_states.csv", index=False)
    print(st.groupby(["K", "state"]).agg(["mean", "std"]).drop(columns="fold").round(2).T.to_string())

    for p in par:
        print(p["fold"], p["n_lags"], {k: round(v, 4) for k, v in p["lag_inner_ll"].items()},
              {k: round(v, 4) for k, v in p["hmm_inner_ll"].items()},
              {n: {q: np.round(p[n][q], 3) for q in ("a_rew", "a_unrew", "h")} | {"beta": np.round(p[n]["w"][9:], 2).tolist()}
               for n in ("bayes", "kernel", "hybrid")})

    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.2))
    show = {"kernel": "C2", "bayes": "C0", "hybrid": "k", "glmhmm2": "C1", "lagN": "C4"}
    calibration = {}
    print("Expected calibration error (10 equal-width probability bins)")
    for k in [*show, "glmhmm3"]:
        probability = z[k]
        bins = np.minimum((probability * 10).astype(int), 9)
        groups = pd.DataFrame({"predicted": probability, "observed": y}).groupby(bins)
        means = groups.mean()
        calibration[k] = means
        ece = np.average((means["predicted"] - means["observed"]).abs(), weights=groups.size())
        print(f"{NAMES[k]:20s} {ece:.6f}")

    for k, col in show.items():
        dl = (df["ll_" + k] - df["ll_contrast"]) / np.log(2)
        a = dl.groupby(df["c"].abs()).mean()
        ax[0].plot(range(len(a)), a, "o-", ms=2.5, lw=1, c=col, label=NAMES[k])
        a = dl.groupby((df["since"] // 5 * 5).clip(upper=60)).mean()
        ax[1].plot(a.index, a, lw=1, c=col)
        means = calibration[k]
        ax[2].plot(means["predicted"], means["observed"], "o-", ms=2, lw=.8, c=col)
    ax[0].set_xticks(range(5), ["0", "6.25", "12.5", "25", "100"])
    ax[0].set(xlabel="|contrast| (%)", ylabel="gain over contrast (bits/trial)")
    ax[1].set(xlabel="trials since block switch", ylabel="gain (bits/trial)")
    ax[1].axhline(0, c=".7", lw=.6)
    ax[2].plot([0, 1], [0, 1], c=".7", lw=.6)
    ax[2].set(xlabel="predicted P(right)", ylabel="observed")
    ax[0].legend(frameon=False, fontsize=6)
    fig.tight_layout()
    fig.savefig(FIG / "fig_errors.pdf")
    fig.savefig(FIG / "fig_errors.png", dpi=150)


if __name__ == "__main__":
    main()
