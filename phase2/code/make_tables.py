"""Write the LaTeX tables, number macros and recovery figure used by report/report.tex."""
import json
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data import ROOT, load_dev

RES, OUT = ROOT / "results", ROOT / "report"
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})


def tex(rows, name):
    text = "\n".join(" & ".join(r) + r" \\" for r in rows)
    text = re.sub(r"\$-(0\.0+)(?![0-9])", r"$\1", text)          # only a true "-0.00" loses its sign
    (OUT / name).write_text(text + "\n\\bottomrule\n")


t = pd.read_csv(RES / "baseline_table.csv")
tex([[r.model.replace("lag-n GLM", "lag-15 GLM"), f"${r.ll:.4f} \\pm {r.fold_sd:.4f}$", f"{r.bits_vs_contrast:.3f}", f"${r.ll_low:.4f}$",
      f"${r.ll_post:.4f}$", f"{r.brier:.4f}", f"{r.acc:.1f}"] for r in t.itertuples()], "tab_models.tex")

p = pd.read_csv(RES / "paired_tests.csv")
fmt = lambda v: "$<10^{-3}$" if v < 1e-3 else f"{v:.3f}"
tex([[r.a.replace("lag-n", "lag-15"), r.b.replace("lag-n", "lag-15"), f"${r.diff_bits:+.4f}$", f"$[{r.lo:+.4f},\\,{r.hi:+.4f}]$",
      f"{100 * r.mice_better:.0f}\\%", fmt(r.p_holm)] for r in p.itertuples()], "tab_tests.tex")

s = pd.read_csv(RES / "glmhmm_states.csv")
g = s.groupby(["K", "state"]).agg(["mean", "std"])
cell = lambda k, c: f"${g.loc[k, (c, 'mean')]:.2f} \\pm {g.loc[k, (c, 'std')]:.2f}$"
tex([[str(k[0]), str(k[1])] + [cell(k, c) for c in ("bias_c0", "stim_gain", "rew_lag1", "occupancy", "stay", "corr_block")]
     for k in g.index], "tab_states.tex")

r = pd.read_csv(RES / "synthetic_recovery.csv")
q = r[r["sessions"] == 330].groupby(["condition", "state", "recursion"])[["true_bayes", "true_kernel", "fit_bayes", "fit_kernel"]].agg(["mean", "std"])
rows = []
for c, k in q.index.droplevel(2).unique():
    a, b = q.loc[(c, k, "known")], q.loc[(c, k, "estimated")]
    v = lambda x, n: f"${x[(n, 'mean')]:.2f} \\pm {x[(n, 'std')]:.2f}$"
    rows.append([c if k == 1 else "", str(k), f"{a[('true_bayes', 'mean')]:.1f}", v(a, "fit_bayes"), v(b, "fit_bayes"),
                 f"{a[('true_kernel', 'mean')]:.1f}", v(a, "fit_kernel"), v(b, "fit_kernel")])
tex(rows, "tab_recovery.tex")

par = json.loads((RES / "cv_params.json").read_text())
lag = json.loads((RES / "lag_sensitivity.json").read_text())
split = pd.read_csv(RES / "split.csv")
d = load_dev()
hy, ke, ba = ([x[n] for x in par] for n in ("hybrid", "kernel", "bayes"))
rng = lambda xs, f="{:.2f}": f.format(min(xs)) + "--" + f.format(max(xs))
est = r[(r["recursion"] == "estimated") & (r["sessions"] == 330)].groupby("condition")[["a_rew", "a_unrew", "h"]].mean()
mac = {
    "DevTrials": f"{d.valid.sum():,}", "DevScored": f"{d.scored.sum():,}",
    "NoGo": f"{int((d.valid & np.isnan(d.choice)).sum()):,}",
    "TestMice": split[split.split == "test"]["subject"].nunique(), "TestSessions": (split.split == "test").sum(),
    "HyRew": rng([x["a_rew"] for x in hy], "{:.3f}"), "HyUnrew": rng([x["a_unrew"] for x in hy]), "HyH": rng([x["h"] for x in hy]),
    "HyBB": rng([x["w"][9] for x in hy]), "HyBA": rng([x["w"][10] for x in hy]),
    "KeRew": rng([x["a_rew"] for x in ke]), "KeUnrew": rng([x["a_unrew"] for x in ke]), "BaH": rng([x["h"] for x in ba], "{:.3f}"),
    "LagA": f"{lag['ll']['15']:.4f}", "LagB": f"{lag['ll']['25']:.4f}", "LagC": f"{lag['ll']['40']:.4f}",
    "LagR": f"{lag['spearman_r']:.2f}", "SynHrew": f"{est.loc['H1: state-dependent', 'a_rew']:.2f}",
    "SynHunrew": f"{est.loc['H1: state-dependent', 'a_unrew']:.2f}", "SynHh": f"{est.loc['H1: state-dependent', 'h']:.2f}",
}
(OUT / "numbers.tex").write_text("\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in mac.items()).replace(",", "{,}") + "\n")
print(json.dumps(mac, default=str, indent=1), "lag p", lag["p"])

fig, ax = plt.subplots(1, 4, figsize=(7.2, 2.0), sharey=True)
for a, c in zip(ax, r["condition"].unique()):
    x = r[(r["condition"] == c) & (r["sessions"] == 330)]
    for i, (w, col) in enumerate([("bayes", "C0"), ("kernel", "C2")]):
        for k in (1, 2):
            for j, (m, mk) in enumerate([("known", "o"), ("estimated", "x")]):
                v = x[(x["state"] == k) & (x["recursion"] == m)]
                pos = (k - 1) * 2.4 + i + j * .35
                a.plot(np.full(len(v), pos), v["fit_" + w], mk, ms=3, c=col, mew=.8, alpha=.7)
            tr = x[x["state"] == k]["true_" + w].iloc[0]
            a.plot([(k - 1) * 2.4 + i - .25, (k - 1) * 2.4 + i + .6], [tr, tr], "k-", lw=1)
    a.set_title(c, fontsize=6.5)
    a.set_xticks([.6, 3.0], ["state 1", "state 2"])
ax[0].set_ylabel("recovered weight")
h = [plt.Line2D([], [], marker="s", ls="", c=c, ms=3) for c in ("C0", "C2")] + [plt.Line2D([], [], marker=m, ls="", c=".3", ms=3) for m in "ox"]
fig.legend(h, ["Bayes weight", "kernel weight", "recursion known", "recursion estimated"], ncol=4, frameon=False, fontsize=6.5, loc="lower center")
fig.tight_layout(rect=(0, .07, 1, 1))
fig.savefig(ROOT / "figures" / "fig_recovery.pdf")
fig.savefig(ROOT / "figures" / "fig_recovery.png", dpi=150)
