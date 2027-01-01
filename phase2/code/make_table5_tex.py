"""results/table5/*.csv -> report/tab_belief_states.tex and report/numbers_belief.tex."""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RES, REP = ROOT / "results" / "table5", ROOT / "report"

t = pd.read_csv(RES / "table5.csv", header=[0, 1], skiprows=lambda i: i == 2, index_col=[0, 1])
q = pd.read_csv(RES / "bootstrap.csv").set_index("quantity")
n_boot = len(list(RES.glob("boot[0-9]*.pkl")))

cols = ["bias", "gain", "beta_B", "beta_A", "occupancy", "stay", "corr_block"]
rows = []
for model, short in [("GLM-HMM (Phase 2)", "GLM-HMM"), ("Belief-GLM-HMM", "Belief-GLM-HMM")]:
    for k in (1, 2):
        r = t.loc[(model, k)]
        cells = ["--" if pd.isna(r[c, "mean"]) else f"${r[c, 'mean']:.{d}f} \\pm {r[c, 'std']:.{d}f}$" for c in cols for d in [3 if c == "stay" else 2]]
        rows.append(" & ".join([short, str(k)] + cells) + r" \\")
(REP / "tab_belief_states.tex").write_text("\n".join(rows) + "\n\\bottomrule\n")

# the paragraph's wording depends on these, so stop if a new run changes them
bel = t.loc["Belief-GLM-HMM"]
assert bel.loc[1, ("gain", "mean")] > bel.loc[2, ("gain", "mean")]
assert q.lo["gain, higher-gain minus other"] > 0
assert q.lo["beta_B, higher-gain minus other"] < 0 < q.hi["beta_B, higher-gain minus other"]
assert q.lo["abs bias, higher-gain minus other"] < 0 < q.hi["abs bias, higher-gain minus other"]
assert q.lo["beta_B - beta_A, state 1"] > 0 and q.lo["beta_B - beta_A, state 2"] > 0


def ci(name):
    r = q.loc[name]
    return f"${r.estimate:.2f}$ (95\\% interval ${r.lo:.2f}$ to ${r.hi:.2f}$)"


glm = t.loc["GLM-HMM (Phase 2)"]
macros = {
    "BelGain": ci("gain, higher-gain minus other"),
    "BelBayes": ci("beta_B, higher-gain minus other"),
    "BelBias": ci("abs bias, higher-gain minus other"),
    "BelDiffOne": ci("beta_B - beta_A, state 1"),
    "BelDiffTwo": ci("beta_B - beta_A, state 2"),
    "BelCorr": f"{bel[('corr_block', 'mean')].abs().max():.2f}",
    "GlmCorr": f"{glm[('corr_block', 'mean')].abs().max():.2f}",
    "BelRatioOne": f"{bel.loc[1, ('beta_B', 'mean')] / bel.loc[1, ('gain', 'mean')]:.2f}",
    "BelRatioTwo": f"{bel.loc[2, ('beta_B', 'mean')] / bel.loc[2, ('gain', 'mean')]:.2f}",
    "BelBoot": str(n_boot),
}
(REP / "numbers_belief.tex").write_text("".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in macros.items()))
print(f"wrote 2 files; bootstrap refits found: {n_boot}")
