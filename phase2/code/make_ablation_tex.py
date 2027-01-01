"""results/ablations/paired_tests_*.csv -> report/ablations_section.tex (table and text).

python make_ablation_tex.py           needs all 330 development sessions
python make_ablation_tex.py --draft   allow missing sessions; the text says so
"""
import sys

import pandas as pd

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

RES = ROOT / "results" / ("ablations_quick" if "--quick" in sys.argv else "ablations")
NAME = {"belief": "Belief-GLM-HMM", "belief_A": r"only $\piA$", "belief_B": r"only $\piB$",
        "hybrid": "single state ($K=1$)", "glmhmm2": "GLM-HMM with lags"}

CSV_ONLY = "--from-csv" in sys.argv               # no trial data: state mouse counts only
if not CSV_ONLY:
    from data import load_dev
    d = load_dev()
    n_ses = len(d.eid)
    n_low = int(((d.reward * d.valid).sum(1) / d.valid.sum(1) < .7).sum())
    if n_ses != 330 and "--draft" not in sys.argv:
        sys.exit(f"Only {n_ses} of 330 development sessions. Fix the download, or use --draft.")

T = {s: pd.read_csv(RES / f"paired_tests_{s}.csv").set_index(["a", "b"]) for s in ("all", "no_lowperf")}


def verdict(s, pair):
    r = T[s].loc[pair]
    if r.p_holm < .05 and r.lo > 0:
        return 1
    if r.p_holm < .05 and r.hi < 0:
        return -1
    return 0


def num(pair):
    r = T["all"].loc[pair]
    p = "p<0.001" if r.p_holm < .001 else f"p={r.p_holm:.3f}"
    return (f"(${r.diff_bits:+.4f}$ bits per trial, 95\\% interval ${r.lo:+.4f}$ to ${r.hi:+.4f}$, "
            f"Holm ${p}$, better in {100 * r.mice_better:.0f}\\% of mice)")


def compare(a, b):
    word = {1: "predicts held-out choices better than", -1: "predicts held-out choices worse than",
            0: "is not clearly different from"}[verdict("all", (a, b))]
    first = NAME[a] if a != "belief" else "the " + NAME[a]
    return f"{first[0].upper() + first[1:]} {word} {NAME[b] if b != 'belief' else 'the full model'} {num((a, b))}."


def reduced(b, what):
    v = verdict("all", ("belief", b))
    lead = {1: f"Removing {what} lowers predictive performance.", -1: f"Removing {what} improves prediction.",
            0: f"We cannot show that removing {what} changes prediction."}[v]
    return f"{lead} {compare('belief', b)}"


changed = [p for p in T["all"].index if verdict("all", p) != verdict("no_lowperf", p)]
if changed:
    sens = ("Removing low-performance sessions changes the conclusion for: "
            + "; ".join(f"{NAME[a]} against {NAME[b]}" for a, b in changed) + ".")
else:
    sens = "Removing low-performance sessions does not change the conclusion of any comparison."

rows = []
for (a, b), r in T["all"].iterrows():
    s = T["no_lowperf"].loc[(a, b)]
    rows.append(f"{NAME[a]} & {NAME[b]} & ${r.diff_bits:+.4f}$ & $[{r.lo:+.4f}, {r.hi:+.4f}]$ & "
                f"{'$<0.001$' if r.p_holm < .001 else f'{r.p_holm:.3f}'} & ${s.diff_bits:+.4f}$ \\\\")

n_all, n_cut = int(T["all"].n_mice.iloc[0]), int(T["no_lowperf"].n_mice.iloc[0])
if CSV_ONLY:
    draft, sample = "", f"{n_all} mice; this differs from the 103 development mice of Phase~2"
    low = f"sessions below 70\\% correct ({n_cut} mice remain)"
else:
    draft = "" if n_ses == 330 else f"\\textbf{{Draft: {330 - n_ses} development sessions are missing.}} "
    sample = f"{n_all} mice, {n_ses} sessions"
    low = f"the {n_low} sessions below 70\\% correct"
text = rf"""\subsection{{Which parts of the model matter?}}
{draft}We compare the two-state Belief-GLM-HMM with versions that keep only one prior, with a single-state model and with a two-state GLM-HMM that uses lag regressors. All models use the same mouse-level folds. For each mouse we take the difference in mean held-out log-likelihood ({sample}), with a bootstrap interval over mice and a Wilcoxon test, Holm-corrected over {len(T['all'])} comparisons.

\begin{{table}}[t]\centering\small
\caption{{Paired per-mouse differences in bits per trial (first minus second). The last column repeats the difference without {low}.}}\label{{tab:ablations}}
\resizebox{{\linewidth}}{{!}}{{\begin{{tabular}}{{llcccc}}\toprule
First & Second & Mean & 95\% interval & $p$ (Holm) & Without low perf.\\ \midrule
{chr(10).join(rows)}
\bottomrule
\end{{tabular}}}}\end{{table}}

\paragraph{{Each prior.}} {reduced('belief_A', r'$\piB$')} {reduced('belief_B', r'$\piA$')}

\paragraph{{Hidden states.}} {compare('belief', 'hybrid')}

\paragraph{{Priors against lags.}} {compare('belief', 'glmhmm2')}

\paragraph{{Sensitivity.}} {sens}

Parameter recovery for the jointly fitted model has not been checked, and the model has no lapse rate.
"""
(ROOT / "report" / "ablations_section.tex").write_text(text)
print(text)
