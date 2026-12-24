"""Phase-1 data inspection for the IBL Brain-Wide-Map behavioural data.

Reads data/bwm_trials.parquet (made by fetch_trials.py) and writes
results/inspection_summary.json plus the figures used in the proposal.

Run:  python fetch_trials.py && python inspect_data.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "bwm_trials.parquet"
RES = ROOT / "results"
FIG = ROOT / "figures"
HAZARD = 0.02          # task's generative block-switch rate (1 / mean block length), fixed
N_LAGS = 5
RNG = np.random.default_rng(0)

RES.mkdir(exist_ok=True)
FIG.mkdir(exist_ok=True)
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})


# ---------------------------------------------------------------- derived variables
def add_task_variables(df):
    df = df.copy()
    cl = df["contrastLeft"].fillna(0.0)
    cr = df["contrastRight"].fillna(0.0)
    df["signed_contrast"] = cr - cl
    df["stim_right"] = df["contrastRight"].notna().astype(int)
    df["nogo"] = df["choice"] == 0
    # IBL convention: choice = -1 is the wheel turn that is correct for a right-side stimulus.
    df["choice_right"] = (df["choice"] == -1).astype(float)
    df.loc[df["nogo"], "choice_right"] = np.nan
    df["rewarded"] = (df["feedbackType"] == 1).astype(int)
    df["rt"] = df["firstMovement_times"] - df["stimOn_times"]
    return df


def bayes_prior(stim_right, hazard=HAZARD):
    """P(next stimulus right | past stimulus sides) for a two-state hidden block (0.8 / 0.2)."""
    p_high = 0.5                      # P(block = right-biased) before trial 0
    out = np.empty(len(stim_right))
    for t, s in enumerate(stim_right):
        p_high = (1 - hazard) * p_high + hazard * (1 - p_high)     # block may have flipped
        out[t] = 0.8 * p_high + 0.2 * (1 - p_high)                 # prior before seeing s_t
        like_high = 0.8 if s else 0.2
        like_low = 0.2 if s else 0.8
        p_high = like_high * p_high / (like_high * p_high + like_low * (1 - p_high))
    return out


def action_kernel(choice_right, alpha):
    """Leaky average of past choices; no-go trials leave the estimate unchanged."""
    pi = 0.5
    out = np.empty(len(choice_right))
    for t, a in enumerate(choice_right):
        out[t] = pi
        if not np.isnan(a):
            pi = pi + alpha * (a - pi)
    return out


def add_history(df, alpha_ak=0.2):
    parts = []
    for _, s in df.groupby("eid", sort=False):
        s = s.sort_values("trial").copy()
        s["pi_bayes"] = bayes_prior(s["stim_right"].to_numpy())
        s["pi_ak"] = action_kernel(s["choice_right"].to_numpy(), alpha_ak)
        a = s["choice_right"].fillna(0.5).to_numpy() * 2 - 1        # +1 right, -1 left, 0 no-go
        r = s["rewarded"].to_numpy()
        for k in range(1, N_LAGS + 1):
            a_k = np.r_[np.zeros(k), a[:-k]]
            r_k = np.r_[np.zeros(k), r[:-k]]
            s[f"rew_lag{k}"] = a_k * r_k
            s[f"unrew_lag{k}"] = a_k * (1 - r_k)
        block = s["probabilityLeft"].to_numpy()
        switch = np.r_[True, block[1:] != block[:-1]]
        block_id = np.cumsum(switch)
        s["trials_since_switch"] = s.groupby(block_id).cumcount().to_numpy()
        s["block_id"] = block_id
        parts.append(s)
    return pd.concat(parts, ignore_index=True)


def logit(p):
    p = np.clip(p, 1e-3, 1 - 1e-3)
    return np.log(p / (1 - p))


# ---------------------------------------------------------------- baseline comparison
def contrast_onehot(sc):
    levels = np.array([-1, -.25, -.125, -.0625, 0, .0625, .125, .25, 1])
    idx = np.abs(sc.to_numpy()[:, None] - levels[None]).argmin(1)
    return np.eye(len(levels))[idx][:, 1:]          # drop one level (intercept is separate)


def design(d, terms):
    cols = [contrast_onehot(d["signed_contrast"])] if "contrast" in terms else []
    if "block" in terms:
        cols.append((d["probabilityLeft"].to_numpy() < 0.5).astype(float)[:, None])
    if "history" in terms:
        cols.append(d[[f"{p}_lag{k}" for p in ("rew", "unrew") for k in range(1, N_LAGS + 1)]].to_numpy())
    if "pi_bayes" in terms:
        cols.append(logit(d["pi_bayes"].to_numpy())[:, None])
    if "pi_ak" in terms:
        cols.append(logit(d["pi_ak"].to_numpy())[:, None])
    if not cols:
        return np.zeros((len(d), 1))
    return np.hstack(cols)


MODELS = {
    "intercept only": [],
    "contrast": ["contrast"],
    "contrast + block (oracle)": ["contrast", "block"],
    "contrast + lagged history": ["contrast", "history"],
    "contrast + Bayes prior": ["contrast", "pi_bayes"],
    "contrast + action kernel": ["contrast", "pi_ak"],
    "contrast + Bayes + kernel": ["contrast", "pi_bayes", "pi_ak"],
}


def compare_baselines(d, n_splits=5):
    y = d["choice_right"].to_numpy().astype(int)
    groups = d["subject"].to_numpy()       # split by mouse: no animal is in both train and test
    rows = []
    for name, terms in MODELS.items():
        X = design(d, terms)
        ll, acc, ll_low = [], [], []
        for tr, te in GroupKFold(n_splits).split(X, y, groups):
            m = LogisticRegression(C=1e4, max_iter=2000).fit(X[tr], y[tr])
            p = np.clip(m.predict_proba(X[te])[:, 1], 1e-9, 1 - 1e-9)
            ll_t = y[te] * np.log(p) + (1 - y[te]) * np.log(1 - p)
            ll.append(ll_t.mean())
            acc.append(((p > .5) == y[te]).mean())
            low = np.abs(d["signed_contrast"].to_numpy()[te]) <= 0.0625
            ll_low.append(ll_t[low].mean())
        rows.append({"model": name, "heldout_ll_per_trial": float(np.mean(ll)),
                     "heldout_ll_sd": float(np.std(ll)), "accuracy": float(np.mean(acc)),
                     "heldout_ll_low_contrast": float(np.mean(ll_low))})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- figures
def fig_overview(df, sess):
    fig, ax = plt.subplots(1, 4, figsize=(7.2, 1.8))
    ax[0].hist(sess["n_trials"], bins=30, color="0.4")
    ax[0].set(xlabel="trials per session", ylabel="sessions")
    rt = df["rt"].dropna()
    ax[1].hist(np.log10(rt[rt > 0]).clip(-2, 2), bins=np.linspace(-2, 2, 61), color="0.4")
    ax[1].axvline(np.log10(0.08), ls="--", c="C3", lw=.8)
    ax[1].axvline(np.log10(60), ls="--", c="C3", lw=.8)
    ax[1].set(xlabel="log10 RT (s)", ylabel="trials")
    bl = df[df["probabilityLeft"] != 0.5].groupby(["eid", "block_id"]).size()
    ax[2].hist(bl, bins=np.arange(0, 110, 4), color="0.4")
    ax[2].set(xlabel="biased block length (trials)", ylabel="blocks")
    cc = df["signed_contrast"].round(4).value_counts().sort_index()
    ax[3].bar(range(len(cc)), cc.values, color="0.4")
    ax[3].set_xticks(range(len(cc)), [f"{v:g}" for v in cc.index], rotation=90)
    ax[3].set(xlabel="signed contrast", ylabel="trials")
    fig.tight_layout()
    fig.savefig(FIG / "fig_overview.pdf")
    plt.close(fig)


def fig_psychometric(d):
    fig, ax = plt.subplots(1, 2, figsize=(5.4, 2.1))
    for pl, col, lab in [(0.2, "C0", "P(left)=0.2"), (0.8, "C3", "P(left)=0.8"), (0.5, "0.5", "unbiased")]:
        s = d[np.isclose(d["probabilityLeft"], pl)]
        g = s.groupby(s["signed_contrast"].round(4))["choice_right"].agg(["mean", "sem"])
        ax[0].errorbar(g.index, g["mean"], g["sem"], color=col, marker="o", ms=2.5, lw=1, label=lab)
    ax[0].set(xlabel="signed contrast (right +)", ylabel="P(choose right)")
    ax[0].legend(frameon=False, fontsize=6)
    g = d.groupby("trials_since_switch").apply(
        lambda s: pd.Series({"bayes": np.corrcoef(s["pi_bayes"], s["prev_choice"])[0, 1]
                             if s["prev_choice"].std() > 0 else np.nan,
                             "ak": np.corrcoef(s["pi_bayes"], s["pi_ak"])[0, 1]}))
    g = g.loc[:60]
    ax[1].plot(g.index, g["ak"], c="C2", label=r"corr($\pi^B$, $\pi^{AK}$)")
    ax[1].plot(g.index, g["bayes"], c="C1", label=r"corr($\pi^B$, $a_{t-1}$)")
    ax[1].set(xlabel="trials since block switch", ylabel="Pearson r", ylim=(0, 1))
    ax[1].legend(frameon=False, fontsize=6)
    fig.tight_layout()
    fig.savefig(FIG / "fig_psychometric_collinearity.pdf")
    plt.close(fig)


# ---------------------------------------------------------------- LaTeX export
def write_latex(summary, base):
    """Numbers quoted in the proposal are generated here, so the text cannot drift from the data."""
    pct = lambda x: f"{100 * x:.1f}\\%"
    macros = {
        "NSessions": f"{summary['n_sessions']}", "NMice": f"{summary['n_subjects']}",
        "NLabs": f"{summary['n_labs']}", "NTrials": f"{summary['n_trials']:,}".replace(",", "{,}"),
        "NBiased": f"{summary['n_biased_trials_analysed']:,}".replace(",", "{,}"),
        "TrialsMedian": f"{summary['trials_per_session_median']:.0f}",
        "TrialsMin": f"{summary['trials_per_session_range'][0]}",
        "TrialsMax": f"{summary['trials_per_session_range'][1]}",
        "SessPerMouseMax": f"{summary['sessions_per_subject_max']}",
        "SessPerMouseMedian": f"{summary['sessions_per_subject_median']:.0f}",
        "NoGo": pct(summary["nogo_fraction"]), "ChoiceRight": pct(summary["choice_right_fraction"]),
        "RewardRate": pct(summary["reward_rate"]),
        "RewardZero": pct(summary["reward_rate_zero_contrast"]),
        "RewardFull": pct(summary["reward_rate_full_contrast"]),
        "ZeroFrac": pct(summary["zero_contrast_fraction"]),
        "LowFrac": pct(summary["low_contrast_fraction_le_0.0625"]),
        "RTMedian": f"{1000 * summary['rt_median_s']:.0f}",
        "RTNaN": pct(summary["rt_nan_fraction"]), "RTFast": pct(summary["rt_lt_0.08_fraction"]),
        "FirstMoveMissing": pct(summary["missing_fraction"]["firstMovement_times"]),
        "StimOnMissing": pct(summary["missing_fraction"]["stimOn_times"]),
        "SessLowPerf": f"{summary['session_perf_lt_0.7']}",
        "BlockMedian": f"{summary['biased_block_length_median']:.0f}",
        "BlockMean": f"{summary['biased_block_length_mean']:.1f}",
        "StimOnBlock": pct(summary["stim_on_block_side_fraction"]),
        "ZeroMatchBlock": pct(summary["zero_contrast_choice_matches_block"]),
        "CorrBA": f"{summary['corr_logit_bayes_vs_logit_ak']:.2f}",
        "CorrBPrev": f"{summary['corr_bayes_vs_prev_choice']:.2f}",
        "CorrBBlock": f"{summary['corr_bayes_vs_block']:.2f}",
        "CorrABlock": f"{summary['corr_ak_vs_block']:.2f}",
        "Dissoc": pct(summary["dissociation_trial_fraction"]),
        "DissocEarly": pct(summary["dissociation_fraction_first10_after_switch"]),
        "VIF": f"{summary['vif_bayes_ak']:.2f}",
        "NDissoc": f"{round(summary['dissociation_trial_fraction'] * summary['n_biased_trials_analysed'], -3):,.0f}".replace(",", "{,}"),
    }
    lines = [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in macros.items()]
    (RES / "numbers.tex").write_text("\n".join(lines) + "\n")
    rows = [f"{r.model} & {r.heldout_ll_per_trial:.4f} $\\pm$ {r.heldout_ll_sd:.4f} & "
            f"{r.heldout_ll_low_contrast:.4f} & {100 * r.accuracy:.1f} \\\\" for r in base.itertuples()]
    head = ["\\begin{tabular}{lccc}", "\\toprule",
            "Model & Held-out LL / trial & LL / trial, low contrast & Accuracy (\\%)\\\\", "\\midrule"]
    tail = ["\\bottomrule", "\\end{tabular}"]
    (RES / "baselines_table.tex").write_text("\n".join(head + rows + tail) + "\n")


# ---------------------------------------------------------------- main
def main():
    raw = pd.read_parquet(DATA)
    df = add_task_variables(raw)
    df = add_history(df)
    df["prev_choice"] = df.groupby("eid")["choice_right"].shift(1).fillna(0.5)

    sess = df.groupby("eid").agg(subject=("subject", "first"), lab=("lab", "first"),
                                 n_trials=("trial", "size"),
                                 perf=("rewarded", "mean"), nogo=("nogo", "mean"))
    core_cols = ["choice", "contrastLeft", "contrastRight", "feedbackType", "probabilityLeft",
                 "stimOn_times", "firstMovement_times", "response_times", "feedback_times"]
    missing = {c: float(raw[c].isna().mean()) for c in core_cols if c in raw}
    both_nan = float((raw["contrastLeft"].isna() & raw["contrastRight"].isna()).mean())

    rt = df["rt"]
    summary = {
        "n_sessions": int(df["eid"].nunique()),
        "n_subjects": int(df["subject"].nunique()),
        "n_labs": int(df["lab"].nunique()),
        "n_trials": int(len(df)),
        "trials_per_session_median": float(sess["n_trials"].median()),
        "trials_per_session_range": [int(sess["n_trials"].min()), int(sess["n_trials"].max())],
        "sessions_per_subject_median": float(sess.groupby("subject").size().median()),
        "sessions_per_subject_max": int(sess.groupby("subject").size().max()),
        "missing_fraction": missing,
        "trials_with_no_stimulus_side": both_nan,
        "nogo_fraction": float(df["nogo"].mean()),
        "choice_right_fraction": float(df["choice_right"].mean()),
        "reward_rate": float(df["rewarded"].mean()),
        "reward_rate_zero_contrast": float(df.loc[df["signed_contrast"] == 0, "rewarded"].mean()),
        "reward_rate_full_contrast": float(df.loc[df["signed_contrast"].abs() == 1, "rewarded"].mean()),
        "zero_contrast_fraction": float((df["signed_contrast"] == 0).mean()),
        "low_contrast_fraction_le_0.0625": float((df["signed_contrast"].abs() <= 0.0625).mean()),
        "probabilityLeft_counts": {str(k): int(v) for k, v in df["probabilityLeft"].value_counts().items()},
        "rt_median_s": float(rt.median()),
        "rt_nan_fraction": float(rt.isna().mean()),
        "rt_lt_0.08_fraction": float((rt < 0.08).mean()),
        "rt_gt_60_fraction": float((rt > 60).mean()),
        "session_perf_median": float(sess["perf"].median()),
        "session_perf_lt_0.7": int((sess["perf"] < 0.7).sum()),
    }

    biased = df[(df["probabilityLeft"] != 0.5) & ~df["nogo"]].copy()
    bl = biased.groupby(["eid", "block_id"]).size()
    summary["biased_block_length_median"] = float(bl.median())
    summary["biased_block_length_mean"] = float(bl.mean())
    summary["n_biased_trials_analysed"] = int(len(biased))

    # block side -> stimulus side: how informative is the block?
    s_match = np.where(biased["probabilityLeft"] < 0.5, biased["stim_right"], 1 - biased["stim_right"])
    summary["stim_on_block_side_fraction"] = float(s_match.mean())
    zero = biased[biased["signed_contrast"] == 0]
    summary["zero_contrast_choice_matches_block"] = float(
        np.where(zero["probabilityLeft"] < 0.5, zero["choice_right"], 1 - zero["choice_right"]).mean())

    # collinearity between candidate prior signals (the central data issue)
    lb, la = logit(biased["pi_bayes"].to_numpy()), logit(biased["pi_ak"].to_numpy())
    pc = biased["prev_choice"].to_numpy()
    blk = (biased["probabilityLeft"] < 0.5).astype(float).to_numpy()
    summary["corr_logit_bayes_vs_logit_ak"] = float(np.corrcoef(lb, la)[0, 1])
    summary["corr_bayes_vs_prev_choice"] = float(np.corrcoef(biased["pi_bayes"], pc)[0, 1])
    summary["corr_bayes_vs_block"] = float(np.corrcoef(biased["pi_bayes"], blk)[0, 1])
    summary["corr_ak_vs_block"] = float(np.corrcoef(biased["pi_ak"], blk)[0, 1])
    disagree = np.sign(biased["pi_bayes"] - .5) != np.sign(biased["pi_ak"] - .5)
    summary["dissociation_trial_fraction"] = float(disagree.mean())
    summary["dissociation_fraction_first10_after_switch"] = float(
        disagree[biased["trials_since_switch"] < 10].mean())
    r2 = np.corrcoef(lb, la)[0, 1] ** 2
    summary["vif_bayes_ak"] = float(1 / (1 - r2))

    base = compare_baselines(biased)
    base.to_csv(RES / "baseline_comparison.csv", index=False)
    summary["baselines"] = base.to_dict(orient="records")

    write_latex(summary, base)
    sess.to_csv(RES / "sessions.csv")
    (RES / "inspection_summary.json").write_text(json.dumps(summary, indent=2))
    fig_overview(df, sess)
    fig_psychometric(df[~df["nogo"]])
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
