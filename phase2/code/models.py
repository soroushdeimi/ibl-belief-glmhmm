"""Priors, logistic regression and the GLM-HMM (EM), written in plain NumPy.

Conventions: S sessions, T trials, D inputs, K states. y = 1 is a right choice.
"""
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logsumexp

RIDGE = 1.0        # Gaussian prior on every weight: penalty RIDGE/2 * ||w||^2


# ------------------------------------------------------------------ recursive priors
def bayes_filter(stim, h):
    """pi_t = P(stimulus t is right | s_1..s_{t-1}) for a hidden two-state block."""
    q = np.full(stim.shape[0], .5)
    out = np.empty(stim.shape)
    for t in range(stim.shape[1]):
        q = (1 - h) * q + h * (1 - q)                   # predict: the block may switch
        out[:, t] = .8 * q + .2 * (1 - q)
        like = np.where(stim[:, t] == 1, .8, .2)        # correct: Bayes rule
        q = like * q / (like * q + (1 - like) * (1 - q))
    return out


def action_kernel(choice, reward, a_rew, a_unrew):
    """Leaky average of past choices with separate rates after reward and error."""
    pi = np.full(choice.shape[0], .5)
    out = np.empty(choice.shape)
    for t in range(choice.shape[1]):
        out[:, t] = pi
        rate = np.where(reward[:, t] == 1, a_rew, a_unrew)
        step = np.where(np.isnan(choice[:, t]), 0., rate * (choice[:, t] - pi))
        pi = pi + step
    return out


def logit(p):
    p = np.clip(p, 1e-3, 1 - 1e-3)
    return np.log(p / (1 - p))


# ------------------------------------------------------------------ inputs
def contrast_onehot(d):
    return np.eye(9)[d.level]                # 9 columns; they also carry the bias term


def lagged(d, n):
    """Past choices (+1/-1) at lags 1..n, split by whether they were rewarded."""
    a = np.nan_to_num(d.choice * 2 - 1)
    cols = []
    for k in range(1, n + 1):
        for x in (a * d.reward, a * (1 - d.reward)):
            z = np.zeros_like(x)
            z[:, k:] = x[:, :-k]
            cols.append(z)
    return np.stack(cols, -1)


# ------------------------------------------------------------------ logistic regression
def fit_logistic(X, y, sample_weight=None, w0=None, tol=1e-6, max_iter=50):
    """Newton's method for the ridge-penalised (weighted) Bernoulli log-likelihood."""
    w = np.zeros(X.shape[1]) if w0 is None else w0.copy()
    g_w = np.ones(len(y)) if sample_weight is None else sample_weight

    def value(w):
        z = X @ w
        return g_w @ (y * z - np.logaddexp(0, z)) - RIDGE / 2 * w @ w

    f = value(w)
    for _ in range(max_iter):
        p = expit(X @ w)
        grad = X.T @ (g_w * (y - p)) - RIDGE * w
        H = (X * (g_w * p * (1 - p))[:, None]).T @ X + RIDGE * np.eye(len(w))
        step = np.linalg.solve(H, grad)
        size = 1.
        while value(w + size * step) < f and size > 1e-6:
            size /= 2
        w = w + size * step
        f_new = value(w)
        if f_new - f < tol * max(1, abs(f)) * 1e-2:
            f = f_new
            break
        f = f_new
    return w, f


# ------------------------------------------------------------------ single-state prior models
def prior_inputs(d, theta, use):
    """theta = unconstrained (a_rew, a_unrew, h); `use` picks 'A', 'B' or 'AB'."""
    cols = []
    if "B" in use:
        cols.append(logit(bayes_filter(d.stim, .5 * expit(theta[2]))))
    if "A" in use:
        cols.append(logit(action_kernel(d.choice, d.reward, expit(theta[0]), expit(theta[1]))))
    return np.stack(cols, -1)


def fit_prior_model(d, use):
    """Profile likelihood: Nelder-Mead over theta, Newton for the weights at each theta."""
    C, y = contrast_onehot(d)[d.scored], d.choice[d.scored]
    free = [i for i, c in enumerate("AAB") if c in use]
    theta0 = np.array([logit(.2), logit(.2), logit(.04)])
    warm = {"w": None}

    def full(x):
        th = theta0.copy()
        th[free] = x
        return th

    def loss(x):
        X = np.hstack([C, prior_inputs(d, full(x), use)[d.scored]])
        warm["w"], f = fit_logistic(X, y, w0=warm["w"])
        return -f / len(y)

    r = minimize(loss, theta0[free], method="Nelder-Mead",
                 options={"xatol": .01, "fatol": 1e-7, "maxfev": 150})
    loss(r.x)
    return full(r.x), warm["w"]


# ------------------------------------------------------------------ GLM-HMM
class Packed:
    """Scored trials of each session moved to the front, so the HMM sees no gaps."""

    def __init__(self, d, X):
        n = d.scored.sum(1)
        self.mask = np.arange(n.max())[None] < n[:, None]
        self.X = X[d.scored]                    # boolean indexing keeps session/trial order
        self.y = d.choice[d.scored]

    def pad(self, flat, fill=0.):
        out = np.full(self.mask.shape + flat.shape[1:], fill)
        out[self.mask] = flat
        return out


def emission_loglik(P, W):
    z = P.X @ W.T
    return P.y[:, None] * z - np.logaddexp(0, z)


def forward(P, logB, pi, A):
    """Scaled forward pass. pred[s,t] = p(z_t | a_1..a_{t-1}); its scores sum to log p(a)."""
    B = P.pad(np.exp(logB), 1.)
    S, T, K = B.shape
    pred, alpha, c = np.empty((S, T, K)), np.empty((S, T, K)), np.empty((S, T))
    p = np.tile(pi, (S, 1))
    for t in range(T):
        pred[:, t] = p
        a = p * B[:, t]
        c[:, t] = a.sum(1)
        alpha[:, t] = a / c[:, t, None]
        p = alpha[:, t] @ A
    return B, pred, alpha, c


def e_step(P, logB, pi, A):
    B, _, alpha, c = forward(P, logB, pi, A)
    S, T, K = B.shape
    beta = np.ones((S, K))
    gamma = np.empty((S, T, K))
    xi = np.zeros((K, K))
    gamma[:, -1] = alpha[:, -1]
    for t in range(T - 2, -1, -1):
        m = P.mask[:, t + 1]
        bb = B[:, t + 1] * beta / c[:, t + 1, None]
        xi += A * (alpha[m, t].T @ bb[m])
        beta = np.where(m[:, None], bb @ A.T, 1.)
        gamma[:, t] = alpha[:, t] * beta
    return gamma, xi, np.log(c[P.mask]).sum()


def em(P, W, pi, A, n_iter, tol=1e-7, stick=2.):
    """EM for the GLM-HMM. Transition rows have a weak Dirichlet(stick) prior."""
    trace = []
    K = len(pi)
    for _ in range(n_iter):
        gamma, xi, ll = e_step(P, emission_loglik(P, W), pi, A)
        obj = ll - RIDGE / 2 * (W ** 2).sum() + (stick - 1) * (np.log(A).sum() + np.log(pi).sum())
        trace.append(obj)
        if len(trace) > 1 and trace[-1] - trace[-2] < tol * abs(trace[-2]):
            break
        pi = gamma[:, 0].sum(0) + stick - 1
        pi /= pi.sum()
        A = xi + stick - 1
        A /= A.sum(1, keepdims=True)
        g = gamma[P.mask]
        W = np.stack([fit_logistic(P.X, P.y, g[:, k], W[k], max_iter=4)[0] for k in range(K)])
    return {"W": W, "pi": pi, "A": A, "trace": trace}


def fit_glmhmm(P, K, restarts=6, seed=0, n_iter=300, screen=20):
    """Several short EM runs from perturbed single-state weights; the best one is finished."""
    rng = np.random.default_rng(seed)
    base, _ = fit_logistic(P.X, P.y)
    A = np.full((K, K), .05 / max(K - 1, 1))
    np.fill_diagonal(A, .95)
    # Two structured starts (states differ in side bias / in gain) plus random ones. With random
    # starts only, EM missed the side-biased solution on some synthetic data sets.
    side = np.tile(base, (K, 1))
    side[:, :9] += np.linspace(-1, 1, K)[:, None]          # columns 0-8 are the contrast one-hot
    starts = [side, np.outer(np.linspace(1.5, .4, K), base)]
    for _ in range(restarts):
        starts.append(base * rng.uniform(.4, 1.6, (K, 1)) + rng.normal(0, .3, (K, len(base))))
    runs = [em(P, W, np.full(K, 1 / K), A, screen) for W in starts]
    finals = [r["trace"][-1] for r in runs]
    best = runs[int(np.argmax(finals))]
    out = em(P, best["W"], best["pi"], best["A"], n_iter)
    out["restart_objectives"] = finals
    return out


def predict_glmhmm(P, m):
    """One-step-ahead P(right) using only past choices, for every scored trial."""
    logB = emission_loglik(P, m["W"])
    _, pred, _, _ = forward(P, logB, m["pi"], m["A"])
    return (pred[P.mask] * expit(P.X @ m["W"].T)).sum(1)
