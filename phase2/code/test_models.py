"""Checks: no leakage in the priors, EM monotone, forward pass equals brute force."""
import itertools

import numpy as np
from types import SimpleNamespace
from scipy.special import expit

import models as M

rng = np.random.default_rng(1)


def toy(S=3, T=6):
    d = SimpleNamespace()
    d.stim = rng.integers(0, 2, (S, T)).astype(float)
    d.choice = rng.integers(0, 2, (S, T)).astype(float)
    d.reward = (d.stim == d.choice).astype(float)
    d.scored = np.ones((S, T), bool)
    return d


def test_priors_use_only_the_past():
    d = toy(4, 30)
    for t in (0, 7, 29):
        c, s = d.choice.copy(), d.stim.copy()
        c[:, t:] = 1 - c[:, t:]
        s[:, t:] = 1 - s[:, t:]
        r = (c == s).astype(float)
        r[:, t:] = 1 - r[:, t:]
        assert np.allclose(M.bayes_filter(d.stim, .02)[:, :t + 1], M.bayes_filter(s, .02)[:, :t + 1])
        assert np.allclose(M.action_kernel(d.choice, d.reward, .2, .1)[:, :t + 1],
                           M.action_kernel(c, r, .2, .1)[:, :t + 1])


def test_forward_and_gamma_match_brute_force():
    d = toy()
    d.scored[1, 4:] = False                      # sessions of unequal length
    P = M.Packed(d, rng.normal(size=(3, 6, 2)))
    W, pi = rng.normal(size=(2, 2)), np.array([.3, .7])
    A = np.array([[.9, .1], [.2, .8]])
    gamma, xi, ll = M.e_step(P, M.emission_loglik(P, W), pi, A)
    B = P.pad(np.exp(M.emission_loglik(P, W)), 1.)
    total, xi_b = 0, np.zeros((2, 2))
    for s in range(3):
        n = P.mask[s].sum()
        g, z = np.zeros((n, 2)), 0
        x = np.zeros((2, 2))
        for path in itertools.product(range(2), repeat=int(n)):
            p = pi[path[0]] * B[s, 0, path[0]]
            for t in range(1, n):
                p *= A[path[t - 1], path[t]] * B[s, t, path[t]]
            z += p
            for t in range(n):
                g[t, path[t]] += p
            for t in range(1, n):
                x[path[t - 1], path[t]] += p
        assert np.allclose(gamma[s, :n], g / z)
        total += np.log(z)
        xi_b += x / z
    assert np.isclose(ll, total) and np.allclose(xi, xi_b)


def test_em_is_monotone_and_predictions_sum_to_likelihood():
    d = toy(20, 100)
    P = M.Packed(d, rng.normal(size=(20, 100, 3)))
    m = M.fit_glmhmm(P, 2, restarts=2)
    assert np.all(np.diff(m["trace"]) > -1e-6)
    p = M.predict_glmhmm(P, m)
    ll = np.log(np.where(P.y == 1, p, 1 - p)).sum()
    assert np.isclose(ll, M.e_step(P, M.emission_loglik(P, m["W"]), m["pi"], m["A"])[2])
