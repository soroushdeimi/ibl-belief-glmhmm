"""Compiled (numba) versions of the slow loops in models.py. Same maths, same results."""
import numpy as np
from numba import njit

import models as M


@njit(cache=True)
def bayes_filter(stim, h):
    out = np.empty(stim.shape)
    for s in range(stim.shape[0]):
        q = .5
        for t in range(stim.shape[1]):
            q = (1 - h) * q + h * (1 - q)
            out[s, t] = .8 * q + .2 * (1 - q)
            like = .8 if stim[s, t] == 1 else .2
            q = like * q / (like * q + (1 - like) * (1 - q))
    return out


@njit(cache=True)
def action_kernel(choice, reward, a_rew, a_unrew):
    out = np.empty(choice.shape)
    for s in range(choice.shape[0]):
        pi = .5
        for t in range(choice.shape[1]):
            out[s, t] = pi
            if not np.isnan(choice[s, t]):
                pi += (a_rew if reward[s, t] == 1 else a_unrew) * (choice[s, t] - pi)
    return out


@njit(cache=True)
def _forward(B, pi, A):
    S, T, K = B.shape
    pred, alpha, c = np.empty((S, T, K)), np.empty((S, T, K)), np.empty((S, T))
    for s in range(S):
        p = pi.copy()
        for t in range(T):
            tot = 0.
            for k in range(K):
                pred[s, t, k] = p[k]
                alpha[s, t, k] = p[k] * B[s, t, k]
                tot += alpha[s, t, k]
            c[s, t] = tot
            for k in range(K):
                alpha[s, t, k] /= tot
            for j in range(K):
                v = 0.
                for k in range(K):
                    v += alpha[s, t, k] * A[k, j]
                p[j] = v
    return pred, alpha, c


@njit(cache=True)
def _backward(B, mask, alpha, c, A):
    S, T, K = B.shape
    gamma, xi = np.empty((S, T, K)), np.zeros((K, K))
    bb, new = np.empty(K), np.empty(K)
    for s in range(S):
        beta = np.ones(K)
        for k in range(K):
            gamma[s, T - 1, k] = alpha[s, T - 1, k]
        for t in range(T - 2, -1, -1):
            if mask[s, t + 1]:
                for k in range(K):
                    bb[k] = B[s, t + 1, k] * beta[k] / c[s, t + 1]
                for j in range(K):
                    new[j] = 0.
                    for k in range(K):
                        xi[j, k] += A[j, k] * alpha[s, t, j] * bb[k]
                        new[j] += A[j, k] * bb[k]
                beta[:] = new
            else:
                beta[:] = 1.
            for k in range(K):
                gamma[s, t, k] = alpha[s, t, k] * beta[k]
    return gamma, xi


def forward(P, logB, pi, A):
    B = P.pad(np.exp(logB), 1.)
    return (B,) + _forward(B, pi, A)


def e_step(P, logB, pi, A):
    B, _, alpha, c = forward(P, logB, pi, A)
    gamma, xi = _backward(B, P.mask, alpha, c, A)
    return gamma, xi, np.log(c[P.mask]).sum()


def install():
    M.bayes_filter, M.action_kernel = bayes_filter, action_kernel
    M.forward, M.e_step = forward, e_step
