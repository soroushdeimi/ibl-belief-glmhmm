"""Does the lagged GLM keep improving beyond 15 lags, and is that a side-preference effect?"""
import json

import numpy as np
from scipy.stats import spearmanr

import models as M
from data import ROOT, load_dev
from run_cv import folds, logistic_predict, loglik

d = load_dev()
z = np.load(ROOT / "results" / "cv_predictions.npz")
gain, side = {}, {}
sess = np.broadcast_to(np.arange(len(d.eid))[:, None], d.scored.shape)[d.scored]
mouse, y = d.subject[sess], d.choice[d.scored]
pred = {}
for n in (15, 25, 40):
    make = lambda x: np.concatenate([M.contrast_onehot(x), M.lagged(x, n)], -1)
    full = np.full(d.scored.shape, np.nan)
    for tr, te in folds(d):
        val = d.subset(te)
        block = np.full(val.scored.shape, np.nan)
        block[val.scored] = logistic_predict(d.subset(tr), val, make)[0]
        full[te] = block
    pred[n] = loglik(y, full[d.scored])
for m in np.unique(mouse):
    k = mouse == m
    gain[m] = (pred[40][k] - pred[15][k]).mean()
    side[m] = abs((y[k] - z["hybrid"][k]).mean())        # unexplained preference for one side
r, p = spearmanr(list(gain.values()), list(side.values()))
out = {"ll": {n: float(v.mean()) for n, v in pred.items()}, "spearman_r": float(r), "p": float(p),
       "median_side_preference": float(np.median(list(side.values())))}
print(out)
(ROOT / "results" / "lag_sensitivity.json").write_text(json.dumps(out, indent=1))
