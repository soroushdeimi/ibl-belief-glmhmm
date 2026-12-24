"""Load the development trials and turn them into padded (session x trial) arrays.

Development data = the 103 mice inspected in Phase 1. Mice that were not in Phase 1
are reserved for the final Phase 3 test and are never loaded here.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEV = ROOT.parent / "phase1" / "data" / "bwm_trials.parquet"
if not DEV.exists():
    DEV = ROOT / "data" / "dev_trials.parquet"
LEVELS = np.array([-1, -.25, -.125, -.0625, 0, .0625, .125, .25, 1])


class Trials:
    """Every array has shape (sessions, max trials); `valid` marks real trials."""

    def __init__(self, df):
        groups = [g.sort_values("trial") for _, g in df.groupby("eid", sort=True)]
        S, T = len(groups), max(map(len, groups))
        self.eid = np.array([g["eid"].iloc[0] for g in groups])
        self.subject = np.array([g["subject"].iloc[0] for g in groups])
        self.lab = np.array([g["lab"].iloc[0] for g in groups])
        self.valid = np.zeros((S, T), bool)
        self.stim = np.zeros((S, T))            # 1 = stimulus on the right
        self.choice = np.full((S, T), np.nan)   # 1 = right, 0 = left, nan = no-go
        self.reward = np.zeros((S, T))
        self.level = np.zeros((S, T), int)      # index into LEVELS
        self.block = np.full((S, T), 0.5)       # P(left); diagnostics only, never an input
        self.rt = np.full((S, T), np.nan)
        for i, g in enumerate(groups):
            n = len(g)
            sc = (g["contrastRight"].fillna(0) - g["contrastLeft"].fillna(0)).to_numpy()
            ch = g["choice"].to_numpy()
            self.valid[i, :n] = True
            self.stim[i, :n] = g["contrastRight"].notna()
            # IBL convention: choice -1 is the turn that is correct for a right stimulus
            self.choice[i, :n] = np.where(ch == 0, np.nan, (ch == -1).astype(float))
            self.reward[i, :n] = g["feedbackType"] == 1
            self.level[i, :n] = np.abs(sc[:, None] - LEVELS).argmin(1)
            self.block[i, :n] = g["probabilityLeft"]
            self.rt[i, :n] = g["firstMovement_times"] - g["stimOn_times"]
        # scored trials: biased blocks with a choice. Recursions still use every trial.
        self.scored = self.valid & ~np.isnan(self.choice) & (np.abs(self.block - .5) > .1)
        switch = np.ones((S, T), bool)
        switch[:, 1:] = self.block[:, 1:] != self.block[:, :-1]
        start = np.maximum.accumulate(np.where(switch, np.arange(T), 0), axis=1)
        self.since_switch = np.arange(T) - start

    def subset(self, idx):
        out = object.__new__(Trials)
        for k, v in self.__dict__.items():
            setattr(out, k, v[idx])
        return out


def load_dev():
    return Trials(pd.read_parquet(DEV))
