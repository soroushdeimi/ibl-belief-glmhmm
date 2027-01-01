"""data/bwm_trials.parquet -> data/dev_trials.parquet (development sessions of the frozen split only)."""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent

t = pd.read_parquet(ROOT / "data" / "bwm_trials.parquet")
t["eid"] = [f"{s}/{d}/{int(n):03d}" for s, d, n in zip(t.subject, t.date, t.number)]
split = pd.read_csv(ROOT / "results" / "split.csv")
want = set(split.loc[split.split == "dev", "eid"])
dev = t[t.eid.isin(want)]
missing = want - set(dev.eid)
if missing:
    raise SystemExit(f"{len(missing)} development sessions missing, e.g. {sorted(missing)[:3]}")
dev.to_parquet(ROOT / "data" / "dev_trials.parquet")
print(dev.eid.nunique(), "sessions,", dev.subject.nunique(), "mice")
