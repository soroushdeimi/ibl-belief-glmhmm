"""Freeze the mouse-level split. Uses session metadata only, never the behaviour of test mice."""
import pandas as pd

from data import DEV, ROOT

cols = ["eid", "subject", "lab"]
dev = pd.read_parquet(DEV, columns=cols).drop_duplicates("eid").assign(split="dev")
new = pd.read_parquet(ROOT / "data" / "bwm_trials.parquet", columns=cols).drop_duplicates("eid")
test = new[~new["subject"].isin(dev["subject"])].assign(split="test")
split = pd.concat([dev, test])
assert not set(dev["subject"]) & set(test["subject"])
split.to_csv(ROOT / "results" / "split.csv", index=False)
print(split.groupby("split").agg(sessions=("eid", "size"), mice=("subject", "nunique")))
