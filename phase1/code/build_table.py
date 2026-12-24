"""Combine the trials tables cached by fetch_trials.py into data/bwm_trials.parquet.

fetch_trials.py downloads into ibl_cache/<lab>/Subjects/<subject>/<date>/<number>/alf/.
This script reads whatever is in the cache, so it also works on a partial download.
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "ibl_cache"
OUT = ROOT / "data" / "bwm_trials.parquet"


def session_info(path):
    parts = path.relative_to(CACHE).parts
    lab, subject, date, number = parts[0], parts[2], parts[3], parts[4]
    return lab, subject, date, number


def main():
    frames = []
    for f in sorted(CACHE.rglob("_ibl_trials.table.pqt")):
        lab, subject, date, number = session_info(f)
        df = pd.read_parquet(f)
        df["eid"] = f"{subject}/{date}/{number}"
        df["subject"], df["lab"], df["date"] = subject, lab, date
        df["trial"] = range(len(df))
        frames.append(df)
    out = pd.concat(frames, ignore_index=True)
    OUT.parent.mkdir(exist_ok=True)
    out.to_parquet(OUT)
    print(f"{len(frames)} sessions, {out['subject'].nunique()} mice, {len(out)} trials -> {OUT}")


if __name__ == "__main__":
    main()
