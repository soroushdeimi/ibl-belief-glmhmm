"""Download the trials table of every Brain-Wide-Map ephys session from the public IBL server.

Output: data/bwm_trials.parquet (one row per trial, with eid and subject columns).
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import logging

import pandas as pd
from one.api import ONE

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "bwm_trials.parquet"

logging.getLogger("one").setLevel(logging.ERROR)
one = ONE(base_url="https://openalyx.internationalbrainlab.org",
          username="intbrainlab", password="international", silent=True,
          cache_dir=str(ROOT / "ibl_cache"))


def load(eid):
    try:
        df = one.load_dataset(eid, "_ibl_trials.table.pqt", collection="alf")
    except Exception as exc:  # some sessions lack the aggregated table
        return eid, None, repr(exc)
    df = pd.DataFrame(df)
    df["eid"] = str(eid)
    df["trial"] = range(len(df))
    return eid, df, None


def main():
    eids = one.search(project="ibl_neuropixel_brainwide_01", task_protocol="ephys")
    print("sessions found:", len(eids))
    sess = {str(s["id"]): s for s in one.alyx.rest("sessions", "list",
            project="ibl_neuropixel_brainwide_01", task_protocol="ephys")}
    with ThreadPoolExecutor(8) as pool:
        results = list(pool.map(load, eids))
    frames, failed = [], []
    for eid, df, err in results:
        if df is None:
            failed.append((eid, err))
            continue
        meta = sess.get(str(eid), {})
        df["subject"] = meta.get("subject")
        df["lab"] = meta.get("lab")
        df["date"] = meta.get("start_time", "")[:10]
        frames.append(df)
    out = pd.concat(frames, ignore_index=True)
    OUT.parent.mkdir(exist_ok=True)
    out.to_parquet(OUT)
    print("loaded", len(frames), "sessions,", len(out), "trials; failed", len(failed))


if __name__ == "__main__":
    main()
