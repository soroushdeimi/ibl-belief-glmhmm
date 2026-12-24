"""Save the list of Brain-Wide-Map ephys sessions (metadata only) to data/session_list.csv."""
from pathlib import Path

import pandas as pd
from one.api import ONE

ROOT = Path(__file__).resolve().parents[1]
PHASE1 = ROOT / "data" / "phase1_sessions.csv"

one = ONE(base_url="https://openalyx.internationalbrainlab.org",
          username="intbrainlab", password="international", silent=True,
          cache_dir=str(ROOT / "ibl_cache"))
rows = one.alyx.rest("sessions", "list", project="ibl_neuropixel_brainwide_01",
                     task_protocol="ephys")
df = pd.DataFrame([{"eid": str(s["id"]), "subject": s["subject"], "lab": s["lab"],
                    "date": s["start_time"][:10], "number": s["number"]} for s in rows])
seen = set(pd.read_csv(PHASE1)["subject"])
df["mouse_in_phase1"] = df["subject"].isin(seen)
df = df.sort_values(["subject", "date", "number"])
df.to_csv(ROOT / "data" / "session_list.csv", index=False)
print(len(df), "sessions,", df["subject"].nunique(), "mice")
print(df.groupby("mouse_in_phase1").agg(sessions=("eid", "size"), mice=("subject", "nunique"),
                                        labs=("lab", "nunique")))
