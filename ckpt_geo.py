"""When do the map and the clock appear during training? Space/time probes on Olmicro checkpoint keys.

usage: python3 ckpt_geo.py   (after ckpts.sh). writes data/ckpt_geo.json
"""
import glob
import json
import os

import numpy as np

import geometry as G
from geo import DATA, PLACE, TIME, center_by_relation, cv_predict, space_err, time_err, to_latlon, to_xyz, years

LO = 6  # Olmicro layer used for the swaps into Qwen
revs = sorted(os.path.basename(p)[len("keys_olmi@"):-4] for p in glob.glob(os.path.join(DATA, "keys_olmi@*.npy")))
rows = []
for rev in revs + ["main"]:
    K = G.load_keys("olmi" if rev == "main" else f"olmi@{rev}")
    Xp = center_by_relation(K[PLACE, LO].astype(np.float64), PLACE)
    Xt = center_by_relation(K[TIME, LO].astype(np.float64), TIME)
    ps, _ = cv_predict(Xp, to_xyz(PLACE), space_err)
    pt, _ = cv_predict(Xt, years(TIME), time_err)
    la, lo = to_latlon(ps)  # where each place lands, for the map-forming animation
    rows.append({"rev": rev, "km": space_err(ps, to_xyz(PLACE)), "years": time_err(pt, years(TIME)),
                 "latlon": np.round(np.stack([la, lo], 1), 1).tolist()})
    print(rev, f"{rows[-1]['km']:.0f} km  {rows[-1]['years']:.1f} years")
with open(os.path.join(DATA, "ckpt_geo.json"), "w") as f:
    json.dump(rows, f)
