"""Recall check + keys at every layer for one model.

usage: python3 extract.py <tag> [revision]
writes data/keys_<name>.npy (n_facts, n_layers+1, d) float16 and data/recall_<name>.json,
name = tag, or tag@revision for an intermediate checkpoint
"""
import json
import os
import sys
import time

import numpy as np

from common import DATA, load, load_facts, matches, run_all, seed_all

tag = sys.argv[1]
rev = sys.argv[2] if len(sys.argv) > 2 else None
name = f"{tag}@{rev}" if rev else tag
seed_all()
_, facts = load_facts()
tok, model, dev = load(tag, rev)
t0 = time.time()
texts, keys = run_all(tok, model, dev, [f["prompt"] for f in facts], [f["subj_end"] for f in facts], keys=True)
ok = [matches(t, f["aliases"]) for t, f in zip(texts, facts)]
np.save(os.path.join(DATA, f"keys_{name}.npy"), keys.astype(np.float16))
with open(os.path.join(DATA, f"recall_{name}.json"), "w") as fh:
    json.dump([{"id": f["id"], "out": t, "ok": o} for f, t, o in zip(facts, texts, ok)], fh, indent=0)
print(f"{name} on {dev}: {sum(ok)}/{len(ok)} recalled, keys {keys.shape}, {time.time()-t0:.0f}s")
by = {}
for f, o in zip(facts, ok):
    by.setdefault(f["relation"], []).append(o)
for r, v in by.items():
    print(f"  {r:18s} {sum(v):3d}/{len(v)}")
