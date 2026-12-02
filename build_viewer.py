"""Bundle everything the viewer needs into viewer/data.json.

usage: python3 build_viewer.py   (after extract.py, swap.py and project.py for each direction)
"""
import glob
import json
import os
import re

from common import DATA, HERE, MODELS, PREFIX, load_facts, matches

NAMES = {"qwen": "Qwen2.5-1.5B", "smol": "SmolLM2-1.7B"}
relations, facts = load_facts()
byid = {f["id"]: f for f in facts}
CONDS = ("none", "self", "rotated", "random_rotation", "shuffled_pairs", "pcs_2")
recall = {}
for tag in MODELS:
    with open(os.path.join(DATA, f"recall_{tag}.json")) as f:
        recall[tag] = {r["id"]: r for r in json.load(f)}

out = {
    "models": NAMES,
    "prefix": PREFIX,
    "relations": {k: v["template"] for k, v in relations.items()},
    "facts": [
        {"id": f["id"], "rel": f["relation"], "subj": f["subject"], "ans": f["answer"], "group": f["group"],
         "out": {t: recall[t][f["id"]]["out"].split("\n")[0].strip() for t in MODELS}}
        for f in facts
    ],
    "directions": {},
}
for path in sorted(glob.glob(os.path.join(DATA, "swap_*_to_*.json"))):
    donor, recip = re.match(r"swap_(\w+)_to_(\w+)\.json", os.path.basename(path)).groups()
    vpath = os.path.join(DATA, f"view_{donor}_to_{recip}.json")
    if not os.path.exists(vpath):
        continue
    with open(path) as f:
        sw = json.load(f)
    with open(vpath) as f:
        vw = json.load(f)
    split = {i: k for k, ids in sw["split"].items() for i in ids}
    out["directions"][f"{donor}_to_{recip}"] = {
        "donor": donor, "recipient": recip, "n_layers": sw["n_layers"],
        "best": sw["best"], "test": sw["test"], "n_test_pairs": sw["n_test_pairs"],
        "sweep": sw["sweep"], "self_by_LB": sw["self_by_LB"],
        "ids": vw["ids"], "split": [split[i] for i in vw["ids"]],
        "views": vw["views"], "mknn_curve": vw["mknn_curve"],
        "examples": [
            {"x": e["x"], "y": e["y"],
             "outs": {k: e["outs"][k].split("\n")[0].strip() for k in CONDS if k in e["outs"]},
             "ok": {k: matches(e["outs"][k], byid[e["x"]]["aliases"]) for k in CONDS if k in e["outs"]}}
            for e in sw["examples"]
        ],
    }
os.makedirs(os.path.join(HERE, "docs", "lab"), exist_ok=True)
dest = os.path.join(HERE, "docs", "lab", "data.json")
with open(dest, "w") as f:
    json.dump(out, f, separators=(",", ":"), ensure_ascii=False)
print(dest, f"{os.path.getsize(dest)/1e3:.0f} KB", list(out["directions"]))
