"""Key swap from a donor model into a recipient model (the core experiment of the post).

usage: python3 swap.py <donor> <recipient>     e.g. python3 swap.py qwen smol
needs data/keys_<tag>.npy and data/recall_<tag>.json for both (extract.py).
writes data/swap_<donor>_to_<recipient>.json
"""
import json
import os
import sys
import time

import numpy as np

import geometry as G
from common import DATA, load, load_facts, matches, run_all, seed_all

donor, recip = sys.argv[1], sys.argv[2]
FRACS = [float(x) for x in os.environ.get("PK_FRACS", "0.1,0.2,0.3,0.4,0.5").split(",")]
KS = [] if recip == "olmi" else [2, 4, 8, 16, 32, 64, 128]  # olmi runs on the slow PyTorch path
seed_all()
rng = np.random.default_rng(0)

relations, facts = load_facts()
KA, KB = G.load_keys(donor), G.load_keys(recip)
ra, rb = G.load_recall(donor), G.load_recall(recip)
nA, nB = KA.shape[1] - 1, KB.shape[1] - 1  # number of decoder layers

# split by subject over ALL facts, then keep the ones both models recall
subjects = sorted({f["subject"] for f in facts})
rng.shuffle(subjects)
cut1, cut2 = int(0.6 * len(subjects)), int(0.8 * len(subjects))
part = {s: ("train" if i < cut1 else "val" if i < cut2 else "test") for i, s in enumerate(subjects)}
both = [f for f in facts if ra[f["id"]]["ok"] and rb[f["id"]]["ok"]]
split = {k: [f["id"] for f in both if part[f["subject"]] == k] for k in ("train", "val", "test")}
train_all = [f["id"] for f in facts if part[f["subject"]] == "train"]  # incl. facts not recalled
print(f"both recall {len(both)}/{len(facts)}; train {len(split['train'])} val {len(split['val'])} "
      f"test {len(split['test'])}; donor {nA} layers, recipient {nB} layers")

byid = {f["id"]: f for f in facts}


def carriers(ids, k):
    """(x, y) pairs: x's key goes into y's prompt; same relation, different answer."""
    pairs = []
    for x in ids:
        fx = byid[x]
        cands = [f["id"] for f in both if f["relation"] == fx["relation"] and f["id"] != x
                 and not matches(f["answer"], fx["aliases"]) and not matches(fx["answer"], f["aliases"])]
        for y in rng.choice(cands, size=min(k, len(cands)), replace=False):
            pairs.append((x, int(y)))
    return pairs


tok, model, dev = load(recip)


def evaluate(pairs, LB, vecs):
    prompts = [byid[y]["prompt"] for _, y in pairs]
    ends = [byid[y]["subj_end"] for _, y in pairs]
    outs, _ = run_all(tok, model, dev, prompts, ends, swap_layer=LB, swap_vecs=vecs)
    hit = [matches(o, byid[x]["aliases"]) for o, (x, _) in zip(outs, pairs)]
    return float(np.mean(hit)), outs


def fit_layers(LA, LB, ids):
    return KA[ids, LA], KB[ids, LB]


# ---- layer sweep on validation (donor depth x recipient depth) ----
t0 = time.time()
val_pairs = carriers(split["val"], 1)
vx = [x for x, _ in val_pairs]
sweep, self_by = [], {}
for fr in FRACS:
    LB = max(1, round(fr * nB))
    acc, _ = evaluate(val_pairs, LB, KB[vx, LB])
    self_by[LB] = acc
    for fa in FRACS:
        LA = max(1, round(fa * nA))
        m = G.procrustes(*fit_layers(LA, LB, split["train"]))
        acc, _ = evaluate(val_pairs, LB, m(KA[vx, LA]))
        sweep.append({"fa": fa, "fr": fr, "LA": LA, "LB": LB, "acc": acc})
        print(f"  val  LA {LA:2d} ({fa:.1f})  LB {LB:2d} ({fr:.1f})  rotated {acc:.2f}  self {self_by[LB]:.2f}")
best = max(sweep, key=lambda r: r["acc"])
LA, LB = best["LA"], best["LB"]
print(f"best LA {LA} LB {LB} (val {best['acc']:.2f}), sweep {time.time()-t0:.0f}s")

# ---- test ----
test_pairs = carriers(split["test"], 2)
tx = [x for x, _ in test_pairs]
A_tr, B_tr = fit_layers(LA, LB, split["train"])
maps = {
    "rotated": G.procrustes(A_tr, B_tr),
    "rotated_all_train": G.procrustes(KA[train_all, LA], KB[train_all, LB]),
    "random_rotation": G.random_rotation(A_tr, B_tr),
    "shuffled_pairs": G.shuffled(A_tr, B_tr),
}
for k in KS:
    if k < len(split["train"]):
        maps[f"pcs_{k}"] = G.compressed(A_tr, B_tr, k)

conds = {"none": np.full((len(test_pairs), KB.shape[2]), np.nan, np.float32), "self": KB[tx, LB]}
conds.update({name: m(KA[tx, LA]) for name, m in maps.items()})
results, outs = {}, {}
for name, vecs in conds.items():
    acc, o = evaluate(test_pairs, LB, vecs)
    if name == "none":  # sanity: without a swap the carrier keeps its own answer
        acc = float(np.mean([matches(t, byid[y]["aliases"]) for t, (_, y) in zip(o, test_pairs)]))
    results[name] = acc
    outs[name] = o
    print(f"  test {name:18s} {acc:.3f}  (n={len(test_pairs)})")

examples = [{"x": x, "y": y, "outs": {c: outs[c][i] for c in outs}} for i, (x, y) in enumerate(test_pairs)]
res = {
    "donor": donor, "recipient": recip, "n_layers": {"donor": nA, "recipient": nB},
    "split": split, "train_all": train_all, "sweep": sweep,
    "self_by_LB": {str(k): v for k, v in self_by.items()},
    "best": {"LA": LA, "LB": LB, "val": best["acc"]},
    "test": results, "n_test_pairs": len(test_pairs), "examples": examples,
}
with open(os.path.join(DATA, f"swap_{donor}_to_{recip}.json"), "w") as fh:
    json.dump(res, fh)
print(f"total {time.time()-t0:.0f}s")
