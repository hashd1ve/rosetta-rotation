"""Follow-up experiments with Qwen2.5-1.5B as the recipient (fastest model on the Mac).

usage: python3 curiosities.py [telephone] [mix] [noise] [borrow] [ckpt]     (default: all)
needs keys/recall for qwen, smol, olmi (extract.py), the swap results for smol->qwen and olmi->qwen,
and optionally keys_olmi@<revision>.npy checkpoints (ckpts.sh). Writes data/cur_<name>.json.

telephone  Qwen -> SmolLM2 -> Olmicro -> Qwen, lap after lap: how long does a key survive?
mix        (1-a) key(X) + a key(Z) in X's own prompt: where does the answer flip, and what is said halfway?
noise      own key + random noise of growing size, to compare with the error of a translated key
borrow     facts Qwen gets wrong but a donor knows: Qwen's prompt with the donor's rotated key
ckpt       keys from Olmicro checkpoints across pretraining, rotated into Qwen
"""
import glob
import json
import os
import sys
import time

import numpy as np

import geometry as G
from common import DATA, load, load_facts, matches, run_all, seed_all

WHAT = sys.argv[1:] or ["telephone", "mix", "noise", "borrow", "ckpt"]
seed_all()
relations, facts = load_facts()
byid = {f["id"]: f for f in facts}

# same subject split as swap.py
rng = np.random.default_rng(0)
subjects = sorted({f["subject"] for f in facts})
rng.shuffle(subjects)
c1, c2 = int(0.6 * len(subjects)), int(0.8 * len(subjects))
part = {s: ("train" if i < c1 else "val" if i < c2 else "test") for i, s in enumerate(subjects)}
rng = np.random.default_rng(1)

K = {t: G.load_keys(t) for t in ("qwen", "smol", "olmi")}
R = {t: G.load_recall(t) for t in ("qwen", "smol", "olmi")}
knows = lambda t, i: R[t][i]["ok"]


def best_donor_layer(donor, LB):
    with open(os.path.join(DATA, f"swap_{donor}_to_qwen.json")) as f:
        sw = json.load(f)
    rows = [r for r in sw["sweep"] if r["LB"] == LB]
    return max(rows, key=lambda r: r["acc"])["LA"]


LQ = 8  # Qwen layer 8 of 28: the recipient layer picked by the smol->qwen sweep
L = {"qwen": LQ, "smol": best_donor_layer("smol", LQ), "olmi": best_donor_layer("olmi", LQ)}
print("layers", L)


def ids_where(split, *models):
    return [f["id"] for f in facts if part[f["subject"]] == split and all(knows(m, f["id"]) for m in models)]


def carriers(xs, k, pool):
    pairs = []
    for x in xs:
        fx = byid[x]
        cands = [i for i in pool if byid[i]["relation"] == fx["relation"] and i != x
                 and not matches(byid[i]["answer"], fx["aliases"]) and not matches(fx["answer"], byid[i]["aliases"])]
        for y in rng.choice(cands, size=min(k, len(cands)), replace=False):
            pairs.append((x, int(y)))
    return pairs


tok, model, dev = load("qwen")


def swap(pairs, vecs, want=None):
    """Insert vecs[i] at the subject of pair i's carrier prompt in Qwen (layer LQ)."""
    prompts = [byid[y]["prompt"] for _, y in pairs]
    ends = [byid[y]["subj_end"] for _, y in pairs]
    return run_all(tok, model, dev, prompts, ends, swap_layer=LQ, swap_vecs=np.asarray(vecs, np.float32), want=want)


def hits(outs, pairs):
    return [bool(matches(o, byid[x]["aliases"])) for o, (x, _) in zip(outs, pairs)]


def first_token(text):
    return tok(" " + text, add_special_tokens=False)["input_ids"][0]


def save(name, obj):
    with open(os.path.join(DATA, f"cur_{name}.json"), "w") as f:
        json.dump(obj, f)


def nearest_subject(vecs, pool_ids):
    B = K["qwen"][pool_ids, LQ]
    mu = B.mean(0)
    b = (B - mu) / np.linalg.norm(B - mu, axis=1, keepdims=True)
    v = vecs - mu
    v = v / np.linalg.norm(v, axis=1, keepdims=True)
    return [pool_ids[j] for j in np.argmax(v @ b.T, 1)]


t0 = time.time()
all3_train = ids_where("train", "qwen", "smol", "olmi")
all3_test = ids_where("test", "qwen", "smol", "olmi")
qwen_known = [f["id"] for f in facts if knows("qwen", f["id"])]

# ---------------- telephone game ----------------
if "telephone" in WHAT:
    tr = all3_train
    m_qs = G.procrustes(K["qwen"][tr, L["qwen"]], K["smol"][tr, L["smol"]])
    m_so = G.procrustes(K["smol"][tr, L["smol"]], K["olmi"][tr, L["olmi"]])
    m_oq = G.procrustes(K["olmi"][tr, L["olmi"]], K["qwen"][tr, L["qwen"]])
    lap = lambda z: m_oq(m_so(m_qs(z)))
    pairs = carriers(all3_test, 2, qwen_known)
    xs = [x for x, _ in pairs]
    z = K["qwen"][xs, LQ].copy()
    mu = K["qwen"][qwen_known, LQ].mean(0)
    z0 = z - mu
    laps = []
    for k in range(0, 11):
        outs, _ = swap(pairs, z)
        h = hits(outs, pairs)
        zc = z - mu
        cos = np.sum(zc * z0, 1) / (np.linalg.norm(zc, axis=1) * np.linalg.norm(z0, axis=1))
        near = nearest_subject(z, qwen_known)
        laps.append({"lap": k, "acc": float(np.mean(h)), "cos": cos.tolist(), "norm_ratio": (np.linalg.norm(zc, axis=1) / np.linalg.norm(z0, axis=1)).tolist(),
                     "near": near, "outs": [o.split("\n")[0].strip() for o in outs], "hit": h})
        print(f"  telephone lap {k}: acc {np.mean(h):.3f}  cos {np.mean(cos):.3f}  nn-self {np.mean([n == x for n, x in zip(near, xs)]):.2f}")
        z = lap(z)
    # single hops for reference
    hop = {}
    for d in ("smol", "olmi"):
        m = G.procrustes(K[d][tr, L[d]], K["qwen"][tr, LQ])
        outs, _ = swap(pairs, m(K[d][xs, L[d]]))
        hop[d] = float(np.mean(hits(outs, pairs)))
    save("telephone", {"layers": L, "pairs": pairs, "laps": laps, "one_hop": hop})
    print(f"  one hop {hop}  ({time.time()-t0:.0f}s)")

# ---------------- mixing two keys ----------------
if "mix" in WHAT:
    pool = [i for i in qwen_known if part[byid[i]["subject"]] in ("val", "test")]
    trios = []
    for rel in relations:
        ids = [i for i in pool if byid[i]["relation"] == rel]
        for _ in range(8):
            x, z = rng.choice(ids, 2, replace=False)
            x, z = int(x), int(z)
            if matches(byid[x]["answer"], byid[z]["aliases"]) or matches(byid[z]["answer"], byid[x]["aliases"]):
                continue
            trios.append((x, z))
    alphas = [round(a, 2) for a in np.linspace(0, 1, 11)]
    pairs, vecs, want = [], [], []
    for x, z in trios:
        kx, kz = K["qwen"][x, LQ], K["qwen"][z, LQ]
        wx, wz = first_token(byid[x]["answer"]), first_token(byid[z]["answer"])
        for a in alphas:
            pairs.append((x, x))  # X's own prompt, its key replaced by the mix
            vecs.append((1 - a) * kx + a * kz)
            want.append([wx, wz])
    outs, _, probs = swap(pairs, vecs, want)
    rows = []
    for j, (x, z) in enumerate(trios):
        sl = slice(j * len(alphas), (j + 1) * len(alphas))
        o = [t.split("\n")[0].strip() for t in outs[sl]]
        rows.append({"x": x, "z": z, "outs": o, "px": [p[0] for p in probs[sl]], "pz": [p[1] for p in probs[sl]],
                     "says_x": [bool(matches(t, byid[x]["aliases"])) for t in o],
                     "says_z": [bool(matches(t, byid[z]["aliases"])) for t in o]})
    save("mix", {"alphas": alphas, "rows": rows})
    third = sum(1 for r in rows for a, b in zip(r["says_x"], r["says_z"]) if not a and not b)
    print(f"  mix: {len(rows)} pairs, {third} of {len(rows)*len(alphas)} outputs are neither answer  ({time.time()-t0:.0f}s)")

# ---------------- noise vs translation error ----------------
if "noise" in WHAT:
    tr = [f["id"] for f in facts if part[f["subject"]] == "train" and knows("qwen", f["id"]) and knows("smol", f["id"])]
    te = [f["id"] for f in facts if part[f["subject"]] == "test" and knows("qwen", f["id"]) and knows("smol", f["id"])]
    pairs = carriers(te, 2, qwen_known)
    xs = [x for x, _ in pairs]
    own = K["qwen"][xs, LQ]
    mu = K["qwen"][qwen_known, LQ].mean(0)
    scale = np.linalg.norm(own - mu, axis=1, keepdims=True)
    u = np.random.default_rng(2).standard_normal(own.shape).astype(np.float32)
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    curve = []
    for eps in (0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0):
        outs, _ = swap(pairs, own + eps * scale * u)
        curve.append({"eps": eps, "acc": float(np.mean(hits(outs, pairs)))})
        print(f"  noise {eps:.2f}: {curve[-1]['acc']:.3f}")
    # the translated keys: how big is their error, and where does it point?
    trans = {}
    for d in ("smol", "olmi"):
        trd = [i for i in tr if knows(d, i)]
        m = G.procrustes(K[d][trd, L[d]], K["qwen"][trd, LQ])
        rot = m(K[d][xs, L[d]])
        err = rot - own
        outs, _ = swap(pairs, rot)
        # share of the error that falls in Qwen's top principal directions (fit on known facts)
        P = G.pcs(K["qwen"][qwen_known, LQ], 64)
        share = float(np.mean(np.sum((err @ P.T) ** 2, 1) / np.sum(err ** 2, 1)))
        share_noise = float(np.mean(np.sum((u @ P.T) ** 2, 1)))
        trans[d] = {"rel_err": (np.linalg.norm(err, axis=1) / scale[:, 0]).tolist(), "acc": float(np.mean(hits(outs, pairs))),
                    "err_share_top64": share, "noise_share_top64": share_noise}
        print(f"  {d} rotated: acc {trans[d]['acc']:.3f}, median rel err {np.median(trans[d]['rel_err']):.2f}, "
              f"error in top-64 PCs {share:.2f} (random {share_noise:.3f})")
    save("noise", {"curve": curve, "translated": trans, "n": len(pairs)})

# ---------------- borrowed memories ----------------
if "borrow" in WHAT:
    rows = []
    for d in ("smol", "olmi"):
        tr = [f["id"] for f in facts if part[f["subject"]] == "train" and knows("qwen", f["id"]) and knows(d, f["id"])]
        miss = [f["id"] for f in facts if knows(d, f["id"]) and not knows("qwen", f["id"])]
        for LB in (LQ, 11):  # recipient layers 8 and 11 of 28 (both in the swap sweep)
            LA = best_donor_layer(d, LB)
            m = G.procrustes(K[d][tr, LA], K["qwen"][tr, LB])
            mr = G.random_rotation(K[d][tr, LA], K["qwen"][tr, LB])
            prompts = [byid[i]["prompt"] for i in miss]
            ends = [byid[i]["subj_end"] for i in miss]
            o_rot, _ = run_all(tok, model, dev, prompts, ends, swap_layer=LB, swap_vecs=m(K[d][miss, LA]))
            o_rnd, _ = run_all(tok, model, dev, prompts, ends, swap_layer=LB, swap_vecs=mr(K[d][miss, LA]))
            for i, a, b in zip(miss, o_rot, o_rnd):
                rows.append({"donor": d, "LA": LA, "LB": LB, "x": i, "qwen_own": R["qwen"][i]["out"].split("\n")[0].strip(),
                             "donor_own": R[d][i]["out"].split("\n")[0].strip(),
                             "rotated": a.split("\n")[0].strip(), "random": b.split("\n")[0].strip(),
                             "ok": bool(matches(a, byid[i]["aliases"])), "ok_random": bool(matches(b, byid[i]["aliases"]))})
            n_ok = sum(r["ok"] for r in rows if r["donor"] == d and r["LB"] == LB)
            n_rnd = sum(r["ok_random"] for r in rows if r["donor"] == d and r["LB"] == LB)
            print(f"  borrow {d} L{LA}->L{LB}: {n_ok}/{len(miss)} recovered (random {n_rnd})")
    save("borrow", {"rows": rows})

# ---------------- checkpoints ----------------
if "ckpt" in WHAT:
    revs = sorted(os.path.basename(p)[len("keys_olmi@"):-4] for p in glob.glob(os.path.join(DATA, "keys_olmi@*.npy")))
    tr = [f["id"] for f in facts if part[f["subject"]] == "train" and knows("qwen", f["id"])]
    te = [f["id"] for f in facts if part[f["subject"]] == "test" and knows("qwen", f["id"])]
    pairs = carriers(te, 2, qwen_known)
    xs = [x for x, _ in pairs]
    out = []
    for rev in revs + ["main"]:
        name = "olmi" if rev == "main" else f"olmi@{rev}"
        KA, RA = G.load_keys(name), G.load_recall(name)
        m = G.procrustes(KA[tr, L["olmi"]], K["qwen"][tr, LQ])
        outs, _ = swap(pairs, m(KA[xs, L["olmi"]]))
        h = hits(outs, pairs)
        kn = [RA[x]["ok"] for x in xs]
        row = {"rev": rev, "recall": float(np.mean([r["ok"] for r in RA.values()])), "acc": float(np.mean(h)),
               "acc_known": float(np.mean([a for a, k in zip(h, kn) if k])) if any(kn) else None,
               "acc_unknown": float(np.mean([a for a, k in zip(h, kn) if not k])) if not all(kn) else None,
               "n_known": int(sum(kn)), "n": len(h),
               "nn_top1": G.nn_top1(m(KA[te, L["olmi"]]), K["qwen"][te, LQ]),
               "outs": [o.split("\n")[0].strip() for o in outs], "hit": h, "knows": kn}
        if rev in (revs[0], "main"):
            mr = G.random_rotation(KA[tr, L["olmi"]], K["qwen"][tr, LQ])
            o2, _ = swap(pairs, mr(KA[xs, L["olmi"]]))
            row["acc_random"] = float(np.mean(hits(o2, pairs)))
        out.append(row)
        print(f"  ckpt {rev}: recall {row['recall']:.2f}  transfer {row['acc']:.3f} (known {row['acc_known']}, unknown {row['acc_unknown']}, "
              f"n_known {row['n_known']}/{row['n']})  nn@1 {row['nn_top1']:.2f}")
    save("ckpt", {"layers": L, "pairs": pairs, "rows": out})

print(f"done {time.time()-t0:.0f}s")
