"""2D views of the key spaces for the viewer (PCA + UMAP), per layer pair.

usage: uv run --with umap-learn --with numpy python project.py <donor> <recipient>
needs data/swap_<donor>_to_<recipient>.json (swap.py). writes data/view_<donor>_to_<recipient>.json
"""
import json
import os
import sys
import time

import numpy as np
import umap

import geometry as G

donor, recip = sys.argv[1], sys.argv[2]
DATA = G.DATA
with open(os.path.join(DATA, f"swap_{donor}_to_{recip}.json")) as f:
    sw = json.load(f)
KA, KB = G.load_keys(donor), G.load_keys(recip)
split = sw["split"]
ids = sorted(split["train"] + split["val"] + split["test"])
pos = {i: n for n, i in enumerate(ids)}
tr = [pos[i] for i in split["train"]]
te = [pos[i] for i in split["test"]]

nA, nB = sw["n_layers"]["donor"], sw["n_layers"]["recipient"]
pairs = [(r["LA"], r["LB"]) for r in sw["sweep"] if r["fa"] == r["fr"]]
if (sw["best"]["LA"], sw["best"]["LB"]) not in pairs:
    pairs.append((sw["best"]["LA"], sw["best"]["LB"]))
acc = {(r["LA"], r["LB"]): r["acc"] for r in sw["sweep"]}


def pca2(X, ref=None):
    """Project X on the top-2 PCs of ref (default X). Returns coords and variance share."""
    ref = X if ref is None else ref
    mu = ref.mean(0)
    _, S, Vt = np.linalg.svd(ref - mu, full_matrices=False)
    return (X - mu) @ Vt[:2].T, float((S[:2] ** 2).sum() / (S ** 2).sum())


def mknn(X, Y, k=10):
    """Mutual k-NN alignment (the PRH metric): mean overlap of k-NN sets, cosine."""
    def nn(Z):
        Z = Z - Z.mean(0)
        Z = Z / np.linalg.norm(Z, axis=1, keepdims=True)
        s = Z @ Z.T
        np.fill_diagonal(s, -np.inf)
        return np.argsort(-s, 1)[:, :k]
    a, b = nn(X), nn(Y)
    return float(np.mean([len(set(a[i]) & set(b[i])) / k for i in range(len(X))]))


def umap2(X):
    X = X - X.mean(0)
    return umap.UMAP(n_neighbors=15, min_dist=0.15, metric="cosine", random_state=0).fit_transform(X)


def r3(a):
    return np.round(np.asarray(a, dtype=np.float64), 3).tolist()


t0 = time.time()
views = []
for LA, LB in pairs:
    A, B = KA[ids, LA], KB[ids, LB]
    rot = G.procrustes(A[tr], B[tr])
    rnd = G.random_rotation(A[tr], B[tr])
    Ar, Ax = rot(A), rnd(A)
    b2, bvar = pca2(B)
    a2, avar = pca2(A)
    u_rot = umap2(np.concatenate([B, Ar]))
    u_rnd = umap2(np.concatenate([B, Ax]))
    n = len(ids)
    views.append({
        "LA": LA, "LB": LB, "fa": round(LA / nA, 2), "fb": round(LB / nB, 2),
        "transfer_val": acc.get((LA, LB)),
        "self_val": sw["self_by_LB"].get(str(LB)),
        "mknn": mknn(A, B),
        "nn_top1_test": {"rotated": G.nn_top1(Ar[te], B[te]), "random": G.nn_top1(Ax[te], B[te])},
        "pca_var": {"donor": avar, "recipient": bvar},
        "pca": {"b": r3(b2), "a_own": r3(a2), "a_rot": r3(pca2(Ar, B)[0]), "a_rand": r3(pca2(Ax, B)[0])},
        "umap": {"b_rot": r3(u_rot[:n]), "a_rot": r3(u_rot[n:]), "b_rand": r3(u_rnd[:n]), "a_rand": r3(u_rnd[n:])},
    })
    v = views[-1]
    print(f"LA {LA:2d} LB {LB:2d}  transfer {v['transfer_val']}  mknn {v['mknn']:.3f}  "
          f"nn@1 rot {v['nn_top1_test']['rotated']:.2f} rand {v['nn_top1_test']['random']:.2f}  "
          f"pca var B {bvar:.2f}  ({time.time()-t0:.0f}s)")

# mutual kNN at every matched depth (finer curve than the transfer sweep)
mk_curve = []
for LB in range(1, nB):
    LA = max(1, round(LB / nB * nA))
    mk_curve.append({"LA": LA, "LB": LB, "fb": round(LB / nB, 3), "mknn": mknn(KA[ids, LA], KB[ids, LB])})

with open(os.path.join(DATA, f"view_{donor}_to_{recip}.json"), "w") as f:
    json.dump({"ids": ids, "views": views, "mknn_curve": mk_curve}, f)
print(f"done {time.time()-t0:.0f}s")
