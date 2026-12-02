"""Space and time inside the keys, and read across models with one rotation.

usage: python3 geo.py      (numpy only; needs keys for qwen/smol/olmi, data/attributes.json, swap results)
writes data/geo.json

Space: ridge probe from a key to the 3D unit vector of (lat, lon), cross-validated by fact (the probe never
sees the place it is scored on). Time: same with the year (birth, publication, painting).
Across models: donor keys are rotated into Qwen's space with a Procrustes map fitted ONLY on facts of the other
kind (geography read with a rotation fitted on books, paintings, people, elements and products), then read with
Qwen's probe, trained on the other folds.
"""
import json
import os

import numpy as np

import geometry as G
from common import DATA, load_facts

relations, facts = load_facts()
with open(os.path.join(DATA, "attributes.json")) as f:
    ATTR = {int(k): v for k, v in json.load(f).items()}
MODELS = ("qwen", "smol", "olmi")
K = {t: G.load_keys(t) for t in MODELS}
R = {t: G.load_recall(t) for t in MODELS}
rel = np.array([f["relation"] for f in facts])
PLACE = [f["id"] for f in facts if "lat" in ATTR.get(f["id"], {})]
TIME = [f["id"] for f in facts if "year" in ATTR.get(f["id"], {})]
LQ = 8


def best_donor_layer(donor, LB=LQ):
    with open(os.path.join(DATA, f"swap_{donor}_to_qwen.json")) as f:
        rows = [r for r in json.load(f)["sweep"] if r["LB"] == LB]
    return max(rows, key=lambda r: r["acc"])["LA"]


L = {"qwen": LQ, "smol": best_donor_layer("smol"), "olmi": best_donor_layer("olmi")}


def to_xyz(ids):
    lat = np.radians([ATTR[i]["lat"] for i in ids])
    lon = np.radians([ATTR[i]["lon"] for i in ids])
    return np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], 1)


def to_latlon(xyz):
    xyz = xyz / np.linalg.norm(xyz, axis=1, keepdims=True)
    return np.degrees(np.arcsin(np.clip(xyz[:, 2], -1, 1))), np.degrees(np.arctan2(xyz[:, 1], xyz[:, 0]))


def km(lat1, lon1, lat2, lon2):
    p1, p2, dl = np.radians(lat1), np.radians(lat2), np.radians(lon2 - lon1)
    a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 6371 * 2 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def center_by_relation(X, ids):
    """Remove each relation's mean key (the template shifts all keys of a relation together)."""
    X = X.copy()
    r = rel[ids]
    for v in np.unique(r):
        X[r == v] -= X[r == v].mean(0)
    return X


def ridge(Xtr, Ytr, lam):
    mx, my = Xtr.mean(0), Ytr.mean(0)
    Xc = Xtr - mx
    A = Xc @ Xc.T
    alpha = np.linalg.solve(A + lam * np.trace(A) / len(A) * np.eye(len(A)), Ytr - my)
    W = Xc.T @ alpha
    return lambda X: (X - mx) @ W + my


LAMS = [1e-3, 1e-2, 1e-1, 1.0, 10.0]


def fit_cv_lambda(X, Y, score, folds=4, seed=0):
    idx = np.random.default_rng(seed).permutation(len(X)) % folds
    best = None
    for lam in LAMS:
        pred = np.zeros_like(Y)
        for k in range(folds):
            tr, te = idx != k, idx == k
            pred[te] = ridge(X[tr], Y[tr], lam)(X[te])
        s = score(pred, Y)
        if best is None or s < best[0]:
            best = (s, lam)
    return best[1]


def folds_of(n, k=5, seed=0):
    return np.random.default_rng(seed).permutation(n) % k


def space_err(pred, Y):
    la, lo = to_latlon(pred)
    tla, tlo = to_latlon(Y)
    return float(np.median(km(la, lo, tla, tlo)))


def time_err(pred, Y):
    return float(np.median(np.abs(pred[:, 0] - Y[:, 0])))


def cv_predict(X, Y, score, apply_to=None):
    """5-fold CV; lambda chosen inside each training fold. apply_to: other feature rows (same facts) read
    with the probe trained on the other folds."""
    f = folds_of(len(X))
    pred = np.zeros_like(Y)
    other = None if apply_to is None else {k: np.zeros_like(Y) for k in apply_to}
    for k in range(5):
        tr, te = f != k, f == k
        lam = fit_cv_lambda(X[tr], Y[tr], score)
        probe = ridge(X[tr], Y[tr], lam)
        pred[te] = probe(X[te])
        if apply_to:
            for name, Z in apply_to.items():
                other[name][te] = probe(Z[te])
    return pred, other


def years(ids):
    return np.array([[ATTR[i]["year"]] for i in ids], dtype=np.float64)



def main():
    out = {"layers": L, "place_ids": PLACE, "time_ids": TIME}

    # --- 1. how the map and the clock sharpen with depth, each model on its own keys ---
    depth = {}
    for t in MODELS:
        n = K[t].shape[1] - 1
        rows = []
        for layer in range(0, n + 1, max(1, n // 14)):
            Xp = center_by_relation(K[t][PLACE, layer].astype(np.float64), PLACE)
            Xt = center_by_relation(K[t][TIME, layer].astype(np.float64), TIME)
            ps, _ = cv_predict(Xp, to_xyz(PLACE), space_err)
            pt, _ = cv_predict(Xt, years(TIME), time_err)
            rows.append({"layer": layer, "frac": layer / n, "km": space_err(ps, to_xyz(PLACE)), "years": time_err(pt, years(TIME))})
        depth[t] = rows
        print(t, " ".join(f"L{r['layer']}:{r['km']:.0f}km/{r['years']:.0f}y" for r in rows))
    out["depth"] = depth

    # --- 2. world map and timeline at the swap layers: own probe, and Qwen's probe through the rotation ---
    GEO_RELS = {"country_capital", "city_country", "landmark_city"}
    # The map rotation also leaves out birthplaces: their answers are countries, and people's keys carry geography.
    SPACE_EXCL = GEO_RELS | {"person_country"}
    TIME_RELS = {"person_country", "book_author", "painting_painter"}


    def rotation_from(donor, exclude):
        """Procrustes donor -> Qwen fitted only on facts whose relation is NOT in `exclude`."""
        ids = [f["id"] for f in facts if f["relation"] not in exclude]
        return G.procrustes(K[donor][ids, L[donor]], K["qwen"][ids, LQ]), G.random_rotation(K[donor][ids, L[donor]], K["qwen"][ids, LQ]), len(ids)


    for kind, ids, Y, score, excl in (("space", PLACE, to_xyz(PLACE), space_err, SPACE_EXCL),
                                      ("time", TIME, years(TIME), time_err, TIME_RELS)):
        Xq = center_by_relation(K["qwen"][ids, LQ].astype(np.float64), ids)
        apply = {}
        own = {}
        nfit = {}
        for d in ("smol", "olmi"):
            m, mr, nfit[d] = rotation_from(d, excl)
            apply[f"{d}_rotated"] = center_by_relation(m(K[d][ids, L[d]]).astype(np.float64), ids)
            apply[f"{d}_random"] = center_by_relation(mr(K[d][ids, L[d]]).astype(np.float64), ids)
            own[d], _ = cv_predict(center_by_relation(K[d][ids, L[d]].astype(np.float64), ids), Y, score)
        pq, other = cv_predict(Xq, Y, score, apply)
        res = {"n_fit_rotation": nfit}
        if kind == "space":
            tla, tlo = to_latlon(Y)
            res["true"] = np.round(np.stack([tla, tlo], 1), 2).tolist()

            def pack(P):
                la, lo = to_latlon(P)
                return {"latlon": np.round(np.stack([la, lo], 1), 2).tolist(), "km": np.round(km(la, lo, tla, tlo)).tolist(),
                        "median_km": float(np.median(km(la, lo, tla, tlo)))}
        else:
            res["true"] = Y[:, 0].tolist()

            def pack(P):
                e = np.abs(P[:, 0] - Y[:, 0])
                r = np.corrcoef(np.argsort(np.argsort(P[:, 0])), np.argsort(np.argsort(Y[:, 0])))[0, 1]
                return {"pred": np.round(P[:, 0], 1).tolist(), "median_abs": float(np.median(e)), "spearman": float(r)}
        res["qwen_own"] = pack(pq)
        if kind == "space":  # the looser fit, with birthplaces allowed, for comparison
            loose, n_loose = {}, 0
            for d in ("smol", "olmi"):
                m, _, n_loose = rotation_from(d, GEO_RELS)
                loose[d] = center_by_relation(m(K[d][ids, L[d]]).astype(np.float64), ids)
            _, oth = cv_predict(Xq, Y, score, loose)
            res["with_birthplaces"] = {"n_fit": n_loose, **{d: pack(oth[d])["median_km"] for d in ("smol", "olmi")}}
        for d in ("smol", "olmi"):
            res[f"{d}_own"] = pack(own[d])
            res[f"{d}_via_qwen_probe"] = pack(other[f"{d}_rotated"])
            res[f"{d}_random_rotation"] = pack(other[f"{d}_random"])
        # baseline: always predict the mean of the training folds
        f = folds_of(len(Y))
        base = np.zeros_like(Y)
        for k in range(5):
            base[f == k] = Y[f != k].mean(0)
        res["mean_baseline"] = pack(base)
        out[kind] = res
        key = "median_km" if kind == "space" else "median_abs"
        print(kind, {k: round(v[key], 1) for k, v in res.items() if isinstance(v, dict) and key in v})

    # --- 3. the geography probe applied to PEOPLE: where does it put Mozart? ---
    Xp = center_by_relation(K["qwen"][PLACE, LQ].astype(np.float64), PLACE)
    lam = fit_cv_lambda(Xp, to_xyz(PLACE), space_err)
    probe = ridge(Xp, to_xyz(PLACE), lam)
    people = [f["id"] for f in facts if f["relation"] == "person_country"]
    cap = {f["subject"].lower().removeprefix("the "): f["id"] for f in facts if f["relation"] == "country_capital"}
    la, lo = to_latlon(probe(center_by_relation(K["qwen"][people, LQ].astype(np.float64), people)))
    ppl = []
    for i, a, b in zip(people, la, lo):
        ans = facts[i]["answer"].lower().removeprefix("the ")
        c = cap.get(ans)
        row = {"id": i, "lat": round(float(a), 2), "lon": round(float(b), 2), "country": facts[i]["answer"]}
        if c is not None:
            row["country_latlon"] = [ATTR[c]["lat"], ATTR[c]["lon"]]
            row["km"] = round(float(km(a, b, ATTR[c]["lat"], ATTR[c]["lon"])))
        ppl.append(row)
    # control: the same people with their birth countries shuffled
    d_true = [r["km"] for r in ppl if "km" in r]
    rng = np.random.default_rng(0)
    withc = [r for r in ppl if "km" in r]
    perm = rng.permutation(len(withc))
    d_shuf = [float(km(r["lat"], r["lon"], *withc[j]["country_latlon"])) for r, j in zip(withc, perm)]
    out["people"] = {"rows": ppl, "median_km": float(np.median(d_true)), "median_km_shuffled": float(np.median(d_shuf)), "n": len(d_true)}
    print(f"people located by the place probe: median {np.median(d_true):.0f} km from their birth country's capital "
          f"(shuffled countries {np.median(d_shuf):.0f} km), n={len(d_true)}")

    with open(os.path.join(DATA, "geo.json"), "w") as f:
        json.dump(out, f)


if __name__ == "__main__":
    main()
