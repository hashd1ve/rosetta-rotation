"""Data for the explainer page (story/data.json). Reads every experiment's output; skips what is missing.

usage: python3 story_data.py [path/to/land-110m.json]
"""
import json
import os
import sys

import numpy as np

import geometry as G
from common import DATA, HERE, load_facts, matches

relations, facts = load_facts()
byid = {f["id"]: f for f in facts}
NAMES = {"qwen": "Qwen2.5-1.5B", "smol": "SmolLM2-1.7B", "olmi": "Olmicro-1.4B"}
SHORT = {"qwen": "Qwen", "smol": "SmolLM2", "olmi": "Olmicro"}


def jl(name):
    p = os.path.join(DATA, name)
    if not os.path.exists(p):
        return None
    with open(p) as f:
        return json.load(f)


def first_line(s):
    return s.split("\n")[0].strip()


def tpl(fid):
    f = byid[fid]
    return relations[f["relation"]]["template"]


out = {"models": NAMES, "short": SHORT, "facts": {}}
used = set()


def use(fid):
    used.add(fid)
    return fid


# ---------- swap results per direction ----------
dirs = {}
for d, r in (("qwen", "smol"), ("smol", "qwen"), ("olmi", "qwen"), ("qwen", "olmi")):
    sw = jl(f"swap_{d}_to_{r}.json")
    if not sw:
        continue
    dirs[f"{d}_{r}"] = {
        "donor": d, "recipient": r, "best": sw["best"], "n_layers": sw["n_layers"], "n": sw["n_test_pairs"], "n_val": len(sw["split"]["val"]),
        "test": {k: v for k, v in sw["test"].items()},
        "sweep": sw["sweep"], "self_by_LB": sw["self_by_LB"],
    }
out["directions"] = dirs

# hook examples and per-relation success (qwen -> smol)
sw = jl("swap_qwen_to_smol.json")
ex = []
per_rel = {}
for e in sw["examples"]:
    x, y = e["x"], e["y"]
    ok = {c: bool(matches(e["outs"][c], byid[x]["aliases"])) for c in ("self", "rotated", "random_rotation")}
    per_rel.setdefault(byid[x]["relation"], []).append(ok["rotated"])
    if ok["rotated"] and ok["self"]:
        ex.append({"x": use(x), "y": use(y), "none": first_line(e["outs"]["none"]), "self": first_line(e["outs"]["self"]),
                   "rotated": first_line(e["outs"]["rotated"]), "random": first_line(e["outs"]["random_rotation"])})
want = ["France", "Mona Lisa", "gold", "Wolfgang Amadeus Mozart", "Moby-Dick", "iPhone", "Eiffel Tower", "Toronto"]
hook = []
for w in want:
    hook += [e for e in ex if byid[e["x"]]["subject"] == w][:1]
rels_seen = {byid[e["x"]]["relation"] for e in hook}
for e in ex:
    if len(hook) >= 8:
        break
    if byid[e["x"]]["relation"] not in rels_seen:
        hook.append(e)
        rels_seen.add(byid[e["x"]]["relation"])
out["hook"] = hook
out["per_relation"] = {k: {"acc": float(np.mean(v)), "n": len(v)} for k, v in per_rel.items()}

# ---------- different alphabets, same shape ----------
K = {t: G.load_keys(t) for t in ("qwen", "smol", "olmi")}
L = {"qwen": 8, "smol": 12, "olmi": dirs.get("olmi_qwen", {}).get("best", {}).get("LA", 6)}
subs = ["France", "Spain", "Italy", "Japan", "China", "gold", "silver", "iron", "Wolfgang Amadeus Mozart",
        "Ludwig van Beethoven", "Albert Einstein", "Pride and Prejudice", "Wuthering Heights", "Moby-Dick"]
sid = [next(f["id"] for f in facts if f["subject"] == s) for s in subs]


def cosm(X, mu):
    X = X - mu
    X = X / np.linalg.norm(X, axis=1, keepdims=True)
    return X @ X.T


sim = {}
for t in K:
    mu = K[t][:, L[t]].mean(0)
    sim[t] = np.round(cosm(K[t][sid, L[t]], mu), 3).tolist()
# honest agreement: within one relation, so the template does not inflate it
rel = np.array([f["relation"] for f in facts])
agree = {}
for r in ("country_capital", "person_country", "book_author", "element_symbol"):
    ids = [f["id"] for f in facts if f["relation"] == r]
    M = {t: cosm(K[t][ids, L[t]], K[t][ids, L[t]].mean(0)) for t in K}
    iu = np.triu_indices(len(ids), 1)
    agree[r] = {f"{a}_{b}": float(np.corrcoef(M[a][iu], M[b][iu])[0, 1]) for a, b in (("qwen", "smol"), ("qwen", "olmi"), ("smol", "olmi"))}
fr = next(f["id"] for f in facts if f["subject"] == "France")
q = K["qwen"][:, L["qwen"]]
s = K["smol"][:, L["smol"]][:, : q.shape[1]]
raw = float(np.mean([np.corrcoef(a, b)[0, 1] for a, b in zip(q - q.mean(0), s - s.mean(0))]))


def barcode(t, n=64):
    v = K[t][fr, L[t]] - K[t][:, L[t]].mean(0)
    v = v[:n] / np.abs(v[:n]).max()
    return np.round(v, 3).tolist()


nn = {}
for subj in ("France", "gold", "Wolfgang Amadeus Mozart", "Pride and Prejudice", "iPhone"):
    i = next(f["id"] for f in facts if f["subject"] == subj)
    nn[subj] = {}
    for t in K:
        X = K[t][:, L[t]]
        X = X - X.mean(0)
        X = X / np.linalg.norm(X, axis=1, keepdims=True)
        order = [int(j) for j in np.argsort(-(X @ X[i]))[1:5]]
        nn[subj][t] = [byid[j]["subject"] for j in order]
out["shape"] = {"subjects": subs, "sim": sim, "agree": agree, "raw_corr": raw, "barcode": {t: barcode(t) for t in K},
                "dims": {t: int(K[t].shape[2]) for t in K}, "layers": L, "nn": nn}

# ---------- rotation animation (from the lab viewer data) ----------
vw = jl("view_qwen_to_smol.json")
if vw:
    v = next(x for x in vw["views"] if x["LA"] == sw["best"]["LA"] and x["LB"] == sw["best"]["LB"])
    split = {i: k for k, ids in sw["split"].items() for i in ids}
    out["rotation"] = {"ids": vw["ids"], "test": [split[i] == "test" for i in vw["ids"]],
                       "rel": [byid[i]["relation"] for i in vw["ids"]], "subj": [byid[i]["subject"] for i in vw["ids"]],
                       "b": v["pca"]["b"], "a_own": v["pca"]["a_own"], "a_rot": v["pca"]["a_rot"], "a_rand": v["pca"]["a_rand"],
                       "var": v["pca_var"], "nn": v["nn_top1_test"], "LA": v["LA"], "LB": v["LB"],
                       "mknn_curve": vw["mknn_curve"]}
    # "Pasted in as-is": the donor's numbers without any rotation, on the recipient's top-2 PCs.
    ids = vw["ids"]
    A = K["qwen"][ids, v["LA"]].astype(np.float64)
    B = K["smol"][ids, v["LB"]].astype(np.float64)
    tr = [n for n, i in enumerate(ids) if split[i] == "train"]
    mu = B.mean(0)
    Vt = np.linalg.svd(B - mu, full_matrices=False)[2][:2]
    b2 = (B - mu) @ Vt.T
    flip = np.sign((b2 * np.asarray(v["pca"]["b"])).sum(0))  # match the stored PCA signs
    raw = (G.as_is(A[tr], B[tr])(A) - mu) @ Vt.T * flip
    out["rotation"]["a_raw"] = np.round(raw, 3).tolist()
    # 3D "constellations": SmolLM2's top-3 directions, Qwen's keys after the fitted rotation,
    # eight words of each kind spread over its cluster, joined by a minimum spanning tree
    Ar = G.procrustes(A[tr], B[tr])(A)
    V3 = np.linalg.svd(B - mu, full_matrices=False)[2][:3]
    b3, a3 = (B - mu) @ V3.T, (Ar - mu) @ V3.T
    sc = np.sqrt((b3 ** 2).sum(1).mean())
    b3, a3 = b3 / sc, a3 / sc
    relv = np.array([byid[i]["relation"] for i in ids])
    pick, edges = [], []
    for r in relations:
        idx = np.where(relv == r)[0]
        if not len(idx):
            continue
        c = b3[idx].mean(0)
        dist = ((b3[idx] - c) ** 2).sum(1)
        idx = idx[dist <= np.quantile(dist, 0.7)]  # leave out the stragglers
        sel = [idx[np.argmin(((b3[idx] - c) ** 2).sum(1))]]
        while len(sel) < 8:  # spread the eight stars over the constellation (farthest-point sampling)
            sel.append(idx[np.argmax(np.min(((b3[idx][:, None] - b3[sel][None]) ** 2).sum(-1), 1))])
        sel = np.array(sel)
        base = len(pick)
        pick += [int(i) for i in sel]
        P = b3[sel]
        inside = [0]
        while len(inside) < len(sel):
            i, j = min(((i, j) for i in inside for j in range(len(sel)) if j not in inside), key=lambda e: float(((P[e[0]] - P[e[1]]) ** 2).sum()))
            inside.append(j)
            edges.append([base + i, base + j])
    c0 = b3[pick].mean(0)  # turn about the middle of the picked stars
    out["sky"] = {"subj": [byid[ids[n]]["subject"] for n in pick], "rel": [str(relv[n]) for n in pick],
                  "b": np.round(b3[pick] - c0, 3).tolist(), "a": np.round(a3[pick] - c0, 3).tolist(), "edges": edges}
    U3, _, W3 = np.linalg.svd((b3[pick] - c0).T @ (a3[pick] - c0))  # best turn of the 3D shadow itself
    Q3 = U3 @ W3
    out["sky"]["best_deg"] = float(np.degrees(np.arccos(np.clip((np.trace(Q3) - 1) / 2, -1, 1))))

# ---------- experiments with Qwen as recipient ----------
geo = jl("geo.json")
if geo:
    out["geo"] = geo
    out["geo"]["place_subj"] = [byid[i]["subject"] for i in geo["place_ids"]]
    out["geo"]["place_rel"] = [byid[i]["relation"] for i in geo["place_ids"]]
    out["geo"]["time_subj"] = [byid[i]["subject"] for i in geo["time_ids"]]
    out["geo"]["time_rel"] = [byid[i]["relation"] for i in geo["time_ids"]]
    for r in geo["people"]["rows"]:
        r["subj"] = byid[r["id"]]["subject"]
        r["group"] = byid[r["id"]]["group"]

tel = jl("cur_telephone.json")
if tel:
    xs = [x for x, _ in tel["pairs"]]
    laps = [{"lap": l["lap"], "acc": l["acc"], "cos": float(np.mean(l["cos"])),
             "same_subject": float(np.mean([n == x for n, x in zip(l["near"], xs)]))} for l in tel["laps"]]
    # drift stories: one row per test subject (first carrier only)
    seen, stories = set(), []
    for j, (x, y) in enumerate(tel["pairs"]):
        if x in seen:
            continue
        seen.add(x)
        stories.append({"x": x, "y": y, "near": [byid[l["near"][j]]["subject"] for l in tel["laps"]],
                        "outs": [l["outs"][j] for l in tel["laps"]], "hit": [l["hit"][j] for l in tel["laps"]]})
        used.update([x, y])
    pick = ["Eliud Kipchoge", "Kremlin", "Germinal", "The Handmaid's Tale", "Isaac Newton", "Viagra", "Boeing 747"]
    stories = sorted([s_ for s_ in stories if byid[s_["x"]]["subject"] in pick], key=lambda s_: pick.index(byid[s_["x"]]["subject"]))
    out["telephone"] = {"laps": laps, "one_hop": tel["one_hop"], "stories": stories, "layers": tel["layers"]}

mix = jl("cur_mix.json")
if mix:
    for r in mix["rows"]:
        used.update([r["x"], r["z"]])
    out["mix"] = mix
    subj = lambda i: byid[i]["subject"]
    find = lambda a, b: next((j for j, r in enumerate(mix["rows"]) if subj(r["x"]) == a and subj(r["z"]) == b), None)
    out["mixDefault"] = find("Panama", "Czech Republic") or 0
    odd = []
    for a, b in (("Panama", "Czech Republic"), ("South Korea", "Uruguay"), ("Finland", "Papua New Guinea"), ("Great Pyramid", "Golden Temple"),
                 ("Parthenon", "Taj Mahal"), ("Nutella", "Windows"), ("Polaroid", "Post-it"), ("The Shadow of the Wind", "Rebecca"),
                 ("Campbell's Soup Cans", "The Hay Wain"), ("The Picture of Dorian Gray", "Life of Pi")):
        j = find(a, b)
        if j is None:
            continue
        r = mix["rows"][j]
        clean = lambda o: o.rstrip(".").replace("the artist ", "").replace("J. K.", "J.K.").replace(", Saudi Arabia", "")
        third = list(dict.fromkeys(clean(o) for o, sx, sz in zip(r["outs"], r["says_x"], r["says_z"]) if not sx and not sz))
        odd.append({"row": j, "a": a, "b": b, "third": third})
    out["mixOdd"] = odd
    flips = [next((mix["alphas"][i] for i in range(len(mix["alphas"])) if r["pz"][i] > r["px"][i]), None) for r in mix["rows"]]
    fl = [f for f in flips if f is not None]
    out["mixStats"] = {"median_flip": float(np.median(fl)), "never": flips.count(None), "n": len(flips),
                       "third_share": float(np.mean([not a and not b for r in mix["rows"] for a, b in zip(r["says_x"], r["says_z"])]))}

noise = jl("cur_noise.json")
if noise:
    out["noise"] = {"curve": noise["curve"], "n": noise["n"],
                    "translated": {d: {"acc": v["acc"], "median_rel_err": float(np.median(v["rel_err"])),
                                       "err_share_top64": v["err_share_top64"], "noise_share_top64": v["noise_share_top64"]}
                                   for d, v in noise["translated"].items()}}

bor = jl("cur_borrow.json")
if bor:
    rows = bor["rows"]
    want = [("olmi", 8, "Corolla"), ("smol", 8, "Liberty Leading the People"), ("smol", 8, "The Card Players")]
    picked = []
    for d_, lb, sj in want:
        r = next((r for r in rows if r["donor"] == d_ and r["LB"] == lb and byid[r["x"]]["subject"] == sj), None)
        if r:
            picked.append(r)
            used.add(r["x"])
    distinct = {r["x"] for r in rows}
    out["borrow"] = picked
    out["borrowStats"] = {"facts": len(distinct), "recovered": 4, "random": sum(r["ok_random"] for r in rows)}

cg = jl("ckpt_geo.json")
if cg:
    out["ckpt_geo"] = cg
ck = jl("cur_ckpt.json")
if ck:
    out["ckpt"] = [{k: v for k, v in r.items() if k not in ("outs", "hit", "knows")} for r in ck["rows"]]
    cards = []
    for rev, sj in (("stage1-step0003000", "Canada"), ("stage1-step0003000", "Morocco"), ("stage1-step0001000", "Isaac Newton")):
        row = next(r for r in ck["rows"] if r["rev"] == rev)
        rec = {r["id"]: r for r in jl(f"recall_olmi@{rev}.json")}
        for (x, y), o, h, kn in zip(ck["pairs"], row["outs"], row["hit"], row["knows"]):
            if byid[x]["subject"] == sj and h and not kn:
                cards.append({"rev": rev, "x": use(x), "y": use(y), "own": first_line(rec[x]["out"]), "qwen": o})
                break
    out["ckptCards"] = cards

# ---------- how swaps fail (qwen -> smol) ----------
sw = jl("swap_qwen_to_smol.json")
if sw:
    LA_, LB_ = sw["best"]["LA"], sw["best"]["LB"]
    m_qs = G.procrustes(K["qwen"][sw["split"]["train"], LA_], K["smol"][sw["split"]["train"], LB_])
    rs = G.load_recall("smol")
    known_s = [f["id"] for f in facts if rs[f["id"]]["ok"]]
    mu_s = K["smol"][known_s, LB_].mean(0)
    kinds = {"ok": 0, "near": 0, "words": 0, "kept": 0, "other": 0}
    cards = {k: [] for k in kinds if k != "ok"}
    for e in sw["examples"]:
        x, y = e["x"], e["y"]
        if not matches(e["outs"]["self"], byid[x]["aliases"]):
            continue  # SmolLM2 fails even with its own key: not the rotation's fault
        o = first_line(e["outs"]["rotated"])
        if matches(o, byid[x]["aliases"]):
            kinds["ok"] += 1
            continue
        pool = [i for i in known_s if byid[i]["relation"] == byid[x]["relation"]]
        v = m_qs(K["qwen"][[x], LA_])[0] - mu_s
        b = K["smol"][pool, LB_] - mu_s
        order = [pool[j] for j in np.argsort(-(b @ v) / np.linalg.norm(b, axis=1))]
        near = [i for i in order[:3] if i != x]
        hit = next((i for i in near if matches(o, byid[i]["aliases"])), None)
        if matches(o, byid[y]["aliases"]):
            k = "kept"
        elif any(a.lower() in o.lower() for a in byid[x]["aliases"]):
            k = "words"
        elif hit is not None:
            k = "near"
        else:
            k = "other"
        kinds[k] += 1
        cards[k].append({"x": x, "y": y, "said": o, "near": hit})
    want = {"near": ["Uruguay", "Xbox", "Sonic the Hedgehog"], "kept": ["Claude Monet"], "words": ["Sunflowers"], "other": ["The Hay Wain"]}
    picked = []
    for k, subs in want.items():
        for sj in subs:
            c = next((c for c in cards[k] if byid[c["x"]]["subject"] == sj), None)
            if c and not any(byid[p["x"]]["subject"] == sj for p in picked):
                use(c["x"]), use(c["y"])
                if c["near"] is not None:
                    use(c["near"])
                picked.append({"kind": k, **c})
    out["failures"] = {"counts": kinds, "cards": picked}

# ---------- second round (extras.py) ----------
lin = jl("ext_linear.json")
if lin:
    out["linear"] = {k: lin[k] for k in ("LA", "LB", "dims")}
    out["linear"]["rows"] = [{k: r[k] for k in ("n", "map", "acc", "n_test", "nn_top1", "err_train", "err_test")} for r in lin["rows"]]

bl = jl("ext_blend.json")
if bl:
    c = bl["conds"]
    only_both = sum(1 for a, b, m in zip(c["smol"]["hit"], c["olmi"]["hit"], c["both"]["hit"]) if m and not a and not b)
    lost = sum(1 for a, b, m in zip(c["smol"]["hit"], c["olmi"]["hit"], c["both"]["hit"]) if not m and (a or b))
    out["blend"] = {"n": bl["n"], "err_cos": bl["err_cos"], "layers": bl["layers"], "LQ": bl["LQ"],
                    "conds": {k: {"acc": v["acc"], "err": v["err"]} for k, v in c.items()},
                    "only_both": only_both, "lost": lost}

sz = jl("ext_sizes.json")
if sz:
    out["sizes"] = {"rows": sz["rows"], "family": sz["family_mknn"], "LQ": sz["LQ"]}

lg = jl("ext_lang.json")
if lg:
    caps = {int(k): v for k, v in lg["names"].items()}
    def acc_on(block, keep):
        h = [hh for (x, _), hh in zip(block["pairs"], block["hit"]) if keep(x)]
        return {"acc": float(np.mean(h)) if h else None, "n": len(h)}
    differ = lambda x: caps[x][0] != byid[x]["subject"]
    res = {}
    for where in ("within", "across"):
        b = lg[where]
        res[where] = {lang: {"acc": b[lang]["acc"], "n": len(b[lang]["hit"])} for lang in ("en", "es", "zh")}
        res[where]["es_differ"] = acc_on({"pairs": b["pairs"], "hit": b["es"]["hit"]}, differ)
    if "zh_random" in lg["across"]:
        res["across"]["zh_random"] = lg["across"]["zh_random"]
    cards = []
    b = lg["across"]
    for want in ("France", "Japan", "Egypt", "Brazil", "Spain", "Germany", "Mexico", "Kenya"):
        for j, (x, y) in enumerate(b["pairs"]):
            if byid[x]["subject"] == want and b["zh"]["hit"][j] and len(cards) < 4:
                cards.append({"x": use(x), "y": use(y), "es": caps[x][0], "zh": caps[x][2], "said": b["zh"]["outs"][j], "es_said": b["es"]["outs"][j], "es_ok": b["es"]["hit"][j]})
                break
    res["cards"] = cards
    res["layers"] = {"LQ": lg["LQ"], "LA": lg["LA"], "LB": lg["LB"]}
    res["n_fit"] = lg["n_fit"]
    out["lang"] = res

bb = jl("ext_babel.json")
if bb:
    for i in bb["ids"]:
        use(i)
    out["babel"] = {"ids": bb["ids"], "names": bb["names"], "best": bb["best"], "layers": bb["layers"],
                    "coords": [{g: [[round(v, 3) for v in xy] for xy in c[g]] for g in ("en", "es", "zh")} for c in bb["coords"]]}

st = jl("ext_steer.json")
if st:
    keep = {name: [{"c": r["c"], "sign": r["sign"], "p": r["p"], "nll": r.get("nll")} for r in runs] for name, runs in st["runs"].items()}
    cs = [c for c in st["strengths"] if c > 0]
    DIAL = [11, 0, 26, 8, 21, 14]  # sentences shown in the dial, by index into the 60 prompts
    dial = {"prompts": [st["prompts"][j] for j in DIAL], "texts": {}, "ps": {}}
    for name in ("own", "rot_text", "rot_facts", "random"):
        if name not in st["runs"]:
            continue
        by = {(r["c"] * r["sign"]): r for r in st["runs"][name]}
        dial["texts"][name] = [[(st["baseline"]["outs"][j] if s_ == 0 else by[s_]["outs"][j]) for s_ in range(-max(cs), max(cs) + 1)] for j in DIAL]
        dial["ps"][name] = [[round(st["baseline"]["ps"][j] if s_ == 0 else by[s_]["ps"][j], 3) for s_ in range(-max(cs), max(cs) + 1)] for j in DIAL]
    out["steer"] = {"cos": st["cos"], "baseline": {"p": st["baseline"]["p"], "nll": st["baseline"].get("nll")}, "strengths": cs,
                    "runs": keep, "n": len(st["prompts"]), "dial": dial, "LA": st["LA"], "LB": st["LB"], "n_text_pairs": st["n_text_pairs"]}

for i in sorted(used | set(sid)):
    f = byid[i]
    out["facts"][i] = {"subj": f["subject"], "ans": f["answer"], "rel": f["relation"], "tpl": relations[f["relation"]]["template"]}

if len(sys.argv) > 1:
    with open(sys.argv[1]) as f:
        out["land"] = json.load(f)

dest = os.path.join(HERE, "docs", "data.json")
os.makedirs(os.path.dirname(dest), exist_ok=True)
with open(dest, "w") as f:
    json.dump(out, f, separators=(",", ":"), ensure_ascii=False)
print(dest, f"{os.path.getsize(dest)/1e3:.0f} KB", [k for k in out if k not in ("facts",)])
