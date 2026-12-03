"""Second round of experiments for the page (all on the Mac).

usage: python3 extras.py [linear] [blend] [sizes] [lang] [steer]     (default: all, in that order)
needs the keys/recall of qwen, smol, olmi (extract.py), the swap results (swap.py) and, for sizes,
keys of the other Olmicro sizes (sizes.sh). Writes data/ext_<name>.json.

linear  a rotation against an unconstrained linear map, fitted on few or many pairs (Qwen -> SmolLM2)
blend   two translations of the same word (from SmolLM2 and from Olmicro), averaged, into Qwen
sizes   the five Olmicro sizes, each rotated into Qwen
lang    keys read from Spanish and Chinese prompts, used in English prompts (Qwen, and SmolLM2 via the rotation)
steer   a positive-minus-negative direction from Qwen, rotated into SmolLM2 and added while it writes
"""
import gc
import json
import os
import sys
import time

import numpy as np
import torch

import geometry as G
from common import DATA, PREFIX, load, load_facts, matches, run_all, seed_all, subject_pos

WHAT = sys.argv[1:] or ["linear", "blend", "sizes", "lang", "steer"]
seed_all()
relations, facts = load_facts()
byid = {f["id"]: f for f in facts}

# same subject split as swap.py
rng = np.random.default_rng(0)
subjects = sorted({f["subject"] for f in facts})
rng.shuffle(subjects)
c1, c2 = int(0.6 * len(subjects)), int(0.8 * len(subjects))
part = {s: ("train" if i < c1 else "val" if i < c2 else "test") for i, s in enumerate(subjects)}
rng = np.random.default_rng(7)

K = {t: G.load_keys(t) for t in ("qwen", "smol", "olmi")}
R = {t: G.load_recall(t) for t in ("qwen", "smol", "olmi")}
knows = lambda t, i: R[t][i]["ok"]
LQ = 8  # Qwen layer used as recipient in the follow-ups (curiosities.py)
t0 = time.time()


def log(*a):
    print(*a, f"({time.time() - t0:.0f}s)", flush=True)


def save(name, obj):
    with open(os.path.join(DATA, f"ext_{name}.json"), "w") as f:
        json.dump(obj, f)


def jl(name):
    with open(os.path.join(DATA, name)) as f:
        return json.load(f)


def best_donor_layer(donor, LB):
    rows = [r for r in jl(f"swap_{donor}_to_qwen.json")["sweep"] if r["LB"] == LB]
    return max(rows, key=lambda r: r["acc"])["LA"]


def carriers(xs, k, pool):
    """(x, y): x's key goes into y's prompt; same relation, different answer."""
    pairs = []
    for x in xs:
        fx = byid[x]
        cands = [i for i in pool if byid[i]["relation"] == fx["relation"] and i != x
                 and not matches(byid[i]["answer"], fx["aliases"]) and not matches(fx["answer"], byid[i]["aliases"])]
        for y in rng.choice(cands, size=min(k, len(cands)), replace=False):
            pairs.append((x, int(y)))
    return pairs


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


class Lin:
    """Unconstrained linear map z_B = mu_B + (z_A - mu_A) W, fitted by (ridge) least squares."""

    def __init__(self, A, B, lam=0.0):
        self.mu_a, self.mu_b = A.mean(0), B.mean(0)
        Ac, Bc = (A - self.mu_a).astype(np.float64), (B - self.mu_b).astype(np.float64)
        if lam == 0:
            self.W = np.linalg.pinv(Ac) @ Bc  # minimum-norm solution when there are fewer pairs than dimensions
        else:  # dual form: n x n instead of d x d
            n = len(Ac)
            self.W = Ac.T @ np.linalg.solve(Ac @ Ac.T + lam * np.eye(n), Bc)

    def __call__(self, za):
        return (self.mu_b + (za - self.mu_a) @ self.W).astype(np.float32)


def rel_err(pred, true, mu):
    return float(np.mean(np.linalg.norm(pred - true, axis=1) / np.linalg.norm(true - mu, axis=1)))


class Recipient:
    """One model loaded at a time (16 GB of RAM)."""

    def __init__(self, tag):
        self.tag = tag
        self.tok, self.model, self.dev = load(tag)

    def swap(self, pairs, LB, vecs, prompts=None):
        prompts = prompts or [byid[y]["prompt"] for _, y in pairs]
        ends = [byid[y]["subj_end"] for _, y in pairs]
        outs, _ = run_all(self.tok, self.model, self.dev, prompts, ends, swap_layer=LB, swap_vecs=np.asarray(vecs, np.float32))
        return outs

    def close(self):
        del self.model
        gc.collect()
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()


def hits(outs, pairs):
    return [bool(matches(o, byid[x]["aliases"])) for o, (x, _) in zip(outs, pairs)]


def line(o):
    return o.split("\n")[0].strip()


# ---------------- rotation vs free linear map ----------------
def run_linear():
    sw = jl("swap_qwen_to_smol.json")
    LA, LB = sw["best"]["LA"], sw["best"]["LB"]
    train, val = sw["split"]["train"], sw["split"]["val"]
    test_pairs = [(e["x"], e["y"]) for e in sw["examples"]]
    tx = [x for x, _ in test_pairs]
    te = sw["split"]["test"]
    A, B = K["qwen"][:, LA], K["smol"][:, LB]
    perm = list(np.random.default_rng(3).permutation(train))
    sizes = [16, 32, 64, 128, len(train)]
    rec = Recipient("smol")
    rows = []
    for n in sizes:
        tr = perm[:n]
        At, Bt = A[tr], B[tr]
        # ridge strength picked on validation keys (no model runs): nearest-neighbour retrieval, then error
        scale = float(np.mean(np.sum((At - At.mean(0)) ** 2, 1)))
        best = None
        for c in (1e-3, 1e-2, 1e-1, 1, 10):
            m = Lin(At, Bt, c * scale)
            score = (G.nn_top1(m(A[val]), B[val]), -rel_err(m(A[val]), B[val], Bt.mean(0)))
            if best is None or score > best[0]:
                best = (score, c)
        maps = {"rotation": G.procrustes(At, Bt), "linear": Lin(At, Bt), "ridge": Lin(At, Bt, best[1] * scale)}
        for name, m in maps.items():
            outs = rec.swap(test_pairs, LB, m(A[tx]))
            h = hits(outs, test_pairs)
            rows.append({"n": n, "map": name, "acc": float(np.mean(h)), "n_test": len(h),
                         "nn_top1": G.nn_top1(m(A[te]), B[te]),
                         "err_train": rel_err(m(At), Bt, Bt.mean(0)), "err_test": rel_err(m(A[te]), B[te], Bt.mean(0)),
                         "ridge_c": best[1] if name == "ridge" else None})
            r = rows[-1]
            log(f"  linear n={n:3d} {name:8s} swap {r['acc']:.3f}  nn@1 {r['nn_top1']:.2f}  "
                f"err train {r['err_train']:.2f} test {r['err_test']:.2f}")
    rec.close()
    save("linear", {"LA": LA, "LB": LB, "dims": [int(A.shape[1]), int(B.shape[1])], "rows": rows})


# ---------------- two translations averaged ----------------
def run_blend():
    L = {"smol": best_donor_layer("smol", LQ), "olmi": best_donor_layer("olmi", LQ)}
    tr = [f["id"] for f in facts if part[f["subject"]] == "train" and all(knows(t, f["id"]) for t in ("qwen", "smol", "olmi"))]
    te = [f["id"] for f in facts if part[f["subject"]] == "test" and all(knows(t, f["id"]) for t in ("qwen", "smol", "olmi"))]
    qwen_known = [f["id"] for f in facts if knows("qwen", f["id"])]
    pairs = carriers(te, 2, qwen_known)
    xs = [x for x, _ in pairs]
    own = K["qwen"][xs, LQ]
    mu = K["qwen"][tr, LQ].mean(0)
    rot = {d: G.procrustes(K[d][tr, L[d]], K["qwen"][tr, LQ])(K[d][xs, L[d]]) for d in ("smol", "olmi")}
    conds = {"own": own, "smol": rot["smol"], "olmi": rot["olmi"], "both": (rot["smol"] + rot["olmi"]) / 2}
    e1, e2 = rot["smol"] - own, rot["olmi"] - own
    err_cos = np.sum(e1 * e2, 1) / (np.linalg.norm(e1, axis=1) * np.linalg.norm(e2, axis=1))
    rec = Recipient("qwen")
    res = {}
    for name, v in conds.items():
        outs = rec.swap(pairs, LQ, v)
        h = hits(outs, pairs)
        res[name] = {"acc": float(np.mean(h)), "err": rel_err(v, own, mu), "hit": h, "outs": [line(o) for o in outs]}
        log(f"  blend {name:5s} swap {res[name]['acc']:.3f}  error {res[name]['err']:.2f}")
    rec.close()
    log(f"  blend: cosine between the two errors {np.mean(err_cos):.2f}")
    save("blend", {"layers": L, "LQ": LQ, "pairs": pairs, "n": len(pairs), "err_cos": float(np.mean(err_cos)), "conds": res})


# ---------------- the Olmicro family ----------------
SIZES = [("olmi275m", "275M"), ("olmi450m", "450M"), ("olmi810m", "810M"), ("olmi", "1.4B"), ("olmi2.7b", "2.7B")]


def run_sizes():
    have = [(t, s) for t, s in SIZES if os.path.exists(os.path.join(DATA, f"keys_{t}.npy"))]
    qwen_known = [f["id"] for f in facts if knows("qwen", f["id"])]
    tr = [i for i in qwen_known if part[byid[i]["subject"]] == "train"]
    va = [i for i in qwen_known if part[byid[i]["subject"]] == "val"]
    te = [i for i in qwen_known if part[byid[i]["subject"]] == "test"]
    val_pairs, test_pairs = carriers(va, 1, qwen_known), carriers(te, 2, qwen_known)
    vx, tx = [x for x, _ in val_pairs], [x for x, _ in test_pairs]
    B = K["qwen"][:, LQ]
    rec = Recipient("qwen")
    rows, chosen = [], {}
    for tag, size in have:
        KA, RA = G.load_keys(tag), G.load_recall(tag)
        nA = KA.shape[1] - 1
        sweep = []
        for fa in (0.2, 0.3, 0.4, 0.5):
            LA = max(1, round(fa * nA))
            m = G.procrustes(KA[tr, LA], B[tr])
            sweep.append((float(np.mean(hits(rec.swap(val_pairs, LQ, m(KA[vx, LA])), val_pairs))), LA))
        acc_val, LA = max(sweep)
        m = G.procrustes(KA[tr, LA], B[tr])
        h = hits(rec.swap(test_pairs, LQ, m(KA[tx, LA])), test_pairs)
        kn = [RA[x]["ok"] for x in tx]
        mr = G.random_rotation(KA[tr, LA], B[tr])
        h_rand = hits(rec.swap(test_pairs, LQ, mr(KA[tx, LA])), test_pairs)
        ids = qwen_known
        rows.append({"tag": tag, "size": size, "layers": nA, "width": int(KA.shape[2]), "LA": LA, "val": acc_val,
                     "recall": float(np.mean([r["ok"] for r in RA.values()])), "acc": float(np.mean(h)), "n": len(h),
                     "acc_random": float(np.mean(h_rand)),
                     "acc_known": float(np.mean([a for a, k in zip(h, kn) if k])) if any(kn) else None,
                     "n_known": int(sum(kn)), "nn_top1": G.nn_top1(m(KA[te, LA]), B[te]),
                     "mknn_qwen": mknn(KA[ids, LA], B[ids]), "mknn_smol": mknn(KA[ids, LA], K["smol"][ids, 10])})
        chosen[tag] = (KA, LA)
        r = rows[-1]
        log(f"  {size:5s} L{LA}/{nA} w{r['width']}: recall {r['recall']:.2f}  swap {r['acc']:.3f} (random {r['acc_random']:.3f}, "
            f"known {r['acc_known']})  nn@1 {r['nn_top1']:.2f}  mknn qwen {r['mknn_qwen']:.3f}")
    rec.close()
    ids = qwen_known
    tags = [t for t, _ in have]
    mat = [[mknn(chosen[a][0][ids, chosen[a][1]], chosen[b][0][ids, chosen[b][1]]) if a != b else 1.0 for b in tags] for a in tags]
    save("sizes", {"LQ": LQ, "rows": rows, "family_mknn": {"tags": [s for _, s in have], "m": mat}})


# ---------------- other languages ----------------
# country -> (Spanish name, Spanish prompt, Chinese name). Prompts carry their own article/contraction.
LANG = {
    "France": ("Francia", "La capital de Francia es", "法国"),
    "Germany": ("Alemania", "La capital de Alemania es", "德国"),
    "Italy": ("Italia", "La capital de Italia es", "意大利"),
    "Spain": ("España", "La capital de España es", "西班牙"),
    "Portugal": ("Portugal", "La capital de Portugal es", "葡萄牙"),
    "Greece": ("Grecia", "La capital de Grecia es", "希腊"),
    "Austria": ("Austria", "La capital de Austria es", "奥地利"),
    "Poland": ("Polonia", "La capital de Polonia es", "波兰"),
    "Sweden": ("Suecia", "La capital de Suecia es", "瑞典"),
    "Norway": ("Noruega", "La capital de Noruega es", "挪威"),
    "Finland": ("Finlandia", "La capital de Finlandia es", "芬兰"),
    "Denmark": ("Dinamarca", "La capital de Dinamarca es", "丹麦"),
    "Ireland": ("Irlanda", "La capital de Irlanda es", "爱尔兰"),
    "Russia": ("Rusia", "La capital de Rusia es", "俄罗斯"),
    "Hungary": ("Hungría", "La capital de Hungría es", "匈牙利"),
    "Czech Republic": ("República Checa", "La capital de la República Checa es", "捷克"),
    "Netherlands": ("Países Bajos", "La capital de los Países Bajos es", "荷兰"),
    "Belgium": ("Bélgica", "La capital de Bélgica es", "比利时"),
    "Switzerland": ("Suiza", "La capital de Suiza es", "瑞士"),
    "Ukraine": ("Ucrania", "La capital de Ucrania es", "乌克兰"),
    "United Kingdom": ("Reino Unido", "La capital del Reino Unido es", "英国"),
    "Japan": ("Japón", "La capital de Japón es", "日本"),
    "China": ("China", "La capital de China es", "中国"),
    "India": ("India", "La capital de la India es", "印度"),
    "South Korea": ("Corea del Sur", "La capital de Corea del Sur es", "韩国"),
    "Thailand": ("Tailandia", "La capital de Tailandia es", "泰国"),
    "Vietnam": ("Vietnam", "La capital de Vietnam es", "越南"),
    "Indonesia": ("Indonesia", "La capital de Indonesia es", "印度尼西亚"),
    "Turkey": ("Turquía", "La capital de Turquía es", "土耳其"),
    "Iran": ("Irán", "La capital de Irán es", "伊朗"),
    "Iraq": ("Irak", "La capital de Irak es", "伊拉克"),
    "Saudi Arabia": ("Arabia Saudita", "La capital de Arabia Saudita es", "沙特阿拉伯"),
    "Pakistan": ("Pakistán", "La capital de Pakistán es", "巴基斯坦"),
    "Afghanistan": ("Afganistán", "La capital de Afganistán es", "阿富汗"),
    "Nepal": ("Nepal", "La capital de Nepal es", "尼泊尔"),
    "Philippines": ("Filipinas", "La capital de Filipinas es", "菲律宾"),
    "Mongolia": ("Mongolia", "La capital de Mongolia es", "蒙古"),
    "Malaysia": ("Malasia", "La capital de Malasia es", "马来西亚"),
    "Bangladesh": ("Bangladés", "La capital de Bangladés es", "孟加拉国"),
    "Egypt": ("Egipto", "La capital de Egipto es", "埃及"),
    "Kenya": ("Kenia", "La capital de Kenia es", "肯尼亚"),
    "Ethiopia": ("Etiopía", "La capital de Etiopía es", "埃塞俄比亚"),
    "Morocco": ("Marruecos", "La capital de Marruecos es", "摩洛哥"),
    "Algeria": ("Argelia", "La capital de Argelia es", "阿尔及利亚"),
    "Nigeria": ("Nigeria", "La capital de Nigeria es", "尼日利亚"),
    "Ghana": ("Ghana", "La capital de Ghana es", "加纳"),
    "Libya": ("Libia", "La capital de Libia es", "利比亚"),
    "Tunisia": ("Túnez", "La capital de Túnez es", "突尼斯"),
    "Senegal": ("Senegal", "La capital de Senegal es", "塞内加尔"),
    "Angola": ("Angola", "La capital de Angola es", "安哥拉"),
    "Uganda": ("Uganda", "La capital de Uganda es", "乌干达"),
    "Zimbabwe": ("Zimbabue", "La capital de Zimbabue es", "津巴布韦"),
    "Zambia": ("Zambia", "La capital de Zambia es", "赞比亚"),
    "United States": ("Estados Unidos", "La capital de Estados Unidos es", "美国"),
    "Canada": ("Canadá", "La capital de Canadá es", "加拿大"),
    "Mexico": ("México", "La capital de México es", "墨西哥"),
    "Cuba": ("Cuba", "La capital de Cuba es", "古巴"),
    "Jamaica": ("Jamaica", "La capital de Jamaica es", "牙买加"),
    "Panama": ("Panamá", "La capital de Panamá es", "巴拿马"),
    "Costa Rica": ("Costa Rica", "La capital de Costa Rica es", "哥斯达黎加"),
    "Guatemala": ("Guatemala", "La capital de Guatemala es", "危地马拉"),
    "Honduras": ("Honduras", "La capital de Honduras es", "洪都拉斯"),
    "Argentina": ("Argentina", "La capital de Argentina es", "阿根廷"),
    "Brazil": ("Brasil", "La capital de Brasil es", "巴西"),
    "Chile": ("Chile", "La capital de Chile es", "智利"),
    "Peru": ("Perú", "La capital de Perú es", "秘鲁"),
    "Colombia": ("Colombia", "La capital de Colombia es", "哥伦比亚"),
    "Venezuela": ("Venezuela", "La capital de Venezuela es", "委内瑞拉"),
    "Ecuador": ("Ecuador", "La capital de Ecuador es", "厄瓜多尔"),
    "Uruguay": ("Uruguay", "La capital de Uruguay es", "乌拉圭"),
    "Paraguay": ("Paraguay", "La capital de Paraguay es", "巴拉圭"),
    "Australia": ("Australia", "La capital de Australia es", "澳大利亚"),
    "New Zealand": ("Nueva Zelanda", "La capital de Nueva Zelanda es", "新西兰"),
    "Fiji": ("Fiyi", "La capital de Fiyi es", "斐济"),
    "Papua New Guinea": ("Papúa Nueva Guinea", "La capital de Papúa Nueva Guinea es", "巴布亚新几内亚"),
}
PREFIX_ES = ("El agua hierve a 100 grados Celsius.\n"
             "El planeta más grande del sistema solar es Júpiter.\n"
             "El Pacífico es el océano más grande de la Tierra.\n")
PREFIX_ZH = "水在100摄氏度时沸腾。\n太阳系中最大的行星是木星。\n太平洋是地球上最大的海洋。\n"


def run_lang():
    caps = [f for f in facts if f["relation"] == "country_capital"]
    assert {f["subject"] for f in caps} == set(LANG), set(LANG) ^ {f["subject"] for f in caps}
    prompts = {"en": [f["prompt"] for f in caps], "es": [], "zh": []}
    ends = {"en": [f["subj_end"] for f in caps], "es": [], "zh": []}
    for f in caps:
        es_name, es_prompt, zh_name = LANG[f["subject"]]
        p = PREFIX_ES + es_prompt
        prompts["es"].append(p)
        ends["es"].append(p.index(es_name, len(PREFIX_ES)) + len(es_name))
        p = PREFIX_ZH + zh_name + "的首都是"
        prompts["zh"].append(p)
        ends["zh"].append(len(PREFIX_ZH) + len(zh_name))
    sw = jl("swap_qwen_to_smol.json")
    LA, LB = sw["best"]["LA"], sw["best"]["LB"]

    # 1) Qwen reads its own Spanish/Chinese key inside an English prompt (no rotation)
    rec = Recipient("qwen")
    keys, native = {"en": K["qwen"][[f["id"] for f in caps]]}, {}
    for lg in ("es", "zh"):
        outs, ks = run_all(rec.tok, rec.model, rec.dev, prompts[lg], ends[lg], keys=True)
        keys[lg], native[lg] = ks, [line(o) for o in outs]
        tok_last = [rec.tok.decode(subject_pos(rec.tok, p, e)[0][subject_pos(rec.tok, p, e)[1]]) for p, e in zip(prompts[lg][:3], ends[lg][:3])]
        log(f"  lang {lg}: native outputs e.g. {native[lg][:3]}, key token e.g. {tok_last}")
    ci = {f["id"]: j for j, f in enumerate(caps)}
    q_known = [f["id"] for f in caps if knows("qwen", f["id"])]
    pairs_q = carriers(q_known, 2, q_known)
    xs = [ci[x] for x, _ in pairs_q]
    within = {}
    for lg in ("en", "es", "zh"):
        outs = rec.swap(pairs_q, LQ, keys[lg][xs, LQ])
        h = hits(outs, pairs_q)
        within[lg] = {"acc": float(np.mean(h)), "hit": h, "outs": [line(o) for o in outs]}
        log(f"  lang within Qwen, {lg} key at L{LQ}: {within[lg]['acc']:.3f} (n={len(h)})")
    rec.close()

    # 2) the same keys, rotated into SmolLM2 by a rotation fitted on English keys of other kinds of fact
    fit = [f["id"] for f in facts if f["relation"] != "country_capital" and knows("qwen", f["id"]) and knows("smol", f["id"])]
    m = G.procrustes(K["qwen"][fit, LA], K["smol"][fit, LB])
    mr = G.random_rotation(K["qwen"][fit, LA], K["smol"][fit, LB])
    both = [f["id"] for f in caps if knows("qwen", f["id"]) and knows("smol", f["id"])]
    pairs_s = carriers(both, 2, both)
    xs = [ci[x] for x, _ in pairs_s]
    rec = Recipient("smol")
    across = {}
    for lg in ("en", "es", "zh"):
        outs = rec.swap(pairs_s, LB, m(keys[lg][xs, LA]))
        h = hits(outs, pairs_s)
        across[lg] = {"acc": float(np.mean(h)), "hit": h, "outs": [line(o) for o in outs]}
        log(f"  lang Qwen {lg} key -> SmolLM2: {across[lg]['acc']:.3f} (n={len(h)})")
    outs = rec.swap(pairs_s, LB, mr(keys["zh"][xs, LA]))
    across["zh_random"] = {"acc": float(np.mean(hits(outs, pairs_s)))}
    log(f"  lang zh key, random rotation: {across['zh_random']['acc']:.3f}")
    rec.close()
    same = [f["id"] for f in caps if LANG[f["subject"]][0] == f["subject"]]
    save("lang", {"LQ": LQ, "LA": LA, "LB": LB, "n_fit": len(fit), "names": {f["id"]: LANG[f["subject"]] for f in caps},
                  "native": {lg: {f["id"]: o for f, o in zip(caps, native[lg])} for lg in native},
                  "same_spelling_es": same, "within": {"pairs": pairs_q, **within}, "across": {"pairs": pairs_s, **across}})


# ---------------- steering: a mood through the rotation ----------------
SUBJ = ["The movie", "The food", "The hotel", "My day", "The book", "The concert", "The service", "The weather", "The trip", "The party"]
POS = ["wonderful", "delightful", "fantastic", "lovely", "excellent", "brilliant", "beautiful", "perfect"]
NEG = ["terrible", "awful", "horrible", "dreadful", "miserable", "disgusting", "boring", "disappointing"]
NEUTRAL = [
    "I walked into the kitchen and", "Yesterday my neighbor told me that", "The letter on the table said",
    "When the train finally arrived,", "My first week at the new job", "The old house at the end of the street",
    "After the meeting, everyone", "This morning I opened the window and", "The package arrived today, and",
    "We drove to the coast for the weekend and", "The teacher looked at the class and", "When I tasted the soup,",
    "The new phone I bought", "Our neighbor's dog", "The restaurant downtown", "Last night's game",
    "The museum we visited", "My brother called to say", "The report came back and", "The city in winter",
    "The plan for tomorrow is", "I read the reviews of the hotel and", "The flight was delayed, so",
    "At the end of the film,", "The garden behind the school", "Her new song", "The interview went",
    "On the way home I", "The weather forecast for the weekend", "The first chapter of the book",
    "When my sister opened the door,", "The bus driver turned around and", "Our new apartment", "The doctor looked at the results and",
    "At the party last night,", "The village by the lake", "My grandfather's old car", "The email from my boss said",
    "The first day of school", "When we reached the top of the hill,", "The coffee shop on the corner", "The match ended and",
    "The children in the park", "After the storm passed,", "The new manager", "The hotel room was",
    "When the results were announced,", "My cat jumped onto the table and", "The concert hall", "The neighbors next door",
    "The bakery downtown", "Our trip to the mountains", "The meeting this afternoon", "The old bridge over the river",
    "When I checked my phone,", "The library was", "The waiter brought the food and", "Last summer we",
    "The movie we watched", "My first attempt at painting",
]
STARTERS = [
    "The history of the city begins", "To make bread at home, you", "The committee met on Tuesday to", "In the morning the fishermen",
    "The new law requires companies to", "Scientists studying the river found", "The museum's collection includes", "My grandmother used to say",
    "The train from Madrid to Paris", "During the winter months, the village", "The software update changes how", "At the market you can buy",
    "The football season started with", "In the old library there is", "The recipe calls for two cups of", "Engineers tested the bridge by",
    "The teacher asked the students to", "When the storm reached the coast,", "The company announced that its", "Most birds in the region",
]


@torch.no_grad()
def hidden_all(rec, text, layer):
    """Hidden state entering decoder layer `layer` at every token, plus the offsets."""
    enc = rec.tok(text, return_offsets_mapping=True, return_tensors="pt")
    ids = enc["input_ids"].to(rec.dev)
    hs = rec.model(input_ids=ids, output_hidden_states=True).hidden_states[layer][0].float().cpu().numpy()
    return hs, enc["offset_mapping"][0].tolist()


def word_ends(text):
    out, i = [], 0
    for w in text.split():
        j = text.index(w, i)
        out.append(j + len(w) - 1)
        i = j + len(w)
    return out


def token_at(offsets, c):
    for t, (s, e) in enumerate(offsets):
        if s <= c < e:
            return t
    return None


def direction(rec, layer):
    def mean_act(sents):
        return np.stack([hidden_all(rec, s, layer)[0][1:].mean(0) for s in sents])
    pos = [f"{s} was {a}." for s in SUBJ for a in POS]
    neg = [f"{s} was {a}." for s in SUBJ for a in NEG]
    return mean_act(pos).mean(0) - mean_act(neg).mean(0)


def steer_qwen_half(LA):
    rec = Recipient("qwen")
    vQ = direction(rec, LA)
    texts = []
    for s in STARTERS:
        ids = rec.tok([s] * 4, return_tensors="pt").to(rec.dev)
        torch.manual_seed(len(texts))
        out = rec.model.generate(**ids, max_new_tokens=60, do_sample=True, temperature=0.8, top_p=0.95, pad_token_id=rec.tok.pad_token_id)
        texts += [t.replace("\n", " ").strip() for t in rec.tok.batch_decode(out, skip_special_tokens=True)]
    qa = [hidden_all(rec, t, LA) for t in texts]
    rec.close()
    return vQ, texts, qa


def run_steer():
    sw = jl("swap_qwen_to_smol.json")
    LA, LB = sw["best"]["LA"], sw["best"]["LB"]
    # generic text written by Qwen itself, read by both models: word-level pairs for a "general" rotation
    import pickle
    cache = os.path.join(DATA, "steer_cache.pkl")  # Qwen's half and finished conditions, so a restart resumes
    if os.path.exists(cache):
        with open(cache, "rb") as f:
            C = pickle.load(f)
    else:
        vQ_, texts_, qa_ = steer_qwen_half(LA)
        C = {"vQ": vQ_, "texts": texts_, "qa": qa_, "done": {}}
        with open(cache, "wb") as f:
            pickle.dump(C, f)
    vQ, texts, qa = C["vQ"], C["texts"], C["qa"]
    rec = Recipient("smol")
    vS = direction(rec, LB)
    XA, XB = [], []
    for t, (hq, oq) in zip(texts, qa):
        hs, off = hidden_all(rec, t, LB)
        for c in word_ends(t)[3:]:
            a, b = token_at(oq, c), token_at(off, c)
            if a is not None and b is not None and a > 0 and b > 0:
                XA.append(hq[a]); XB.append(hs[b])
    XA, XB = np.stack(XA), np.stack(XB)
    del qa
    fit = [f["id"] for f in facts if knows("qwen", f["id"]) and knows("smol", f["id"])]
    m_fact = G.procrustes(K["qwen"][fit, LA], K["smol"][fit, LB])
    m_text = G.procrustes(XA, XB)
    m_rand = G.random_rotation(K["qwen"][fit, LA], K["smol"][fit, LB])
    unit = lambda v: v / np.linalg.norm(v)
    asis = np.zeros_like(vS)
    asis[: len(vQ)] = vQ
    dirs = {"own": vS, "rot_text": m_text.R @ vQ, "rot_facts": m_fact.R @ vQ, "random": m_rand.R @ vQ}
    cos = {k: float(unit(v) @ unit(vS)) for k, v in dirs.items()}
    cos["as_is"] = float(unit(asis) @ unit(vS))
    log(f"  steer: {len(XA)} word pairs for the text rotation; cosine with SmolLM2's own direction {cos}")

    from transformers import pipeline
    clf = pipeline("sentiment-analysis", model="distilbert/distilbert-base-uncased-finetuned-sst-2-english", device="cpu")

    def p_pos(txts):
        r = clf([t if t.strip() else "." for t in txts], truncation=True)
        return [x["score"] if x["label"] == "POSITIVE" else 1 - x["score"] for x in r]

    norm = float(np.linalg.norm(vS))
    layer = rec.model.model.layers[LB - 1]

    @torch.no_grad()
    def generate(vec, prompts):
        add = torch.as_tensor(vec, dtype=rec.model.dtype, device=rec.dev)

        def hook(_m, _i, out):
            if isinstance(out, tuple):
                return (out[0] + add,) + tuple(out[1:])
            return out + add
        h = layer.register_forward_hook(hook)
        try:
            enc = rec.tok(prompts, return_tensors="pt", padding=True).to(rec.dev)
            out = rec.model.generate(**enc, max_new_tokens=30, do_sample=False, pad_token_id=rec.tok.pad_token_id,
                                     repetition_penalty=1.3)
        finally:
            h.remove()
            if torch.backends.mps.is_available():
                torch.mps.empty_cache()
        return [t.replace("\n", " ").strip() for t in rec.tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)]

    @torch.no_grad()
    def nll(outs):
        """Mean negative log-likelihood of each continuation under the unsteered model: a fluency check."""
        r = []
        for i in range(0, len(NEUTRAL), 10):
            ps, cs = NEUTRAL[i:i + 10], outs[i:i + 10]
            full = [a + " " + b for a, b in zip(ps, cs)]
            enc = rec.tok(full, return_tensors="pt", padding=True).to(rec.dev)
            n_prompt = [len(rec.tok(a)["input_ids"]) for a in ps]
            logits = rec.model(**enc).logits[:, :-1]
            lp = (torch.gather(logits, -1, enc["input_ids"][:, 1:, None])[..., 0].float() - torch.logsumexp(logits.float(), -1))
            del logits
            mask = enc["attention_mask"][:, 1:].clone()
            for j, k in enumerate(n_prompt):
                pad = int((enc["attention_mask"][j] == 0).sum())
                mask[j, : pad + k - 1] = 0
            r += (-(lp * mask).sum(1) / mask.sum(1).clamp(min=1)).cpu().tolist()
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
        return r

    def gen_all(vec):
        outs = []
        for i in range(0, len(NEUTRAL), 30):
            outs += generate(vec, NEUTRAL[i:i + 30])
        return outs

    strengths = [0, 1, 2, 3, 4]
    if "baseline" not in C["done"]:
        b_ = gen_all(np.zeros_like(vS))
        C["done"]["baseline"] = (b_, p_pos(b_), nll(b_))
        with open(cache, "wb") as f:
            pickle.dump(C, f)
    base, base_p, base_nll = C["done"]["baseline"]
    log(f"  steer baseline P(positive) {np.mean(base_p):.2f}  nll {np.mean(base_nll):.2f}")
    res = {}
    for name, v in dirs.items():
        if name in C["done"]:
            res[name] = C["done"][name]
            log(f"  steer {name}: from cache")
            continue
        u = unit(v)
        res[name] = []
        for c in strengths[1:]:
            for sign in (1, -1):
                outs = gen_all(sign * c * norm * u)
                p, f = p_pos(outs), nll(outs)
                res[name].append({"c": c, "sign": sign, "p": float(np.mean(p)), "nll": float(np.mean(f)), "ps": p, "outs": outs})
            up, dn = res[name][-2], res[name][-1]
            log(f"  steer {name:9s} x{c}: towards positive {up['p']:.2f} (nll {up['nll']:.2f})  towards negative {dn['p']:.2f} (nll {dn['nll']:.2f})")
        C["done"][name] = res[name]
        with open(cache, "wb") as f:
            pickle.dump(C, f)
    rec.close()
    save("steer", {"LA": LA, "LB": LB, "norm": norm, "cos": cos, "n_text_pairs": len(XA), "prompts": NEUTRAL,
                   "baseline": {"p": float(np.mean(base_p)), "nll": float(np.mean(base_nll)), "ps": base_p, "outs": base}, "strengths": strengths,
                   "runs": res, "texts_sample": texts[:6]})


# ---------- the three names of a country, layer by layer ----------
def run_babel():
    caps = [f for f in facts if f["relation"] == "country_capital"]
    prompts = {"es": [], "zh": []}
    ends = {"es": [], "zh": []}
    for f in caps:
        es_name, es_prompt, zh_name = LANG[f["subject"]]
        p = PREFIX_ES + es_prompt
        prompts["es"].append(p)
        ends["es"].append(p.index(es_name, len(PREFIX_ES)) + len(es_name))
        p = PREFIX_ZH + zh_name + "的首都是"
        prompts["zh"].append(p)
        ends["zh"].append(len(PREFIX_ZH) + len(zh_name))
    rec = Recipient("qwen")
    keys = {"en": K["qwen"][[f["id"] for f in caps]]}
    for lg in ("es", "zh"):
        _, ks = run_all(rec.tok, rec.model, rec.dev, prompts[lg], ends[lg], keys=True)
        keys[lg] = ks
    rec.close()
    langs = ("en", "es", "zh")
    n, L1 = len(caps), keys["en"].shape[1]

    def norm(X):  # center on this layer's mean over all languages, then unit length
        return X / np.linalg.norm(X, axis=-1, keepdims=True)
    layers = []
    for l in range(L1):
        allk = np.concatenate([keys[g][:, l] for g in langs])
        mu = allk.mean(0)
        Z = {g: norm(keys[g][:, l] - mu) for g in langs}
        row = {"layer": l}
        for a, b in (("zh", "en"), ("es", "en"), ("zh", "es")):
            S = Z[a] @ Z[b].T
            row[f"nn_{a}_{b}"] = float(np.mean(np.argmax(S, 1) == np.arange(n)))
            row[f"same_{a}_{b}"] = float(np.mean(np.diag(S)))
            row[f"diff_{a}_{b}"] = float((S.sum() - np.trace(S)) / (n * n - n))
        # how much of the spread is about the country, and how much about the language
        Zs = np.stack([Z[g] for g in langs])  # (3, n, d)
        tot = float(np.mean(np.sum((Zs - Zs.mean((0, 1))) ** 2, -1)))
        by_country = float(np.mean(np.sum((Zs.mean(0) - Zs.mean((0, 1))) ** 2, -1)))
        row["country_share"] = by_country / tot
        layers.append(row)
        log(f"  babel L{l:2d}: zh->en nn {row['nn_zh_en']:.2f}  es->en {row['nn_es_en']:.2f}  same {row['same_zh_en']:.2f} diff {row['diff_zh_en']:.2f}  country share {row['country_share']:.2f}")
    # a 2D view per layer: that layer's two main directions (all three languages together), scaled to the
    # same spread and turned (2D Procrustes, mirror allowed) to line up with the layer below, so the picture moves smoothly
    best = max(layers, key=lambda r: r["nn_zh_en"] + r["country_share"])["layer"]
    coords, prev = [], None
    for l in range(L1):
        allk = np.concatenate([keys[g][:, l] for g in langs])
        Z = norm(allk - allk.mean(0))
        # each language's keys share one fixed offset (a marker of the language, the same for every country);
        # measure it, then take it out so the picture shows what tells countries apart
        mus = [Z[k * n:(k + 1) * n].mean(0) for k in range(3)]
        spread = np.sqrt(np.mean(np.sum((Z - Z.mean(0)) ** 2, 1)))
        layers[l]["lang_step"] = float(np.linalg.norm(mus[2] - mus[0]) / spread)
        Z = np.concatenate([Z[k * n:(k + 1) * n] - mus[k] for k in range(3)])
        _, _, Vt = np.linalg.svd(Z, full_matrices=False)
        Y = Z @ Vt[:2].T
        Y = Y / np.sqrt((Y ** 2).sum(1).mean())
        if prev is not None:
            U, _, Wt = np.linalg.svd(Y.T @ prev)
            Y = Y @ (U @ Wt)
        prev = Y
        coords.append({g: np.round(Y[k * n:(k + 1) * n], 4).tolist() for k, g in enumerate(langs)})
    save("babel", {"ids": [f["id"] for f in caps], "names": {f["id"]: LANG[f["subject"]] for f in caps}, "best": best,
                   "layers": layers, "coords": coords})


for name in WHAT:
    log(f"== {name}")
    {"linear": run_linear, "blend": run_blend, "sizes": run_sizes, "lang": run_lang, "steer": run_steer, "babel": run_babel}[name]()
log("done")
