import sys, os, json, time, argparse
_ici = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_ici, "src"))
import numpy as np
from sklearn.metrics import roc_auc_score


def canon(u, v, oriente):
    return (u, v) if oriente else (min(u, v), max(u, v))


def decoupage_froid(n, L, edges_u, oriente, n_plis=10, taux=0.10,
                    graine=72):
    pos_full = [set(e) for e in edges_u]
    plis = []
    for f in range(n_plis):
        l   = f % L
        rng = np.random.default_rng(graine + f)

        noeuds_l = {x for e in edges_u[l] for x in e}
        autres   = {x for ll in range(L) if ll != l
                    for e in edges_u[ll] for x in e}
        elig = sorted(noeuds_l & autres)
        k = max(3, int(round(taux * len(elig))))
        k = min(k, len(elig))
        S = set(int(x) for x in rng.choice(elig, size=k, replace=False))

        test_pos = [e for e in edges_u[l] if e[0] in S or e[1] in S]
        edges_tr = [list(edges_u[ll]) for ll in range(L)]
        edges_tr[l] = [e for e in edges_u[l]
                       if not (e[0] in S or e[1] in S)]

        S_liste = sorted(S)
        vus, test_neg, essais = set(test_pos), [], 0
        while len(test_neg) < len(test_pos) and essais < 200000:
            essais += 1
            v = int(rng.choice(S_liste)); w = int(rng.integers(0, n))
            if v == w: continue
            e = canon(v, w, oriente)
            if e in pos_full[l] or e in vus: continue
            vus.add(e); test_neg.append(e)

        tu, tv, tl, ty = [], [], [], []
        for ll in range(L):
            pos = edges_tr[ll]
            interdit = pos_full[ll] | (vus if ll == l else set())
            deja, neg, essais = set(), [], 0
            while len(neg) < len(pos) and essais < 500000:
                essais += 1
                u = int(rng.integers(0, n)); v = int(rng.integers(0, n))
                if u == v: continue
                e = canon(u, v, oriente)
                if e in interdit or e in deja: continue
                deja.add(e); neg.append(e)
            for (u, v) in pos: tu.append(u); tv.append(v); tl.append(ll); ty.append(1)
            for (u, v) in neg: tu.append(u); tv.append(v); tl.append(ll); ty.append(0)

        eu = [e[0] for e in test_pos] + [e[0] for e in test_neg]
        ev = [e[1] for e in test_pos] + [e[1] for e in test_neg]
        ey = [1] * len(test_pos) + [0] * len(test_neg)

        plis.append({
            "cible": l, "S": S_liste, "edges_tr": edges_tr,
            "train": (np.array(tu), np.array(tv), np.array(tl), np.array(ty)),
            "test":  (np.array(eu), np.array(ev), np.array(ey)),
        })
    return plis


def treillis_du_pli(jeu, edges_tr, meta, n, ns):
    par = ns["GFCA_PARAMS"].get(jeu, dict(sigma_min=1, s_max=3))
    K   = ns["contexte_depuis_aretes"](edges_tr, meta, verbeux=False)
    rap = ns["_f_gfca"](K, Z=2, s_max=par["s_max"],
                        sigma_min=par["sigma_min"], verbeux=False)

    mats = []
    for c in rap.concepts:
        if c.arite != 2: continue
        G = [set() for _ in range(n)]
        for t in c.extension:
            if len(t) != 2: continue
            a, b = t
            try: ja, jb = int(a), int(b)
            except ValueError: continue
            if 0 <= ja < n and 0 <= jb < n:
                G[ja].add(jb); G[jb].add(ja)
        deg = np.array([len(x) for x in G], dtype=np.float32)
        A = np.zeros((n, n), dtype=np.float32)
        act = [u for u in range(n) if G[u]]
        for i, u in enumerate(act):
            for v in act[i+1:]:
                it = len(G[u] & G[v])
                if it: A[u, v] = A[v, u] = it / np.sqrt(deg[u] * deg[v])
        mats.append(A)
    PSI = np.stack(mats, -1).astype(np.float32)
    return PSI


def aa_union(n, L, edges_tr, paires):
    G = [set() for _ in range(n)]
    for ll in range(L):
        for u, v in edges_tr[ll]:
            G[u].add(v); G[v].add(u)
    s = np.zeros(len(paires))
    for k, (u, v) in enumerate(paires):
        for w in G[u] & G[v]:
            if len(G[w]) > 1: s[k] += 1.0 / np.log(len(G[w]))
    return s


def scores_deux_bras(mod, psi_uv, X_t, adjs, u, v, l):
    import torch
    s_c = mod.mlp_psi[l](psi_uv).squeeze(-1)
    Z   = mod.gnn.encode(X_t, adjs)
    s_g = mod.gnn.decode(Z, u, v, l)
    a   = torch.softmax(mod.alpha[l], dim=-1)
    return a[0] * s_c + a[1] * s_g, s_c, s_g


CONFIGS_APPRISES = [
    ("GNN_In",    "gnn_In",       "eye"),
    ("psi",       "concept_seul", "eye"),
    ("GLIA_In",   "combine_In",   "eye"),
]


def entrainer_evaluer(ns, mode, PSI, Xg, pli, cfg, L, n, sym):
    import torch, torch.nn.functional as F
    DEV = ns["DEVICE"]; GLIAPaires = ns["GLIAPaires"]
    mod = GLIAPaires(PSI.shape[2], Xg.shape[1], cfg["d"], L, cfg["K"],
                     cfg["heads"], cfg["attn_dropout"], cfg["dropout"],
                     mode).to(DEV)
    opt = torch.optim.Adam(mod.parameters(), lr=cfg["lr"], weight_decay=1e-5)
    X_t  = torch.tensor(Xg, device=DEV)
    adjs = [ns["adj_normalisee"](n, pli["edges_tr"][ll], sym, DEV)
            for ll in range(L)]
    tu, tv, tl, ty = pli["train"]
    b_u = torch.tensor(tu, dtype=torch.long, device=DEV)
    b_v = torch.tensor(tv, dtype=torch.long, device=DEV)
    b_y = torch.tensor(ty, dtype=torch.float, device=DEV)
    b_p = torch.tensor(PSI[tu, tv, :], device=DEV)
    combine = mode == "combine_In"

    mod.train()
    for ep in range(cfg["epochs"]):
        opt.zero_grad()
        loss = torch.zeros(1, device=DEV)
        for ll in range(L):
            mk = np.where(tl == ll)[0]
            if len(mk) == 0: continue
            mk = torch.from_numpy(mk).long().to(DEV)
            if combine:
                sc, s_c, s_g = scores_deux_bras(mod, b_p[mk], X_t, adjs,
                                                b_u[mk], b_v[mk], ll)
                loss = loss + F.binary_cross_entropy_with_logits(sc, b_y[mk])
                loss = loss + F.binary_cross_entropy_with_logits(s_c, b_y[mk])
                loss = loss + F.binary_cross_entropy_with_logits(s_g, b_y[mk])
            else:
                sc = mod(b_p[mk], X_t, adjs, b_u[mk], b_v[mk], ll)
                loss = loss + F.binary_cross_entropy_with_logits(sc, b_y[mk])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(mod.parameters(), 1.0)
        opt.step()

    mod.eval()
    eu, ev, ey = pli["test"]; l = pli["cible"]
    with torch.no_grad():
        s = torch.sigmoid(mod(torch.tensor(PSI[eu, ev, :], device=DEV), X_t, adjs,
                              torch.tensor(eu, dtype=torch.long, device=DEV),
                              torch.tensor(ev, dtype=torch.long, device=DEV), l))
    s = np.nan_to_num(s.cpu().numpy(), nan=0.0)
    return roc_auc_score(ey, s) * 100


def evaluer_jeu(jeu, data_dir, out_dir, n_plis):
    _ref = os.path.join(_ici, "GLIA_PAIRES.py")
    ns = {"__file__": _ref, "__name__": "glia_paires"}
    exec(compile(open(_ref, encoding="utf-8").read(), _ref, "exec"), ns)
    ns.update({k: v for k, v in ns.get("_ns", {}).items() if k not in ns})

    n, L, edges, _, _, _, _, ori = ns["charger_mllink"](jeu, data_dir)
    edges_u = [sorted(ns["_paires_uniques"](le, n, ori)) for le in edges]
    meta = os.path.join(data_dir, jeu, "meta_info.txt")
    cfg = dict(ns["CONFIGS"][jeu]); sym = not ori
    plis = decoupage_froid(n, L, edges_u, ori, n_plis=n_plis,
                           graine=ns["GRAINE"])

    print(f"\n{'='*70}\n  DEMARRAGE A FROID — {jeu.upper()}  n={n}  L={L}\n{'='*70}")
    res = {c[0]: [] for c in CONFIGS_APPRISES}
    res.update({"AA_union": []})
    infos = []
    t0 = time.time()
    for f, pli in enumerate(plis):
        import torch
        torch.manual_seed(ns["GRAINE"] + f); np.random.seed(ns["GRAINE"] + f)
        PSI = treillis_du_pli(jeu, pli["edges_tr"], meta, n, ns)
        eu, ev, ey = pli["test"]
        couv = float((PSI[eu, ev, :].sum(1) > 0).mean())
        infos.append({"pli": f, "cible": pli["cible"] + 1, "S": len(pli["S"]),
                      "test_pos": int(ey.sum()), "couverture_psi": round(couv, 3)})

        res["AA_union"].append(roc_auc_score(
            ey, aa_union(n, L, pli["edges_tr"], list(zip(eu, ev)))) * 100)
        X = {"eye": np.eye(n, dtype=np.float32)}
        for nom, mode, xk in CONFIGS_APPRISES:
            res[nom].append(entrainer_evaluer(ns, mode, PSI, X[xk], pli,
                                              cfg, L, n, sym))
        print(f"  pli {f+1:2d}  couche {pli['cible']+1}  |S|={len(pli['S']):2d}"
              f"  pos={int(ey.sum()):3d}  couv.psi={couv:.2f}  "
              + "  ".join(f"{k}={v[-1]:.1f}" for k, v in res.items()))

    print(f"\n  Moyennes ({(time.time()-t0)/60:.1f} min)")
    for k, v in res.items():
        print(f"    {k:10s} {np.mean(v):6.2f} +/- {np.std(v):.2f}")
    os.makedirs(out_dir, exist_ok=True)
    fn = os.path.join(out_dir, f"FROID_{jeu}.json")
    json.dump({"jeu": jeu, "n": n, "L": L, "plis": infos,
               "per_fold": {k: [round(x, 2) for x in v] for k, v in res.items()},
               "AUC": {k: round(float(np.mean(v)), 2) for k, v in res.items()},
               "std": {k: round(float(np.std(v)), 2) for k, v in res.items()}},
              open(fn, "w"), indent=2)
    print(f"  -> {fn}")


def analyser(out_dir):
    from scipy.stats import wilcoxon
    comps = [
        ("GLIA_In",  "GNN_In",  "GLIA ameliore-t-il le GNN seul ?"),
        ("GLIA_In",  "psi",     "Le GNN ajoute-t-il quelque chose a psi ?"),
    ]
    print("=" * 78)
    print("  DEMARRAGE A FROID — tests de Wilcoxon apparies (10 plis)")
    print("=" * 78)
    donnees = {}
    for j in ["cs_aarhus", "ckm", "lazega"]:
        p = os.path.join(out_dir, f"FROID_{j}.json")
        if os.path.exists(p): donnees[j] = json.load(open(p))
    for j, d in donnees.items():
        print(f"\n  {j.upper()} : " + "  ".join(f"{k}={v:.2f}" for k, v in d["AUC"].items()))
    for a, b, q in comps:
        print(f"\n  {q}   ({a} contre {b})")
        for j, d in donnees.items():
            fa, fb = np.array(d["per_fold"][a]), np.array(d["per_fold"][b])
            diff = fa - fb
            p = 1.0 if np.allclose(diff, 0) else wilcoxon(fa, fb).pvalue
            print(f"    {j:10s} {fa.mean():6.2f} contre {fb.mean():6.2f}"
                  f"  diff={diff.mean():+6.2f}  gagne {int((diff>0).sum())}/10"
                  f"  p={p:.4f}{'  *' if p < 0.05 else ''}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--jeu", default=None)
    ap.add_argument("--data_dir", default="data/raw")
    ap.add_argument("--output_dir", default="resultats_FROID")
    ap.add_argument("--plis", type=int, default=10)
    ap.add_argument("--analyser", action="store_true")
    a = ap.parse_args()
    if a.analyser:
        analyser(a.output_dir)
    else:
        evaluer_jeu(a.jeu, a.data_dir, a.output_dir, a.plis)
