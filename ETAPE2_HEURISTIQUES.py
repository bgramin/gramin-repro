import sys, os, re, json, time, argparse
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression

_ref = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                    "GLIA_EGC2027.py")
_ns = {"__file__": _ref, "__name__": "glia_ref"}
exec(compile(open(_ref, encoding="utf-8").read(), _ref, "exec"), _ns)

charger_mllink  = _ns["charger_mllink"]
splitter_mllink = _ns["splitter_mllink"]
CONFIGS         = _ns["CONFIGS"]
GFCA_PARAMS     = _ns["GFCA_PARAMS"]
GRAINE          = _ns["GRAINE"]
contexte_depuis_aretes = _ns["contexte_depuis_aretes"]
_f_gfca         = _ns["_f_gfca"]
_f_interface    = _ns["_f_interface"]


def voisinages(n, edges_couche):
    G = [set() for _ in range(n)]
    for u, v in edges_couche:
        if 0 <= u < n and 0 <= v < n and u != v:
            G[u].add(v); G[v].add(u)
    return G


def heuristiques_couche(G, paires):
    cn = np.zeros(len(paires), dtype=np.float32)
    aa = np.zeros(len(paires), dtype=np.float32)
    jc = np.zeros(len(paires), dtype=np.float32)
    ra = np.zeros(len(paires), dtype=np.float32)
    pa = np.zeros(len(paires), dtype=np.float32)
    for k, (u, v) in enumerate(paires):
        Gu, Gv = G[u], G[v]
        pa[k] = len(Gu) * len(Gv)
        if not Gu or not Gv:
            continue
        com = Gu & Gv
        cn[k] = len(com)
        uni = len(Gu | Gv)
        jc[k] = len(com) / uni if uni else 0.0
        for w in com:
            dw = len(G[w])
            if dw > 1:
                aa[k] += 1.0 / np.log(dw)
            if dw > 0:
                ra[k] += 1.0 / dw
    return {"CN": cn, "AA": aa, "JC": jc, "RA": ra, "PA": pa}


def features_heuristiques(n, L, edges_tr, paires):
    Gs = [voisinages(n, edges_tr[l]) for l in range(L)]
    Gu = [set() for _ in range(n)]
    for G in Gs:
        for u in range(n):
            Gu[u] |= G[u]

    cols, noms = [], []
    for l in range(L):
        h = heuristiques_couche(Gs[l], paires)
        for nom in ["CN", "AA", "JC", "RA", "PA"]:
            cols.append(h[nom]); noms.append(f"{nom}_l{l}")
    hm = heuristiques_couche(Gu, paires)
    for nom in ["CN", "AA", "JC", "RA", "PA"]:
        cols.append(hm[nom]); noms.append(f"{nom}_multi")
    return np.stack(cols, axis=1).astype(np.float32), noms


def psi_du_pli(jeu, edges_tr, meta_path, n):
    par = GFCA_PARAMS.get(jeu, dict(sigma_min=1, s_max=3))
    K   = contexte_depuis_aretes(edges_tr, meta_path, verbeux=False)
    rap = _f_gfca(K, Z=2, s_max=par["s_max"],
                  sigma_min=par["sigma_min"], verbeux=False)
    Xo  = _f_interface(rap.concepts, K, verbeux=False)
    idx = {nd: i for i, nd in enumerate(Xo.noeuds)}

    mats = []
    for c in rap.concepts:
        if c.arite != 2:
            continue
        G = [set() for _ in range(n)]
        for t in c.extension:
            if len(t) != 2: continue
            a, b = t
            if a in idx and b in idx:
                try: ja, jb = int(a), int(b)
                except ValueError: continue
                if 0 <= ja < n and 0 <= jb < n:
                    G[ja].add(jb); G[jb].add(ja)
        deg = np.array([len(g) for g in G], dtype=np.float32)
        A   = np.zeros((n, n), dtype=np.float32)
        actifs = [u for u in range(n) if G[u]]
        for ai, u in enumerate(actifs):
            for v in actifs[ai+1:]:
                it = len(G[u] & G[v])
                if it:
                    A[u, v] = A[v, u] = it / np.sqrt(deg[u] * deg[v])
        mats.append(A)
    return np.stack(mats, axis=-1).astype(np.float32)


def auc_lr(Xtr, ytr, Xte, yte):
    if Xtr.shape[1] == 0 or len(np.unique(yte)) < 2:
        return float('nan')
    sd = Xtr.std(axis=0); sd[sd == 0] = 1.0
    mu = Xtr.mean(axis=0)
    clf = LogisticRegression(max_iter=3000, C=1.0)
    clf.fit((Xtr - mu) / sd, ytr)
    return roc_auc_score(yte, clf.predict_proba((Xte - mu) / sd)[:, 1]) * 100


def analyser(jeu, data_dir, n_plis):
    cfg = dict(CONFIGS.get(jeu, CONFIGS["cs_aarhus"]))
    n, L, edges, _, _, _, _, ori = charger_mllink(jeu, data_dir)
    meta = os.path.join(data_dir, jeu, "meta_info.txt")
    plis = splitter_mllink(n, edges, ori, n_splits=cfg['splits'],
                           graine=GRAINE)

    print(f"\n{'='*74}")
    print(f"  {jeu.upper()}   n={n}  L={L}   {n_plis} plis")
    print(f"{'='*74}")

    res = {k: [] for k in
           ["psi", "heur_toutes", "AA_seul", "CN_seul", "JC_seul",
            "RA_seul", "PA_seul", "AA_multi", "combine"]}
    corrs = []

    for pli in plis[:n_plis]:
        tr_u, tr_v, tr_l, tr_y = pli["train"]
        te_u, te_v, te_l, te_y = pli["test"]
        if len(te_y) == 0 or te_y.sum() in (0, len(te_y)):
            continue
        edges_tr = pli["edges_tr"]

        PSI  = psi_du_pli(jeu, edges_tr, meta, n)
        Ptr  = PSI[tr_u, tr_v, :]
        Pte  = PSI[te_u, te_v, :]

        Htr, noms = features_heuristiques(
            n, L, edges_tr, list(zip(tr_u, tr_v)))
        Hte, _    = features_heuristiques(
            n, L, edges_tr, list(zip(te_u, te_v)))

        res["psi"].append(auc_lr(Ptr, tr_y, Pte, te_y))
        res["heur_toutes"].append(auc_lr(Htr, tr_y, Hte, te_y))
        res["combine"].append(
            auc_lr(np.hstack([Ptr, Htr]), tr_y,
                   np.hstack([Pte, Hte]), te_y))

        for nom_h in ["CN", "AA", "JC", "RA", "PA"]:
            cols = [i for i, nm in enumerate(noms)
                    if nm.startswith(nom_h + "_l")]
            res[f"{nom_h}_seul"].append(
                auc_lr(Htr[:, cols], tr_y, Hte[:, cols], te_y))
        c_multi = [i for i, nm in enumerate(noms) if nm == "AA_multi"]
        res["AA_multi"].append(
            auc_lr(Htr[:, c_multi], tr_y, Hte[:, c_multi], te_y))

        i_aa = noms.index("AA_multi")
        aa_te = Hte[:, i_aa]
        best, bcorr = -1, 0.0
        for i in range(Pte.shape[1]):
            if Pte[:, i].std() > 0 and aa_te.std() > 0:
                c = abs(np.corrcoef(Pte[:, i], aa_te)[0, 1])
                if c > bcorr: bcorr, best = c, i
        corrs.append(bcorr)

    def m(k):
        v = [x for x in res[k] if not np.isnan(x)]
        return (np.mean(v), np.std(v)) if v else (float('nan'), 0)

    print(f"\n  1. HEURISTIQUES CLASSIQUES (par couche, reg. logistique)")
    for k, lib in [("CN_seul", "Voisins communs"),
                   ("AA_seul", "Adamic-Adar"),
                   ("JC_seul", "Jaccard"),
                   ("RA_seul", "Allocation de ressources"),
                   ("PA_seul", "Attachement preferentiel"),
                   ("AA_multi", "Adamic-Adar multicouche"),
                   ("heur_toutes", "TOUTES les heuristiques")]:
        a, s = m(k)
        print(f"     {lib:30s} {a:6.2f}% +/-{s:.2f}")

    a_psi, s_psi = m("psi")
    a_heur, _    = m("heur_toutes")
    a_comb, s_c  = m("combine")
    print(f"\n  2. PSI")
    print(f"     {'psi seul':30s} {a_psi:6.2f}% +/-{s_psi:.2f}")
    print(f"\n  3. COMBINAISON")
    print(f"     {'psi + heuristiques':30s} {a_comb:6.2f}% +/-{s_c:.2f}")
    print(f"     gain sur psi seul          {a_comb-a_psi:+6.2f} pts")
    print(f"     gain sur heuristiques      {a_comb-a_heur:+6.2f} pts")
    print(f"\n  4. CORRELATION psi / Adamic-Adar multicouche")
    print(f"     correlation maximale       {np.mean(corrs):.3f}")
    if np.mean(corrs) > 0.8:
        print(f"     -> forte : psi generalise AA")
    elif np.mean(corrs) < 0.5:
        print(f"     -> faible : psi capte une autre information")
    else:
        print(f"     -> moderee : recouvrement partiel")

    return {
        "jeu": jeu, "n": n, "L": L,
        **{k: round(float(m(k)[0]), 2) for k in res},
        "correlation_psi_AA": round(float(np.mean(corrs)), 3),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--jeu", nargs="+", default=["cs_aarhus", "ckm", "lazega"])
    p.add_argument("--data_dir", default="data/raw")
    p.add_argument("--plis", type=int, default=10)
    p.add_argument("--output_dir", default="resultats_PAIRES")
    args = p.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    print(f"\n{'='*74}")
    print("  ETAPE 2 — psi contre les heuristiques classiques")
    print(f"{'='*74}")
    print("  Rappel, AA du tableau auc-glia-pur de l'article A1 :")
    print("    Cs-Aarhus 87,90   CKM 75,74   Lazega 83,10")
    print("  Rappel, psi (GLIA-Paires, MLP) :")
    print("    Cs-Aarhus 90,24   CKM 94,75   Lazega 83,86")

    tous, t0 = {}, time.time()
    for jeu in args.jeu:
        try:
            tous[jeu] = analyser(jeu, args.data_dir, args.plis)
        except FileNotFoundError as e:
            print(f"  {e}")

    fn = os.path.join(args.output_dir, "ETAPE2_heuristiques.json")
    json.dump(tous, open(fn, "w"), indent=2, ensure_ascii=False)
    print(f"\n{'='*74}")
    print(f"  Termine en {(time.time()-t0)/60:.1f} min  ->  {fn}")
    print(f"{'='*74}")
