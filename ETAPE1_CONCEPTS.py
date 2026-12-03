import sys, os, json, time, argparse
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
import re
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


def cle_concept(c):
    contraintes = re.findall(r'(\w+)\(([^)]*)\)', str(c.pgp))
    ordre, ren = [], {}
    for _, vs in contraintes:
        for v in vs.replace(' ', '').split(','):
            if v not in ren:
                ren[v] = f"v{len(ordre)}"
                ordre.append(v)
    parts = sorted(
        "{}({})".format(nom, ",".join(ren[v] for v in
                                      vs.replace(' ', '').split(',')))
        for nom, vs in contraintes)
    return "+".join(parts)


def typer_concept(c):
    txt = cle_concept(c)
    contraintes = re.findall(r'(\w+)\(([^)]*)\)', str(c.pgp))
    couches = {nom for nom, _ in contraintes}
    if len(couches) < 2:
        return "intra", couches, txt
    par_vars = {}
    for nom, vs in contraintes:
        par_vars.setdefault(vs.replace(" ", ""), set()).add(nom)
    if any(len(s) >= 2 for s in par_vars.values()):
        return "inter_strict", couches, txt
    return "inter", couches, txt


def psi_et_types(jeu, edges_tr, meta_path, n):
    par = GFCA_PARAMS.get(jeu, dict(sigma_min=1, s_max=3))
    K   = contexte_depuis_aretes(edges_tr, meta_path, verbeux=False)
    rap = _f_gfca(K, Z=2, s_max=par["s_max"],
                  sigma_min=par["sigma_min"], verbeux=False)
    Xo  = _f_interface(rap.concepts, K, verbeux=False)
    idx = {nd: i for i, nd in enumerate(Xo.noeuds)}

    mats, types, intens = [], [], []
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
                inter = len(G[u] & G[v])
                if inter:
                    A[u, v] = A[v, u] = inter / np.sqrt(deg[u] * deg[v])
        t_, _, cle = typer_concept(c)
        mats.append(A); types.append(t_); intens.append(cle)

    return np.stack(mats, axis=-1).astype(np.float32), types, intens


def auc_logistique(Ptr, ytr, Pte, yte):
    if Ptr.shape[1] == 0 or len(np.unique(yte)) < 2:
        return float('nan')
    if Ptr.std() == 0:
        return 50.0
    clf = LogisticRegression(max_iter=2000, C=1.0)
    clf.fit(Ptr, ytr)
    return roc_auc_score(yte, clf.predict_proba(Pte)[:, 1]) * 100


def analyser(jeu, data_dir, n_plis):
    cfg = dict(CONFIGS.get(jeu, CONFIGS["cs_aarhus"]))
    n, L, edges, _, _, _, _, ori = charger_mllink(jeu, data_dir)
    meta = os.path.join(data_dir, jeu, "meta_info.txt")
    plis = splitter_mllink(n, edges, ori, n_splits=cfg['splits'],
                           graine=GRAINE)

    print(f"\n{'='*74}")
    print(f"  {jeu.upper()}   n={n}  L={L}   {n_plis} plis analyses")
    print(f"{'='*74}")

    auc_solo, auc_topk, auc_type = {}, {}, {}
    type_par_cle, plis_par_cle = {}, {}
    n_plis_ok = 0

    for f, pli in enumerate(plis[:n_plis]):
        tr_u, tr_v, tr_l, tr_y = pli["train"]
        te_u, te_v, te_l, te_y = pli["test"]
        if len(te_y) == 0 or te_y.sum() in (0, len(te_y)):
            continue
        PSI, types, intens = psi_et_types(jeu, pli["edges_tr"], meta, n)
        m2 = PSI.shape[2]
        n_plis_ok += 1

        Ptr = PSI[tr_u, tr_v, :]
        Pte = PSI[te_u, te_v, :]

        for i in range(m2):
            s = Pte[:, i]
            if s.std() > 0:
                a = roc_auc_score(te_y, s) * 100
                cle = intens[i]
                auc_solo.setdefault(cle, []).append(max(a, 100 - a))
                type_par_cle[cle] = types[i]
                plis_par_cle[cle] = plis_par_cle.get(cle, 0) + 1

        ordre = sorted(
            range(m2),
            key=lambda i: -(abs(roc_auc_score(tr_y, Ptr[:, i]) - 0.5)
                            if Ptr[:, i].std() > 0 else 0))
        for k in [1, 3]:
            if k > m2: continue
            cols = ordre[:k]
            a = auc_logistique(Ptr[:, cols], tr_y, Pte[:, cols], te_y)
            auc_topk.setdefault(k, []).append(a)

        for nom in ["intra", "inter", "inter_strict"]:
            cols = [i for i, t in enumerate(types) if t == nom]
            if not cols: continue
            a = auc_logistique(Ptr[:, cols], tr_y, Pte[:, cols], te_y)
            auc_type.setdefault(nom, []).append(a)
        cols_inter = [i for i, t in enumerate(types) if t != "intra"]
        if cols_inter:
            a = auc_logistique(Ptr[:, cols_inter], tr_y,
                               Pte[:, cols_inter], te_y)
            auc_type.setdefault("tous_inter", []).append(a)

    print(f"\n  1. DISCRIMINANCE INDIVIDUELLE — 10 meilleurs concepts")
    print(f"     (un concept peut n'apparaitre que dans certains plis :")
    print(f"      le treillis est recalcule a chaque fois)")
    print(f"\n  {'AUC':>7s}  {'plis':>4s}  {'type':13s}  intension")
    print("  " + "-"*72)
    moy = {c: np.mean(v) for c, v in auc_solo.items() if v}
    for c in sorted(moy, key=lambda c: -moy[c])[:10]:
        t = type_par_cle.get(c, "?")
        q = c if len(c) <= 42 else c[:40] + ".."
        print(f"  {moy[c]:6.2f}%  {plis_par_cle[c]:2d}/{n_plis_ok:<2d}"
              f"  {t:13s}  {q}")

    print(f"\n  2. PARCIMONIE — k meilleurs concepts")
    for k in sorted(auc_topk):
        v = [x for x in auc_topk[k] if not np.isnan(x)]
        if v:
            print(f"     k={k:<4d} AUC={np.mean(v):6.2f}% +/-{np.std(v):.2f}")

    print(f"\n  3. INTRA CONTRE INTER (reponse a QE2)")
    libelles = {"intra": "intra-couche seuls",
                "inter": "inter-couche (variables differentes)",
                "inter_strict": "inter-couche STRICT (meme paire)",
                "tous_inter": "tous les inter reunis"}
    for nom in ["intra", "inter", "inter_strict", "tous_inter"]:
        if nom not in auc_type: continue
        v = [x for x in auc_type[nom] if not np.isnan(x)]
        nb = sum(1 for t in type_par_cle.values() if
                 (t == nom if nom != "tous_inter" else t != "intra"))
        if v:
            print(f"     {libelles[nom]:38s} {np.mean(v):6.2f}%"
                  f" +/-{np.std(v):.2f}   ({nb} concepts)")

    return {
        "jeu": jeu, "n": n, "L": L, "plis_analyses": n_plis_ok,
        "auc_solo": {c: round(float(np.mean(v)), 2)
                     for c, v in auc_solo.items() if v},
        "presence_plis": plis_par_cle,
        "types": type_par_cle,
        "auc_topk": {str(k): round(float(np.nanmean(v)), 2)
                     for k, v in auc_topk.items()},
        "auc_type": {k: round(float(np.nanmean(v)), 2)
                     for k, v in auc_type.items()},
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
    print("  ETAPE 1 — quels concepts portent le signal ?")
    print(f"  Protocole par pli, selection sur le train uniquement")
    print(f"{'='*74}")

    tous = {}
    t0 = time.time()
    for jeu in args.jeu:
        try:
            tous[jeu] = analyser(jeu, args.data_dir, args.plis)
        except FileNotFoundError as e:
            print(f"  {e}")

    fn = os.path.join(args.output_dir, "ETAPE1_concepts.json")
    json.dump(tous, open(fn, "w"), indent=2, ensure_ascii=False)
    print(f"\n{'='*74}")
    print(f"  Termine en {(time.time()-t0)/60:.1f} min  ->  {fn}")
    print(f"{'='*74}")
