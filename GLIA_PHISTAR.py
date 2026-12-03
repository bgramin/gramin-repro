import sys, os, json, time, argparse
_ici = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_ici, "src"))
import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold, train_test_split


def splitter_avec_validation(n, edges_par_couche, oriente, ns,
                             n_splits=10, graine=72, ratio_neg=1):
    L = len(edges_par_couche)
    mono, par_couche = set(), []
    for le in edges_par_couche:
        s = ns["_paires_uniques"](le, n, oriente)
        par_couche.append(s); mono |= s
    mono_arr = np.array(sorted(mono), dtype=np.int64)

    kf = KFold(n_splits=n_splits, shuffle=True, random_state=graine)
    plis = []
    for tr_idx, te_idx in kf.split(mono_arr):
        tr_mono, te_mono = mono_arr[tr_idx], mono_arr[te_idx]
        val_mono = np.empty((0, 2), dtype=np.int64)
        if len(te_mono) >= 2:
            te_mono, val_mono = train_test_split(
                te_mono, train_size=0.5, shuffle=True, random_state=graine)
        set_tr = {tuple(e) for e in tr_mono}
        set_te = {tuple(e) for e in te_mono}
        set_va = {tuple(e) for e in val_mono}

        us_tr, vs_tr, ls_tr, ys_tr = [], [], [], []
        us_te, vs_te, ls_te, ys_te = [], [], [], []
        us_va, vs_va, ls_va, ys_va = [], [], [], []
        edges_tr = [[] for _ in range(L)]
        rng = np.random.default_rng(graine)
        rng_val = np.random.default_rng(graine + 9973)

        for l in range(L):
            pos_l = par_couche[l]
            tr_l = sorted(pos_l & set_tr)
            te_l = sorted(pos_l & set_te)
            va_l = sorted(pos_l & set_va)
            edges_tr[l] = list(tr_l)
            noeuds_tr = {x for e in tr_l for x in e}
            te_l = [(u, v) for u, v in te_l if u in noeuds_tr and v in noeuds_tr]
            va_l = [(u, v) for u, v in va_l if u in noeuds_tr and v in noeuds_tr]

            deja = set()
            def tirer(k, gen):
                if k <= 0: return []
                out, essais = [], 0
                while len(out) < k and essais < k * 500:
                    essais += 1
                    u = int(gen.integers(0, n)); v = int(gen.integers(0, n))
                    if u == v: continue
                    e = (u, v) if oriente else (min(u, v), max(u, v))
                    if e in pos_l or e in deja: continue
                    deja.add(e); out.append(e)
                return out

            neg_te = tirer(len(te_l) * ratio_neg, rng)
            neg_tr = tirer(len(tr_l) * ratio_neg, rng)
            neg_va = tirer(len(va_l) * ratio_neg, rng_val)

            for u, v in tr_l:   us_tr.append(u); vs_tr.append(v); ls_tr.append(l); ys_tr.append(1)
            for u, v in neg_tr: us_tr.append(u); vs_tr.append(v); ls_tr.append(l); ys_tr.append(0)
            for u, v in te_l:   us_te.append(u); vs_te.append(v); ls_te.append(l); ys_te.append(1)
            for u, v in neg_te: us_te.append(u); vs_te.append(v); ls_te.append(l); ys_te.append(0)
            for u, v in va_l:   us_va.append(u); vs_va.append(v); ls_va.append(l); ys_va.append(1)
            for u, v in neg_va: us_va.append(u); vs_va.append(v); ls_va.append(l); ys_va.append(0)

        A = np.array
        plis.append({"train": (A(us_tr), A(vs_tr), A(ls_tr), A(ys_tr)),
                     "test":  (A(us_te), A(vs_te), A(ls_te), A(ys_te)),
                     "valid": (A(us_va), A(vs_va), A(ls_va), A(ys_va)),
                     "edges_tr": edges_tr})
    return plis


def phis_du_pli(jeu, edges_tr, meta, n, ns):
    par = ns["GFCA_PARAMS"].get(jeu, dict(sigma_min=1, s_max=3))
    K   = ns["contexte_depuis_aretes"](edges_tr, meta, verbeux=False)
    rap = ns["_f_gfca"](K, Z=2, s_max=par["s_max"],
                        sigma_min=par["sigma_min"], verbeux=False)
    Xo  = ns["_f_interface"](rap.concepts, K, verbeux=False)
    idx = {nd: i for i, nd in enumerate(Xo.noeuds)}
    def plein(M):
        M = np.array(M, dtype=np.float32)
        out = np.zeros((n, M.shape[1]), dtype=np.float32)
        for nd, i in idx.items():
            try: j = int(nd)
            except ValueError: continue
            if 0 <= j < n: out[j] = M[i]
        return out
    return plein(Xo.phi1), plein(Xo.phi2), plein(Xo.phi3)


INITS = ["identite", "phi1", "phi3", "phistar_fixe"]

def grille(cfg):
    return [("A", cfg["lr"],     cfg["d"]),
            ("B", 5e-3,          cfg["d"]),
            ("C", cfg["lr"], 2 * cfg["d"])]


def construire_source(init, phis, n, torch, nn):
    p1, p2, p3 = phis
    if init == "identite":  return None, np.eye(n, dtype=np.float32), n
    if init == "phi1":      return None, p1, p1.shape[1]
    if init == "phi3":      return None, p3, p3.shape[1]
    if init == "phistar_fixe":
        return None, ((p1 + p2 + p3) / 3.0).astype(np.float32), p1.shape[1]

    raise ValueError(f"initialisation inconnue : {init}")


def entrainer(ns, init, phis, pli, lr, d, cfg, L, n, sym):
    import torch, torch.nn.functional as F
    DEV = ns["DEVICE"]
    mg, Xf, m = construire_source(init, phis, n, torch, torch.nn)
    if mg is not None: mg = mg.to(DEV); mg.P = mg.P.to(DEV)
    mod = ns["MLGAT"](m, d, L, cfg["K"], cfg["heads"],
                      cfg["attn_dropout"], cfg["dropout"]).to(DEV)
    params = list(mod.parameters()) + (list(mg.parameters()) if mg else [])
    opt = torch.optim.Adam(params, lr=lr, weight_decay=1e-5)
    X_fixe = torch.tensor(Xf, device=DEV) if Xf is not None else None
    adjs = [ns["adj_normalisee"](n, pli["edges_tr"][l], sym, DEV) for l in range(L)]

    tu, tv, tl, ty = pli["train"]
    b_u = torch.tensor(tu, dtype=torch.long, device=DEV)
    b_v = torch.tensor(tv, dtype=torch.long, device=DEV)
    b_y = torch.tensor(ty, dtype=torch.float, device=DEV)

    mod.train()
    for ep in range(cfg["epochs"]):
        opt.zero_grad()
        X_t = X_fixe if mg is None else mg()
        Z = mod.encode(X_t, adjs)
        loss = torch.zeros(1, device=DEV)
        for l in range(L):
            mk = np.where(tl == l)[0]
            if len(mk) == 0: continue
            mk = torch.from_numpy(mk).long().to(DEV)
            loss = loss + F.binary_cross_entropy_with_logits(
                mod.decode(Z, b_u[mk], b_v[mk], l), b_y[mk])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()

    mod.eval()
    def auc(part):
        u, v, l_, y = pli[part]
        if len(y) == 0 or y.sum() in (0, len(y)): return float("nan")
        with torch.no_grad():
            X_t = X_fixe if mg is None else mg()
            Z = mod.encode(X_t, adjs)
            s = np.zeros(len(u))
            for l in range(L):
                mk = np.where(l_ == l)[0]
                if len(mk) == 0: continue
                mkt = torch.from_numpy(mk).long().to(DEV)
                s[mk] = torch.sigmoid(mod.decode(
                    Z, torch.tensor(u, dtype=torch.long, device=DEV)[mkt],
                    torch.tensor(v, dtype=torch.long, device=DEV)[mkt], l)).cpu().numpy()
        return roc_auc_score(y, np.nan_to_num(s, nan=0.0)) * 100
    return auc("valid"), auc("test"), None


def evaluer_jeu(jeu, data_dir, out_dir, n_plis):
    _ref = os.path.join(_ici, "GLIA_EGC2027.py")
    ns = {"__file__": _ref, "__name__": "glia_ref"}
    exec(compile(open(_ref, encoding="utf-8").read(), _ref, "exec"), ns)
    import torch

    n, L, edges, _, _, _, _, ori = ns["charger_mllink"](jeu, data_dir)
    meta = os.path.join(data_dir, jeu, "meta_info.txt")
    cfg = dict(ns["CONFIGS"][jeu]); sym = not ori
    plis = splitter_avec_validation(n, edges, ori, ns,
                                    n_splits=cfg["splits"], graine=ns["GRAINE"])[:n_plis]
    G = grille(cfg)
    print(f"\n{'='*72}\n  PHI-STAR APPRIS — {jeu.upper()}  n={n}  L={L}\n"
          f"  grille : " + " | ".join(f"{c} lr={lr} d={d}" for c, lr, d in G) +
          f"\n{'='*72}")

    res = {i: [] for i in INITS}; choix = {i: [] for i in INITS}
    gam = {i: [] for i in INITS}
    t0 = time.time()
    for f, pli in enumerate(plis):
        if len(pli["valid"][3]) == 0 or pli["valid"][3].sum() in (0, len(pli["valid"][3])):
            print(f"  pli {f+1} ignore (validation vide ou monoclasse)"); continue
        torch.manual_seed(ns["GRAINE"] + f); np.random.seed(ns["GRAINE"] + f)
        phis = phis_du_pli(jeu, pli["edges_tr"], meta, n, ns)
        ligne = []
        for init in INITS:
            meilleur = (-1, None, None, None)
            for nom_c, lr, d in G:
                av, at, g = entrainer(ns, init, phis, pli, lr, d, cfg, L, n, sym)
                if not np.isnan(av) and av > meilleur[0]:
                    meilleur = (av, at, nom_c, g)
            res[init].append(meilleur[1]); choix[init].append(meilleur[2])
            if meilleur[3]: gam[init].append(meilleur[3])
            ligne.append(f"{init}={meilleur[1]:.1f}({meilleur[2]})")
        print(f"  pli {f+1:2d}  " + "  ".join(ligne))

    print(f"\n  Test, configuration choisie sur validation ({(time.time()-t0)/60:.1f} min)")
    for i in INITS:
        g = f"   gamma moyen={np.round(np.mean(gam[i], 0), 3).tolist()}" if gam[i] else ""
        from collections import Counter
        print(f"    {i:16s} {np.mean(res[i]):6.2f} +/- {np.std(res[i]):.2f}"
              f"   configs {dict(Counter(choix[i]))}{g}")
    os.makedirs(out_dir, exist_ok=True)
    fn = os.path.join(out_dir, f"PHISTAR_{jeu}.json")
    json.dump({"jeu": jeu, "n": n, "L": L,
               "per_fold": {i: [round(x, 2) for x in res[i]] for i in INITS},
               "AUC": {i: round(float(np.mean(res[i])), 2) for i in INITS},
               "std": {i: round(float(np.std(res[i])), 2) for i in INITS},
               "config_choisie": choix,
               "gamma_moyen": {i: np.round(np.mean(v, 0), 3).tolist()
                               for i, v in gam.items() if v}},
              open(fn, "w"), indent=2)
    print(f"  -> {fn}")


def analyser(out_dir):
    from scipy.stats import wilcoxon
    print("=" * 78)
    print("  PHI-STAR APPRIS — chaque initialisation contre l'identite")
    print("=" * 78)
    for j in ["cs_aarhus", "ckm", "lazega"]:
        p = os.path.join(out_dir, f"PHISTAR_{j}.json")
        if not os.path.exists(p): continue
        d = json.load(open(p))
        print(f"\n  {j.upper()}")
        ref = np.array(d["per_fold"]["identite"])
        for i in INITS:
            fa = np.array(d["per_fold"][i])
            if i == "identite":
                print(f"    {i:16s} {fa.mean():6.2f} +/- {d['std'][i]:.2f}   (reference)")
                continue
            dd = fa - ref
            pv = 1.0 if np.allclose(dd, 0) else wilcoxon(fa, ref).pvalue
            g = d.get("gamma_moyen", {}).get(i)
            print(f"    {i:16s} {fa.mean():6.2f} +/- {d['std'][i]:.2f}"
                  f"   diff={dd.mean():+6.2f}  gagne {int((dd>0).sum())}/{len(dd)}"
                  f"  p={pv:.4f}{'  *' if pv < 0.05 else ''}"
                  + (f"   gamma={g}" if g else ""))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--jeu", default=None)
    ap.add_argument("--data_dir", default="data/raw")
    ap.add_argument("--output_dir", default="resultats_PHISTAR")
    ap.add_argument("--plis", type=int, default=10)
    ap.add_argument("--analyser", action="store_true")
    a = ap.parse_args()
    if a.analyser: analyser(a.output_dir)
    else: evaluer_jeu(a.jeu, a.data_dir, a.output_dir, a.plis)
