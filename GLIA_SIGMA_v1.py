import sys, os, json, time, argparse, math, hashlib
_ici = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_ici, "src"))
import numpy as np
from sklearn.metrics import roc_auc_score

JEUX = ["cs_aarhus", "ckm", "lazega"]
REFERENCE = {"cs_aarhus": 18, "ckm": 100, "lazega": 12}
GRILLES = {
    "cs_aarhus": [1, 18, 100, 200, 400, 800, 1200],
    "ckm":       [1, 100, 150, 300, 500, 900, 1000],
    "lazega":    [1, 12, 400, 600, 1000, 2500, 3500],
}


def charger_espaces():
    ref = os.path.join(_ici, "GLIA_PAIRES.py")
    ns = {"__file__": ref, "__name__": "glia_paires"}
    exec(compile(open(ref, encoding="utf-8").read(), ref, "exec"), ns)
    ns.update({k: v for k, v in ns.get("_ns", {}).items() if k not in ns})
    ref2 = os.path.join(_ici, "GLIA_PHISTAR.py")
    ph = {"__file__": ref2, "__name__": "glia_phistar"}
    exec(compile(open(ref2, encoding="utf-8").read(), ref2, "exec"), ph)
    manquants = [k for k in ("charger_mllink", "CONFIGS", "DEVICE", "GRAINE", "GLIAPaires",
                             "psi_du_pli", "_f_gfca", "GFCA_PARAMS", "_paires_uniques") if k not in ns]
    if "splitter_avec_validation" not in ph:
        manquants.append("splitter_avec_validation (GLIA_PHISTAR.py)")
    if manquants:
        raise RuntimeError(f"noms introuvables : {manquants}")
    return ns, ph


def signature(PSI):
    return hashlib.md5(np.ascontiguousarray(PSI).tobytes()).hexdigest() + f"|{PSI.shape}"


def auc_partie(ns, mod, PSI, partie, L):
    import torch
    DEV = ns["DEVICE"]
    u, v, l_, y = partie
    if len(y) == 0 or y.sum() in (0, len(y)):
        return None
    s_all = np.zeros(len(u))
    with torch.no_grad():
        for l in range(L):
            mk = np.where(l_ == l)[0]
            if len(mk) == 0:
                continue
            pp = torch.tensor(PSI[u[mk], v[mk], :], device=DEV)
            s = mod.mlp_psi[l](pp).squeeze(-1)
            s_all[mk] = torch.sigmoid(s).cpu().numpy()
    return float(roc_auc_score(y, np.nan_to_num(s_all, nan=0.0)) * 100)


def entrainer_concept(ns, PSI, pli, cfg, L, n, epochs, seed):
    import torch, torch.nn.functional as F
    DEV = ns["DEVICE"]
    torch.manual_seed(seed); np.random.seed(seed)
    mod = ns["GLIAPaires"](PSI.shape[2], n, cfg["d"], L, cfg["K"], cfg["heads"],
                           cfg["attn_dropout"], cfg["dropout"], "concept_seul").to(DEV)
    opt = torch.optim.Adam(mod.parameters(), lr=cfg["lr"], weight_decay=1e-5)
    tu, tv, tl, ty = pli["train"]
    b_y = torch.tensor(ty, dtype=torch.float, device=DEV)
    b_p = torch.tensor(PSI[tu, tv, :], device=DEV)
    mod.train()
    for _ in range(epochs):
        opt.zero_grad()
        loss = torch.zeros(1, device=DEV)
        for l in range(L):
            mk = np.where(tl == l)[0]
            if len(mk) == 0:
                continue
            mkt = torch.from_numpy(mk).long().to(DEV)
            s = mod.mlp_psi[l](b_p[mkt]).squeeze(-1)
            loss = loss + F.binary_cross_entropy_with_logits(s, b_y[mkt])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(mod.parameters(), 1.0)
        opt.step()
    mod.eval()
    return auc_partie(ns, mod, PSI, pli["test"], L), auc_partie(ns, mod, PSI, pli["valid"], L)


def evaluer_jeu(ns, ph, jeu, data_dir, out_dir, n_plis, sigmas, epochs):
    n, L, edges, _, _, _, _, ori = ns["charger_mllink"](jeu, data_dir)
    meta = os.path.join(data_dir, jeu, "meta_info.txt")
    cfg = dict(ns["CONFIGS"][jeu])
    if epochs:
        cfg["epochs"] = epochs
    plis = ph["splitter_avec_validation"](n, edges, ori, ns, n_splits=cfg["splits"],
                                          graine=ns["GRAINE"])[:n_plis]
    grille = sigmas or GRILLES[jeu]
    print(f"\n{'='*74}\n  {jeu.upper()}  n={n}  L={L}  epoques={cfg['epochs']}  "
          f"sigma_min : {grille}\n{'='*74}")

    original = ns["_f_gfca"]
    stat = {}
    def espion(K, **kw):
        t0 = time.time()
        rap = original(K, **kw)
        stat.update(t=time.time() - t0, m=len(rap.concepts),
                    m1=sum(1 for c in rap.concepts if c.arite == 1),
                    s_max=getattr(rap, "s_max_utilise", None))
        return rap
    ns["_f_gfca"] = espion

    par = ns["GFCA_PARAMS"][jeu]
    sigma_origine = par["sigma_min"]
    res = {str(s): {"plis": [], "auc_test": [], "auc_valid": [], "m": [], "m1": [], "m2": [],
                    "t_extraction": [], "identique_a": [], "aucun_concept": []} for s in grille}
    erreurs = []
    t0 = time.time()
    try:
        for f, pli in enumerate(plis):
            yte = pli["test"][3]
            if len(yte) == 0 or yte.sum() in (0, len(yte)):
                print(f"  pli {f+1} ignore (test vide ou monoclasse)")
                continue
            vus = {}
            ligne = []
            for s in grille:
                r = res[str(s)]
                par["sigma_min"] = s
                try:
                    PSI, X, _ = ns["psi_du_pli"](jeu, pli["edges_tr"], meta, n)
                except ValueError:
                    r["aucun_concept"].append(f)
                    ligne.append(f"s={s}:aucun concept")
                    continue
                except Exception as e:
                    erreurs.append((f, s, repr(e))); ligne.append(f"s={s}:ERREUR")
                    print(f"    ERREUR pli {f+1} sigma_min={s} : {e!r}")
                    continue
                sig = signature(PSI)
                if sig in vus:
                    at, av, s_ref = vus[sig]
                    ident = s_ref
                else:
                    try:
                        at, av = entrainer_concept(ns, PSI, pli, cfg, L, n, cfg["epochs"], ns["GRAINE"] + f)
                    except Exception as e:
                        erreurs.append((f, s, repr(e))); ligne.append(f"s={s}:ERREUR")
                        print(f"    ERREUR pli {f+1} sigma_min={s} : {e!r}")
                        continue
                    vus[sig] = (at, av, s); ident = None
                r["plis"].append(f); r["auc_test"].append(at); r["auc_valid"].append(av)
                r["m"].append(stat["m"]); r["m1"].append(stat["m1"]); r["m2"].append(int(PSI.shape[2]))
                r["t_extraction"].append(round(stat["t"], 2)); r["identique_a"].append(ident)
                ligne.append(f"s={s}:m2={PSI.shape[2]}/AUC={at:.1f}" + ("(=)" if ident is not None else ""))
            print(f"  pli {f+1:2d}  " + "  ".join(ligne))
            os.makedirs(out_dir, exist_ok=True)
            json.dump({"jeu": jeu, "grille": grille, "reference": REFERENCE[jeu], "epoques": cfg["epochs"],
                       "s_max_utilise": stat.get("s_max"), "res": res, "erreurs": erreurs},
                      open(os.path.join(out_dir, f"SIGMA_{jeu}.json"), "w"), indent=1)
    finally:
        par["sigma_min"] = sigma_origine
        ns["_f_gfca"] = original
    print(f"\n  {(time.time()-t0)/60:.1f} min, {len(erreurs)} erreur(s)")
    print(f"  -> {os.path.join(out_dir, f'SIGMA_{jeu}.json')}")
    return erreurs


def virg(x, n=2, signe=False):
    s = f"{x:+.{n}f}" if signe else f"{x:.{n}f}"
    return s.replace(".", ",")


def holm(ps):
    m = len(ps); ordre = np.argsort(ps); aj = np.empty(m); courant = 0.0
    for rang, i in enumerate(ordre):
        courant = max(courant, min(1.0, (m - rang) * ps[i])); aj[i] = courant
    return aj.tolist()


def analyser(out_dir, racine_paires="resultats_PAIRES"):
    from scipy.stats import wilcoxon
    print("=" * 96)
    print("  SENSIBILITE DE L'AUC (psi seul) AU SUPPORT MINIMAL sigma_min")
    print("=" * 96)
    donnees = {}
    for j in JEUX:
        p = os.path.join(out_dir, f"SIGMA_{j}.json")
        if os.path.exists(p):
            donnees[j] = json.load(open(p))
    if not donnees:
        print("  Aucun fichier SIGMA_*.json dans", out_dir); return
    tests = []
    for j, D in donnees.items():
        ref = str(D["reference"]); res = D["res"]
        print(f"\n{'-'*96}\n  {j.upper()}   valeur de l'article : sigma_min = {ref}   epoques = {D['epoques']}   "
              f"s_max utilise par le moteur = {D.get('s_max_utilise')}\n{'-'*96}")
        if D.get("erreurs"):
            print(f"  ATTENTION : {len(D['erreurs'])} erreur(s) pendant l'execution, ex. {D['erreurs'][0]}")
        if ref not in res or not res[ref]["plis"]:
            print("  valeur de reference absente : analyse impossible"); continue
        valides = [s for s in res if res[s]["plis"]]
        communs = sorted(set.intersection(*[set(res[s]["plis"]) for s in valides]))
        print(f"  {len(communs)} plis communs a toutes les valeurs (un pli sans concept d'arite 2 est exclu pour toutes)")
        def serie(s, cle):
            idx = {f: i for i, f in enumerate(res[s]["plis"])}
            return np.array([res[s][cle][idx[f]] for f in communs], dtype=object)
        ref_t = np.array([x for x in serie(ref, "auc_test")], dtype=float)
        pr = os.path.join(racine_paires, "TOUS_concept_seul.json")
        if os.path.exists(pr):
            r0 = json.load(open(pr)).get(j, {}).get("AUC")
            if r0 is not None:
                ec = ref_t.mean() - r0
                print(f"  Reproduction du controle : {virg(ref_t.mean())} contre {virg(r0)} dans TOUS_concept_seul.json "
                      f"({virg(ec, 2, True)}) -> {'OK' if abs(ec) < 0.5 else 'ECART A EXPLIQUER'}")
        print(f"\n  {'sigma_min':>9s} {'m':>6s} {'m2':>6s} {'t extr.':>8s} {'AUC test':>13s} {'AUC valid':>10s} "
              f"{'diff/ref':>9s} {'plis':>5s} {'p brut':>8s}  remarque")
        lignes = []
        for s in sorted(valides, key=lambda x: int(x)):
            t = np.array(serie(s, "auc_test"), dtype=float); v = np.array(serie(s, "auc_valid"), dtype=float)
            d = t - ref_t
            if s == ref: pv, gag = float("nan"), "-"
            else:
                pv = 1.0 if np.allclose(d, 0) else float(wilcoxon(t, ref_t).pvalue)
                gag = f"{int((d > 0).sum())}/{len(d)}"; tests.append([j, s, float(d.mean()), gag, pv])
            m2 = np.mean(serie(s, "m2").astype(float)); m = np.mean(serie(s, "m").astype(float))
            te = np.mean(serie(s, "t_extraction").astype(float))
            ident = [x for x in serie(s, "identique_a") if x is not None]
            rem = ""
            if s == ref: rem = "VALEUR DE L'ARTICLE"
            elif ident and len(ident) == len(communs): rem = f"treillis identique a sigma_min={ident[0]} (AUC reprise)"
            nulle = res[s]["aucun_concept"]
            if nulle: rem += f" aucun concept dans {len(nulle)} pli(s)"
            print(f"  {s:>9s} {m:6.1f} {m2:6.1f} {te:7.1f}s {virg(t.mean()):>7s} ±{virg(t.std(ddof=1)):<4s} {virg(np.nanmean(v)):>10s} "
                  f"{virg(d.mean(), 2, True):>9s} {gag:>5s} {('-' if s == ref else f'{pv:.4f}'):>8s}  {rem}")
            lignes.append((int(s), float(np.nanmean(v)), float(t.mean()), t))
        etoile = max(lignes, key=lambda x: x[1])
        d = etoile[3] - ref_t
        pv = 1.0 if np.allclose(d, 0) else float(wilcoxon(etoile[3], ref_t).pvalue)
        print(f"\n  sigma* choisi sur la VALIDATION = {etoile[0]} (AUC valid {virg(etoile[1])}) ; son AUC de TEST = {virg(etoile[2])} ; "
              f"contre la valeur de l'article : {virg(d.mean(), 2, True)} ({int((d > 0).sum())}/{len(d)} plis, p = {pv:.4f})")
        un = [x for x in lignes if x[0] == 1]
        if un:
            d1 = un[0][3] - ref_t
            print(f"  Regle deterministe « sigma_min = 1 » (aucun filtrage) : AUC de test {virg(un[0][2])}, "
                  f"ecart a l'article {virg(d1.mean(), 2, True)}")
    if tests:
        aj = holm([t[4] for t in tests])
        print(f"\n{'='*96}\n  CORRECTION DE HOLM sur {len(tests)} tests (chaque valeur contre la valeur de l'article)\n{'='*96}")
        sig = False
        for t, pa in zip(tests, aj):
            if t[4] < 0.05 or pa < 0.05:
                sig = True
                print(f"  {t[0]:10s} sigma_min={t[1]:>5s} diff {virg(t[2], 2, True):>6s}  plis {t[3]:>5s}  p brut {t[4]:.4f}  p Holm {pa:.4f}{'  *' if pa < 0.05 else ''}")
        if not sig:
            print("  Aucune difference significative apres correction.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--jeu", nargs="+", default=JEUX)
    ap.add_argument("--data_dir", default="data/raw")
    ap.add_argument("--output_dir", default="resultats_SIGMA")
    ap.add_argument("--plis", type=int, default=10)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--sigmas", type=int, nargs="+", default=None)
    ap.add_argument("--analyser", action="store_true")
    a = ap.parse_args()
    if a.analyser:
        analyser(a.output_dir)
    else:
        ns, ph = charger_espaces()
        total = 0
        for j in a.jeu:
            total += len(evaluer_jeu(ns, ph, j, a.data_dir, a.output_dir, a.plis, a.sigmas, a.epochs))
        if total:
            sys.exit(f"{total} erreur(s) : voir les messages ERREUR ci-dessus")
