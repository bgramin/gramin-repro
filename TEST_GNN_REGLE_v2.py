import argparse, json, os
from collections import Counter
import numpy as np
from scipy.stats import wilcoxon, spearmanr, mannwhitneyu

JEUX = ["cs_aarhus", "ckm", "lazega"]
SOURCES = {
    "glia":       "resultats_HYBRIDE/TOUS_combine_In_sep.json",
    "psi":        "resultats_PAIRES/TOUS_concept_seul.json",
    "gnn_defaut": "resultats_HYBRIDE/TOUS_gnn_In.json",
}
PHISTAR = "resultats_PHISTAR/PHISTAR_{jeu}.json"
N_PLIS = 10


def virg(x, n=2, signe=False):
    s = f"{x:+.{n}f}" if signe else f"{x:.{n}f}"
    return s.replace(".", ",")


def lire_tous(racine, cle, jeu):
    p = os.path.join(racine, SOURCES[cle])
    if not os.path.exists(p):
        return None, f"fichier absent : {SOURCES[cle]}"
    d = json.load(open(p)).get(jeu)
    if d is None:
        return None, f"jeu {jeu} absent de {SOURCES[cle]}"
    v = d.get("per_fold") or (d.get("HybrideB") or {}).get("per_fold")
    if not v:
        return None, f"pas de per_fold pour {jeu} dans {SOURCES[cle]}"
    return [float(x) for x in v], None


def lire_phistar(racine, jeu):
    p = os.path.join(racine, PHISTAR.format(jeu=jeu))
    if not os.path.exists(p):
        return None, None, f"fichier absent : {PHISTAR.format(jeu=jeu)}"
    d = json.load(open(p))
    v = (d.get("per_fold") or {}).get("identite")
    if not v:
        return None, None, "pas de per_fold['identite']"
    return [float(x) for x in v], (d.get("config_choisie") or {}).get("identite"), None


def holm(ps):
    m = len(ps)
    ordre = np.argsort(ps)
    aj = np.empty(m)
    courant = 0.0
    for rang, i in enumerate(ordre):
        courant = max(courant, min(1.0, (m - rang) * ps[i]))
        aj[i] = courant
    return aj.tolist()


def test_apparie(a, b):
    a, b = np.array(a), np.array(b)
    d = a - b
    p = 1.0 if np.allclose(d, 0) else float(wilcoxon(a, b, alternative="two-sided").pvalue)
    return dict(moy_A=float(a.mean()), moy_B=float(b.mean()), diff=float(d.mean()),
                ecart_type_diff=float(d.std(ddof=1)), plis_A_gagne=int((d > 0).sum()),
                n=len(d), p=p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--racine", default=".")
    ap.add_argument("--sortie", default="resultats_HYBRIDE/WILCOXON_GNN_REGLE_v2.json")
    a = ap.parse_args()

    print("=" * 84)
    print("  GLIA FACE A UN GNN REGLE SUR VALIDATION — Wilcoxon apparie, correction de Holm")
    print("=" * 84)

    series, configs, problemes = {}, {}, []
    for jeu in JEUX:
        s = {}
        for cle in SOURCES:
            v, err = lire_tous(a.racine, cle, jeu)
            if err: problemes.append(f"[{jeu}] {err}")
            s[cle] = v
        v, cfg, err = lire_phistar(a.racine, jeu)
        if err: problemes.append(f"[{jeu}] GNN regle : {err}")
        s["gnn_regle"] = v; configs[jeu] = cfg
        series[jeu] = s

    print("\n--- 1. CONTROLES -------------------------------------------------------")
    utilisables = {}
    for jeu in JEUX:
        s = series[jeu]
        longueurs = {k: (len(v) if v else None) for k, v in s.items()}
        print(f"  {jeu:10s} nombre de plis : {longueurs}")
        ok = all(v is not None and len(v) == N_PLIS for v in s.values())
        if not ok:
            print(f"  {'':10s} -> REFUS : il faut {N_PLIS} plis dans chaque source, "
                  f"sinon l'indice de pli est perdu et l'appariement impossible.")
            continue
        rho, _ = spearmanr(s["gnn_regle"], s["gnn_defaut"])
        etat = "coherent" if rho > 0.5 else "FAIBLE : verifier l'alignement des plis"
        print(f"  {'':10s} Spearman(GNN regle, GNN config. ML-Link) sur les plis = "
              f"{virg(rho, 2)}  ({etat})")
        r_gp = spearmanr(s["glia"], s["psi"])[0]
        r_rg = spearmanr(s["gnn_regle"], s["glia"])[0]
        r_rp = spearmanr(s["gnn_regle"], s["psi"])[0]
        r_dg = spearmanr(s["gnn_defaut"], s["glia"])[0]
        print(f"  {'':10s} references : (GLIA, psi) = {virg(r_gp, 2)} [meme pipeline, memes plis] ; "
              f"(GNN regle, GLIA) = {virg(r_rg, 2)} ; (GNN regle, psi) = {virg(r_rp, 2)} ; "
              f"(GNN ML-Link, GLIA) = {virg(r_dg, 2)}")
        cfg = configs[jeu]
        if cfg:
            print(f"  {'':10s} configuration choisie sur validation pour le GNN regle : "
                  f"{dict(Counter(cfg))}   (A = config. ML-Link, B = lr 5e-3, C = d double)")
        utilisables[jeu] = s
    for p in problemes:
        print("  ATTENTION :", p)
    if not utilisables:
        print("\n  Aucun jeu exploitable. Corriger les points ci-dessus.")
        return

    comparaisons = [("A", "glia", "gnn_regle", "GLIA  contre GNN regle"),
                    ("B", "psi",  "gnn_regle", "psi   contre GNN regle"),
                    ("C", "gnn_regle", "gnn_defaut", "GNN regle contre GNN config. ML-Link")]
    resultats = []
    for code, x, y, lib in comparaisons:
        for jeu, s in utilisables.items():
            r = test_apparie(s[x], s[y])
            r.update(code=code, jeu=jeu, libelle=lib)
            resultats.append(r)
    for r, pa in zip(resultats, holm([r["p"] for r in resultats])):
        r["p_holm"] = pa

    print("\n--- 2. RESULTATS -------------------------------------------------------")
    for code, _, _, lib in comparaisons:
        print(f"\n  {code}. {lib}")
        print(f"     {'jeu':10s} {'moy A':>7s} {'moy B':>7s} {'diff':>7s} {'plis':>6s} "
              f"{'p brut':>8s} {'p Holm':>8s}")
        for r in (x for x in resultats if x["code"] == code):
            sig = "  *" if r["p_holm"] < 0.05 else ""
            print(f"     {r['jeu']:10s} {virg(r['moy_A']):>7s} {virg(r['moy_B']):>7s} "
                  f"{virg(r['diff'], 2, True):>7s} {r['plis_A_gagne']:>2d}/{r['n']:<3d} "
                  f"{r['p']:8.4f} {r['p_holm']:8.4f}{sig}")
    print(f"\n  * : significatif a 5 % apres correction de Holm ({len(resultats)} tests effectues).")
    if len(resultats) < 9:
        print("    Moins de neuf tests : au moins un jeu a ete refuse, la correction de Holm ne porte que sur ceux-ci.")

    print("\n--- 2b. ROBUSTESSE A L'APPARIEMENT (aucune hypothese sur l'alignement des plis) --")
    for code, x, y, lib in comparaisons[:2]:
        print(f"\n  {code}. {lib}")
        for jeu, s in utilisables.items():
            a_, b_ = np.array(s[x]), np.array(s[y])
            sep = float(a_.min() - b_.max())
            pmw = float(mannwhitneyu(a_, b_, alternative="two-sided").pvalue)
            verdict = ("AUCUN recouvrement : pour tout appariement, 10/10 plis gagnes (Wilcoxon p = 0,002)"
                       if sep > 0 else "recouvrement : le resultat depend de l'appariement")
            print(f"     {jeu:10s} min({x}) - max({y}) = {virg(sep, 2, True):>7s}   "
                  f"Mann-Whitney p = {pmw:.6f}   {verdict}")

    print("\n--- 3. A REPORTER DANS L'ARTICLE (tableau d'ablation) ---------------------")
    for r in (x for x in resultats if x["code"] == "A"):
        print(f"  GLIA - GNN regle, {r['jeu']:10s}: {virg(r['diff'], 2, True)} points, "
              f"{r['plis_A_gagne']}/{r['n']} plis, p = {virg(r['p'], 4)}, p Holm = {virg(r['p_holm'], 4)}")

    os.makedirs(os.path.dirname(os.path.join(a.racine, a.sortie)), exist_ok=True)
    json.dump(resultats, open(os.path.join(a.racine, a.sortie), "w"), indent=2, ensure_ascii=False)
    print(f"\n  -> {a.sortie}")


if __name__ == "__main__":
    main()
