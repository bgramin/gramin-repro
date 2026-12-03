import json, os
import numpy as np
from scipy.stats import wilcoxon

FICHIERS = {
    "psi":            "resultats_PAIRES/TOUS_concept_seul.json",
    "hybride_sep":    "resultats_HYBRIDE/TOUS_combine_In_sep.json",
    "gnn_In":         "resultats_HYBRIDE/TOUS_gnn_In.json",
}

COMPARAISONS = [
    ("hybride_sep", "psi",
     "L'ajout du GNN (pertes separees) change-t-il psi seul ?"),
    ("hybride_sep", "gnn_In",
     "L'ajout de psi au GNN ameliore-t-il le GNN seul ?"),
]


def charger(cle):
    p = FICHIERS[cle]
    if not os.path.exists(p):
        return None
    d = json.load(open(p))
    return {jeu: r.get("per_fold") or r.get("HybrideB", {}).get("per_fold")
            for jeu, r in d.items()}


donnees = {k: charger(k) for k in FICHIERS}
print("=" * 76)
print("  TESTS DE WILCOXON APPARIES — ablation interne de GLIA")
print("=" * 76)
for k, v in donnees.items():
    etat = "present" if v else "ABSENT"
    print(f"  {k:14s} {FICHIERS[k]:48s} {etat}")

resultats = {}
for a, b, question in COMPARAISONS:
    if not donnees[a] or not donnees[b]:
        continue
    print(f"\n{'-'*76}")
    print(f"  {question}")
    print(f"  {a}  contre  {b}")
    print(f"{'-'*76}")
    print(f"  {'jeu':11s} {'moy A':>7s} {'moy B':>7s} {'diff':>7s}"
          f" {'A>B':>5s}  {'p (Wilcoxon)':>13s}  conclusion")
    for jeu in ["cs_aarhus", "ckm", "lazega"]:
        fa, fb = donnees[a].get(jeu), donnees[b].get(jeu)
        if not fa or not fb:
            continue
        if len(fa) != len(fb):
            print(f"  {jeu:11s} nombre de plis different "
                  f"({len(fa)} contre {len(fb)}) — appariement impossible")
            continue
        fa, fb = np.array(fa), np.array(fb)
        d = fa - fb
        gagne = int((d > 0).sum())
        if np.allclose(d, 0):
            p = 1.0
        else:
            p = wilcoxon(fa, fb, alternative="two-sided").pvalue
        if p < 0.01:   concl = "difference significative (p<0,01)"
        elif p < 0.05: concl = "difference significative (p<0,05)"
        else:          concl = "non significative"
        print(f"  {jeu:11s} {fa.mean():7.2f} {fb.mean():7.2f}"
              f" {d.mean():+7.2f} {gagne:>2d}/{len(d):<2d}  {p:13.4f}  {concl}")
        resultats.setdefault(f"{a}_vs_{b}", {})[jeu] = {
            "moy_A": round(float(fa.mean()), 2),
            "moy_B": round(float(fb.mean()), 2),
            "diff": round(float(d.mean()), 2),
            "plis_A_gagne": gagne, "p_wilcoxon": round(float(p), 4)}

os.makedirs("resultats_HYBRIDE", exist_ok=True)
fn = "resultats_HYBRIDE/WILCOXON.json"
json.dump(resultats, open(fn, "w"), indent=2, ensure_ascii=False)
print(f"\n{'='*76}")
print("  Rappel : avec 10 plis, p minimal = 0,002. Un p > 0,05 signifie")
print("  « effet non detectable », pas « effet nul ».")
print(f"  -> {fn}")
print("=" * 76)
