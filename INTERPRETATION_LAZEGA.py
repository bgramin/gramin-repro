import sys, os, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
import ETAPE1_CONCEPTS as E

NOMS = {"layer1": "conseil", "layer2": "amitie", "layer3": "collaboration"}


def libelle(cle):
    for k, v in NOMS.items():
        cle = cle.replace(k, v)
    return cle


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", default="data/raw")
    p.add_argument("--pli", type=int, default=0)
    p.add_argument("--k", type=int, default=3)
    p.add_argument("--top", type=int, default=5)
    a = p.parse_args()

    jeu = "lazega"
    cfg = dict(E.CONFIGS[jeu])
    n, L, edges, _, _, _, _, ori = E.charger_mllink(jeu, a.data_dir)
    meta = os.path.join(a.data_dir, jeu, "meta_info.txt")
    plis = E.splitter_mllink(n, edges, ori, n_splits=cfg["splits"], graine=E.GRAINE)
    pli = plis[a.pli]
    tr_u, tr_v, tr_l, tr_y = pli["train"]
    te_u, te_v, te_l, te_y = pli["test"]
    PSI, types, intens = E.psi_et_types(jeu, pli["edges_tr"], meta, n)

    modeles = {}
    for l in range(L):
        m = tr_l == l
        P, y = PSI[tr_u[m], tr_v[m], :], tr_y[m]
        sc = [abs(roc_auc_score(y, P[:, i]) - 0.5) if P[:, i].std() > 0 else 0
              for i in range(P.shape[1])]
        cols = list(np.argsort(sc)[::-1][:a.k])
        clf = LogisticRegression(max_iter=2000, C=1.0).fit(P[:, cols], y)
        modeles[l] = (cols, clf)
        print(f"\nCouche {l + 1} : poids de la regression logistique, pli {a.pli + 1}")
        for c, w in zip(cols, clf.coef_[0]):
            print(f"  {w:+.2f}  {libelle(intens[c])}")

    for l in range(L):
        cols, clf = modeles[l]
        mt = te_l == l
        Pt = PSI[te_u[mt], te_v[mt], :][:, cols]
        yt, ut, vt = te_y[mt], te_u[mt], te_v[mt]
        contrib = Pt * clf.coef_[0]
        meilleur = contrib.argmax(1)
        proba = clf.predict_proba(Pt)[:, 1]
        print(f"\nCouche {l + 1} : predictions de test les plus confiantes (positifs)")
        k = 0
        for i in np.argsort(-proba):
            if yt[i] == 1:
                print(f"  {ut[i]} - {vt[i]}  p={proba[i]:.3f}  "
                      f"{libelle(intens[cols[meilleur[i]]])}")
                k += 1
            if k >= a.top:
                break


if __name__ == "__main__":
    main()
