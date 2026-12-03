import sys, os, time, argparse
_ici = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_ici, "src"))
from pipeline_experimental.f_trans import f_trans_dossier
from pipeline_experimental.f_gfca import f_gfca

SIGMA_MIN = {"cs_aarhus": 18, "ckm": 100, "lazega": 12}
ATTENDU = {"cs_aarhus": (34, 31), "ckm": (21, 15), "lazega": (19, 15)}

ap = argparse.ArgumentParser()
ap.add_argument("--data_dir", default="data/raw")
a = ap.parse_args()
print(f"{'jeu':10s} {'sigma_min':>9s} {'s_max utilise':>14s} {'concepts':>9s} {'arite 2':>8s} {'attendu':>10s} {'temps':>7s}")
ok = True
for jeu in ("cs_aarhus", "ckm", "lazega"):
    chemin = os.path.join(a.data_dir, jeu)
    if not os.path.isdir(chemin):
        print(f"{jeu:10s} dossier introuvable : {chemin} (voir DATA.md)"); ok = False; continue
    K = f_trans_dossier(chemin)
    t0 = time.time()
    rap = f_gfca(K, Z=2, s_max=3, sigma_min=SIGMA_MIN[jeu], verbeux=False)
    m, m2 = len(rap.concepts), sum(1 for c in rap.concepts if c.arite == 2)
    bon = (m, m2) == ATTENDU[jeu]; ok &= bon
    print(f"{jeu:10s} {SIGMA_MIN[jeu]:9d} {rap.s_max_utilise:14d} {m:9d} {m2:8d} {str(ATTENDU[jeu]):>10s} {time.time()-t0:6.1f}s  {'OK' if bon else 'ECART'}")
print("\nRESULTAT :", "tous les comptes correspondent a l'article" if ok else "au moins un ecart : voir ci-dessus")
sys.exit(0 if ok else 1)
