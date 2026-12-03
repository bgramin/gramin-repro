import sys, os, time, argparse, csv, statistics as st
_ici = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_ici, "src")); sys.path.insert(0, _ici)
import ETAPE1_CONCEPTS as E

ap = argparse.ArgumentParser()
ap.add_argument("--data_dir", default="data/raw")
ap.add_argument("--output_dir", default="resultats")
a = ap.parse_args()
os.makedirs(a.output_dir, exist_ok=True)
lignes = [("jeu", "pli", "m", "m1", "m2", "temps_s")]
for jeu in ("cs_aarhus", "ckm", "lazega"):
    n, L, edges, _, _, _, _, ori = E.charger_mllink(jeu, a.data_dir)
    meta = os.path.join(a.data_dir, jeu, "meta_info.txt")
    par = E.GFCA_PARAMS.get(jeu, dict(sigma_min=1, s_max=3))
    plis = E.splitter_mllink(n, edges, ori, n_splits=10, graine=E.GRAINE)
    ms = []
    for f, p in enumerate(plis):
        K = E.contexte_depuis_aretes(p["edges_tr"], meta, verbeux=False)
        t0 = time.time()
        rap = E._f_gfca(K, Z=2, s_max=par["s_max"], sigma_min=par["sigma_min"], verbeux=False)
        m = len(rap.concepts); m2 = sum(1 for c in rap.concepts if c.arite == 2)
        lignes.append((jeu, f, m, m - m2, m2, round(time.time() - t0, 1))); ms.append(m)
        print(f"{jeu:10s} pli {f}  m={m} m1={m-m2} m2={m2}", flush=True)
    print(f"  -> {jeu}: min={min(ms)} max={max(ms)} moyenne={st.mean(ms):.1f}", flush=True)
with open(os.path.join(a.output_dir, "TAILLES_TREILLIS_PAR_PLI.csv"), "w", newline="") as fh:
    csv.writer(fh).writerows(lignes)
