import sys, os, json, argparse
_ici = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_ici, "src"))
import numpy as np

JEUX = ["cs_aarhus", "ckm", "lazega"]
INITS_NOUVELLES = ["identite", "phi2"]
IDENTITE_REF = {"cs_aarhus": 86.50, "ckm": 92.21, "lazega": 76.47}


def charger_phistar():
    ref = os.path.join(_ici, "GLIA_PHISTAR.py")
    ph = {"__file__": ref, "__name__": "glia_phistar"}
    exec(compile(open(ref, encoding="utf-8").read(), ref, "exec"), ph)
    manquants = [k for k in ("INITS", "construire_source", "evaluer_jeu", "analyser", "entrainer",
                             "phis_du_pli", "grille") if k not in ph]
    if manquants:
        raise RuntimeError(f"noms introuvables dans GLIA_PHISTAR.py : {manquants}")
    original = ph["construire_source"]

    def construire_source(init, phis, n, torch, nn):
        p1, p2, p3 = phis
        if init == "phi2":
            return None, p2, p2.shape[1]
        return original(init, phis, n, torch, nn)

    ph["construire_source"] = construire_source
    ph["INITS"] = list(INITS_NOUVELLES)
    return ph


def reproduction(out_dir, racine_phistar="resultats_PHISTAR"):
    print("\n  CONTROLE DE REPRODUCTION de l'identite (doit retomber sur resultats_PHISTAR) :")
    for j in JEUX:
        p = os.path.join(out_dir, f"PHISTAR_{j}.json")
        if not os.path.exists(p):
            continue
        d = json.load(open(p)); m = float(np.mean(d["per_fold"]["identite"]))
        pr = os.path.join(racine_phistar, f"PHISTAR_{j}.json")
        ref = float(np.mean(json.load(open(pr))["per_fold"]["identite"])) if os.path.exists(pr) else IDENTITE_REF[j]
        ec = m - ref
        print(f"    {j:10s} {m:6.2f} contre {ref:6.2f}  (ecart {ec:+.2f})  -> "
              f"{'OK' if abs(ec) <= 0.05 else 'ECART A EXPLIQUER'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--jeu", nargs="+", default=JEUX)
    ap.add_argument("--data_dir", default="data/raw")
    ap.add_argument("--output_dir", default="resultats_PHISTAR_PHI2")
    ap.add_argument("--plis", type=int, default=10)
    ap.add_argument("--analyser", action="store_true")
    a = ap.parse_args()
    ph = charger_phistar()
    if a.analyser:
        ph["analyser"](a.output_dir)
        reproduction(a.output_dir)
    else:
        for j in a.jeu:
            ph["evaluer_jeu"](j, a.data_dir, a.output_dir, a.plis)
