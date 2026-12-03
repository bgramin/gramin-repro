import sys
import os
from typing import List, Dict
import json

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from graphfca_kconcepts.concept_computation import Concept
from graphfca_kconcepts.contexte_graphe import ContexteGraphe


class MatriceX:

    def __init__(self, noeuds: List[str], concepts: List[Concept]):
        self.noeuds = noeuds
        self.concepts = concepts
        self.phi1: List[List[float]] = []
        self.phi2: List[List[float]] = []
        self.phi3: List[List[float]] = []

    @property
    def n(self) -> int:
        return len(self.noeuds)

    @property
    def m(self) -> int:
        return len(self.concepts)

    def __repr__(self):
        return f"MatriceX(n={self.n} noeuds, m={self.m} concepts)"

    def vecteur(self, noeud: str, variante: str = "phi1") -> List[float]:
        if noeud not in self.noeuds:
            raise KeyError(f"Noeud {noeud!r} absent de la matrice (n={self.n} noeuds)")
        idx = self.noeuds.index(noeud)
        matrice = getattr(self, variante)
        return matrice[idx]

    def concept_pour_colonne(self, j: int) -> Concept:
        return self.concepts[j]

    def exporter_json(self, chemin: str):
        donnees = {
            "noeuds": self.noeuds,
            "n": self.n,
            "m": self.m,
            "concepts_intensions": [str(c.pgp.motif) for c in self.concepts],
            "concepts_arites": [c.arite for c in self.concepts],
            "concepts_supports": [c.support for c in self.concepts],
            "phi1": self.phi1,
            "phi2": self.phi2,
            "phi3": self.phi3,
        }
        with open(chemin, "w", encoding="utf-8") as f:
            json.dump(donnees, f, indent=2, ensure_ascii=False)


def _objets_du_tuple(tup) -> set:
    return set(tup)


def f_interface(
    concepts: List[Concept],
    K: ContexteGraphe,
    verbeux: bool = True,
) -> MatriceX:
    noeuds = sorted(K.O, key=lambda n: (0, int(n)) if str(n).isdigit() else (1, str(n)))
    m = len(concepts)
    n_attributs = len(K.attributs_binaires()) + len(
        {a for incs in [K.incidences_unaires.get(o, set()) for o in K.O] for a in incs}
    )
    if n_attributs == 0:
        n_attributs = 1

    matrice = MatriceX(noeuds, concepts)

    if verbeux:
        print(f"[f_interface] {len(noeuds)} noeuds, {m} concepts, "
              f"|A|={n_attributs} attributs distincts dans K")

    for noeud in noeuds:
        ligne_phi1 = []
        ligne_phi2 = []
        ligne_phi3 = []

        for concept in concepts:
            extension = concept.extension
            support = len(extension)

            tuples_contenant_v = [
                tup for tup in extension if noeud in _objets_du_tuple(tup)
            ]
            appartient = len(tuples_contenant_v) > 0

            phi1_val = 1.0 if appartient else 0.0

            n_contraintes = len(concept.pgp.motif.aretes)
            phi2_val = (n_contraintes / n_attributs) if appartient else 0.0

            phi3_val = (len(tuples_contenant_v) / support) if (appartient and support > 0) else 0.0

            ligne_phi1.append(phi1_val)
            ligne_phi2.append(phi2_val)
            ligne_phi3.append(phi3_val)

        matrice.phi1.append(ligne_phi1)
        matrice.phi2.append(ligne_phi2)
        matrice.phi3.append(ligne_phi3)

    if verbeux:
        n_lignes_nulles = sum(
            1 for ligne in matrice.phi1 if all(v == 0.0 for v in ligne)
        )
        print(f"[f_interface] Matrice X produite : {matrice}")
        if n_lignes_nulles > 0:
            print(f"[f_interface] ATTENTION -- {n_lignes_nulles} noeud(s) "
                  f"n'appartiennent a AUCUN concept (vecteur nul) : ceci "
                  f"peut survenir si sigma_min ou s_max ont ete restreints "
                  f"(voir f_gfca, ajustement preventif) et ont exclu des "
                  f"concepts qui auraient couvert ces noeuds.")

    return matrice
