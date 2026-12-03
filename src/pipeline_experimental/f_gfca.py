import sys
import os
import time
from typing import List, Optional

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from graphfca_kconcepts.graphfca import graphfca, TimeoutGraphFCA, empreinte_parametres
from graphfca_kconcepts.concept_computation import Concept
from graphfca_kconcepts.contexte_graphe import ContexteGraphe


SEUIL_NOEUDS_S_MAX_3 = 30


class RapportExecutionGFCA:

    def __init__(self):
        self.concepts: List[Concept] = []
        self.Z_demande: int = None
        self.Z_utilise: int = None
        self.s_max_demande: int = None
        self.s_max_utilise: int = None
        self.sigma_min_demande: int = None
        self.sigma_min_utilise: int = None
        self.duree_s: float = None
        self.ajustement_applique: bool = False
        self.avertissements: List[str] = []

    def __repr__(self):
        return (
            f"RapportExecutionGFCA(n_concepts={len(self.concepts)}, "
            f"s_max={self.s_max_demande}->{self.s_max_utilise}, "
            f"sigma_min={self.sigma_min_demande}->{self.sigma_min_utilise}, "
            f"duree={self.duree_s:.2f}s, "
            f"ajuste={self.ajustement_applique})"
        )

    def resume_texte(self) -> str:
        lignes = [
            f"Concepts produits : {len(self.concepts)}",
            f"Z      : demande={self.Z_demande}, utilise={self.Z_utilise}",
            f"s_max  : demande={self.s_max_demande}, utilise={self.s_max_utilise}",
            f"sigma_min : demande={self.sigma_min_demande}, utilise={self.sigma_min_utilise}",
            f"Duree  : {self.duree_s:.2f}s",
        ]
        if self.ajustement_applique:
            lignes.append("ATTENTION : parametres AJUSTES automatiquement (voir avertissements)")
        for a in self.avertissements:
            lignes.append(f"  [!] {a}")
        return "\n".join(lignes)


def f_gfca(
    K: ContexteGraphe,
    Z: int = 2,
    s_max: int = 3,
    sigma_min: int = 1,
    duree_max_s: float = 30.0,
    autoriser_ajustement: bool = True,
    verbeux: bool = True,
) -> RapportExecutionGFCA:
    rapport = RapportExecutionGFCA()
    rapport.Z_demande = Z
    rapport.s_max_demande = s_max
    rapport.sigma_min_demande = sigma_min

    s_max_effectif = s_max
    n_noeuds = len(K.O)

    if (
        autoriser_ajustement
        and s_max == 3
        and n_noeuds > SEUIL_NOEUDS_S_MAX_3
    ):
        s_max_effectif = 2
        msg = (
            f"s_max abaisse de 3 a 2 : {n_noeuds} noeuds "
            f"(> seuil de {SEUIL_NOEUDS_S_MAX_3})."
        )
        rapport.avertissements.append(msg)
        rapport.ajustement_applique = True
        if verbeux:
            print(f"[f_gfca] ATTENTION -- {msg}")

    rapport.Z_utilise = Z
    rapport.s_max_utilise = s_max_effectif
    rapport.sigma_min_utilise = sigma_min

    if verbeux:
        print(empreinte_parametres(K, Z, s_max_effectif, sigma_min))

    debut = time.time()
    try:
        concepts = graphfca(
            K, Z=Z, s_max=s_max_effectif, sigma_min=sigma_min,
            verbeux=False, duree_max_s=duree_max_s,
        )
        rapport.concepts = concepts
        rapport.duree_s = time.time() - debut
        if verbeux:
            print(f"[f_gfca] {len(concepts)} concepts produits en "
                  f"{rapport.duree_s:.2f}s")
    except TimeoutGraphFCA as e:
        rapport.duree_s = time.time() - debut
        msg = (
            f"TIMEOUT apres {rapport.duree_s:.1f}s avec s_max="
            f"{s_max_effectif}, sigma_min={sigma_min}. Aucun concept "
            f"retourne. Detail : {e}"
        )
        rapport.avertissements.append(msg)
        if verbeux:
            print(f"[f_gfca] ECHEC -- {msg}")
        rapport.concepts = []

    return rapport
