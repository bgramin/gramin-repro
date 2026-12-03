import time
from itertools import product as produit_cartesien
from typing import List
from .contexte_graphe import ContexteGraphe
from .motifs import Motif, motif_deja_present
from .generation_motifs import generation_motifs
from .concept_computation import concept_computation, Concept


class TimeoutGraphFCA(Exception):
    pass


def empreinte_parametres(K, Z: int, s_max: int, sigma_min: int) -> str:
    return (
        f"[empreinte] K={K}  Z={Z}  s_max={s_max}  sigma_min={sigma_min}"
    )


def graphfca(
    K: ContexteGraphe,
    Z: int = 2,
    s_max: int = 3,
    sigma_min: int = 1,
    verbeux: bool = True,
    max_iterations: int = 200,
    duree_max_s: float = None,
) -> List[Concept]:
    pattern_basis: List[Motif] = []
    concepts: List[Concept] = []
    patterns: List = ["I"]

    iteration = 0
    _temps_debut = time.time()

    if verbeux:
        print("=" * 70)
        print("ALGORITHME 1 : GraphFCA -- demarrage")
        print("=" * 70)
        print(f"Contexte : {K}")
        print(f"Parametres : Z={Z}, s_max={s_max}, sigma_min={sigma_min}")

    while patterns and iteration < max_iterations:
        iteration += 1

        if duree_max_s is not None:
            _ecoule = time.time() - _temps_debut
            if _ecoule > duree_max_s:
                raise TimeoutGraphFCA(
                    f"graphfca() interrompu apres {_ecoule:.1f}s "
                    f"(limite duree_max_s={duree_max_s}s), a l'iteration "
                    f"{iteration}, avec {len(concepts)} concepts deja "
                    f"trouves et {len(patterns)} motifs encore en attente. "
                    f"Ce contexte necessite des parametres plus "
                    f"restrictifs (sigma_min plus eleve ou s_max plus bas) "
                    f"-- voir README, limitation 4."
                )

        P = patterns.pop(0)
        est_premier_tour = (P == "I")

        if verbeux:
            print(f"\n{'#' * 70}")
            print(f"ITERATION {iteration}  --  P = {'I (contexte entier)' if est_premier_tour else P}")
            print(f"{'#' * 70}")

        new_patterns = generation_motifs(
            P, K, s_max, est_premier_tour=est_premier_tour, verbeux=verbeux
        )

        for P_a in new_patterns:
            if duree_max_s is not None:
                _ecoule = time.time() - _temps_debut
                if _ecoule > duree_max_s:
                    raise TimeoutGraphFCA(
                        f"graphfca() interrompu apres {_ecoule:.1f}s "
                        f"(limite duree_max_s={duree_max_s}s), a l'iteration "
                        f"{iteration}, avec {len(concepts)} concepts deja "
                        f"trouves et {len(patterns)} motifs encore en attente. "
                        f"Ce contexte necessite des parametres plus "
                        f"restrictifs (sigma_min plus eleve ou s_max plus bas) "
                        f"-- voir README, limitation 4."
                    )

            from .motifs import core as calculer_core
            P_c = calculer_core(P_a)

            pattern_basis.append(P_a)

            variables = sorted(P_a.variables())

            for k in range(1, Z + 1):
                for x_barre in produit_cartesien(variables, repeat=k):
                    if k > 1 and len(set(x_barre)) < k:
                        continue

                    concept = concept_computation(
                        k, x_barre, P_a, K, s_max, sigma_min, verbeux=verbeux
                    )
                    if concept is not None:
                        if not _concept_deja_present(concept, concepts):
                            concepts.append(concept)
                            if verbeux:
                                print(f"    >>> CONCEPT RETENU : {concept}")

            patterns.append(P_a)

    if verbeux:
        print(f"\n{'=' * 70}")
        print(f"ALGORITHME 1 : GraphFCA -- termine en {iteration} iterations")
        print(f"Nombre total de concepts trouves : {len(concepts)}")
        print(f"{'=' * 70}")

    return concepts


def _concept_deja_present(concept: Concept, liste_concepts: List[Concept]) -> bool:
    ext_set = frozenset(concept.extension)
    for c in liste_concepts:
        if frozenset(c.extension) == ext_set and c.arite == concept.arite:
            return True
    return False
