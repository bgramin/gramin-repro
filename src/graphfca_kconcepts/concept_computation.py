from itertools import product as produit_cartesien
from typing import List, Tuple, Optional
from .contexte_graphe import ContexteGraphe
from .motifs import Motif, PGP, sont_isomorphes


class Concept:

    def __init__(self, extension: List[Tuple], pgp: PGP):
        self.extension = list(extension)
        self.pgp = pgp

    @property
    def arite(self) -> int:
        return self.pgp.arite

    @property
    def support(self) -> int:
        return len(self.extension)

    def __repr__(self):
        ext_apercu = self.extension[:4]
        suffixe = "..." if len(self.extension) > 4 else ""
        return (
            f"Concept(arite={self.arite}, support={self.support}, "
            f"intension={self.pgp.motif}, "
            f"extension={ext_apercu}{suffixe})"
        )


def ext(pgp: PGP, K: ContexteGraphe) -> List[Tuple]:
    projection = pgp.projection
    aretes = pgp.motif.aretes
    toutes_variables = pgp.motif.variables() | set(projection)
    variables_libres = toutes_variables - set(projection)

    extension: List[Tuple] = []

    for tuple_candidat in produit_cartesien(K.O, repeat=len(projection)):
        if len(projection) > 1 and len(set(tuple_candidat)) < len(projection):
            continue

        assignation = dict(zip(projection, tuple_candidat))

        if _etendre_assignation(
            assignation, variables_libres, aretes, K
        ):
            extension.append(tuple_candidat)

    return extension


def _etendre_assignation(
    assignation: dict,
    variables_libres: set,
    aretes: List[Tuple],
    K: ContexteGraphe,
) -> bool:
    for arete in aretes:
        if len(arete) == 3:
            attr, v1, v2 = arete
            if v1 in assignation and v2 in assignation:
                o1, o2 = assignation[v1], assignation[v2]
                if not K.satisfait_binaire(o1, o2, attr):
                    return False
        elif len(arete) == 2:
            attr, v = arete
            if v in assignation:
                o = assignation[v]
                if not K.satisfait_unaire(o, attr):
                    return False

    variables_non_assignees = [
        v for v in variables_libres if v not in assignation
    ]
    if not variables_non_assignees:
        return True

    variable_courante = variables_non_assignees[0]
    candidats = _candidats_pour_variable(
        variable_courante, assignation, aretes, K
    )

    for objet in candidats:
        assignation[variable_courante] = objet
        if _etendre_assignation(assignation, variables_libres, aretes, K):
            return True
        del assignation[variable_courante]

    return False


def _candidats_pour_variable(
    variable: str, assignation: dict, aretes: List[Tuple], K: ContexteGraphe
) -> List:
    candidats = None

    for arete in aretes:
        if len(arete) != 3:
            continue
        attr, v1, v2 = arete

        if v1 == variable and v2 in assignation:
            o2 = assignation[v2]
            valides = K.a_voisin_inverse(attr, o2)
            candidats = (
                set(valides) if candidats is None else candidats & set(valides)
            )

        elif v2 == variable and v1 in assignation:
            o1 = assignation[v1]
            valides = K.a_voisin(attr, o1)
            candidats = (
                set(valides) if candidats is None else candidats & set(valides)
            )

    return list(candidats) if candidats is not None else list(K.O)


def int_(extension: List[Tuple], projection: Tuple, K: ContexteGraphe,
         s_max: int) -> Motif:
    if not extension:
        return Motif([])

    attributs = K.attributs_binaires()
    arete_communes = []

    if len(projection) == 1:
        x0 = projection[0]
        objets = [t[0] for t in extension]
        compteur_var = [0]

        def var_fraiche():
            compteur_var[0] += 1
            return f"y{compteur_var[0]}"

        if objets:
            attrs_communs = set(K.incidences_unaires.get(objets[0], set()))
            for o in objets[1:]:
                attrs_communs &= set(K.incidences_unaires.get(o, set()))
            for attr in sorted(attrs_communs):
                arete_communes.append((attr, x0))

        for attr in attributs:
            if all(len(K.a_voisin(attr, o)) > 0 for o in objets):
                arete_communes.append((attr, x0, var_fraiche()))

    elif len(projection) == 2:
        x0, x1 = projection
        paires = extension
        compteur_var = [0]

        def var_fraiche2():
            compteur_var[0] += 1
            return f"y{compteur_var[0]}"

        for attr in attributs:
            if all(K.satisfait_binaire(u, v, attr) for (u, v) in paires):
                arete_communes.append((attr, x0, x1))

        if s_max >= 2:
            for attr1 in attributs:
                for attr2 in attributs:
                    if _chemin_commun_a_toutes_les_paires(
                        paires, attr1, attr2, K
                    ):
                        var_intermediaire = var_fraiche2()
                        arete_communes.append((attr1, x0, var_intermediaire))
                        arete_communes.append((attr2, var_intermediaire, x1))

    return Motif(arete_communes)


def _chemin_commun_a_toutes_les_paires(
    paires: List[Tuple], attr1: str, attr2: str, K: ContexteGraphe
) -> bool:
    for (u, v) in paires:
        voisins_u = K.a_voisin(attr1, u)
        trouve = any(K.satisfait_binaire(w, v, attr2) for w in voisins_u)
        if not trouve:
            return False
    return True


def concept_computation(
    k: int,
    x_barre: Tuple,
    P,
    K: ContexteGraphe,
    s_max: int,
    sigma_min: int = 1,
    verbeux: bool = False,
) -> Optional[Concept]:
    Q = PGP(x_barre, P)
    if verbeux:
        print(f"\n  ConceptComputation(k={k}, x_barre={x_barre}, "
              f"P={P})")
        print(f"    Etape 1 -- Q = {Q}")

    R = ext(Q, K)
    if verbeux:
        print(f"    Etape 2 -- ext(Q) = {R}  (|R|={len(R)})")

    if len(R) < sigma_min:
        if verbeux:
            print(f"    |R| < sigma_min={sigma_min}  --> REJET (trop rare)")
        return None

    Q_etoile_motif = int_(R, x_barre, K, s_max)
    Q_etoile = PGP(x_barre, Q_etoile_motif)
    if verbeux:
        print(f"    Etape 3 -- int(R) = {Q_etoile}")

    ferme = sont_isomorphes(P, Q_etoile_motif) and len(P.aretes) == len(
        Q_etoile_motif.aretes
    )

    if verbeux:
        verdict = "FERME -> ACCEPTE" if ferme else "NON FERME -> REJET"
        print(f"    Etape 4 -- Q == int(ext(Q)) ? {verdict}")

    if ferme:
        return Concept(R, Q_etoile)
    return None
