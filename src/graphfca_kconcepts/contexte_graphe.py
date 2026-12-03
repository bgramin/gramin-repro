from collections import defaultdict
from typing import Dict, List, Set, Tuple


class ContexteGraphe:

    def __init__(self, objets: List, attributs: List, incidences: List[dict]):
        self.O = list(objets)
        self.A = list(attributs)
        self.I = list(incidences)

        self.voisins: Dict[str, Dict] = defaultdict(lambda: defaultdict(set))
        self.voisins_inverse: Dict[str, Dict] = defaultdict(lambda: defaultdict(set))
        self.incidences_binaires: Dict[Tuple, Set[str]] = defaultdict(set)
        self.incidences_unaires: Dict = defaultdict(set)

        self._construire_index()

    def _construire_index(self):
        self.incidences_unaires = defaultdict(set)

        for incidence in self.I:
            tup = incidence["tuple"]
            attr = incidence["attribute"]

            if len(tup) == 2:
                o1, o2 = tup
                self.voisins[attr][o1].add(o2)
                self.voisins_inverse[attr][o2].add(o1)
                self.incidences_binaires[(o1, o2)].add(attr)
            elif len(tup) == 1:
                (o,) = tup
                self.incidences_unaires[o].add(attr)
            else:
                raise ValueError(
                    f"Incidence d'arite {len(tup)} non supportee "
                    f"(seules les arites 1 et 2 sont implementees "
                    f"dans cette version pedagogique) : {incidence}"
                )


    def a_voisin(self, attr: str, objet) -> Set:
        return self.voisins.get(attr, {}).get(objet, set())

    def a_voisin_inverse(self, attr: str, objet) -> Set:
        return self.voisins_inverse.get(attr, {}).get(objet, set())

    def satisfait_binaire(self, o1, o2, attr: str) -> bool:
        return attr in self.incidences_binaires.get((o1, o2), set())

    def satisfait_unaire(self, o, attr: str) -> bool:
        return attr in self.incidences_unaires.get(o, set())

    def attributs_binaires(self) -> List[str]:
        return sorted(self.voisins.keys())

    def statistiques(self) -> dict:
        return {
            "n_objets": len(self.O),
            "n_attributs": len(self.A),
            "n_incidences": len(self.I),
            "attributs": list(self.A),
        }

    def __repr__(self):
        s = self.statistiques()
        return (
            f"ContexteGraphe(|O|={s['n_objets']}, "
            f"|A|={s['n_attributs']}, |I|={s['n_incidences']})"
        )


def rsm_vers_contexte_graphe(
    noeuds: List,
    couches: Dict[str, List[Tuple]],
    oriente: bool = False,
) -> ContexteGraphe:
    O = list(noeuds)
    A = list(couches.keys())
    I = []

    for attr, aretes in couches.items():
        for (u, v) in aretes:
            I.append({"tuple": [u, v], "attribute": attr})
            if not oriente and u != v:
                I.append({"tuple": [v, u], "attribute": attr})

    return ContexteGraphe(O, A, I)
