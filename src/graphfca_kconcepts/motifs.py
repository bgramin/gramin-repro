from typing import List, Tuple, Set, FrozenSet
from itertools import permutations


class Motif:

    def __init__(self, aretes=None):
        self.aretes: List[Tuple] = list(aretes) if aretes else []


    def variables(self) -> Set[str]:
        vs = set()
        for arete in self.aretes:
            if len(arete) == 3:
                vs.add(arete[1])
                vs.add(arete[2])
            elif len(arete) == 2:
                vs.add(arete[1])
        return vs

    def taille(self) -> int:
        return len(self.aretes)


    def forme_canonique(self) -> Tuple:
        return tuple(sorted(self.aretes))

    def __eq__(self, autre):
        if not isinstance(autre, Motif):
            return False
        return self.forme_canonique() == autre.forme_canonique()

    def __hash__(self):
        return hash(self.forme_canonique())

    def __repr__(self):
        parties = []
        for a in self.aretes:
            if len(a) == 3:
                parties.append(f"{a[0]}({a[1]},{a[2]})")
            else:
                parties.append(f"{a[0]}({a[1]})")
        return "{" + ", ".join(parties) + "}"

    def copie(self) -> "Motif":
        return Motif(list(self.aretes))


class PGP:

    def __init__(self, projection: Tuple, motif: Motif):
        self.projection = tuple(projection)
        self.motif = motif

    @property
    def arite(self) -> int:
        return len(self.projection)

    def __eq__(self, autre):
        if not isinstance(autre, PGP):
            return False
        return (
            self.projection == autre.projection
            and self.motif == autre.motif
        )

    def __hash__(self):
        return hash((self.projection, self.motif))

    def __repr__(self):
        return f"({self.projection}, {self.motif})"


def abstraire(aretes_concretes: List[Tuple], objet_vers_variable: dict = None) -> Tuple[Motif, dict]:
    if objet_vers_variable is None:
        objet_vers_variable = {}

    noms_base = ["x", "y", "z", "w"]
    compteur_suffixe = 0
    index_nom = len(objet_vers_variable)

    def variable_fraiche():
        nonlocal index_nom, compteur_suffixe
        if index_nom < len(noms_base):
            nom = f"{noms_base[index_nom]}0"
        else:
            base = noms_base[index_nom % len(noms_base)]
            nom = f"{base}{index_nom // len(noms_base)}"
        index_nom += 1
        return nom

    aretes_abstraites = []
    for arete in aretes_concretes:
        attr = arete[0]
        objets = arete[1:]
        variables = []
        for o in objets:
            if o not in objet_vers_variable:
                objet_vers_variable[o] = variable_fraiche()
            variables.append(objet_vers_variable[o])

        if len(variables) == 2:
            aretes_abstraites.append((attr, variables[0], variables[1]))
        else:
            aretes_abstraites.append((attr, variables[0]))

    return Motif(aretes_abstraites), objet_vers_variable


def core(motif: Motif) -> Motif:
    aretes_uniques = []
    vues = set()
    for arete in motif.aretes:
        if arete not in vues:
            vues.add(arete)
            aretes_uniques.append(arete)
    return Motif(aretes_uniques)


def sont_isomorphes(motif1: Motif, motif2: Motif) -> bool:
    vars1 = sorted(motif1.variables())
    vars2 = sorted(motif2.variables())

    if len(vars1) != len(vars2):
        return False
    if motif1.taille() != motif2.taille():
        return False

    aretes1_triees = sorted(motif1.aretes)

    for permutation in permutations(vars2):
        renommage = dict(zip(vars1, permutation))
        aretes_renommees = []
        for arete in motif1.aretes:
            if len(arete) == 3:
                aretes_renommees.append(
                    (arete[0], renommage[arete[1]], renommage[arete[2]])
                )
            else:
                aretes_renommees.append((arete[0], renommage[arete[1]]))
        if sorted(aretes_renommees) == sorted(motif2.aretes):
            return True

    return False


def motif_deja_present(motif: Motif, ensemble_motifs: List[Motif]) -> bool:
    return any(sont_isomorphes(motif, m) for m in ensemble_motifs)
