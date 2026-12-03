from .contexte_graphe import ContexteGraphe, rsm_vers_contexte_graphe


def construire_rsm_exemple(verbeux: bool = True) -> ContexteGraphe:
    noeuds = ["a", "b", "c", "d"]

    couches = {
        "r1": [("a", "b"), ("b", "c"), ("c", "d")],
        "r2": [("a", "b"), ("b", "d")],
    }

    K = rsm_vers_contexte_graphe(noeuds, couches, oriente=False)

    if verbeux:
        print("=" * 70)
        print("CONSTRUCTION DU RSM EXEMPLE")
        print("=" * 70)
        print(f"Noeuds (V)            : {noeuds}")
        print(f"Couche l1 (r1, prof.) : {couches['r1']}")
        print(f"Couche l2 (r2, amis)  : {couches['r2']}")
        print()
        print(f"Contexte graphe produit : {K}")
        print(f"  O (objets)    = {K.O}")
        print(f"  A (attributs) = {K.A}")
        print(f"  |I| (incidences, apres symetrisation) = {len(K.I)}")
        print()
        print("Incidences completes (I) :")
        for inc in K.I:
            t = inc["tuple"]
            attr = inc["attribute"]
            if len(t) == 2:
                print(f"    (({t[0]},{t[1]}), {attr})")
            else:
                print(f"    (({t[0]},), {attr})")
        print("=" * 70)

    return K


CONCEPTS_ATTENDUS = {
    "C1": {
        "arite": 1,
        "extension": {("a",), ("b",), ("c",), ("d",)},
        "intension_description": "r1(x0,y0) -- noeuds ayant un voisin en l1",
    },
    "C2": {
        "arite": 2,
        "extension": {("a", "b"), ("b", "a"), ("b", "c"),
                      ("c", "b"), ("c", "d"), ("d", "c")},
        "intension_description": "r1(x0,x1) -- collegues directs",
    },
    "C3": {
        "arite": 1,
        "extension": {("a",), ("b",), ("d",)},
        "intension_description": "r2(x0,y0) -- noeuds ayant un ami en l2",
    },
    "C4": {
        "arite": 1,
        "extension": {("a",), ("b",), ("d",)},
        "intension_description": (
            "r1(x0,y0) ET r2(x0,y0) -- noeuds ayant un collegue "
            "ET un ami (sous-concept de C3, decouvert par "
            "execution automatisee)"
        ),
    },
    "C5": {
        "arite": 2,
        "extension": {("a", "b"), ("b", "a")},
        "intension_description": (
            "r1(x0,x1) ET r2(x0,x1) -- collegues ET amis "
            "(concept inter-couches central)"
        ),
    },
    "C6": {
        "arite": 2,
        "extension": {("a", "c"), ("c", "a"), ("b", "d"), ("d", "b")},
        "intension_description": (
            "r1(x0,y0), r1(y0,x1) -- collegue commun en l1"
        ),
    },
    "C7": {
        "arite": 2,
        "extension": {("a", "d"), ("d", "a")},
        "intension_description": (
            "r2(x0,y0), r2(y0,x1) -- ami commun en l2"
        ),
    },
    "C8": {
        "arite": 2,
        "extension": {("a", "d"), ("c", "a"), ("c", "b"), ("c", "d")},
        "intension_description": (
            "r1(x0,y0), r2(y0,x1) -- chemin croise : collegue "
            "qui est lui-meme ami (transitivite inter-couches, "
            "decouvert par execution automatisee)"
        ),
    },
    "C9": {
        "arite": 2,
        "extension": {("a", "b"), ("b", "a"), ("b", "d"), ("d", "b")},
        "intension_description": "r2(x0,x1) -- amis directs",
    },
}
