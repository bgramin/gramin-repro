from typing import List
from .contexte_graphe import ContexteGraphe
from .motifs import Motif, abstraire, core, motif_deja_present


def _produit_graphes_depuis_I(K: ContexteGraphe) -> List[tuple]:
    aretes_concretes = []
    for incidence in K.I:
        tup = incidence["tuple"]
        attr = incidence["attribute"]
        if len(tup) == 2:
            aretes_concretes.append((attr, tup[0], tup[1]))
        else:
            aretes_concretes.append((attr, tup[0]))
    return aretes_concretes


def _greffes_possibles_sur_motif(motif: Motif, K: ContexteGraphe) -> List[Motif]:
    candidats = []
    variables = sorted(motif.variables())
    attributs = K.attributs_binaires()

    for v in variables:
        for attr in attributs:
            nouvelle_var = _variable_fraiche(motif)
            nouveau = motif.copie()
            nouveau.aretes.append((attr, v, nouvelle_var))
            candidats.append(nouveau)

    paires_et_attrs = {}
    for arete in motif.aretes:
        if len(arete) == 3:
            paire = (arete[1], arete[2])
            paires_et_attrs.setdefault(paire, set()).add(arete[0])

    for paire, attrs_deja_presents in paires_et_attrs.items():
        v1, v2 = paire
        for attr in attributs:
            if attr in attrs_deja_presents:
                continue
            nouveau = motif.copie()
            nouveau.aretes.append((attr, v1, v2))
            candidats.append(nouveau)

    return candidats


def _variable_fraiche(motif: Motif) -> str:
    noms_base = ["x", "y", "z", "w"]
    existantes = motif.variables()
    index = 0
    while True:
        base = noms_base[index % len(noms_base)]
        suffixe = index // len(noms_base)
        candidat = f"{base}{suffixe}"
        if candidat not in existantes:
            return candidat
        index += 1


def generation_motifs(
    P,
    K: ContexteGraphe,
    s_max: int,
    est_premier_tour: bool = False,
    verbeux: bool = False,
) -> List[Motif]:
    if verbeux:
        print(f"\n--- GenerationMotifs(P={'I' if est_premier_tour else P}, "
              f"s_max={s_max}) ---")

    if est_premier_tour:
        aretes_brutes = _produit_graphes_depuis_I(K)
        motifs_bruts = []
        for arete in aretes_brutes:
            m, _ = abstraire([arete])
            motifs_bruts.append(m)
        if verbeux:
            print(f"  P x I (premier tour) : {len(aretes_brutes)} "
                  f"incidences concretes -> abstraction individuelle")
    else:
        motifs_bruts = _greffes_possibles_sur_motif(P, K)
        if verbeux:
            print(f"  P x I (motif courant {P}) : "
                  f"{len(motifs_bruts)} greffes candidates generees")

    motifs_apres_core = [core(m) for m in motifs_bruts]

    new_patterns: List[Motif] = []
    for m in motifs_apres_core:
        if m.taille() > s_max:
            continue
        if motif_deja_present(m, new_patterns):
            continue
        new_patterns.append(m)

    if verbeux:
        print(f"  Apres Core + deduplication : {len(new_patterns)} "
              f"motifs distincts retenus")
        for m in new_patterns:
            print(f"    -> {m}")

    return new_patterns
