from typing import Dict, List, Tuple, Optional
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from graphfca_kconcepts.contexte_graphe import ContexteGraphe, rsm_vers_contexte_graphe


class FormatFichierInvalide(Exception):
    pass


def lire_meta_info(chemin_meta: str) -> Dict[str, str]:
    with open(chemin_meta, "r", encoding="utf-8") as f:
        lignes = [l.strip() for l in f.readlines() if l.strip()]
    if len(lignes) < 2:
        raise FormatFichierInvalide(
            f"{chemin_meta} : attendu 2 lignes (en-tetes puis valeurs), "
            f"trouve {len(lignes)} ligne(s) non vide(s)"
        )
    cles = lignes[0].split()
    valeurs = lignes[1].split()
    if len(cles) != len(valeurs):
        raise FormatFichierInvalide(
            f"{chemin_meta} : {len(cles)} colonne(s) d'en-tete mais "
            f"{len(valeurs)} valeur(s) -- lignes : {lignes[0]!r} / {lignes[1]!r}"
        )
    return dict(zip(cles, valeurs))


def lire_edges_mllink(
    chemin_edges: str,
    oriente: bool,
) -> Tuple[List, Dict[str, List[Tuple]]]:
    if not os.path.exists(chemin_edges):
        raise FileNotFoundError(
            f"Fichier introuvable : {chemin_edges}. Ce module lit un "
            f"fichier deja present sur disque -- il ne le telecharge pas."
        )

    couches: Dict[str, List[Tuple[str, str]]] = {}
    tous_noeuds = set()

    with open(chemin_edges, "r", encoding="utf-8") as f:
        for num_ligne, ligne in enumerate(f, start=1):
            ligne = ligne.strip()
            if not ligne or ligne.startswith("#"):
                continue
            champs = ligne.split()
            if len(champs) != 3:
                raise FormatFichierInvalide(
                    f"Ligne {num_ligne} invalide dans {chemin_edges} "
                    f"(format ML-Link attendu : layer src dst, soit "
                    f"EXACTEMENT 3 champs) : trouve {len(champs)} champ(s) "
                    f"-- contenu exact : {ligne!r}"
                )
            try:
                layer_id = int(champs[0])
                u = str(int(champs[1]))
                v = str(int(champs[2]))
            except ValueError as e:
                raise FormatFichierInvalide(
                    f"Ligne {num_ligne} invalide dans {chemin_edges} : "
                    f"layer/src/dst doivent etre des entiers -- contenu "
                    f"exact : {ligne!r} (erreur : {e})"
                )

            nom_couche = f"layer{layer_id}"
            couches.setdefault(nom_couche, []).append((u, v))
            tous_noeuds.add(u)
            tous_noeuds.add(v)

    def cle_tri(n):
        return (0, int(n)) if n.isdigit() else (1, n)

    noeuds = sorted(tous_noeuds, key=cle_tri)
    return noeuds, couches


def lire_edges_gatne(
    chemin_train: str,
) -> Tuple[List, Dict[str, List[Tuple]]]:
    if not os.path.exists(chemin_train):
        raise FileNotFoundError(
            f"Fichier introuvable : {chemin_train}. Ce module lit un "
            f"fichier deja present sur disque -- il ne le telecharge pas."
        )

    couches: Dict[str, List[Tuple[str, str]]] = {}
    tous_noeuds = set()

    with open(chemin_train, "r", encoding="utf-8") as f:
        for num_ligne, ligne in enumerate(f, start=1):
            ligne = ligne.strip()
            if not ligne or ligne.startswith("#"):
                continue
            champs = ligne.split()
            if len(champs) != 3:
                raise FormatFichierInvalide(
                    f"Ligne {num_ligne} invalide dans {chemin_train} "
                    f"(format GATNE attendu : edge_type node1 node2, soit "
                    f"EXACTEMENT 3 champs) : trouve {len(champs)} champ(s) "
                    f"-- contenu exact : {ligne!r}"
                )
            type_arete, u, v = champs
            nom_couche = f"layer_{type_arete}"
            couches.setdefault(nom_couche, []).append((u, v))
            tous_noeuds.add(u)
            tous_noeuds.add(v)

    def cle_tri(n):
        return (0, int(n)) if n.isdigit() else (1, n)

    noeuds = sorted(tous_noeuds, key=cle_tri)
    return noeuds, couches


def detecter_format_dossier(chemin_dossier: str) -> str:
    fichiers = set(os.listdir(chemin_dossier)) if os.path.isdir(chemin_dossier) else set()

    if "meta_info.txt" in fichiers and "net.edges" in fichiers:
        return "mllink"

    if "train.txt" in fichiers:
        return "gatne"

    fichiers_edges = [f for f in fichiers if f.endswith(".edges")]
    if fichiers_edges:
        return "comune"

    raise FileNotFoundError(
        f"Aucun format reconnu dans {chemin_dossier} : attendu soit "
        f"(meta_info.txt + net.edges) pour ML-Link, soit train.txt pour "
        f"GATNE, soit un fichier *.edges pour CoMuNe Lab. Fichiers "
        f"presents : {sorted(fichiers)}"
    )


def f_trans_dossier(
    chemin_dossier: str,
    oriente: Optional[bool] = None,
    verbeux: bool = True,
) -> ContexteGraphe:
    fmt = detecter_format_dossier(chemin_dossier)

    if fmt == "mllink":
        chemin_meta = os.path.join(chemin_dossier, "meta_info.txt")
        chemin_edges = os.path.join(chemin_dossier, "net.edges")
        meta = lire_meta_info(chemin_meta)

        if oriente is None:
            oriente = meta.get("E", "UNDIRECTED").upper() == "DIRECTED"

        if verbeux:
            print(f"[f_trans] Format detecte : ML-Link (dossier {chemin_dossier})")
            print(f"[f_trans] meta_info.txt : {meta}")

        noeuds, couches = lire_edges_mllink(chemin_edges, oriente=oriente)

        n_attendu = meta.get("N")
        if n_attendu is not None and str(len(noeuds)) != str(n_attendu):
            print(f"[f_trans] ATTENTION -- meta_info.txt annonce N={n_attendu} "
                  f"entites, mais {len(noeuds)} noeud(s) distinct(s) trouve(s) "
                  f"dans net.edges. Ceci peut indiquer des noeuds ISOLES "
                  f"(sans aucune arete dans aucune couche), qui ne peuvent "
                  f"pas etre detectes depuis le seul fichier net.edges.")

        l_attendu = meta.get("L")
        if l_attendu is not None and str(len(couches)) != str(l_attendu):
            raise FormatFichierInvalide(
                f"meta_info.txt annonce L={l_attendu} couches, mais "
                f"{len(couches)} couche(s) distincte(s) trouvee(s) dans "
                f"net.edges -- incoherence reelle a investiguer, pas "
                f"seulement des noeuds isoles."
            )

    elif fmt == "gatne":
        chemin_train = os.path.join(chemin_dossier, "train.txt")
        if oriente is None:
            oriente = False
        if verbeux:
            print(f"[f_trans] Format detecte : GATNE (dossier {chemin_dossier})")
            print(f"[f_trans] ATTENTION -- l'orientation (oriente={oriente}) "
                  f"n'est pas confirmee par un fichier de metadonnees pour ce "
                  f"format (contrairement a ML-Link) -- a verifier manuellement "
                  f"pour chaque jeu de donnees (Amazon, Last.fm).")
        noeuds, couches = lire_edges_gatne(chemin_train)

    elif fmt == "comune":
        fichiers_edges = [f for f in os.listdir(chemin_dossier) if f.endswith(".edges")]
        chemin_edges = os.path.join(chemin_dossier, fichiers_edges[0])
        if oriente is None:
            oriente = False
        if verbeux:
            print(f"[f_trans] Format detecte : CoMuNe Lab (dossier {chemin_dossier})")
        return f_trans(chemin_edges, oriente=oriente, verbeux=verbeux)

    else:
        raise AssertionError(f"Format inattendu : {fmt}")

    if verbeux:
        n_incidences_brutes = sum(len(v) for v in couches.values())
        print(f"[f_trans] Noeuds : {len(noeuds)}")
        print(f"[f_trans] Couches : {len(couches)} -- {sorted(couches.keys())}")
        print(f"[f_trans] Aretes brutes (avant symetrisation) : {n_incidences_brutes}")
        print(f"[f_trans] Oriente : {oriente}")

    K = rsm_vers_contexte_graphe(noeuds, couches, oriente=oriente)

    if verbeux:
        print(f"[f_trans] Contexte produit : {K}")

    return K


def lire_layers_txt(chemin_layers: str) -> Dict[int, str]:
    noms = {}
    if not os.path.exists(chemin_layers):
        return noms
    with open(chemin_layers, "r", encoding="utf-8") as f:
        lignes = f.readlines()
    debut = 1 if lignes and not lignes[0].strip().split()[0].isdigit() else 0
    for ligne in lignes[debut:]:
        ligne = ligne.strip()
        if not ligne:
            continue
        parties = ligne.split(None, 1)
        if len(parties) != 2:
            continue
        try:
            layer_id = int(parties[0])
        except ValueError:
            continue
        noms[layer_id] = parties[1].strip()
    return noms


def lire_edges(
    chemin_edges: str,
    noms_couches: Optional[Dict[int, str]] = None,
) -> Tuple[List, Dict[str, List[Tuple]]]:
    if noms_couches is None:
        noms_couches = {}

    if not os.path.exists(chemin_edges):
        raise FileNotFoundError(
            f"Fichier introuvable : {chemin_edges}. Ce module lit un "
            f"fichier deja present sur disque -- il ne le telecharge pas."
        )

    couches: Dict[str, List[Tuple[str, str]]] = {}
    tous_noeuds = set()

    with open(chemin_edges, "r", encoding="utf-8") as f:
        for num_ligne, ligne in enumerate(f, start=1):
            ligne = ligne.strip()
            if not ligne or ligne.startswith("#") or ligne.startswith("%"):
                continue
            champs = ligne.split()
            if len(champs) < 3:
                raise FormatFichierInvalide(
                    f"Ligne {num_ligne} invalide dans {chemin_edges} : "
                    f"attendu au moins 3 champs (layerID nodeID nodeID), "
                    f"trouve {len(champs)} champ(s) -- contenu exact : "
                    f"{ligne!r}"
                )
            try:
                layer_id = int(champs[0])
                u = str(int(champs[1]))
                v = str(int(champs[2]))
            except ValueError as e:
                raise FormatFichierInvalide(
                    f"Ligne {num_ligne} invalide dans {chemin_edges} : "
                    f"layerID/nodeID doivent etre des entiers -- contenu "
                    f"exact : {ligne!r} (erreur : {e})"
                )

            nom_couche = noms_couches.get(layer_id, f"layer{layer_id}")
            couches.setdefault(nom_couche, []).append((u, v))
            tous_noeuds.add(u)
            tous_noeuds.add(v)

    def cle_tri(n):
        return (0, int(n)) if n.isdigit() else (1, n)

    noeuds = sorted(tous_noeuds, key=cle_tri)
    return noeuds, couches


def f_trans(
    chemin_edges: str,
    chemin_layers: Optional[str] = None,
    oriente: bool = False,
    verbeux: bool = True,
) -> ContexteGraphe:
    if chemin_layers is None:
        base, _ = os.path.splitext(chemin_edges)
        candidat = base.replace("_multiplex", "") + "_layers.txt"
        if os.path.exists(candidat):
            chemin_layers = candidat

    noms_couches = lire_layers_txt(chemin_layers) if chemin_layers else {}
    noeuds, couches = lire_edges(chemin_edges, noms_couches)

    if verbeux:
        n_incidences_brutes = sum(len(v) for v in couches.values())
        print(f"[f_trans] Fichier source : {chemin_edges}")
        print(f"[f_trans] Noeuds : {len(noeuds)}")
        print(f"[f_trans] Couches : {len(couches)} -- {sorted(couches.keys())}")
        print(f"[f_trans] Aretes brutes (avant symetrisation) : {n_incidences_brutes}")

    K = rsm_vers_contexte_graphe(noeuds, couches, oriente=oriente)

    if verbeux:
        print(f"[f_trans] Contexte produit : {K}")

    return K
