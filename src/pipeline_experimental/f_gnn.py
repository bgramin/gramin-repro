from typing import Dict, List, Tuple, Optional
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    _TORCH_DISPONIBLE = True
except ImportError:
    _TORCH_DISPONIBLE = False


def _verifier_torch_disponible():
    if not _TORCH_DISPONIBLE:
        raise ImportError(
            "PyTorch n'est pas installe. Ce module (f_gnn.py) ne peut "
            "pas fonctionner sans PyTorch -- installez-le avec "
            "'pip install torch' sur une machine avec acces reseau, "
            "puis reessayez. Voir le docstring du module pour le "
            "contexte complet (ce code n'a jamais ete execute par "
            "l'assistant, faute de PyTorch disponible dans son propre "
            "environnement)."
        )


def construire_voisinages_multiplex(
    K, noeuds_par_couche: Optional[Dict[str, List[str]]] = None
) -> Tuple[Dict[Tuple[str, str], List[Tuple[str, str]]], Dict[Tuple[str, str], List[Tuple[str, str]]]]:
    couches = K.attributs_binaires()
    entites = list(K.O)

    if noeuds_par_couche is None:
        noeuds_par_couche = {l: entites for l in couches}

    gamma: Dict[Tuple[str, str], List[Tuple[str, str]]] = {}
    psi: Dict[Tuple[str, str], List[Tuple[str, str]]] = {}

    for l in couches:
        for i in noeuds_par_couche.get(l, []):
            voisins_within = sorted(K.a_voisin(l, i))
            gamma[(i, l)] = [(j, l) for j in voisins_within]

            psi[(i, l)] = [
                (i, m) for m in couches
                if m != l and i in noeuds_par_couche.get(m, [])
            ]

    return gamma, psi


class MLGATLayer(nn.Module if _TORCH_DISPONIBLE else object):

    def __init__(self, dim_entree: int, dim_sortie: int, dropout_attn: float = 0.3):
        if not _TORCH_DISPONIBLE:
            _verifier_torch_disponible()
        super().__init__()
        self.W = nn.Parameter(torch.empty(dim_entree, dim_sortie))
        self.a = nn.Parameter(torch.empty(2 * dim_sortie, 1))
        self.dropout_attn = nn.Dropout(dropout_attn)
        self.leaky_relu = nn.LeakyReLU(0.2)

        nn.init.xavier_normal_(self.W)
        nn.init.xavier_normal_(self.a)

    def forward(
        self,
        h: Dict[Tuple[str, str], "torch.Tensor"],
        voisinages: Dict[Tuple[str, str], List[Tuple[str, str]]],
        noeuds: List[Tuple[str, str]],
    ) -> Dict[Tuple[str, str], "torch.Tensor"]:
        h_transforme = {n: self.W.T @ h[n] for n in h}

        sortie = {}
        for n in noeuds:
            voisins = voisinages.get(n, [])
            if not voisins:
                sortie[n] = torch.zeros(self.W.shape[1])
                continue

            h_i = h_transforme[n]
            scores = []
            for voisin in voisins:
                h_j = h_transforme[voisin]
                concat = torch.cat([h_i, h_j], dim=0)
                e = self.leaky_relu(self.a.T @ concat)
                scores.append(e.squeeze())

            scores_tensor = torch.stack(scores)
            alpha = F.softmax(scores_tensor, dim=0)
            alpha = self.dropout_attn(alpha)

            agregation = sum(
                alpha[idx] * h_transforme[voisin]
                for idx, voisin in enumerate(voisins)
            )
            sortie[n] = F.elu(agregation)

        return sortie


class MultiHeadMLGATLayer(nn.Module if _TORCH_DISPONIBLE else object):

    def __init__(self, dim_entree: int, dim_sortie: int, n_tetes: int = 1,
                 dropout_attn: float = 0.3):
        if not _TORCH_DISPONIBLE:
            _verifier_torch_disponible()
        super().__init__()
        self.tetes = nn.ModuleList([
            MLGATLayer(dim_entree, dim_sortie, dropout_attn)
            for _ in range(n_tetes)
        ])
        self.n_tetes = n_tetes

    def forward(self, h, voisinages, noeuds):
        sorties_tetes = [tete(h, voisinages, noeuds) for tete in self.tetes]
        sortie = {}
        for n in noeuds:
            sortie[n] = sum(s[n] for s in sorties_tetes) / self.n_tetes
        return sortie


class MLGAT(nn.Module if _TORCH_DISPONIBLE else object):

    def __init__(self, dim_entree: int, dim_cachee: int, n_tetes: int = 4,
                 dropout_attn: float = 0.3):
        if not _TORCH_DISPONIBLE:
            _verifier_torch_disponible()
        super().__init__()
        self.couche1 = MultiHeadMLGATLayer(dim_entree, dim_cachee, n_tetes, dropout_attn)
        self.couche2 = MultiHeadMLGATLayer(dim_cachee, dim_cachee, n_tetes, dropout_attn)

    def forward(self, h0, voisinages, noeuds):
        h1 = self.couche1(h0, voisinages, noeuds)
        z = self.couche2(h1, voisinages, noeuds)
        return z


def combiner_voisinages(gamma, psi, noeuds):
    return {n: gamma.get(n, []) + psi.get(n, []) for n in noeuds}


def f_gnn(
    matrice_X,
    K,
    dim_cachee: int = 64,
    n_tetes: int = 4,
    dropout_attn: float = 0.3,
):
    _verifier_torch_disponible()

    gamma, psi = construire_voisinages_multiplex(K)
    couches = K.attributs_binaires()
    noeuds = [(e, l) for l in couches for e in K.O]
    voisinages = combiner_voisinages(gamma, psi, noeuds)

    m = matrice_X.m
    h0 = {}
    for idx_entite, entite in enumerate(matrice_X.noeuds):
        vecteur = torch.tensor(matrice_X.phi1[idx_entite], dtype=torch.float32)
        for l in couches:
            h0[(entite, l)] = vecteur

    modele = MLGAT(dim_entree=m, dim_cachee=dim_cachee, n_tetes=n_tetes,
                    dropout_attn=dropout_attn)
    z = modele(h0, voisinages, noeuds)
    return z


