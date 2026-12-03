# Résultats attendus

Valeurs de l'article, pour vérifier une exécution. AUC en %, moyenne sur dix plis (± écart-type de population
quand il est donné). Ordre des colonnes : Cs-Aarhus / CKM / Lazega. Graine : `GRAINE = 72`.

Tolérance : deux exécutions peuvent différer de 0,1 à 0,5 point sur certains plis.

## Composantes de GRAMIN
| Configuration | Cs-Aarhus | CKM | Lazega |
|---|---|---|---|
| Composante conceptuelle seule (ψ) | 90,24 ± 4,30 | 94,75 ± 1,57 | 83,86 ± 1,46 |
| GNN seul, configuration de ML-Link | 86,73 ± 4,67 | 90,89 ± 1,44 | 58,66 ± 3,48 |
| GRAMIN (pertes séparées) | 89,80 ± 3,70 | 94,80 ± 1,04 | 84,07 ± 1,50 |
| GNN seul, réglé sur validation | 86,50 ± 5,01 | 92,21 ± 1,35 | 76,47 ± 1,19 |

Tests (Wilcoxon apparié) : GRAMIN − GNN seul : +3,07 / +3,92 / +25,41 (10/10 plis, p = 0,002) ; GRAMIN − ψ :
−0,44 / +0,05 / +0,21 (p = 0,375 / 0,492 / 0,131) ; GRAMIN − GNN réglé : +3,26 (9/10) /
+2,59 / +7,59, p de Holm = 0,018. Avec une seconde exécution du GNN réglé sur Cs-Aarhus (identité 87,17 au lieu de 86,50), l'écart de GRAMIN est +2,59 au lieu de +3,26 ; GRAMIN gagne 9 plis sur 10 dans les deux cas (p brut = 0,0039 ; p de Holm = 0,018 puis 0,0195). Avec la seconde exécution, les trois comparaisons « GRAMIN − GNN réglé » restent significatives après Holm (0,0195 / 0,0176 / 0,0176).

## Initialisations du GNN
| Initialisation | Cs-Aarhus | CKM | Lazega |
|---|---|---|---|
| I_n (identité) | 86,50 | 92,21 | 76,47 |
| φ¹ | 76,96 | 63,33 | 54,65 |
| φ³ | 83,92 | 76,62 | 56,54 |
| φ★, γ = 1/3 | 78,68 | 61,85 | 54,28 |
| φ² *(seconde exécution)* | 77,75 | 62,72 | 54,57 |

La seconde exécution recalcule l'identité : 87,17 / 92,19 / 76,42. L'écart de
Cs-Aarhus (+0,67) vient d'un seul pli (pli 5 : réglage A → B).

## Démarrage à froid
GNN seul : 85,70 / 88,25 / 62,83 ; ψ seul : 75,79 / 91,58 / 70,58 ; GRAMIN : 83,81 / 92,01 / 72,60 ; Adamic-Adar, union des couches : 82,56 / 85,62 / 77,75.

## Sensibilité à σ_min
| Jeu | σ_min → AUC de test |
|---|---|
| Cs-Aarhus | 1 → 90,39 ; **18 → 90,24** ; 100 → 90,06 ; 200 → 90,66 ; 400 → 85,20 ; 800 → 82,42 ; 1200 → 73,31 |
| CKM | 1 → 94,89 ; **100 → 94,75** ; 150 → 94,69 ; 300 → 94,85 ; 500 → 93,94 ; 900 → 80,93 |
| Lazega | 1 → 83,86 ; **12 → 83,86** ; 400 → 84,04 ; 600 → 82,37 ; 1000 → 68,82 ; 2500 → 67,41 ; 3500 → 58,92 |

(en gras : valeur de l'article.) Temps d'extraction : environ 2,4 s / 10,9 s / 1,4 s par pli, indépendants de σ_min.

## Heuristiques et parcimonie
Adamic-Adar : 91,26 / 85,84 / 82,32 ; toutes les heuristiques : 90,49 / 90,22 / 83,38.
Régression logistique sur k concepts, k = 1 et 3 : 77,59 / 85,55 (Cs-Aarhus) ; 80,91 / 89,08 (CKM) ;
80,02 / 82,16 (Lazega).


## Interprétation sur Lazega, premier pli
Couche de conseil : +4,90 (conseil), +2,75 (collaboration), +1,22 (conseil et collaboration). Collaboration entre 16 et 18 : p = 0,939, expliquée par le conseil.
