# GRAMIN : code de reproduction

Python 3.11, CPU uniquement. `pip install -r requirements.txt`. Lancer les commandes depuis la racine du dépôt.
Données : `data/raw/` (voir `DATA.md`). Moteur Graph-FCA d'origine : https://bitbucket.org/sebferre/graph-fca/src/master/. Valeurs de référence : `EXPECTED_RESULTS.md` (graine 72, dix plis).

## Démarrage rapide (exemples simples, jeu Lazega)

```
python3 check_lattice.py --data_dir data/raw
python3 INTERPRETATION_LAZEGA.py --data_dir data/raw
```

Le premier vérifie les tailles du treillis des trois jeux (34/31, 21/15, 19/15) ; le second reproduit l'interprétation sur Lazega (premier pli).

## Commandes

| Résultat de l'article | Commande (depuis la racine) | Sortie |
|---|---|---|
| ψ seul | `python3 GLIA_PAIRES.py --jeu cs_aarhus ckm lazega --data_dir data/raw --mode concept_seul --output_dir resultats_PAIRES` | `resultats_PAIRES/TOUS_concept_seul.json` |
| GNN seul (configuration de ML-Link) | `python3 GLIA_PAIRES.py --jeu cs_aarhus ckm lazega --data_dir data/raw --mode gnn_In --output_dir resultats_HYBRIDE` | `resultats_HYBRIDE/TOUS_gnn_In.json` |
| GRAMIN (pertes séparées) | `python3 GLIA_PAIRES.py --jeu cs_aarhus ckm lazega --data_dir data/raw --mode combine_In --pertes_separees --output_dir resultats_HYBRIDE` | `resultats_HYBRIDE/TOUS_combine_In_sep.json` |
| Tests de l'ablation | `python3 TEST_WILCOXON.py` | affichage |
| GNN réglé sur validation ; φ★ | `python3 GLIA_PHISTAR.py --jeu <jeu> --data_dir data/raw --output_dir resultats_PHISTAR --plis 10` (une exécution par jeu), puis `--analyser` | `resultats_PHISTAR/PHISTAR_<jeu>.json` |
| φ² (et reproduction de l'identité) | `python3 GLIA_PHISTAR_PHI2_v1.py --jeu <jeu> --data_dir data/raw` (par jeu), puis `--analyser` | `resultats_PHISTAR_PHI2/` |
| GRAMIN contre le GNN réglé | `python3 TEST_GNN_REGLE_v2.py` (après les trois lignes précédentes) | `resultats_HYBRIDE/WILCOXON_GNN_REGLE_v2.json` |
| Démarrage à froid | `python3 GLIA_FROID.py --jeu <jeu> --data_dir data/raw --output_dir resultats_FROID --plis 10`, puis `--analyser` | `resultats_FROID/` |
| Types de concepts, parcimonie | `python3 ETAPE1_CONCEPTS.py --jeu cs_aarhus ckm lazega --data_dir data/raw --plis 10 --output_dir resultats_PAIRES` | `resultats_PAIRES/` |
| Heuristiques classiques | `python3 ETAPE2_HEURISTIQUES.py --jeu cs_aarhus ckm lazega --data_dir data/raw --plis 10 --output_dir resultats_PAIRES` | `resultats_PAIRES/` |
| Sensibilité à σ_min | `python3 GLIA_SIGMA_v1.py --jeu <jeu> --data_dir data/raw`, puis `--analyser` | `resultats_SIGMA/` |
| Interprétation sur Lazega (poids, prédictions confiantes, premier pli) | `python3 INTERPRETATION_LAZEGA.py --data_dir data/raw` | affichage |
| Tailles du treillis par pli | `python3 taille_treillis_par_pli.py --data_dir data/raw` | `resultats/TAILLES_TREILLIS_PAR_PLI.csv` |

`<jeu>` : `cs_aarhus`, `ckm` ou `lazega`. Les fichiers `slurm/*.sh` sont des modèles de jobs (renseigner `--account`).
