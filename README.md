# GRAMIN : code de reproduction

Code de l'article « GRAMIN » (EGC 2027). Python 3.11, CPU uniquement.

```
pip install -r requirements.txt
python3 check_lattice.py --data_dir data/raw
python3 INTERPRETATION_LAZEGA.py --data_dir data/raw
```

- `data/raw/` : les trois jeux (Cs-Aarhus, CKM, Lazega), décrits dans `DATA.md`.
- `EXPECTED_RESULTS.md` : valeurs attendues (graine 72, dix plis).
- Moteur Graph-FCA d'origine : https://bitbucket.org/sebferre/graph-fca/src/master/

## Résultats principaux

Depuis la racine du dépôt, pour `cs_aarhus ckm lazega` :

```
python3 GLIA_PAIRES.py --jeu cs_aarhus ckm lazega --data_dir data/raw --mode concept_seul --output_dir resultats_PAIRES
python3 GLIA_PAIRES.py --jeu cs_aarhus ckm lazega --data_dir data/raw --mode gnn_In --output_dir resultats_HYBRIDE
python3 GLIA_PAIRES.py --jeu cs_aarhus ckm lazega --data_dir data/raw --mode combine_In --pertes_separees --output_dir resultats_HYBRIDE
```

Ils produisent respectivement ψ seul, le GNN seul et GRAMIN. Les autres expériences (démarrage à froid, σ_min, GNN réglé, tests de Wilcoxon) se lancent avec les scripts `GLIA_FROID.py`, `GLIA_SIGMA_v1.py`, `GLIA_PHISTAR.py` et `TEST_WILCOXON.py` ; `--help` donne les arguments (sauf `TEST_WILCOXON.py`, sans argument). Les modèles de jobs sont dans `slurm/`.
