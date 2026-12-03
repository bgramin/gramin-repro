#!/bin/bash
#SBATCH --job-name=glia_HYB
#SBATCH --account=<ACCOUNT>
#SBATCH --time=04:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --output=logs/HYB_%j.out
#SBATCH --error=logs/HYB_%j.err

echo "Debut : $(date)"

cd ${GLIA_DIR:-$PWD}
mkdir -p logs resultats_HYBRIDE

module load python/3.11 cuda/12.2
source venv_glia/bin/activate

echo ""
python3 GLIA_PAIRES.py --jeu cs_aarhus ckm lazega \
    --data_dir data/raw --mode gnn_In \
    --output_dir resultats_HYBRIDE

echo ""
python3 GLIA_PAIRES.py --jeu cs_aarhus ckm lazega \
    --data_dir data/raw --mode combine_In --pertes_separees \
    --output_dir resultats_HYBRIDE

echo ""
echo "Fin : $(date)"
ls -la resultats_HYBRIDE/
