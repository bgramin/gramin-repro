#!/bin/bash
#SBATCH --job-name=glia_PAIRES
#SBATCH --account=<ACCOUNT>
#SBATCH --time=06:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --output=logs/PAIRES_%j.out
#SBATCH --error=logs/PAIRES_%j.err

echo "Debut : $(date)"

cd ${GLIA_DIR:-$PWD}
mkdir -p logs resultats_PAIRES

module load python/3.11 cuda/12.2
source venv_glia/bin/activate

if [ ! -d src ]; then
    echo "ERREUR : dossier src/ absent (moteur Graph-FCA)."
    exit 1
fi

python3 GLIA_PAIRES.py \
    --jeu cs_aarhus ckm lazega \
    --data_dir data/raw \
    --mode concept_seul \
    --output_dir resultats_PAIRES

echo ""
echo "Fin : $(date)"
ls -la resultats_PAIRES/
