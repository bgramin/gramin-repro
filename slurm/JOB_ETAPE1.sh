#!/bin/bash
#SBATCH --job-name=glia_ETAPE1
#SBATCH --account=<ACCOUNT>
#SBATCH --time=01:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --output=logs/ETAPE1_%j.out
#SBATCH --error=logs/ETAPE1_%j.err

echo "Debut : $(date)"

cd ${GLIA_DIR:-$PWD}
mkdir -p logs resultats_PAIRES

module load python/3.11 cuda/12.2
source venv_glia/bin/activate

python3 ETAPE1_CONCEPTS.py \
    --jeu cs_aarhus ckm lazega \
    --data_dir data/raw \
    --plis 10 \
    --output_dir resultats_PAIRES

echo ""
echo "Fin : $(date)"
