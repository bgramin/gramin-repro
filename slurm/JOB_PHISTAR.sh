#!/bin/bash
#SBATCH --job-name=glia_PHIST
#SBATCH --account=<ACCOUNT>
#SBATCH --array=0-2
#SBATCH --time=08:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --output=logs/PHIST_%A_%a.out
#SBATCH --error=logs/PHIST_%A_%a.err

JEUX=(cs_aarhus ckm lazega)
JEU=${JEUX[$SLURM_ARRAY_TASK_ID]}

echo "Debut : $(date)"
cd ${GLIA_DIR:-$PWD}
mkdir -p logs resultats_PHISTAR
module load python/3.11 cuda/12.2
source venv_glia/bin/activate

python3 GLIA_PHISTAR.py --jeu $JEU --data_dir data/raw \
    --output_dir resultats_PHISTAR --plis 10

echo "Fin : $(date)"
