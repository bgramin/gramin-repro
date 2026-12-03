#!/bin/bash
#SBATCH --job-name=glia_FROID
#SBATCH --account=<ACCOUNT>
#SBATCH --array=0-2
#SBATCH --time=03:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --output=logs/FROID_%A_%a.out
#SBATCH --error=logs/FROID_%A_%a.err

JEUX=(cs_aarhus ckm lazega)
JEU=${JEUX[$SLURM_ARRAY_TASK_ID]}

echo "Debut : $(date)"
cd ${GLIA_DIR:-$PWD}
mkdir -p logs resultats_FROID
module load python/3.11 cuda/12.2
source venv_glia/bin/activate

python3 GLIA_FROID.py --jeu $JEU --data_dir data/raw \
    --output_dir resultats_FROID --plis 10

echo "Fin : $(date)"
