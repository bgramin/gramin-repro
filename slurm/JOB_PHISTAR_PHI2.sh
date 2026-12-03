#!/bin/bash
#SBATCH --job-name=glia_PHI2
#SBATCH --account=<ACCOUNT>
#SBATCH --array=0-2
#SBATCH --time=04:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --output=logs/PHI2_%A_%a.out
#SBATCH --error=logs/PHI2_%A_%a.err

JEUX=(cs_aarhus ckm lazega)
JEU=${JEUX[$SLURM_ARRAY_TASK_ID]}

echo "Debut : $(date)"
cd ${GLIA_DIR:-$PWD}
mkdir -p logs resultats_PHISTAR_PHI2 resultats_PHISTAR_PHI2_test
module load python/3.11 cuda/12.2
source venv_glia/bin/activate

python3 GLIA_PHISTAR_PHI2_v1.py --jeu lazega --data_dir data/raw --plis 1 \
    --output_dir resultats_PHISTAR_PHI2_test \
  || { echo "TEST RAPIDE ECHOUE : voir ci-dessus"; exit 1; }

python3 GLIA_PHISTAR_PHI2_v1.py --jeu $JEU --data_dir data/raw --plis 10 \
    --output_dir resultats_PHISTAR_PHI2

echo "Fin : $(date)"
