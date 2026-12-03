#!/bin/bash
#SBATCH --job-name=glia_SIGMA
#SBATCH --account=<ACCOUNT>
#SBATCH --array=0-2
#SBATCH --time=03:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --output=logs/SIGMA_%A_%a.out
#SBATCH --error=logs/SIGMA_%A_%a.err

JEUX=(cs_aarhus ckm lazega)
JEU=${JEUX[$SLURM_ARRAY_TASK_ID]}
declare -A REF=( [cs_aarhus]=18 [ckm]=100 [lazega]=12 )
declare -A HAUT=( [cs_aarhus]=400 [ckm]=500 [lazega]=600 )

echo "Debut : $(date)"
cd ${GLIA_DIR:-$PWD}
mkdir -p logs resultats_SIGMA resultats_SIGMA_test
module load python/3.11 cuda/12.2
source venv_glia/bin/activate

python3 GLIA_SIGMA_v1.py --jeu $JEU --data_dir data/raw --plis 1 --epochs 3 \
    --sigmas ${REF[$JEU]} ${HAUT[$JEU]} --output_dir resultats_SIGMA_test \
  || { echo "TEST RAPIDE ECHOUE : voir ci-dessus"; exit 1; }

python3 GLIA_SIGMA_v1.py --jeu $JEU --data_dir data/raw --plis 10 \
    --output_dir resultats_SIGMA

echo "Fin : $(date)"
