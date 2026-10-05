#!/usr/bin/env bash

#SBATCH -t 1:0:0
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --gres=gpu:1

module load python/miniconda25.5.1
module load cuda/12.9
source "$(conda info --base)/etc/profile.d/conda.sh"
source ~/.bashrc
conda activate py39

SCRIPT_DIR="${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)}"
PROJECT_ROOT="$(cd -- "$SCRIPT_DIR/../.." && pwd)"
export PYTHONPATH="$PROJECT_ROOT${PYTHONPATH:+:$PYTHONPATH}"
cd -- "$SCRIPT_DIR"

srun python accuracy.py \
    --repeatID $1 \
    --useSAweight $2 \
    --useSOAP $3 \
    --id_train $4 \
    --modelNames $5
