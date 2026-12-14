#!/bin/bash

#SBATCH -J DriverNbrAbl
#SBATCH -p h100-single
#SBATCH -o slurm_logs/run_nbr_%a_%j.txt
#SBATCH -e slurm_logs/run_nbr_%a_%j.err
#SBATCH --mail-type=ALL
#SBATCH --mail-user=sidrajes@iu.edu
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-gpu=8
#SBATCH --time=12:00:00
#SBATCH --mem=50GB
#SBATCH -A r00750
#SBATCH --array=1-90

# Neighbour ablation (RESULTS §3.10, Fig 7) on one training run: 18 configs x 5 folds = 90 tasks.
# random_r0.2 also gets leave-one-out (--loo, one driver edge at a time); the other configs get the driver cut + controls.
# Main run and seed-7 replication:
#   sbatch --export=ALL,RUN_TAG=2026-12-11,OUT=Downstream/neighbour_ablation_1211 run_neighbour_ablation_array.sh
#   sbatch --export=ALL,RUN_TAG=2026-12-15-seed7,OUT=Downstream/neighbour_ablation_seed7 run_neighbour_ablation_array.sh
# Optional: DEGMATCH=1 adds --degmatch (degree-matched controls); write those to their own OUT folder.
# Then, from the repo root:
#   python Downstream/neighbour_ablation_summary.py 12-11=Downstream/neighbour_ablation_1211 seed7=Downstream/neighbour_ablation_seed7
RUN_TAG=${RUN_TAG:?set RUN_TAG, e.g. --export=ALL,RUN_TAG=2026-12-11,OUT=Downstream/neighbour_ablation_1211}
OUT=${OUT:?set OUT, e.g. Downstream/neighbour_ablation_1211}

NETS=(GGNet PathNet PPNet)
STRATS=(random priority coarsening)
RATIOS=(0.1 0.2)

i=$((SLURM_ARRAY_TASK_ID - 1))
FOLD=$((i % 5 + 1))
CFG=$((i / 5))
NET=${NETS[$((CFG / 6))]}
STRAT=${STRATS[$((CFG % 6 / 2))]}
RATIO=${RATIOS[$((CFG % 2))]}
TAG=${NET}_${STRAT}_r${RATIO}
EXTRA=()
[ "$TAG" = "${NET}_random_r0.2" ] && EXTRA+=(--loo)
[ -n "$DEGMATCH" ] && EXTRA+=(--degmatch)

base=/N/project/Krolab/Siddharth/DriverGenePred
cd $base

module load conda
conda activate conda_envs/envs/gnn_env
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
set -e

echo "Task ${SLURM_ARRAY_TASK_ID}: ${TAG} fold ${FOLD} run ${RUN_TAG} (${EXTRA[*]}) on $(hostname)"

python Downstream/neighbour_ablation.py \
    --configs ${TAG} \
    --folds ${FOLD} \
    --models_dir trained_models_${RUN_TAG} \
    --results_dir model_results_${RUN_TAG} \
    --out ${OUT} \
    "${EXTRA[@]}"
