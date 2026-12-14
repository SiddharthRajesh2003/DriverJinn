#!/bin/bash

#SBATCH -J NbrDegMatch
#SBATCH -p h100-single
#SBATCH -o slurm_logs/run_nbr_degmatch_%a_%j.txt
#SBATCH -e slurm_logs/run_nbr_degmatch_%a_%j.err
#SBATCH --mail-type=ALL
#SBATCH --mail-user=sidrajes@iu.edu
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-gpu=8
#SBATCH --time=18:00:00
#SBATCH --mem=50GB
#SBATCH -A r00750
#SBATCH --array=1-90

# Neighbour ablation with degree-matched controls (degctrl_<k>) on the 10-16 main run: 18 configs x 5 folds = 90 tasks.
# all_drivers rows must equal those in Downstream/neighbour_ablation_1016/*_neighbour_ablation.csv (sanity check).
#   sbatch run_neighbour_degmatch_array.sh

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

base=/N/project/Krolab/Siddharth/DriverGenePred
cd $base

module load conda
conda activate conda_envs/envs/gnn_env
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
set -e

echo "Task ${SLURM_ARRAY_TASK_ID}: ${TAG} fold ${FOLD} on $(hostname)"

python Downstream/neighbour_ablation.py \
    --configs ${TAG} \
    --folds ${FOLD} \
    --models_dir trained_models_2026-10-16 \
    --out Downstream/neighbour_ablation_1016 \
    --degmatch
