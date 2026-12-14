#!/bin/bash

#SBATCH -J DriverCurvOff
#SBATCH -p h100-single
#SBATCH -o slurm_logs/run_curvoff_%a_%j.txt
#SBATCH -e slurm_logs/run_curvoff_%a_%j.err
#SBATCH --mail-type=ALL
#SBATCH --mail-user=sidrajes@iu.edu
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-gpu=8
#SBATCH --time=48:00:00
#SBATCH --mem=50GB
#SBATCH -A r00750
#SBATCH --array=1-30

# Curvature-off control for the 12-11 main run: random elimination r0.2, 2 variants x 3 networks x 5 folds = 30 tasks.
# Same code, hyperparameters and seed (42) as 12-11, so each fold pairs with model_results_2026-12-11/*_random_r0.2.
#   edge0   : edge curvature zeroed, node curvature features kept   (= the pre-fix bug, inside the fixed code)
#   curvoff : edge curvature zeroed AND the 15 node curvature features dropped (no curvature anywhere)
#   sbatch --export=ALL,RUN_TAG=curvoff-2026-12-15 run_curvoff_array.sh
# Decision rule (set 2026-12-14, before results): curvature is credited with the weaker proximity shortcut only if
# rho(DJ score, training-driver fraction | held-out non-drivers) rises by >= +0.05 vs 12-11 on >= 2 networks, in >= 4/5
# folds each (same-seed noise SD <= 0.033; fix effect -0.08 to -0.10). Within +-0.03 everywhere: credit the other fixes.
RUN_TAG=${RUN_TAG:?set RUN_TAG at submission, e.g. sbatch --export=ALL,RUN_TAG=curvoff-2026-12-15 run_curvoff_array.sh}

NETS=(GGNet PathNet PPNet)
VARIANTS=(edge0 curvoff)
declare -A EXTRA=(
    [edge0]="--zero_edge_curvature"
    [curvoff]="--zero_edge_curvature --drop_curvature_features"
)

i=$((SLURM_ARRAY_TASK_ID - 1))
FOLD=$((i % 5 + 1))
CFG=$((i / 5))
NET=${NETS[$((CFG / 2))]}
VARIANT=${VARIANTS[$((CFG % 2))]}
PREFIX=${NET}_random_r0.2_${VARIANT}

base=/N/project/Krolab/Siddharth/DriverGenePred
cd $base

module load conda
conda activate conda_envs/envs/gnn_env
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo "Task ${SLURM_ARRAY_TASK_ID}: ${PREFIX} fold ${FOLD} (${EXTRA[$VARIANT]}) on $(hostname)"

python -m model.train_model \
    --dataset_file curvature_output/${NET}_contrastive_v2_random_r0.2_stratified5CV.pkl \
    --split_file baseline_comparison/HGDC/data/${NET}/dataset_${NET}_ten_5CV.pkl \
    --split_repeat 0 \
    --inner_val_size 0.15 \
    --num_epochs 1000 \
    --hidden_channels 128 \
    --projection_dim 96 \
    --num_layers 2 \
    --num_heads 4 \
    --concat_heads \
    --num_folds 5 \
    --train_metrics_dir model_results_${RUN_TAG} \
    --model_out_dir trained_models_${RUN_TAG} \
    --specific_folds ${FOLD} \
    --model_out_prefix ${PREFIX}_fold${FOLD} \
    --temperature 0.3 \
    --dropout 0.3 \
    --attention_mode hybrid \
    --pathway_aggregator hierarchical \
    --aggregation add \
    --negative_slope 0.25 \
    --attention_chunk_size 1000 \
    --gradient_accumulation_steps 8 \
    --mixed_precision \
    --early_stopping_patience 15 \
    --validation_frequency 20 \
    --scheduler_patience 5 \
    --scheduler_factor 0.5 \
    --ranking_loss_type bpr \
    --ranking_loss_scale 5 \
    --ranking_margin 0.5 \
    --ranking_loss_samples 512 \
    --contrastive_weight 0.2 \
    --learning_rate 5e-4 \
    --weight_decay 5e-4 \
    --seed 42 \
    ${EXTRA[$VARIANT]}

# After all tasks finish (same RUN_TAG):
#   for net in GGNet PathNet PPNet; do for v in edge0 curvoff; do
#     python -m model.aggregate_fold_results --prefix ${net}_random_r0.2_${v} --results_dir model_results_${RUN_TAG}
#   done; done
# Neighbour ablation on these checkpoints must pass the same curvature flags, e.g.
#   python Downstream/neighbour_ablation.py --configs GGNet_random_r0.2_curvoff --zero_edge_curvature \
#       --drop_curvature_features --models_dir trained_models_${RUN_TAG} --results_dir model_results_${RUN_TAG} \
#       --out Downstream/neighbour_ablation_curvoff
