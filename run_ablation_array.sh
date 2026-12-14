#!/bin/bash

#SBATCH -J DriverAblation
#SBATCH -p h100-single
#SBATCH -o slurm_logs/run_ablation_%a_%j.txt
#SBATCH -e slurm_logs/run_ablation_%a_%j.err
#SBATCH --mail-type=ALL
#SBATCH --mail-user=sidrajes@iu.edu
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-gpu=8
#SBATCH --time=48:00:00
#SBATCH --mem=50GB
#SBATCH -A r00750
#SBATCH --array=1-90

# Ablations on the main config (random elimination, r0.2): 6 variants x 3 networks x 5 folds = 90 tasks, HGDC splits.
# The full model (hybrid attention, curvature features, contrastive augmentation) is not retrained: compare fold by
# fold with the *_random_r0.2 runs in model_results_2026-10-16 (the paper's main run; hyperparameters below are that
# run's, from commit f800a7c. It passed --aggregation max, but train_model then dropped the flag and trained with add).
#   sbatch --export=ALL,RUN_TAG=ablation-2026-11-18 run_ablation_array.sh
RUN_TAG=${RUN_TAG:?set RUN_TAG at submission, e.g. sbatch --export=ALL,RUN_TAG=ablation-2026-11-18 run_ablation_array.sh}

NETS=(GGNet PathNet PPNet)
VARIANTS=(no_aug no_curvfeat attn_standard attn_edge_feature attn_bias attn_gated)
declare -A EXTRA=(
    [no_aug]="--no_augmentation"                         # ranking loss only (weight unchanged); Schur views never used
    [no_curvfeat]="--drop_curvature_features"           # remove the 15 node-curvature feature columns
    [attn_standard]="--attention_mode standard"         # no curvature in attention scores (curvature-sign edge routing remains)
    [attn_edge_feature]="--attention_mode edge_feature"
    [attn_bias]="--attention_mode bias"
    [attn_gated]="--attention_mode gated"
)

i=$((SLURM_ARRAY_TASK_ID - 1))
FOLD=$((i % 5 + 1))
CFG=$((i / 5))
NET=${NETS[$((CFG / 6))]}
VARIANT=${VARIANTS[$((CFG % 6))]}
PREFIX=${NET}_ablation_${VARIANT}

base=/N/project/Krolab/Siddharth/DriverGenePred
cd $base

module load conda
conda activate conda_envs/envs/gnn_env
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo "Task ${SLURM_ARRAY_TASK_ID}: ${PREFIX} fold ${FOLD} (${EXTRA[$VARIANT]}) on $(hostname)"

# Variant flags go last: argparse keeps the last value, so they override the defaults above them.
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
    --ranking_loss_samples 512 \
    --contrastive_weight 0.2 \
    --learning_rate 5e-4 \
    --weight_decay 5e-4 \
    ${EXTRA[$VARIANT]}

# After every task has finished, aggregate each variant (same RUN_TAG):
#   for net in GGNet PathNet PPNet; do for v in no_aug no_curvfeat attn_standard attn_edge_feature attn_bias attn_gated; do
#     python -m model.aggregate_fold_results --prefix ${net}_ablation_${v} --results_dir model_results_${RUN_TAG}
#   done; done
