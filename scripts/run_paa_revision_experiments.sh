#!/usr/bin/env bash
# ==============================================================================
# FedRAS PAA Revision Experiments Runner (100% verified run_case.py CLI flags)
#
# Blocks:
#   block0 : Unified rerun of main CIFAR-100-C (run1-3) & cost timing (run1, 3 repeats)
#            for Tent / ReCAP / ASR / FedRAS without `--revision-track reasonable`
#            to eliminate the Table 3 vs. Fig. 7 protocol mismatch.
#   block1 : [E5 / M4] Low-budget fixed-ratio DSR controls (rho in {0.005, 0.01}, run1-3)
#   block2 : [E3 / M2] Simple full-parameter EMA pullback (Base + rho=1.0, lambda in {0.01, 0.05}, run1-3)
#   block3 : [E7 / M6] Matched parameter scope (excluding_layer4) for baselines
#            on CIFAR-100-C (run1-3) and Tiny-ImageNet-C ResNet-34
#   block4 : [E10 / M4] Hyperparameter sensitivity for gamma_A in {0.25, 1.0} & lambda_max in {0.5, 0.9}
#   block5 : [E8 / M6] Loss normalization cross-check (CIFAR L_RGA^norm & Tiny-R34 L_RGA^mean)
#   block6 : [E13 / M7] Batch-size sensitivity (BS in {16, 32, 64}) on CIFAR-100-C run1
#
# Usage:
#   bash run_paa_revision_experiments.sh              # runs all blocks
#   bash run_paa_revision_experiments.sh block0 block1 # runs selected blocks only
# ==============================================================================

set -euo pipefail

# ---- Paths (edit to match your Colab / server environment) ----
REPO_DIR="/content/FedRAS"
RUN_CASE="${REPO_DIR}/scripts/revision_20261018/run_case.py"
DATA_CIFAR_C="/content/data/CIFAR-100-C"
DATA_CIFAR_CLEAN="/content/data/cifar100"
DATA_TINY_C="/content/data/Tiny-ImageNet-C"
DATA_TINY_CLEAN="/content/data/tiny-imagenet-200"

ASSETS_DIR="/content/drive/MyDrive/FedRAS_assets"
OUT_ROOT="/content/drive/MyDrive/FedRAS_outputs/paa_revision_experiments"
DEVICE="cuda:0"
BATCH_SIZE=128
NUM_WORKERS=2

cd "${REPO_DIR}"

# Verified run1-3 CIFAR-100-C FedACG ResNet-18 checkpoints & statistics
declare -A CIFAR_MODELS=(
  ["run1"]="${ASSETS_DIR}/train/results/cifar100_100clients_alpha0.3_equal/fedacg_resnet18/cifar100_resnet18_run1/model_round499.pt"
  ["run2"]="${ASSETS_DIR}/train/results/cifar100_100clients_alpha0.3_equal/fedacg_resnet18/run2/model_round499.pt"
  ["run3"]="${ASSETS_DIR}/train/results/cifar100_100clients_alpha0.3_equal/fedacg_resnet18/run3/model_round499.pt"
)
declare -A CIFAR_STATS=(
  ["run1"]="${ASSETS_DIR}/tests/outputs/fedacg_run1_statistics.pt"
  ["run2"]="${ASSETS_DIR}/tests/outputs/fedacg_run2_statistics.pt"
  ["run3"]="${ASSETS_DIR}/tests/outputs/fedacg_run3_statistics.pt"
)

# Tiny-ImageNet-C ResNet-34 checkpoint & statistics
TINY_R34_MODEL="${ASSETS_DIR}/train/results/tiny_imagenet_100clients_alpha0.3_equal/fedacg_resnet34/model_round499.pt"
TINY_R34_STATS="${ASSETS_DIR}/tests/outputs/tiny_imagenet_fedacg_resnet34_statistics.pt"

mkdir -p "${OUT_ROOT}"

# Common base flags for FedRAS (without budget/risk flags so fixed/adaptive can override)
FEDRAS_BASE_ARGS=(
  --tta_method rga_dsr
  --revision-ranking drift_only
  --review_continual_only
  --device "${DEVICE}"
  --seed 0
  --num_workers "${NUM_WORKERS}"
  --max_batches -1
  --adapt_lr 0.001
  --rga_sample_reliability_mode entropy
  --rga_weight_mode sample_only
  --rga_hybrid_threshold 0
  --rga_anchor_rectify_beta 0.3
  --disable_rga_view_consistency
  --dsr_grad_clip_norm 15
  --disable_dsr_reliability_gate
  --dsr_hierarchical_budget
  --dsr_layer_quota_cap 0.35
  --dsr_selection_criterion drift_only
)

# Default adaptive FedRAS flags
FEDRAS_ADAPTIVE_ARGS=(
  "${FEDRAS_BASE_ARGS[@]}"
  --dsr_continuous_risk
  --dsr_risk_gamma_anchor 0.5
  --dsr_risk_rho_min 0
  --dsr_risk_rho_max 0.10
  --dsr_risk_tau_drift 0.35
  --recovery_interval 10
  --restore_strength 0.7
  --dsr_event_trigger
  --rga_ablation_variant anchor_only
)

# Helper to skip already-completed runs (idempotent resume)
run_if_missing() {
  local out_json="$1"
  shift
  if [[ -f "${out_json}" ]]; then
    echo "[SKIP] Already exists: ${out_json}"
    return 0
  fi
  local out_dir
  out_dir="$(dirname "${out_json}")"
  mkdir -p "${out_dir}"
  "$@" --output_path "${out_json}" 2>&1 | tee "${out_dir}/run.log"
}

# ==============================================================================
# Block 0: Unified rerun of main CIFAR-100-C (run1-3) + cost repeats (run1)
#          Eliminates `--revision-track reasonable` discrepancy between Table 3 & Fig. 7
# ==============================================================================
run_block0() {
  echo "==================== [Block 0] Unified Main + Cost Rerun ===================="
  for RUN in run1 run2 run3; do
    for METHOD in tent recap asr; do
      run_if_missing "${OUT_ROOT}/block0_main/${RUN}/${METHOD}/result.json" \
        python "${RUN_CASE}" \
          --dataset cifar100 \
          --federated_method fedacg \
          --anchor_key lookahead_anchor \
          --tta_method "${METHOD}" \
          --review_continual_only \
          --device "${DEVICE}" \
          --cifar_c_path "${DATA_CIFAR_C}" \
          --clean_data_root "${DATA_CIFAR_CLEAN}" \
          --batch_size "${BATCH_SIZE}" \
          --seed 0 \
          --num_workers "${NUM_WORKERS}" \
          --max_batches -1 \
          --model_path "${CIFAR_MODELS[$RUN]}" \
          --statistics_path "${CIFAR_STATS[$RUN]}"
    done

    run_if_missing "${OUT_ROOT}/block0_main/${RUN}/fedras/result.json" \
      python "${RUN_CASE}" \
        --dataset cifar100 \
        --federated_method fedacg \
        --anchor_key lookahead_anchor \
        --cifar_c_path "${DATA_CIFAR_C}" \
        --clean_data_root "${DATA_CIFAR_CLEAN}" \
        --batch_size "${BATCH_SIZE}" \
        --model_path "${CIFAR_MODELS[$RUN]}" \
        --statistics_path "${CIFAR_STATS[$RUN]}" \
        "${FEDRAS_ADAPTIVE_ARGS[@]}"
  done

  # Timed cost repeats on run1 (with warmup, identical protocol to block0_main)
  for REP in repeat1 repeat2 repeat3; do
    for METHOD in tent recap asr; do
      run_if_missing "${OUT_ROOT}/block0_cost/${METHOD}/${REP}/result.json" \
        python "${RUN_CASE}" \
          --dataset cifar100 \
          --federated_method fedacg \
          --anchor_key lookahead_anchor \
          --tta_method "${METHOD}" \
          --revision-warmup \
          --review_continual_only \
          --device "${DEVICE}" \
          --cifar_c_path "${DATA_CIFAR_C}" \
          --clean_data_root "${DATA_CIFAR_CLEAN}" \
          --batch_size "${BATCH_SIZE}" \
          --seed 0 \
          --num_workers "${NUM_WORKERS}" \
          --max_batches -1 \
          --model_path "${CIFAR_MODELS[run1]}" \
          --statistics_path "${CIFAR_STATS[run1]}"
    done

    run_if_missing "${OUT_ROOT}/block0_cost/fedras/${REP}/result.json" \
      python "${RUN_CASE}" \
        --dataset cifar100 \
        --federated_method fedacg \
        --anchor_key lookahead_anchor \
        --revision-warmup \
        --cifar_c_path "${DATA_CIFAR_C}" \
        --clean_data_root "${DATA_CIFAR_CLEAN}" \
        --batch_size "${BATCH_SIZE}" \
        --model_path "${CIFAR_MODELS[run1]}" \
        --statistics_path "${CIFAR_STATS[run1]}" \
        "${FEDRAS_ADAPTIVE_ARGS[@]}"
  done
}

# ==============================================================================
# Block 1 [E5 / M4]: Low-budget fixed-ratio DSR controls (rho in {0.005, 0.01})
# ==============================================================================
run_block1() {
  echo "==================== [Block 1] E5 Low-Budget Fixed-Ratio Controls ===================="
  for RUN in run1 run2 run3; do
    for RHO in 0.005 0.01; do
      run_if_missing "${OUT_ROOT}/block1_fixed_low/${RUN}/rho_${RHO}/result.json" \
        python "${RUN_CASE}" \
          --dataset cifar100 \
          --federated_method fedacg \
          --anchor_key lookahead_anchor \
          --cifar_c_path "${DATA_CIFAR_C}" \
          --clean_data_root "${DATA_CIFAR_CLEAN}" \
          --batch_size "${BATCH_SIZE}" \
          --model_path "${CIFAR_MODELS[$RUN]}" \
          --statistics_path "${CIFAR_STATS[$RUN]}" \
          "${FEDRAS_BASE_ARGS[@]}" \
          --rga_ablation_variant anchor_only \
          --disable_dsr_event_trigger \
          --disable_dsr_continuous_risk \
          --recovery_interval 10 \
          --restore_budget_mode fixed \
          --sparse_ratio "${RHO}" \
          --restore_strength 0.7
    done
  done
}

# ==============================================================================
# Block 2 [E3 / M2]: Simple full-parameter EMA pullback (Base + rho=1.0)
# ==============================================================================
run_block2() {
  echo "==================== [Block 2] E3 Full-Parameter EMA Pullback ===================="
  for RUN in run1 run2 run3; do
    for LAM in 0.01 0.05; do
      run_if_missing "${OUT_ROOT}/block2_full_ema/${RUN}/lambda_${LAM}/result.json" \
        python "${RUN_CASE}" \
          --dataset cifar100 \
          --federated_method fedacg \
          --anchor_key lookahead_anchor \
          --cifar_c_path "${DATA_CIFAR_C}" \
          --clean_data_root "${DATA_CIFAR_CLEAN}" \
          --batch_size "${BATCH_SIZE}" \
          --model_path "${CIFAR_MODELS[$RUN]}" \
          --statistics_path "${CIFAR_STATS[$RUN]}" \
          --tta_method rga_dsr \
          --revision-ranking drift_only \
          --review_continual_only \
          --device "${DEVICE}" \
          --seed 0 \
          --num_workers "${NUM_WORKERS}" \
          --max_batches -1 \
          --adapt_lr 0.001 \
          --rga_sample_reliability_mode entropy \
          --rga_weight_mode sample_only \
          --rga_hybrid_threshold 0 \
          --rga_anchor_rectify_beta 0.3 \
          --disable_rga_view_consistency \
          --dsr_grad_clip_norm 15 \
          --disable_dsr_reliability_gate \
          --dsr_hierarchical_budget \
          --dsr_layer_quota_cap 1.0 \
          --dsr_selection_criterion drift_only \
          --rga_ablation_variant uniform_recap \
          --disable_dsr_event_trigger \
          --disable_dsr_continuous_risk \
          --recovery_interval 10 \
          --restore_budget_mode fixed \
          --sparse_ratio 1.0 \
          --restore_strength "${LAM}"
    done
  done
}

# ==============================================================================
# Block 3 [E7 / M6]: Matched parameter scope (excluding_layer4)
# ==============================================================================
run_block3() {
  echo "==================== [Block 3] E7 Matched Parameter Scope ===================="
  for RUN in run1 run2 run3; do
    for METHOD in tent eata sar asr recap; do
      run_if_missing "${OUT_ROOT}/block3_matched_scope/cifar100/${RUN}/${METHOD}/result.json" \
        python "${RUN_CASE}" \
          --dataset cifar100 \
          --federated_method fedacg \
          --anchor_key lookahead_anchor \
          --tta_method "${METHOD}" \
          --adapt_bn_scope excluding_layer4 \
          --review_continual_only \
          --device "${DEVICE}" \
          --cifar_c_path "${DATA_CIFAR_C}" \
          --clean_data_root "${DATA_CIFAR_CLEAN}" \
          --batch_size "${BATCH_SIZE}" \
          --seed 0 \
          --num_workers "${NUM_WORKERS}" \
          --max_batches -1 \
          --model_path "${CIFAR_MODELS[$RUN]}" \
          --statistics_path "${CIFAR_STATS[$RUN]}"
    done
  done

  if [[ -f "${TINY_R34_MODEL}" ]]; then
    for METHOD in tent eata sar asr recap; do
      run_if_missing "${OUT_ROOT}/block3_matched_scope/tiny_r34/${METHOD}/result.json" \
        python "${RUN_CASE}" \
          --dataset tiny-imagenet \
          --federated_method fedacg \
          --anchor_key lookahead_anchor \
          --tta_method "${METHOD}" \
          --adapt_bn_scope excluding_layer4 \
          --review_continual_only \
          --device "${DEVICE}" \
          --cifar_c_path "${DATA_TINY_C}" \
          --clean_data_root "${DATA_TINY_CLEAN}" \
          --batch_size "${BATCH_SIZE}" \
          --seed 0 \
          --num_workers "${NUM_WORKERS}" \
          --max_batches -1 \
          --model_path "${TINY_R34_MODEL}" \
          --statistics_path "${TINY_R34_STATS}"
    done
  else
    echo "[Block 3] Skipping Tiny-ImageNet-C ResNet-34: checkpoint not found at ${TINY_R34_MODEL}"
  fi
}

# ==============================================================================
# Block 4 [E10 / M4]: Missing hyperparameter sensitivity (gamma_A & lambda_max)
# ==============================================================================
run_block4() {
  echo "==================== [Block 4] E10 gamma_A & lambda_max Sensitivity ===================="
  for GAMMA in 0.25 1.0; do
    run_if_missing "${OUT_ROOT}/block4_sensitivity/gammaA_${GAMMA}/result.json" \
      python "${RUN_CASE}" \
        --dataset cifar100 \
        --federated_method fedacg \
        --anchor_key lookahead_anchor \
        --cifar_c_path "${DATA_CIFAR_C}" \
        --clean_data_root "${DATA_CIFAR_CLEAN}" \
        --batch_size "${BATCH_SIZE}" \
        --model_path "${CIFAR_MODELS[run1]}" \
        --statistics_path "${CIFAR_STATS[run1]}" \
        "${FEDRAS_BASE_ARGS[@]}" \
        --dsr_continuous_risk \
        --dsr_risk_gamma_anchor "${GAMMA}" \
        --dsr_risk_rho_min 0 \
        --dsr_risk_rho_max 0.10 \
        --dsr_risk_tau_drift 0.35 \
        --recovery_interval 10 \
        --restore_strength 0.7 \
        --dsr_event_trigger \
        --rga_ablation_variant anchor_only
  done

  for LMAX in 0.5 0.9; do
    run_if_missing "${OUT_ROOT}/block4_sensitivity/lambdaMax_${LMAX}/result.json" \
      python "${RUN_CASE}" \
        --dataset cifar100 \
        --federated_method fedacg \
        --anchor_key lookahead_anchor \
        --cifar_c_path "${DATA_CIFAR_C}" \
        --clean_data_root "${DATA_CIFAR_CLEAN}" \
        --batch_size "${BATCH_SIZE}" \
        --model_path "${CIFAR_MODELS[run1]}" \
        --statistics_path "${CIFAR_STATS[run1]}" \
        "${FEDRAS_BASE_ARGS[@]}" \
        --dsr_continuous_risk \
        --dsr_risk_gamma_anchor 0.5 \
        --dsr_risk_rho_min 0 \
        --dsr_risk_rho_max 0.10 \
        --dsr_risk_tau_drift 0.35 \
        --recovery_interval 10 \
        --restore_strength "${LMAX}" \
        --dsr_event_trigger \
        --rga_ablation_variant anchor_only
  done
}

# ==============================================================================
# Block 5 [E8 / M6]: Loss normalization cross-check (L_RGA^norm vs L_RGA^mean)
# ==============================================================================
run_block5() {
  echo "==================== [Block 5] E8 Loss Normalization Cross-Check ===================="
  for RUN in run1 run2 run3; do
    run_if_missing "${OUT_ROOT}/block5_loss_norm/cifar100_norm/${RUN}/result.json" \
      python "${RUN_CASE}" \
        --dataset cifar100 \
        --federated_method fedacg \
        --anchor_key lookahead_anchor \
        --cifar_c_path "${DATA_CIFAR_C}" \
        --clean_data_root "${DATA_CIFAR_CLEAN}" \
        --batch_size "${BATCH_SIZE}" \
        --model_path "${CIFAR_MODELS[$RUN]}" \
        --statistics_path "${CIFAR_STATS[$RUN]}" \
        --rga_normalize_by_weight \
        "${FEDRAS_ADAPTIVE_ARGS[@]}"
  done

  if [[ -f "${TINY_R34_MODEL}" ]]; then
    run_if_missing "${OUT_ROOT}/block5_loss_norm/tiny_r34_mean/result.json" \
      python "${RUN_CASE}" \
        --dataset tiny-imagenet \
        --federated_method fedacg \
        --anchor_key lookahead_anchor \
        --cifar_c_path "${DATA_TINY_C}" \
        --clean_data_root "${DATA_TINY_CLEAN}" \
        --batch_size "${BATCH_SIZE}" \
        --model_path "${TINY_R34_MODEL}" \
        --statistics_path "${TINY_R34_STATS}" \
        --rga_batch_mean \
        "${FEDRAS_ADAPTIVE_ARGS[@]}"
  else
    echo "[Block 5] Skipping Tiny-ImageNet-C ResNet-34 mean control: checkpoint not found."
  fi
}

# ==============================================================================
# Block 6 [E13 / M7]: Batch-size sensitivity (BS in {16, 32, 64}) on run1
# ==============================================================================
run_block6() {
  echo "==================== [Block 6] E13 Batch-Size Sensitivity ===================="
  for BS in 16 32 64; do
    for METHOD in recap asr; do
      run_if_missing "${OUT_ROOT}/block6_batch_size/bs_${BS}/${METHOD}/result.json" \
        python "${RUN_CASE}" \
          --dataset cifar100 \
          --federated_method fedacg \
          --anchor_key lookahead_anchor \
          --tta_method "${METHOD}" \
          --review_continual_only \
          --device "${DEVICE}" \
          --cifar_c_path "${DATA_CIFAR_C}" \
          --clean_data_root "${DATA_CIFAR_CLEAN}" \
          --batch_size "${BS}" \
          --seed 0 \
          --num_workers "${NUM_WORKERS}" \
          --max_batches -1 \
          --model_path "${CIFAR_MODELS[run1]}" \
          --statistics_path "${CIFAR_STATS[run1]}"
    done

    run_if_missing "${OUT_ROOT}/block6_batch_size/bs_${BS}/fedras/result.json" \
      python "${RUN_CASE}" \
        --dataset cifar100 \
        --federated_method fedacg \
        --anchor_key lookahead_anchor \
        --cifar_c_path "${DATA_CIFAR_C}" \
        --clean_data_root "${DATA_CIFAR_CLEAN}" \
        --batch_size "${BS}" \
        --model_path "${CIFAR_MODELS[run1]}" \
        --statistics_path "${CIFAR_STATS[run1]}" \
        "${FEDRAS_ADAPTIVE_ARGS[@]}"
  done
}

# ---- Dispatcher ----
TARGETS=("$@")
if [[ ${#TARGETS[@]} -eq 0 ]]; then
  TARGETS=(block0 block1 block2 block3 block4 block5 block6)
fi

for TARGET in "${TARGETS[@]}"; do
  case "${TARGET}" in
    block0) run_block0 ;;
    block1) run_block1 ;;
    block2) run_block2 ;;
    block3) run_block3 ;;
    block4) run_block4 ;;
    block5) run_block5 ;;
    block6) run_block6 ;;
    *)
      echo "Unknown block: ${TARGET} (expected block0..block6)" >&2
      exit 1
      ;;
  esac
done

echo "Done: ${TARGETS[*]}"
