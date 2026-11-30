#!/usr/bin/env bash
# Launch from any directory; the active environment/image must provide DART dependencies.
set -euo pipefail
PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "${PROJECT_ROOT}"
ENGINE=${ENGINE:-vllm_osworld}
MODEL_PATH=${MODEL_PATH:-/path/to/UI-TARS-1.5-7B}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3}
N_NODES=${N_NODES:-1}
N_GPUS_PER_NODE=${N_GPUS_PER_NODE:-4}
export RUN_ID=${RUN_ID:-results/skc_stage1}
export ROLLOUTER_DATA_DIR=${ROLLOUTER_DATA_DIR:-dart_rollouter/${RUN_ID}}
export EXPERIMENT_NAME=${EXPERIMENT_NAME:-SKC_$(date +%Y%m%d_%H%M%S)}
export ROLLOUT_SERVER_URL=${ROLLOUT_SERVER_URL:-http://127.0.0.1:15959}
export DB_HOST=${DB_HOST:-127.0.0.1}
export DB_USER=${DB_USER:-root}
export DB_DATABASE=${DB_DATABASE:-dart}
export DB_PORT=${DB_PORT:-3306}
export DB_CHARSET=${DB_CHARSET:-utf8mb4}

# First stage: ordinary full-parameter training. Later stages: load the historical state.
if [[ -n "${GRADIENT_SURGERY_STATE_PATH:-}" ]]; then
    export GRADIENT_SURGERY=${GRADIENT_SURGERY:-true}
fi
if [[ "${GRADIENT_SURGERY:-false}" =~ ^([Tt]rue|1)$ ]]; then
    : "${GRADIENT_SURGERY_STATE_PATH:?Set the historical SKC state file}"
    if [[ "${DRY_RUN:-0}" != "1" && ! -f "${GRADIENT_SURGERY_STATE_PATH}" ]]; then
        echo "SKC state does not exist: ${GRADIENT_SURGERY_STATE_PATH}" >&2
        exit 1
    fi
    if [[ "${USE_LORA:-false}" =~ ^([Tt]rue|1)$ ]]; then
        echo "Use full-parameter training for SKC; run LoRA as a separate baseline." >&2
        exit 1
    fi
fi
if [[ "${USE_EWC:-false}" =~ ^([Tt]rue|1)$ ]]; then
    : "${EWC_STATE_PATH:?Set EWC_STATE_PATH for the EWC baseline}"
fi

adv_estimator=grpo
loss_mode=${LOSS_MODE:-gspo}

use_kl_in_reward=False
kl_coef=0.0
use_kl_loss=True
kl_loss_coef=0.1

use_lora_setting=${USE_LORA:-false}
lora_rank=32
lora_alpha=32
lora_target_modules=all-linear
prune_lora_artifacts=true
lora_resume_ckpt_to_keep=1

use_ewc=${USE_EWC:-false}
ewc_state_path=${EWC_STATE_PATH:-}
ewc_coef=100

clip_ratio_low=0.1
clip_ratio_high=0.28

max_prompt_length=32000
max_response_length=500

loss_agg_mode="seq-mean-token-mean"

train_bz_min=4
train_bz_max=8
train_prompt_bsz=4
rollout_n=8
train_prompt_mini_bsz=32

use_replay=${USE_REPLAY:-false}
replay_run_ids=${REPLAY_RUN_IDS:-'[]'}

sp_size=4
use_dynamic_bsz=False
actor_ppo_max_token_len=$(((max_prompt_length + max_response_length) * 2))
infer_ppo_max_token_len=$(((max_prompt_length + max_response_length) * 3))
offload=False
gen_tp=4
fsdp_size=${FSDP_SIZE:-32}

limit_messages=35
splitter=stepwise
splitter_parallel=True
window_size=5 
stride_size=5
max_steps=30

use_vllm_logp=True
use_sft_loss=False
use_token_ids_from_pt=True
use_pr=none
gradient_surgery=${GRADIENT_SURGERY:-false}
gradient_surgery_state_path=${GRADIENT_SURGERY_STATE_PATH:-}
gradient_surgery_all_project=${GRADIENT_SURGERY_ALL_PROJECT:-false}
gradient_surgery_all_zero=${GRADIENT_SURGERY_ALL_ZERO:-false}
profile_efficiency_metrics=${PROFILE_EFFICIENCY_METRICS:-false}
efficiency_metrics_path="logs/${EXPERIMENT_NAME}_efficiency_metrics.jsonl"

lora_args=()
if [ "${use_lora_setting}" = "true" ]; then
    lora_args+=(actor_rollout_ref.model.lora_rank=${lora_rank})
    lora_args+=(actor_rollout_ref.model.lora_alpha=${lora_alpha})
    lora_args+=(actor_rollout_ref.model.target_modules=${lora_target_modules})
    lora_args+=(+actor_rollout_ref.actor.prune_lora_artifacts=${prune_lora_artifacts})
    lora_args+=(+actor_rollout_ref.actor.lora_resume_ckpt_to_keep=${lora_resume_ckpt_to_keep})
fi

trainer=(python3 -m verl.trainer.main_ppo_async \
    algorithm.adv_estimator=grpo \
    data.train_files="${TRAIN_TASKS:-evaluation_examples/filtered_test_all.json}" \
    data.val_files="${VAL_TASKS:-evaluation_examples/filtered_test_all.json}" \
    data.train_batch_size=${train_prompt_bsz} \
    data.val_batch_size=4 \
    data.max_prompt_length=${max_prompt_length} \
    data.max_response_length=${max_response_length} \
    data.filter_overlong_prompts=True \
    data.truncation='error' \
    data.trust_remote_code=True \
    data.image_key=images \
    data.custom_cls.path=verl/utils/dataset/osworld_dataset_iter.py \
    data.custom_cls.name=OSWorldAsyncDataset \
    data.shuffle=false \
    +data.rotate_task_groups=true \
    +data.root_data_dir="$ROLLOUTER_DATA_DIR" \
    +data.window_size=${window_size} \
    +data.stride_size=${stride_size} \
    +data.max_steps=${max_steps} \
    +data.num_workers=0 \
    +data.run_id="$RUN_ID" \
    +data.steps_per_epoch=200 \
    +data.train_batch_size_min=${train_bz_min} \
    +data.train_batch_size_max=${train_bz_max} \
    +data.use_replay=${use_replay} \
    +data.replay_run_ids=${replay_run_ids} \
    +data.top_mvs_n=2 \
    +data.use_pr=${use_pr} \
    algorithm.adv_estimator=${adv_estimator} \
    algorithm.use_kl_in_reward=${use_kl_in_reward} \
    algorithm.kl_ctrl.kl_coef=${kl_coef} \
    reward_model.reward_manager=osworld \
    actor_rollout_ref.actor.use_kl_loss=${use_kl_loss} \
    actor_rollout_ref.actor.kl_loss_coef=${kl_loss_coef} \
    "${lora_args[@]}" \
    +actor_rollout_ref.actor.use_ewc=${use_ewc} \
    +actor_rollout_ref.actor.ewc_state_path="${ewc_state_path}" \
    +actor_rollout_ref.actor.ewc_coef=${ewc_coef} \
    actor_rollout_ref.actor.clip_ratio_low=${clip_ratio_low} \
    actor_rollout_ref.actor.clip_ratio_high=${clip_ratio_high} \
    actor_rollout_ref.actor.clip_ratio_c=10.0 \
    actor_rollout_ref.model.path="$MODEL_PATH" \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.optim.lr=1e-7 \
    actor_rollout_ref.actor.optim.weight_decay=0.1 \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.actor.ppo_mini_batch_size=${train_prompt_mini_bsz} \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.actor.fsdp_config.param_offload=${offload} \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=${offload} \
    actor_rollout_ref.actor.entropy_coeff=0 \
    actor_rollout_ref.actor.grad_clip=2.0 \
    actor_rollout_ref.actor.loss_agg_mode=${loss_agg_mode} \
    "actor_rollout_ref.actor.checkpoint.save_contents=['model', 'optimizer', 'extra', 'hf_model']" \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.ref.fsdp_config.param_offload=${offload} \
    +actor_rollout_ref.actor.use_vllm_logp=${use_vllm_logp} \
    +actor_rollout_ref.actor.use_sft_loss=${use_sft_loss} \
    +actor_rollout_ref.actor.use_token_ids_from_pt=${use_token_ids_from_pt} \
    +actor_rollout_ref.actor.gradient_surgery=${gradient_surgery} \
    +actor_rollout_ref.actor.gradient_surgery_state_path="${gradient_surgery_state_path}" \
    +actor_rollout_ref.actor.gradient_surgery_all_project=${gradient_surgery_all_project} \
    +actor_rollout_ref.actor.gradient_surgery_all_zero=${gradient_surgery_all_zero} \
    +actor_rollout_ref.actor.profile_efficiency_metrics=${profile_efficiency_metrics} \
    actor_rollout_ref.actor.policy_loss.loss_mode=${loss_mode} \
    "trainer.logger=${TRAINER_LOGGER:-[console]}" \
    trainer.project_name='verl_osworld_grpo_ppu' \
    trainer.experiment_name=$EXPERIMENT_NAME \
    trainer.n_gpus_per_node=$N_GPUS_PER_NODE \
    trainer.nnodes=$N_NODES \
    trainer.save_freq=1 \
    trainer.test_freq=10 \
    trainer.val_before_train=False \
    trainer.total_epochs=1 \
    trainer.max_actor_ckpt_to_keep=5 \
    +trainer.profile_efficiency_metrics=${profile_efficiency_metrics} \
    +trainer.efficiency_metrics_path="${efficiency_metrics_path}" \
    +trainer.run_id="$RUN_ID" \
    +trainer.splitter=${splitter} \
    +trainer.limit_messages=${limit_messages} \
    +trainer.splitter_parallel=${splitter_parallel} \
    actor_rollout_ref.model.trust_remote_code=True \
    critic.model.trust_remote_code=True \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=2 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.name=$ENGINE \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.6 \
    actor_rollout_ref.rollout.enable_chunked_prefill=False \
    actor_rollout_ref.rollout.enforce_eager=False \
    actor_rollout_ref.rollout.free_cache_engine=False \
    actor_rollout_ref.rollout.n=8 \
    actor_rollout_ref.rollout.top_k=200 \
    +actor_rollout_ref.rollout.max_steps=15 \
    +actor_rollout_ref.rollout.limit_images=5 \
    +actor_rollout_ref.rollout.server_url="$ROLLOUT_SERVER_URL" \
    +actor_rollout_ref.actor.offline=false \
    "$@"
)

if [[ "${DRY_RUN:-0}" == "1" ]]; then
    printf '%q ' "${trainer[@]}"
    printf '\n'
    exit 0
fi

: "${DB_PASSWORD:?Set DB_PASSWORD for the DART database}"
mkdir -p logs
exec > >(tee "logs/${EXPERIMENT_NAME}.log") 2>&1
exec "${trainer[@]}"
