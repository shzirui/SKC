# Selective Knowledge Control for Continual Learning of GUI Agents over Application Streams

[Project page](https://shzirui.github.io/SKC/) · [Paper](https://arxiv.org/abs/2609.06530) · [Models](https://huggingface.co/XinShu3047/gui-agent-checkpoints)

This repository extends [DART-GUI](https://github.com/Computer-use-agents/dart-gui) with **Selective Knowledge Control (SKC)** for continual learning over application streams. SKC protects application-specific knowledge and permits controlled updates to shared knowledge through activation-conditioned gradient manipulation.

## Repository layout

```text
verl/                  Async trainer and SKC gradient control
scripts/protection/    Activation selection and historical SVD directions
scripts/               State utilities, prompt preparation and baseline tools
examples/osworld/      Training entry points
dart_rollouter/       Model service and GUI rollout workers
GUI-Docker-Env/        GUI environment service
evaluation_examples/  Task definitions and task indexes
eval/ and mm_agents/  Evaluation and UI-TARS agent support
```

The environment and rollout code is included directly; no submodule initialization is needed. For Docker image downloads, environment deployment, and the original distributed training architecture, follow the [DART-GUI setup](https://github.com/Computer-use-agents/dart-gui). `GUI-Docker-Env/` retains its upstream installation instructions.

## 1. Environment and shared configuration

Use matching DART-GUI trainer, rollout, and GUI environment images. Keep their CUDA, PyTorch, vLLM and flash-attention versions together. In the trainer and rollout environments, install the local code and additional dependencies:

```bash
python -m pip install -e . --no-deps
python -m pip install -r requirements.txt
```

`requirements.txt` contains additions to the DART images, not a standalone GPU-stack lockfile. The optional `environment.yml` creates only a Python 3.10 shell environment; install the DART GPU stack separately if not using its images.

Mount this checkout, models, and rollout results at the same paths in the relevant containers. Export these settings in each trainer and rollout shell:

```bash
export MODEL_PATH=/path/to/UI-TARS-1.5-7B
export DB_HOST=127.0.0.1
export DB_PORT=3306
export DB_USER=root
export DB_PASSWORD='your-database-password'
export DB_DATABASE=dart
export RUN_ID=results/skc_stage1
export ROLLOUT_SERVER_URL=http://127.0.0.1:15959
```

Create the `dart` database in MySQL before launching workers. The ORM creates its tables when connecting. The trainer and rollout processes must use the same database and `RUN_ID`.

Copy and edit the rollout configuration:

```bash
cp dart_rollouter/config/config_example.yaml dart_rollouter/config/config.yaml
```

Set `task.task_file` to the current application's training-task index and `task.osworld_root` to its task-definition directory. Paths in this configuration are relative to `dart_rollouter/` unless absolute. Configure model replicas, ports, environment provider, and concurrency for your deployment. The template reads `MODEL_PATH`, `RUN_ID`, and `DB_PASSWORD` from the environment; these settings must be consistent across processes.

## 2. Prepare prompts and start rollout

Run these commands from the repository root. Prompt preparation creates `evaluation_examples/system_prompt_token_ids/system_prompts.pt`, which the asynchronous trainer requires:

```bash
python scripts/prepare_system_prompts.py
```

Start the model service, then the rollout workers, in separate shells:

```bash
CUDA_VISIBLE_DEVICES=0,1 bash dart_rollouter/model_service.sh
bash dart_rollouter/run.sh
```

Both scripts use the active environment and locate the rollout directory themselves. `model_service.sh` accepts Hydra overrides, for example `model.replicas=1`. GPU allocation for rollout should be separate from the trainer allocation when running on the same host.

## 3. Train an application stage

For the first application, run full-parameter training without a historical state:

```bash
CUDA_VISIBLE_DEVICES=2,3,4,5 N_GPUS_PER_NODE=4 \
  TRAIN_TASKS=/data/skc/application_train.json \
  VAL_TASKS=/data/skc/application_eval.json \
  bash examples/osworld/async/train.sh
```

For subsequent applications, select their task indexes and `RUN_ID` in both rollout and training, and supply the previous history state:

```bash
GRADIENT_SURGERY_STATE_PATH=/data/skc/stage1/gradient_surgery_state.pt \
  bash examples/osworld/async/train.sh
```

Providing a state enables SKC automatically. With no state, the default is ordinary full-parameter training; LoRA is disabled. `debug.sh` remains a compatibility alias for `train.sh`.

The launcher retains the existing experiment hyperparameters and `gspo` loss setting. Use `LOSS_MODE=vanilla` for the vanilla policy-loss setting. To inspect the resolved command without starting Ray, loading a model, or connecting to MySQL:

```bash
DRY_RUN=1 bash examples/osworld/async/train.sh
```

Additional Hydra overrides can be appended, for example `trainer.total_epochs=2`. Logging defaults to the console and a local log file. Set `TRAINER_LOGGER='[console,swanlab]'` and your SwanLab credentials to enable SwanLab.

## 4. Build the historical state

After each stage, collect successful trajectories and select critical neurons. The included extractor can convert rollout/evaluation traces into activation-analysis samples:

```bash
python scripts/protection/extract_samples_smart.py \
  --task_id_file /data/skc/application_train.json \
  --results_dir /data/skc/application_results \
  --output_path /data/skc/application_samples.jsonl
```

Edit the configuration block in `scripts/protection/prepare_skc_state.sh`:

- `MODEL_PATH`, `SAMPLES_JSONL`, `PROTECTION_ROOT`, and `APPLICATION_NAME` select the current activation analysis. Extracted samples use `INPUT_FIELD=content`.
- `CHECKPOINT_DIRS` lists the initial checkpoint and the checkpoint after **every** completed application, in order.
- `TASK_SPECS` lists each completed application as `name=protection_folder`, in the same order. There must be one more checkpoint than task specification.
- `STATE_OUTPUT_DIR` selects the output directory. The supplied model settings use layer 20, top-2% activation selection and four historical directions.

```bash
bash scripts/protection/prepare_skc_state.sh
```

The script selects the current application's neurons and recomputes dSVD history over **all** configured applications, directly writing `gradient_surgery_state.pt`. Retain the older protection folders and checkpoint paths when extending the stream. Feed this file to the next stage's `GRADIENT_SURGERY_STATE_PATH`.

The complete state already contains the historical neuron union and per-neuron direction subspaces. `scripts/build_gradient_surgery_state.py` is available for converting existing layer-20 artifacts; `scripts/merge_gradient_surgery_state.py` supports legacy **2D vector states**, not the 3D dSVD states used by this workflow.

## 5. Baselines, ablations and evaluation

Use the same task indexes and training resources for comparisons. Select one baseline at a time:

```bash
# Replay
GRADIENT_SURGERY=false USE_REPLAY=true REPLAY_RUN_IDS='[results/stage1]' \
  bash examples/osworld/async/train.sh

# EWC (prepare the state with scripts/build_ewc_state.py --help)
GRADIENT_SURGERY=false USE_EWC=true EWC_STATE_PATH=/data/skc/ewc_state.pt \
  bash examples/osworld/async/train.sh

# LoRA; instruction-router tools are scripts/build_lora_router_dataset.py and train_lora_router.py
GRADIENT_SURGERY=false USE_LORA=true bash examples/osworld/async/train.sh
```

For SKC ablations, set `GRADIENT_SURGERY_ALL_PROJECT=true` or `GRADIENT_SURGERY_ALL_ZERO=true` with a historical state. `PROFILE_EFFICIENCY_METRICS=true` records timing/throughput metrics in `logs/`.

The trainer's OSWorld evaluation dependencies are retained. To evaluate a served UI-TARS checkpoint separately, configure its OpenAI-compatible endpoint and the GUI environment server:

```bash
export OPENAI_BASE_URL=http://127.0.0.1:8000/v1
export GUI_SERVER_URL=http://127.0.0.1:4999
python -m eval.run_uitars --model /path/to/served/checkpoint \
  --test_all_meta_path /data/skc/application_eval.json \
  --observation_type screenshot --max_steps 30
```

The model name must match the served model ID. The full benchmark task definitions remain under `evaluation_examples/examples/`; choose the intended evaluation subset explicitly. This launcher connects to an existing model endpoint and GUI service.

## Acknowledgments

Built on [DART-GUI](https://github.com/Computer-use-agents/dart-gui), [verl](https://github.com/volcengine/verl), and the included GUI environment infrastructure. Original licenses and source attributions are preserved.
