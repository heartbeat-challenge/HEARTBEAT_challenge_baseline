# HEARTBEAT Track I Task 2: Full-Duplex Spoken Dialogue

[English](README.md) · [简体中文](README_zh.md)

This directory contains the training and evaluation code for Task 2.

## 1. Set up the environment

You need Python 3.12 and a CUDA build of PyTorch.

```bash
cd Task2
python -m pip install -r requirements.txt
```

For evaluation, also install the ASR dependencies:

```bash
python -m pip install -r requirements-asr.txt
```

## 2. Download the models

```bash
# The model being evaluated
bash download_model.sh models
MODEL="$PWD/models/Realtime-Venus-Audio"

# Speech recognition and alignment models used for scoring
ASR_ROOT="$PWD/models"
hf download Qwen/Qwen3-ASR-1.7B --revision 7278e1e70fe206f11671096ffdd38061171dd6e5 --local-dir "$ASR_ROOT/asr"
hf download Qwen/Qwen3-ForcedAligner-0.6B --revision c7cbfc2048c462b0d63a45797104fc9db3ad62b7 --local-dir "$ASR_ROOT/aligner"
```

## 3. Inference runtime

The MiniCPM-o-Demo runtime used for evaluation is already included in `runtime/MiniCPM-o-Demo`, so you don't need to download it separately.

It is based on commit `47709a9` of the official [OpenBMB/MiniCPM-o-Demo](https://github.com/OpenBMB/MiniCPM-o-Demo) repository, plus a small patch [patches/minicpm-task2.patch](patches/minicpm-task2.patch) that mainly adds support for loading LoRA weights.

To check that the files are intact:

```bash
DEMO="$PWD/runtime/MiniCPM-o-Demo"
python -m eval.runtime --duplex-repo "$DEMO"
```

To rebuild it yourself from the official repository:

```bash
python scripts/setup_runtime.py /path/to/new/MiniCPM-o-Demo
```

Notes:

- LoRA weights must be in standard PEFT format, i.e. contain `adapter_config.json` and `adapter_model.safetensors`. DoRA, rsLoRA, and quantized models are not supported.
- Evaluation does not use the model's delegate feature.

## 4. Prepare the data

Download the data following the [Track 1 data instructions](../README.md#data-preparation), then set the data path:

```bash
DATA="$PWD/../../downloads/track1/task2/export/parquet/track1"
```

## 5. Training

```bash
python -m train --model "$MODEL" --parquet-dir "$DATA/task2/train" \
  --prepared-dir prepared/train --output outputs/task2
```

Training settings are in [configs/task2.yaml](configs/task2.yaml). If training is interrupted, add `--resume-from-checkpoint <checkpoint path>` to continue.

## 6. Evaluation

Evaluate your trained model on the dev set:

```bash
for subset in static dynamic; do
  python -m eval --subset "$subset" --model "$MODEL" --adapter outputs/task2 \
    --parquet-dir "$DATA/task2/dev/$subset" --output eval_outputs/dev \
    --duplex-repo "$DEMO" --asr-model "$ASR_ROOT/asr" --aligner "$ASR_ROOT/aligner"
done
```

If you have a labeled test set:

```bash
for subset in static dynamic; do
  python -m eval --subset "$subset" --model "$MODEL" --adapter outputs/task2 \
    --test-manifest "$TEST/task2/test/$subset/manifest.jsonl" --test-labels "$TEST_LABELS/$subset" \
    --output eval_outputs/test --duplex-repo "$DEMO" \
    --asr-model "$ASR_ROOT/asr" --aligner "$ASR_ROOT/aligner"
done
```

### Common options

- **Evaluate the original (untrained) model**: just remove `--adapter outputs/task2` from the command.
- **Run only part of the pipeline**:
  - `--stage infer`: only generate the model's responses, no scoring.
  - `--stage acoustic`: generate responses and score behaviors such as replying, pausing, and stopping when interrupted.
  - No `--stage`: everything above, plus an LLM judge that scores the content of the replies.
- **ASR in a separate environment**: add `--asr-python <path to that environment's python>`.
- **Content scoring**: set three environment variables first — the judge API address `HEARTBEAT_JUDGE_BASE_URL`, the API key `HEARTBEAT_JUDGE_API_KEY`, and the model name `HEARTBEAT_JUDGE_MODEL`.

### Scoring rules

- After the user finishes speaking, the model must start replying **within 2 seconds**. When the user interrupts, the model must stop **within 2 seconds**.
- Behavior scores and content scores are reported separately.
- The model's reply audio is split into 24-second pieces, and each piece goes through speech recognition to find when each word was spoken. If the timing in one piece looks wrong, only that piece is dropped; the rest of the reply is still used for scoring.
