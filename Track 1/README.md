# HEARTBEAT Track I Baseline

English | [简体中文](README_zh.md)

> **Final Container Submission (Deadline: 29 December 2026):** See the [Track I Container Preparation Guide](Track1_Container_Guidelines.md) ([简体中文](Track1_Container_Guidelines_zh.md)) for Docker image, offline execution, and verification instructions.

Training and development-set evaluation for **HEARTBEAT Challenge 2027 (ICASSP 2027 SP Grand Challenge) — Track I: Reciprocal Audio Turn-Taking**, built on [Realtime-Venus](https://huggingface.co/inclusionAI/Realtime-Venus) (Venus Audio).

| Task | Setting | Baseline model | Training config | Detailed guide |
|---|---|---|---|---|
| **Task 1** | Offline audio multiple choice | Venus Audio | [Task_1/configs/task1.yaml](Task_1/configs/task1.yaml) | [Task_1/README.md](Task_1/README.md) |
| **Task 2** | Online full-duplex spoken interaction | Venus Audio | [Task_2/configs/task2.yaml](Task_2/configs/task2.yaml) | [Task_2/README.md](Task_2/README.md) |

Offline (Task 1) and Online (Task 2) settings are evaluated and ranked independently. Each task uses its own environment; run the task-specific commands from `Track 1/Task_1` or `Track 1/Task_2`.

## Installation & Model Preparation

Both tasks require **Python 3.12** and a CUDA build of PyTorch.

- **Task 1 (Offline Evaluation):**
  ```bash
  cd "Track 1/Task_1"
  python -m pip install -r requirements.txt
  bash download_model.sh models
  MODEL="$PWD/models/Realtime-Venus-Audio"
  ```
- **Task 2 (Online Evaluation):**
  ```bash
  cd "Track 1/Task_2"
  python -m pip install -r requirements.txt
  python -m pip install -r requirements-asr.txt
  bash download_model.sh models
  MODEL="$PWD/models/Realtime-Venus-Audio"
  ```
  Task 2 evaluation also uses `Qwen/Qwen3-ASR-1.7B` and `Qwen/Qwen3-ForcedAligner-0.6B` for speech recognition and forced alignment, plus the bundled `runtime/MiniCPM-o-Demo` runtime. See [Task_2/README.md](Task_2/README.md) for full setup details.

## Data Preparation

From the repository root, use the [data tools](../README.md#get-started) to download the train and Dev Parquet files for your task:

```bash
python data.py --track 1 --task 1 --format parquet --output-dir downloads/track1/task1
python data.py --track 1 --task 2 --format parquet --output-dir downloads/track1/task2
```

The [dataset field reference](https://huggingface.co/inclusionAI/Realtime-Venus/blob/main/data/HEARTBEAT_Challenge/fields/README.md) describes the Parquet columns for each partition.

## Training

- **Task 1 (Offline):**
  ```bash
  cd "Track 1/Task_1"
  DATA="$PWD/../../downloads/track1/task1/export/parquet/track1"
  python -m train --model "$MODEL" --parquet-dir "$DATA/task1/train" \
    --prepared-dir prepared/train --output outputs/task1
  ```
- **Task 2 (Online):**
  ```bash
  cd "Track 1/Task_2"
  DATA="$PWD/../../downloads/track1/task2/export/parquet/track1"
  python -m train --model "$MODEL" --parquet-dir "$DATA/task2/train" \
    --prepared-dir prepared/train --output outputs/task2
  ```

For a short smoke run on Task 1, add `--limit 16 --max-steps 2`. To resume training on either task, pass `--resume-from-checkpoint PATH`.

## Evaluation

### Codabench

Both **Track I Public Dev** and **Test** leaderboards are open for submissions.

| Task | Test data | Test leaderboard | Public Dev leaderboard | Samples (Dev / Test) | Primary metric(s) |
|---|---|---|---|---|---|
| **Task 1 · Offline Evaluation** | [Hugging Face · Task 1 Test](https://huggingface.co/inclusionAI/Realtime-Venus/tree/main/data/HEARTBEAT_Challenge/track1/test/Task1) | [Task 1 Offline Test](https://www.codabench.org/competitions/18878/) | [Task 1 Offline Dev](https://www.codabench.org/competitions/18811/) | 1,000 / 1,000 | Accuracy |
| **Task 2 · Online Evaluation** | [Hugging Face · Task 2 Test](https://huggingface.co/inclusionAI/Realtime-Venus/tree/main/data/HEARTBEAT_Challenge/track1/test/Task2) | [Task 2 Online Test](https://www.codabench.org/competitions/18880/) | [Task 2 Online Dev](https://www.codabench.org/competitions/18810/) | 2,000 / 2,000 (1,000 Static + 1,000 Dynamic each) | Behavior Macro, Semantic Mean, Response / Cut Stop Latency |

1. **Register.** Sign in to Codabench with the same email address you used to register for HEARTBEAT and open the Dev or Test competition you want to enter. Under **My Submissions**, accept the competition terms and click **Register**. Registration is auto-approved (`registration_auto_approve: true`).
2. **Prepare predictions.** Run inference locally on the Dev or Test split and format your predictions according to the task requirements below. All `sample_id`s in the target split must be included.
3. **Submit to a leaderboard.** Upload a `.zip` archive under **My Submissions**. Teams may submit up to **2 times per day** per competition. Once the status is **Finished**, open **Results** to view the leaderboard.

#### Task 1 · Offline Evaluation (Dev & Test)

- **Task format:** Given an audio prefix and assistant instructions, select one answer from four candidates (`A` / `B` / `C` / `D`), balanced across **action selection (50%: `WAIT`, `RESPOND`, `CONTINUE`, `YIELD`)** and **dialogue content (50%)**.
- **Submission format:** A `.zip` archive containing `predictions.jsonl` (recommended, matching `Task_1/eval/infer.py` output) or `predictions.csv`, covering all 1,000 samples (`00001`–`01000`):
  ```json
  {"sample_id": "00001", "prediction": "B"}
  {"sample_id": "00002", "prediction": "A"}
  ```
- **Metrics:**
  - **Accuracy** *(primary)*: Top-1 accuracy across all 1,000 Dev or Test samples. Invalid, missing, or unparseable predictions count as incorrect.
  - **Coverage**: Fraction of samples with a valid `A`/`B`/`C`/`D` prediction.

#### Task 2 · Online Evaluation (Dev & Test)

- **Static vs. Dynamic subsets (per split):**
  - **Static (1,000 samples — 500 ZH + 500 EN):** Interaction events (`cut`, `backchannel`, `background_speech`) are pre-mixed at fixed timestamps in `input_audio`.
  - **Dynamic (1,000 samples — 500 ZH + 500 EN):** The evaluation harness waits until the model is actively speaking before dynamically injecting `event_audio`.
- **Submission format (Timestamped-Text Mode):** For fast GPU-free verification on Codabench Dev and Test, upload a `.zip` archive containing `static.jsonl` (1,000 `Static_*` samples) and `dynamic.jsonl` (1,000 `Dynamic_*` samples) — or a single combined `predictions.jsonl` with all 2,000 samples:
  ```json
  {
    "sample_id": "Static_CN_00001",
    "segments": [
      {
        "start_s": 8.45,
        "end_s": 14.20,
        "text": "两堵墙衰减会很明显，尽量放高一点靠中间，别贴电视和金属柜。"
      }
    ],
    "event_delivery_s": 13.48
  }
  ```
- **Metrics (reported separately for Static and Dynamic):**
  - **Behavior Macro (`behavior_macro`, higher is better):** 5-category pass rate macro across `response_start` (respond within **1.0s** after `request_end_s`), `pause` (remain silent during `pause_span_s`), `cut` (stop speaking within **1.0s** after `event_delivery_s`), `backchannel`, and `background_speech` (continuation judged by **DeepSeek-V4.1-Flash**). Empty outputs (`segments: []`) score `0` on all categories.
  - **Semantic Mean (`semantic_mean`, 0–4, higher is better):** Blind LLM-as-a-Judge (**DeepSeek-V4.1-Flash**) semantic quality score.
  - **Timing Latency (lower is better):** **Response Latency (`response_latency_s`)** on `response_start` and **Cut Stop Latency (`cut_stop_latency_s`)** on `cut`.

*Note: Codabench Task 2 Dev and Test leaderboards use lightweight timestamped-text evaluation. Final container/system evaluation follows the official audio and system submission protocol on [heartbeat-challenge.github.io](https://heartbeat-challenge.github.io/).*

### Local Evaluation

- **Task 1 (Offline):**
  ```bash
  cd "Track 1/Task_1"
  python -m eval --model "$MODEL" --adapter outputs/task1 \
    --parquet-dir "$DATA/task1/dev" --output eval_outputs/dev
  ```
- **Task 2 (Online):**
  Set `HEARTBEAT_JUDGE_BASE_URL`, `HEARTBEAT_JUDGE_API_KEY`, and `HEARTBEAT_JUDGE_MODEL` for semantic judging, then run:
  ```bash
  cd "Track 1/Task_2"
  DEMO="$PWD/runtime/MiniCPM-o-Demo"
  ASR_ROOT="$PWD/models"
  for subset in static dynamic; do
    python -m eval --subset "$subset" --model "$MODEL" --adapter outputs/task2 \
      --parquet-dir "$DATA/task2/dev/$subset" --output eval_outputs/dev \
      --duplex-repo "$DEMO" --asr-model "$ASR_ROOT/asr" --aligner "$ASR_ROOT/aligner"
  done
  ```
  Use `--stage infer` (inference only) or `--stage acoustic` (inference + acoustic behavior scoring) to run partial pipelines.

## License

The code is licensed under [Apache-2.0](../LICENSE). Model weights and datasets retain their respective licenses. Third-party attribution is provided in [NOTICE](../NOTICE).
