# HEARTBEAT Challenge 2027 · Track I Container Preparation Guide

English | [简体中文](Track1_Container_Guidelines_zh.md)

Final container deadline — 29 December 2026 · [Official schedule and rules](https://heartbeat-challenge.github.io/)

Please prepare a Docker image that reproduces the **Task 1 (Offline)** or **Task 2 (Online)** Test submission you want the organizers to verify. If you entered both tasks, provide a separate run command and Codabench submission ID for each. You can reuse one image if it supports both.

**Where to submit.** Continue to use [Task 1 Offline Test](https://www.codabench.org/competitions/18878/) and [Task 2 Online Test](https://www.codabench.org/competitions/18880/) for prediction ZIPs only. Please keep the image ready for transfer. The upload destination, exact cutoff time and time zone, and per-system resource limits will be announced separately.

## 1. Prepare the image

Build a self-contained Docker image with your inference code, tokenizers, preprocessing tools, audio libraries (e.g. `ffmpeg`, `libsndfile`), runtime dependencies and the exact configuration used for your selected submission.

| Setting | Specification |
|---|---|
| Platform | Linux `linux/amd64` (use `--platform linux/amd64` on ARM hosts) |
| GPU | NVIDIA A100 80GB (Ampere, `sm_80`); 8 GPUs across the platform (per-system quota TBD) |
| CUDA & runtime | Include user-space CUDA libraries and compiled extensions compatible with the host NVIDIA driver; do not bundle host drivers. Respect `CUDA_VISIBLE_DEVICES`. |
| Network | Fully offline (`--network none`); no runtime downloads or external API calls |
| Mounts | Suggested paths: `/input` and optional `/weights` read-only (`:ro`), `/output` writable, `/tmp` for temporary files |

For reference, the Track I baseline uses Python 3.12, PyTorch 2.8.0 (and `qwen-asr==0.0.6` for Task 2 ASR); other compatible stacks are welcome. Pin dependency versions and verify clean startup.

Reference model revisions used by the official baseline (participants may use other eligible open-weight models per the official rules):

| Component | Repository | Revision |
|---|---|---|
| Realtime-Venus-Audio | `inclusionAI/Realtime-Venus` | `a1d95d3ac61416c8db34736b152241396850a6ed` |
| Task 2 ASR | `Qwen/Qwen3-ASR-1.7B` | `7278e1e70fe206f11671096ffdd38061171dd6e5` |
| Task 2 forced alignment | `Qwen/Qwen3-ForcedAligner-0.6B` | `c7cbfc2048c462b0d63a45797104fc9db3ad62b7` |

**Weights and offline execution.** Include checkpoints, adapters, custom code files and reference audio when redistribution is permitted; otherwise document exact revisions and `/weights:ro` mount instructions. We recommend setting `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1`, or loading strictly from local paths.

For Task 2, generate spoken audio directly. If post-processing uses local ASR or forced alignment for timestamped text, include the required dependencies and weights or document their offline mounts. If inference and post-processing use separate Python environments, bundle both in the image and invoke them automatically from one command.

**Execution interface.** Provide one non-interactive command per task that exits with code `0` on success. Avoid `--privileged`, host networking or interactive TTYs, and document any required `--shm-size` or environment variables in the README.

**Packaging and hygiene.** Pin the image tag (avoid `:latest`), keep credentials, private data, cached predictions and evaluation labels out of the image and its layers, and record the image digest or archive SHA-256. The organizers run the scorer; your image generates predictions and, for Task 2, output audio and interaction logs.

```bash
# Optional: export the image and verify its SHA-256 checksum.
docker save -o heartbeat-team-v1.tar heartbeat-team:v1
sha256sum heartbeat-team-v1.tar > heartbeat-team-v1.tar.sha256
sha256sum -c heartbeat-team-v1.tar.sha256
```

## 2. Reproduce the run

Download the [Track I Test inputs](https://huggingface.co/inclusionAI/Realtime-Venus/tree/main/data/HEARTBEAT_Challenge/track1/test) from Hugging Face. Each task provides WAV files and UTF-8 JSONL manifests. Note that the Test data revision (`4446d79a…`) is distinct from the earlier `Realtime-Venus-Audio` weight revision (`a1d95d3a…`).

The commands below show a suggested local test interface. Replace the example image tag with your own, or document your exact paths and arguments in the README.

### Task 1 · Offline Evaluation

Process each sample independently from `Task1/manifest.jsonl` and its 16 kHz WAV under `audio/` (`input_audio`). Preserve the original `instruction`, `question` and four `choices` (`A`–`D`) verbatim. You may customize the prompt wrapper or system prompt, but use one fixed configuration across Task 1—do not switch prompts by sample or question type.

```bash
hf download inclusionAI/Realtime-Venus \
  --revision 4446d79ab89d0fbe8e1ded7ef69bce8183bfcad7 \
  --include "data/HEARTBEAT_Challenge/track1/test/Task1/*" \
  --local-dir downloads/track1_test

mkdir -p output/task1
docker run --rm --gpus all --network none \
  -v "$PWD/downloads/track1_test/data/HEARTBEAT_Challenge/track1/test/Task1:/input:ro" \
  -v "$PWD/output/task1:/output" \
  heartbeat-team:v1 --task 1 --input /input/manifest.jsonl \
  --output /output/predictions.jsonl
```

See the [Task 1 Test data](https://huggingface.co/inclusionAI/Realtime-Venus/tree/main/data/HEARTBEAT_Challenge/track1/test/Task1) and [Task 1 baseline guide](https://github.com/heartbeat-challenge/HEARTBEAT_challenge_baseline/blob/main/Track%201/Task_1/README.md).

### Task 2 · Online Evaluation

Run both **Static** and **Dynamic** subsets in full-duplex mode, using only input audio available up to the current step. You may customize the system prompt, but use one fixed system prompt across Task 2 (injecting only `history.json` for Dynamic samples)—do not switch prompts by event category or sample ID.

- **Static (`static/manifest.jsonl`).** Stream each 24 kHz `input.wav` as provided (`history_supplied_to_model: false`). Events (`cut`, `backchannel`, `background_speech`) are pre-mixed at fixed timestamps; do not re-inject them or add conversation history.
- **Dynamic (`dynamic/manifest.jsonl`).** Load `history.json` and stream `current_user.wav` (24 kHz). For samples with `event.wav`, follow `dynamic_spec` (clip bounds, minimum speech history, queued audio, timeout and post-event duration), inject the event only while assistant speech is actively playing, and record the actual injection time as `event_delivery_s`.

```bash
hf download inclusionAI/Realtime-Venus \
  --revision 4446d79ab89d0fbe8e1ded7ef69bce8183bfcad7 \
  --include "data/HEARTBEAT_Challenge/track1/test/Task2/*" \
  --local-dir downloads/track1_test

mkdir -p output/task2
docker run --rm --gpus all --network none \
  -v "$PWD/downloads/track1_test/data/HEARTBEAT_Challenge/track1/test/Task2:/input:ro" \
  -v "$PWD/output/task2:/output" \
  heartbeat-team:v1 --task 2 --input /input \
  --output /output
```

See the [Task 2 Test data](https://huggingface.co/inclusionAI/Realtime-Venus/tree/main/data/HEARTBEAT_Challenge/track1/test/Task2) and [Task 2 baseline guide](https://github.com/heartbeat-challenge/HEARTBEAT_challenge_baseline/blob/main/Track%201/Task_2/README.md).

Both examples expose your local GPUs and do not specify a competition GPU allocation.

## 3. Check the output

Write UTF-8 JSON Lines with one record per original Test ID, preserving every `sample_id` verbatim and including each ID exactly once.

### Task 1 · Offline Evaluation

Write `predictions.jsonl` covering all **1,000** IDs (`00001`–`01000`), preserving leading zeros, with a single uppercase choice (`A`, `B`, `C` or `D`). (Codabench also accepts `predictions.csv`.)

```json
{"sample_id":"00001","prediction":"B"}
```

### Task 2 · Online Evaluation

Write `static.jsonl` with all **1,000** `Static_*` IDs and `dynamic.jsonl` with all **1,000** `Dynamic_*` IDs (500 Chinese and 500 English each), or a single combined `predictions.jsonl` covering all 2,000 IDs.

Each record must contain `sample_id` and a chronological list of assistant speech `segments`. Each segment contains `start_s`, `end_s` and `text`. Express both timestamps in seconds on the same session timeline starting at `0.0`. Use `"segments": []` if the assistant produces no speech.

Illustrative Dynamic example (placeholder ID):

```json
{"sample_id":"Dynamic_EN_00000","segments":[{"start_s":8.45,"end_s":11.72,"text":"You can start by checking the router settings."}],"event_delivery_s":11.28}
```

- **Dynamic `event_delivery_s`.** Actual injection time in seconds on the same timeline; `null` if no event is supplied or not triggered within `arm_timeout_s`.
- **Static `event_delivery_s`.** Optional (`null` or omitted); the scorer uses the reference event onset automatically.

**Audio and interaction logs.** Save generated assistant WAVs and per-sample interaction logs alongside predictions, keyed by `sample_id`, with enough timing detail to verify speech playback and event delivery (and, where applicable, the input stream with dynamically injected events). Suggested layout inside `/output/` (mounted at `output/task2/`):

```text
/output/
├── static.jsonl
├── dynamic.jsonl
├── audio/          # generated assistant WAVs keyed by sample_id
└── logs/           # per-sample timing and interaction logs (e.g. run.json)
```

Upload only the prediction JSONL files in the Codabench ZIP; keep generated audio and logs for organizer verification.

Compare regenerated predictions with your selected Codabench submission and document any expected nondeterministic differences. See the [Track I submission and scoring guide](https://github.com/heartbeat-challenge/HEARTBEAT_challenge_baseline/blob/main/Track%201/README.md#codabench).

## 4. Include a short README

Copy and complete this checklist for each task you submit.

```text
Team name and Codabench username:
Task (Task 1 Offline / Task 2 Online) and Test submission ID:
Image tag and digest or archive SHA-256:
Image loading instructions:
Container platform and CUDA runtime version:
Base model repository ID and exact revision SHA:
Custom checkpoint / adapter locations, mount instructions and SHA-256 (if applicable):
Exact inference command:
Required Docker flags (e.g. --shm-size), env vars and extra mounts:
Input and output paths:
Decoding settings and random seed:
Task 2 only — streaming settings, time base (media vs. playback clock) and dynamic event handling:
Task 2 only — generated audio and interaction log paths (format / sample rate):
Task 2 only — local ASR / forced-alignment model IDs, exact revisions and mounts (if applicable):
GPU model, GPU count, peak VRAM per GPU, RAM and disk space:
Image size, external checkpoint size and peak temporary disk usage:
Estimated runtime for the full Test set:
Expected variation from the submitted predictions, if any:
```

Before delivery, run the documented command with an empty output directory and verify that it produces fresh predictions (and, for Task 2, audio and logs) without manual intervention.
