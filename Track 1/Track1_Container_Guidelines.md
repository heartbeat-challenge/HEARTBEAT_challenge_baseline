# HEARTBEAT Challenge 2027 · Track I Container Preparation Guide

English | [简体中文](Track1_Container_Guidelines_zh.md)

**Final container deadline — 29 December 2026** · [Official schedule and rules](https://heartbeat-challenge.github.io/)

Please prepare a Docker image that reproduces the **Task 1 (Offline)** or **Task 2 (Online)** Test submission you want us to verify. If you entered both tasks, give us a separate run command and Codabench submission ID for each (you can use one image for both).

**Where to submit.** Keep using [Task 1 Offline Test](https://www.codabench.org/competitions/18878/) and [Task 2 Online Test](https://www.codabench.org/competitions/18880/) for prediction ZIPs only. Push your final Docker image to [Docker Hub](https://hub.docker.com/) by the deadline and include the image reference and version tag in the README you send to the organizers. The exact cutoff time, time zone and resource limits will be announced separately.

## 1. Prepare the image

Pack everything needed to run inference into your Docker image: inference code, tokenizers, audio libraries (such as `ffmpeg` and `libsndfile`), Python dependencies, and the exact config used for your submission.

| Item | What to make sure of |
|---|---|
| Platform | Linux `linux/amd64` (if building on an Apple Silicon / ARM machine, add `--platform linux/amd64`) |
| GPU | Runs on NVIDIA A100 80GB (Ampere, `sm_80`); our evaluation server has 8 × A100 80GB in total (per-team quota TBA) |
| CUDA | Include the CUDA libraries and extensions your code needs (no host GPU drivers). Respect `CUDA_VISIBLE_DEVICES` instead of hardcoding GPU IDs. |
| Network | Must run completely offline (`--network none`)—no runtime downloads or external API calls |
| Folders | Suggested mounts: `/input` (and optional `/weights`) read-only (`:ro`); write outputs to `/output` and temp files to `/tmp` |

Pin your package versions and test from a clean container. For reference baseline dependencies and model versions, see the [Task 1](https://github.com/heartbeat-challenge/HEARTBEAT_challenge_baseline/blob/main/Track%201/Task_1/README.md) and [Task 2](https://github.com/heartbeat-challenge/HEARTBEAT_challenge_baseline/blob/main/Track%201/Task_2/README.md) baseline guides—other eligible open-weight models and setups are welcome.

- **Weights & offline run.** Include model weights, adapters, custom code, and reference audio inside the image if licensing allows; otherwise tell us the exact model version and how to mount them (e.g. `/weights:ro`). Set `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1`, or load strictly from local paths.
- **Task 2 audio & post-processing.** Your model must generate speech audio directly. If you run local ASR or forced alignment afterward to extract timestamped text, include those models and dependencies in the image (or explain how to mount them offline). If inference and ASR use two separate Python environments, put both in the image and run them automatically from a single command.
- **Keep it clean and easy to run.** Provide one non-interactive command per task that exits with `0` on success (no `--privileged` or interactive TTY; note any needed `--shm-size` or env vars in the README). Give your image a clear version tag (like `heartbeat-team:v1`, not `:latest`), and leave out API keys, private data, cached predictions, and test labels. We run the scorer—your image only generates predictions (and, for Task 2, output audio and logs).

## 2. Reproduce the run

Get the official Test inputs from [Task 1 Test data](https://huggingface.co/inclusionAI/Realtime-Venus/tree/main/data/HEARTBEAT_Challenge/track1/test/Task1) and [Task 2 Test data](https://huggingface.co/inclusionAI/Realtime-Venus/tree/main/data/HEARTBEAT_Challenge/track1/test/Task2). Below is a **suggested local run interface**—replace the image tag with yours, or write your exact command in the README if your paths/arguments differ.

### Task 1 · Offline Evaluation

Run each sample in `manifest.jsonl` independently using its audio (`input_audio`), keeping the original `instruction`, `question`, and four `choices` (`A`–`D`) unchanged. You can customize your prompt wrapper or system prompt, as long as you use the same fixed setup for all Task 1 samples (do not switch prompts per sample or question type).

```bash
mkdir -p output/task1
docker run --rm --gpus all --network none \
  -v "$PWD/Task1:/input:ro" \
  -v "$PWD/output/task1:/output" \
  heartbeat-team:v1 --task 1 --input /input/manifest.jsonl \
  --output /output/predictions.jsonl
```

### Task 2 · Online Evaluation

Run both **Static** (`static/manifest.jsonl`) and **Dynamic** (`dynamic/manifest.jsonl`) subsets in streaming full-duplex mode. Only use input audio received up to the current moment—no looking ahead. Use one fixed system prompt across Task 2 (only loading `history.json` for Dynamic samples), without switching prompts by event category or sample ID.

- **Static:** Stream each `input.wav` as is (`history_supplied_to_model: false`); interaction events are already mixed into the audio.
- **Dynamic:** Load `history.json` and stream `current_user.wav`. When a sample has `event.wav`, follow `dynamic_spec` to inject the event only while the assistant is actually speaking, and record the actual injection time as `event_delivery_s`.

```bash
mkdir -p output/task2
docker run --rm --gpus all --network none \
  -v "$PWD/Task2:/input:ro" \
  -v "$PWD/output/task2:/output" \
  heartbeat-team:v1 --task 2 --input /input \
  --output /output
```

Note: `--gpus all` in these examples just uses your local GPUs and does not represent the official GPU quota.

## 3. Check the output

Write UTF-8 JSON Lines (one line per test sample). Keep every `sample_id` exact, with no missing or duplicate IDs.

- **Task 1 (`predictions.jsonl`):** All **1,000** IDs (`00001`–`01000`, keeping leading zeros), each with one uppercase letter (`A`, `B`, `C`, or `D`). (Codabench also accepts `predictions.csv`.)
  ```json
  {"sample_id":"00001","prediction":"B"}
  ```
- **Task 2 (`static.jsonl` & `dynamic.jsonl`, or one combined `predictions.jsonl`):** All **1,000** `Static_*` and **1,000** `Dynamic_*` IDs (2,000 total). Each line has `sample_id` and chronologically ordered speech `segments` (`start_s`, `end_s`, `text`, with timestamps in seconds starting from `0.0`; use `"segments": []` if silent). For Dynamic samples, set `event_delivery_s` to the actual injection time in seconds (`null` if no event or not triggered before timeout); for Static, you can omit it or set `null`.
  ```json
  {"sample_id":"Dynamic_EN_00000","segments":[{"start_s":8.45,"end_s":11.72,"text":"You can start by checking the router settings."}],"event_delivery_s":11.28}
  ```
- **Task 2 audio and logs for verification:** Alongside the JSONL files in `/output/`, save the generated assistant WAVs (e.g. `/output/audio/`) and per-sample timing/interaction logs (e.g. `/output/logs/`) matched by `sample_id`, so we can verify actual speech playback and event timing. Upload only the JSONL files to Codabench.

Compare your regenerated output with your selected Codabench submission, and note any minor variation if inference has randomness. See the [Track I submission and scoring guide](https://github.com/heartbeat-challenge/HEARTBEAT_challenge_baseline/blob/main/Track%201/README.md#codabench).

## 4. Include a short README

Copy and fill out this checklist for each task you submit:

```text
Team name, Codabench username, task (Task 1 / Task 2), and Test submission ID:
Docker Hub image reference with version tag and full docker pull command:
Base model and exact version (plus mount instructions if weights are not inside the image):
Exact docker run command (including any needed --shm-size or env vars):
Decoding settings and random seed (plus any expected minor variation):
Task 2 only — output WAV/log paths, and local ASR/alignment models (if used):
GPU count, peak VRAM, and approximate runtime on the full Test set:
```

Before sending your image, run your exact command once with an **empty output folder** to confirm it generates fresh predictions (and for Task 2, audio and logs) end-to-end without manual steps.

## 5. Push your image to Docker Hub

Create a repository on Docker Hub. Replace `your-namespace/your-repo` with your namespace and repository name, and `heartbeat-team:v1` with the local image you tested. Use a distinct tag for each submitted version.

```bash
docker login
docker tag heartbeat-team:v1 your-namespace/your-repo:v1
docker push your-namespace/your-repo:v1
docker pull your-namespace/your-repo:v1
```

Include the complete `docker pull` command and the corresponding Codabench Test submission ID in your README. Keep the image available and leave the tag unchanged until verification is complete. For private repositories, arrange pull access for the organizers in advance. Keep passwords and access tokens out of the README and image.
