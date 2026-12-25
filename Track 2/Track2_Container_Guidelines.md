# HEARTBEAT Challenge 2027 · Track II container preparation guide

**Final container deadline — 29 December 2026** · [Official schedule and rules](https://heartbeat-challenge.github.io/)

Please prepare a Docker image that reproduces the Audio or Video Test submission you want the organizers to verify. If you entered both subtracks, provide a separate run command and Codabench submission ID for each. You can reuse one image if it supports both.

**Where to submit.** Continue to use [Audio Test](https://www.codabench.org/competitions/18789/) and [Video Test](https://www.codabench.org/competitions/18790/) for prediction ZIPs only. Please keep the image ready for transfer. The upload destination, exact cutoff time and time zone, and per-system resource limits will be announced separately.

## 1. Prepare the image

- Include inference code, tokenizers, preprocessing tools, runtime dependencies and the exact configuration used for the selected submission. Pin the image version and record its digest or archive checksum.
- Include the checkpoint and any adapters when redistribution is permitted. Otherwise, document the exact revision and how to mount the weights separately. Check that inference works from a clean environment without downloading files at runtime.
- Keep credentials, private data, cached predictions and evaluation labels out of the image and its layers. The organizers run the scorer. Your image only generates predictions.

## 2. Reproduce the streaming run

Process each clip in order. Use only media available up to the current chunk. Provide the original question at its specified time and preserve its wording exactly. You may customize the system prompt, but use one fixed system prompt per subtrack. Do not switch prompts based on the subtask, audio type or level.

Use the [official Test download commands](https://github.com/heartbeat-challenge/HEARTBEAT_challenge_baseline/blob/main/Track%202/README.md#download-test-inputs) to obtain the Parquet inputs. The following is a **suggested local test interface**. If your image uses different paths or arguments, include your exact command in the README.

```bash
# Run from the Track 2 directory after exporting Audio Test.
# Replace the example image tag with your own.
mkdir -p output/audio
docker run --rm --gpus all --network none \
  -v "$PWD/downloads/audio_test/export/parquet/track2/task2_audio/test:/input:ro" \
  -v "$PWD/output/audio:/output" \
  heartbeat-team:v1 --task audio --input /input/00000/data.parquet \
  --output /output/predictions.jsonl
```

For Video, use `downloads/video_test/export/parquet/track2/task1_video/test`, create and mount `output/video`, and pass `--task video`. The example exposes the GPUs available on your local machine. It does not specify a competition GPU allocation.

## 3. Check the output

Write UTF-8 JSON Lines with one record per original Test ID. Include all **938 Audio** or **1,000 Video** IDs exactly once. Preserve every chunk in order, including listening intervals. Use a single chunk duration across the submission. Only the final chunk of each clip may be shorter.

Example of one prediction for an illustrative four-second clip:

```json
{"id":"example_only","chunks":[{"input_start":0,"input_end":2,"text":"","is_listen":true,"end_of_turn":false},{"input_start":2,"input_end":4,"text":"The bell rang.","is_listen":false,"end_of_turn":true}]}
```

Compare your regenerated predictions with the selected Codabench submission. Document any expected differences due to nondeterministic inference. See the [Track II submission and scoring guide](https://github.com/heartbeat-challenge/HEARTBEAT_challenge_baseline/blob/main/Track%202/README.md#codabench).

## 4. Include a short README

Copy and complete this checklist for each subtrack.

```text
Team name and Codabench username:
Subtrack and Test submission ID:
Image tag and digest or archive SHA-256:
Image loading instructions:
Checkpoint location and mount instructions, if applicable:
Exact inference command:
Input and output paths:
Chunk duration, decoding settings and random seed:
GPU model, GPU count, peak VRAM per GPU, RAM and disk space:
Estimated runtime for the full Test set:
Expected variation from the submitted predictions, if any:
```

Before delivery, run the documented command with an empty output directory and verify that it produces a fresh predictions file without manual intervention.
