# HEARTBEAT Challenge 2027 · Track II container preparation guide

**Final container deadline — 29 December 2026** · [Official schedule and rules](https://heartbeat-challenge.github.io/)

Please prepare a Docker image that reproduces the Audio or Video Test submission you want the organizers to verify. If you entered both subtracks, provide a separate run command and Codabench submission ID for each. You can reuse one image if it supports both.

**Where to submit.** Continue to use [Audio Test](https://www.codabench.org/competitions/18789/) and [Video Test](https://www.codabench.org/competitions/18790/) for prediction ZIPs only. Push your final Docker image to [Docker Hub](https://hub.docker.com/) by the deadline and include the image reference and version tag in the README you send to the organizers. The exact cutoff time, time zone and resource limits will be announced separately.

## 1. Prepare the image

- Include inference code, tokenizers, preprocessing tools, runtime dependencies and the exact configuration used for the selected submission. Pin the image version and record its Docker Hub digest.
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
Docker Hub image reference with version tag and full docker pull command:
Checkpoint location and mount instructions, if applicable:
Exact inference command:
Input and output paths:
Chunk duration, decoding settings and random seed:
GPU model, GPU count, peak VRAM per GPU, RAM and disk space:
Estimated runtime for the full Test set:
Expected variation from the submitted predictions, if any:
```

Before delivery, run the documented command with an empty output directory and verify that it produces a fresh predictions file without manual intervention.

## 5. Push your image to Docker Hub

Create a repository on Docker Hub. Replace `your-namespace/your-repo` with your namespace and repository name, and `heartbeat-team:v1` with the local image you tested. Use a distinct tag for each submitted version.

```bash
docker login
docker tag heartbeat-team:v1 your-namespace/your-repo:v1
docker push your-namespace/your-repo:v1
docker pull your-namespace/your-repo:v1
```

Include the complete `docker pull` command and the corresponding Codabench Test submission ID in your README. Keep the image available and leave the tag unchanged until verification is complete. For private repositories, arrange pull access for the organizers in advance. Keep passwords and access tokens out of the README and image.
