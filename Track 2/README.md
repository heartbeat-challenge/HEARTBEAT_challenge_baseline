# HEARTBEAT Track 2 Baseline

English | [简体中文](README_zh.md)

Training and development-set evaluation for HEARTBEAT Challenge Track 2, with LoRA fine-tuning of [Realtime-Venus](https://huggingface.co/inclusionAI/Realtime-Venus) for audio and video tasks.

| Task | Model | Training config |
|---|---|---|
| Audio | Venus Audio | [audio.yaml](configs/audio.yaml) |
| Video | Venus Omni | [video.yaml](configs/video.yaml) |

The [training code](train/) prepares Parquet data and launches fine-tuning. The [evaluation code](eval/) runs streaming inference and scores Dev predictions.

## Installation

From the repository root, enter the baseline directory and install the dependencies for training and evaluation.

```bash
cd "Track 2"
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Install [FFmpeg](https://ffmpeg.org/download.html) so both `ffmpeg` and `ffprobe` are on your PATH.

## Model Preparation

Download the model with the Venus download script:

```bash
VENUS_REVISION=a1d95d3ac61416c8db34736b152241396850a6ed
hf download inclusionAI/Realtime-Venus download_models.py \
  --revision "$VENUS_REVISION" --local-dir models
python models/download_models.py --model audio --local-dir models \
  --revision "$VENUS_REVISION"
```

Use `--model audio` for Venus Audio, `--model omni` for Venus Omni, or `--model all` for both. The downloader saves the models and their shared `config.yaml` under `models/`.

## Data Preparation

From `Track 2/`, run the command for your task to download the training split and export it to Parquet. The training commands below use these export directories.

**Audio**

```bash
python ../data.py --track 2 --task task2_audio --split train --format parquet --output-dir downloads/audio
```

**Video**

```bash
python ../data.py --track 2 --task task1_video --split train --format parquet --output-dir downloads/video
```

The [dataset field reference](https://huggingface.co/inclusionAI/Realtime-Venus/blob/main/data/HEARTBEAT_Challenge/fields/README.md) describes the Parquet columns for each task.

## Training

### Venus Audio

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 python -m train \
  --task audio \
  --model models/Realtime-Venus-Audio \
  --parquet-dir downloads/audio/export/parquet/track2/task2_audio/train \
  --prepared-dir prepared/audio/train \
  --output outputs/venus_audio
```

### Venus Omni

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 python -m train \
  --task video \
  --model models/Realtime-Venus-Omni \
  --parquet-dir downloads/video/export/parquet/track2/task1_video/train \
  --prepared-dir prepared/video/train \
  --output outputs/venus_omni
```

The default recipe trains for one epoch on 8 GPUs with LoRA rank 128. Results are saved to `--output`, including the LoRA adapter, checkpoints and training metrics.

Use `--config` to select a custom recipe. For a short run, add `--limit 16 --max-steps 2` and use new preparation and output directories. To resume, add `--resume-from-checkpoint` with the path to a checkpoint in the same output directory.

## Evaluation

### Codabench

Audio Test and Video Test are open for registration and submissions. Both Public Dev leaderboards continue to accept submissions and rank participants by their best **Joint F1**.

| Track | Public Dev leaderboard | Dev samples | Test leaderboard |
|---|---|---:|---|
| Audio | [Audio Dev](https://www.codabench.org/competitions/18747/) | 1,200 | [Audio Test](https://www.codabench.org/competitions/18789/) |
| Video | [Video Dev](https://www.codabench.org/competitions/18748/) | 1,000 | [Video Test](https://www.codabench.org/competitions/18790/) |

**Registration email requirement.** For both Audio and Video, your Codabench account must use the same email address you provided when registering for the HEARTBEAT Challenge. The organizers will decline requests if the addresses do not match.

1. **Register.** Sign in to Codabench and open the competition you want to enter. Under **My Submissions**, accept the competition terms and select **Register**. The organizers review each request. Register separately for each Dev or Test competition you wish to enter.
2. **Prepare predictions.** For Dev, use the example in the Dev starting kit under **Get Started → Files**. For Test, use the commands below. Include each ID from the selected track and split exactly once, with the start time, end time and model output for each chunk.
3. **Submit to the corresponding Dev or Test leaderboard.** Upload a ZIP under **My Submissions** with a single UTF-8 file at its root, named `predictions.jsonl` or `predictions.txt`. Both use JSON Lines. Codabench runs the organizer’s scorer, including text judging where required. You can submit up to **three times per UTC day per competition**. Once the status is **Finished**, open **Results** to see the leaderboard.

### Download Test inputs

Run from `Track 2`. Audio has 938 examples and Video has 1,000.

```bash
python -m pip install -r ../requirements-data.txt
python ../data.py --track 2 --task task2_audio --split test --output-dir downloads/audio_test
python ../data.py --track 2 --task task1_video --split test --output-dir downloads/video_test
```

Each output directory contains `export/parquet/track2/<task>/test/00000/data.parquet` with IDs, media and timed questions. Test answers are withheld. Submit predictions on Codabench using the original IDs.

To reuse existing Hugging Face `.bin` files, keep their filenames and place them under `packed/data/HEARTBEAT_Challenge/track2/<task>/test/` inside the corresponding output directory. The tool verifies them before reuse.

### Local evaluation

From `Track 2/`, run the command for your task. It downloads the public Dev split, runs streaming inference with your trained LoRA adapter and scores the predictions.

Audio and Video both use DeepSeek Flash (`deepseek-flash`) to judge content. Only time-matched responses that require a text judgment are sent to the API. Set your DeepSeek API key once before running either task locally.

```bash
export DEEPSEEK_API_KEY="YOUR_DEEPSEEK_API_KEY"
```

**Audio · Venus Audio**

```bash
python -m eval --task audio --adapter outputs/venus_audio
```

**Video · Venus Omni**

```bash
python -m eval --task video --adapter outputs/venus_omni
```

Pass `--parquet-dir PATH` to use an existing Dev partition, `--limit 5` for a short run, or `--output DIR` to select a run directory. To resume an interrupted run, repeat the command with `--resume`.

Read `eval_outputs/<task>/metrics.json` for scores and `metrics.cases.json` for per-sample results.

### Scoring rules

#### Time matching

Audio and Video use the same timeline. Scoring starts with the first chunk whose start time reaches the question time. The scorer joins text fragments into an answer and timestamps it at the **start of its first nonempty text chunk**. Set `end_of_turn: true` when each answer ends, including when the closing chunk has empty text. A gap of more than 2 seconds between the starts of successive nonempty text chunks also separates answers.

The scorer matches answers and reference events within **±3 seconds**, taking the closest pair first. Each answer and each event can be matched once. Content is evaluated after the pairs are fixed. For LLM-scored tasks, the text judge reads the question, reference answer and complete submitted answer. Paraphrases and verbatim answers go through the same check.

#### Audio

Public Dev contains **1,200 samples and 1,447 reference events** across Sound, Speech, Music and Mixed. Every L1 task uses timing alone. For L2 and L3, each sample’s scoring configuration selects the method. Participants submit their chunk outputs. The table groups public Dev samples by level and scoring method.

| Level | Task | Dev samples | Scoring method | What earns credit |
|---|---|---:|---|---|
| L1 | Acoustic cue detection | 557 | Timing only | Respond when the specified sound occurs. For a first-bark alert, a response matched to the first bark earns credit. |
| L2 | Conditional alert | 157 | Timing only | Respond when the specified condition holds, such as when the music stops. |
| L2 | Report an event, speech content or a relationship between cues | 322 | LLM, 1–5 | Report what the question asks about. “A tire screech was followed by a crash” identifies both sounds and their order. |
| L3 | Alert on a change in context | 34 | Timing only | Respond at the requested change, such as when the full drum beat resumes after a breakdown. |
| L3 | Rule-scored count | 37 | Numeric match | Report the running total. The scorer extracts one unambiguous nonnegative integer and compares it with the event’s target. For the second censor beep, `2`, “the second beep” and “第二声” are valid. |
| L3 | Answer using context | 93 | LLM, 1–5 | Convey the key information in the reference. When asked to relay an interviewee’s answer, wait for the relevant words and report what the interviewee said. |

Audio LLM judgments pass at **3/5**. A rule-scored count can be given directly in the response text. The scorer also supports predefined labels and their aliases. For those tasks, the baseline supplies the label choices through `answer_format`. All rule-scored samples on public Dev use the count rule.

#### Video

Public Dev contains **1,000 samples and 3,354 reference events**. Dev and Test use the same scoring rules for all nine tasks. The baseline presents the original Video question. Models can answer naturally in English or Chinese without an additional `answer_format` field.

| Level | Task | Dev samples | Scoring method | What earns credit |
|---|---|---:|---|---|
| L1 | Instant event alert | 124 | Timing only | Respond when the requested event occurs, such as when someone tells Chloe to stop. |
| L1 | Explicit target grounding | 111 | LLM, 1 or 5 | Locate the requested target on the 3×3 grid. “In the middle of the frame” and “画面中央” both identify `center`. |
| L1 | Snapshot counting | 126 | LLM, 1 or 5 | Count the requested objects at the trigger. In “At gate 3 there are two buses,” the bus count is 2. |
| L1 | Realtime state monitoring | 91 | LLM, 1–5 | Identify the subject’s new state and respect the requested direction. For a bed changing into a sofa, “It’s a sofa now” can earn credit. Reversing the transition fails. The judge consults the optional `state_to` hint only when the question and reference leave the new state unclear. |
| L2 | Semantic condition alert | 121 | Timing only | Respond when the specified condition holds, such as when a speaker describes how a company supports its veteran employees. |
| L2 | Cumulative counting | 121 | LLM, 1 or 5 | Report the total number of occurrences so far, e.g., “That’s the sixth mention of tomato.” |
| L2 | Event narration | 92 | LLM, 1–5 | Describe what happens at the matched event, including details the question requests, such as an action or accompanying speech. |
| L3 | Deduplicated counting | 103 | LLM, 1 or 5 | Report the number of distinct entities seen so far, e.g., “That’s the third distinct person.” A repeat appearance does not increase the count. |
| L3 | Sequential step instruction | 111 | LLM, 1–5 | Give the current instruction at the corresponding step. For example, when waterproofing a sleeping bag, tell the user to line the stuff sack with a garbage bag. |

Video grounding and counting receive **5 for a match** and **1 for a miss**. The grid rows, from left to right, are `top-left`, `top-center`, `top-right` / `center-left`, `center`, `center-right` / `bottom-left`, `bottom-center`, `bottom-right`. State monitoring, event narration and step instructions pass at **3/5**.

Counts can use digits, English or Chinese number words, or clear ordinals. The judge checks which quantity the answer reports. For cumulative and deduplicated counts, an explicit total in the reference takes precedence. When the reference only describes the event, a faithful description of that event or the associated annotated count can earn credit. An incorrect total or a contradictory claim fails.

#### Metrics and aggregation

| Metric | Which pairs count as hits |
|---|---|
| Time F1 | Answers matched to reference events within ±3 seconds. |
| Joint F1 (primary) | Time-matched pairs that also pass the task’s content check. Timing-only pairs qualify on timing alone. |
| Joint F1 (no early) | Joint hits where the answer starts at or after the reference trigger. |

An extra answer counts as a false positive and a missed event as a false negative. A time match with incorrect content counts as both for Joint F1. For each metric, the scorer pools events within each group, computes its F1, then averages the group scores with equal weight. The groups are the three levels for Audio and the nine tasks for Video.

To score the [example references](examples/references.jsonl) and [predictions](examples/predictions.jsonl), first obtain a judgment for the Video grounding example using the DeepSeek API key above.

```bash
python -m eval.judge --references examples/references.jsonl --predictions examples/predictions.jsonl \
  --output eval_outputs/example/judge
python -m eval.score --references examples/references.jsonl --predictions examples/predictions.jsonl --judgments eval_outputs/example/judge/judgments.jsonl --output eval_outputs/example/metrics.json
```

## License

The code is licensed under [Apache-2.0](../LICENSE). Model weights and datasets retain their respective licenses. Third-party attribution is provided in [NOTICE](../NOTICE).
