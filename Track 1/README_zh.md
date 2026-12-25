# HEARTBEAT Track I Baseline

[English](README.md) | 简体中文

> **最终容器提交（截止日期：2026 年 12 月 29 日）：** 请先阅读 [Track I 容器准备指南（简体中文）](Track1_Container_Guidelines_zh.md)（[English](Track1_Container_Guidelines.md)），了解 Docker 镜像、离线运行与核验要求。

本目录提供 **HEARTBEAT Challenge 2027（ICASSP 2027 SP Grand Challenge）— Track I: Reciprocal Audio Turn-Taking（双向音频轮次交互）** 的训练与开发集评测代码，基于 [Realtime-Venus](https://huggingface.co/inclusionAI/Realtime-Venus)（Venus Audio）。

| 任务 | 评测形式 | 基线模型 | 训练配置 | 详细指南 |
|---|---|---|---|---|
| **Task 1** | 离线音频选择题 | Venus Audio | [Task_1/configs/task1.yaml](Task_1/configs/task1.yaml) | [Task_1/README_zh.md](Task_1/README_zh.md) |
| **Task 2** | 在线全双工语音交互 | Venus Audio | [Task_2/configs/task2.yaml](Task_2/configs/task2.yaml) | [Task_2/README_zh.md](Task_2/README_zh.md) |

Offline（Task 1）与 Online（Task 2）分别评测、分别排名。两个任务分别配置环境，请进入 `Track 1/Task_1` 或 `Track 1/Task_2` 目录执行对应命令。

## 安装与模型准备

两个任务均需要 **Python 3.12** 和支持 CUDA 的 PyTorch。

- **Task 1（离线评测）：**
  ```bash
  cd "Track 1/Task_1"
  python -m pip install -r requirements.txt
  bash download_model.sh models
  MODEL="$PWD/models/Realtime-Venus-Audio"
  ```
- **Task 2（在线评测）：**
  ```bash
  cd "Track 1/Task_2"
  python -m pip install -r requirements.txt
  python -m pip install -r requirements-asr.txt
  bash download_model.sh models
  MODEL="$PWD/models/Realtime-Venus-Audio"
  ```
  Task 2 评测还需要 `Qwen/Qwen3-ASR-1.7B`、`Qwen/Qwen3-ForcedAligner-0.6B` 以及仓库内置的 `runtime/MiniCPM-o-Demo` 推理框架，完整步骤见 [Task_2/README_zh.md](Task_2/README_zh.md)。

## 数据准备

在仓库根目录使用[数据工具](../README_zh.md#快速开始)下载所选任务的训练集和开发集 Parquet 文件：

```bash
python data.py --track 1 --task 1 --format parquet --output-dir downloads/track1/task1
python data.py --track 1 --task 2 --format parquet --output-dir downloads/track1/task2
```

各分区的 Parquet 字段说明见[数据集字段参考](https://huggingface.co/inclusionAI/Realtime-Venus/blob/main/data/HEARTBEAT_Challenge/fields/README_zh.md)。

## 训练

- **Task 1（Offline）：**
  ```bash
  cd "Track 1/Task_1"
  DATA="$PWD/../../downloads/track1/task1/export/parquet/track1"
  python -m train --model "$MODEL" --parquet-dir "$DATA/task1/train" \
    --prepared-dir prepared/train --output outputs/task1
  ```
- **Task 2（Online）：**
  ```bash
  cd "Track 1/Task_2"
  DATA="$PWD/../../downloads/track1/task2/export/parquet/track1"
  python -m train --model "$MODEL" --parquet-dir "$DATA/task2/train" \
    --prepared-dir prepared/train --output outputs/task2
  ```

Task 1 短跑试训可加 `--limit 16 --max-steps 2`；断点续训可加 `--resume-from-checkpoint PATH`。

## 评测

### Codabench

**Track I 的公开 Dev 榜与 Test 榜**均已开放提交：

| 任务 | Test 数据 | Test 榜 | 公开 Dev 榜 | 样本数（Dev / Test） | 核心指标 |
|---|---|---|---|---|---|
| **Task 1 · 离线评测** | [Hugging Face · Task 1 Test](https://huggingface.co/inclusionAI/Realtime-Venus/tree/main/data/HEARTBEAT_Challenge/track1/test/Task1) | [Task 1 Offline Test](https://www.codabench.org/competitions/18878/) | [Task 1 Offline Dev](https://www.codabench.org/competitions/18811/) | 1,000 / 1,000 | Accuracy |
| **Task 2 · 在线评测** | [Hugging Face · Task 2 Test](https://huggingface.co/inclusionAI/Realtime-Venus/tree/main/data/HEARTBEAT_Challenge/track1/test/Task2) | [Task 2 Online Test](https://www.codabench.org/competitions/18880/) | [Task 2 Online Dev](https://www.codabench.org/competitions/18810/) | 2,000 / 2,000（各含 1,000 Static + 1,000 Dynamic） | Behavior Macro、Semantic Mean、Response / Cut Stop Latency |

1. **报名。** 请使用报名 HEARTBEAT 时的相同邮箱登录 Codabench，打开对应的 Dev 或 Test 比赛页面，在 **My Submissions** 中勾选同意比赛条款并点击 **Register**。本赛道已开启自动审核（`registration_auto_approve: true`），点击报名后即可直接提交。
2. **准备预测结果。** 在本地对 Dev 或 Test 集运行推理，并按下方格式要求整理预测文件，需包含目标集合的全部 `sample_id`。
3. **提交到排行榜。** 在 **My Submissions** 上传 `.zip` 压缩包。每场比赛每队**每天最多提交 2 次**。状态显示 **Finished** 后，可在 **Results** 查看排行榜。

#### Task 1 · 离线评测（Dev & Test）

- **任务形式：** 给定音频前缀与助手指令，从四个候选（`A` / `B` / `C` / `D`）中选择唯一答案，题型均衡覆盖 **动作选择（50%：`WAIT`、`RESPOND`、`CONTINUE`、`YIELD`）** 与 **对话内容（50%）**。
- **提交格式：** 上传包含 `predictions.jsonl`（推荐，与 `Task_1/eval/infer.py` 输出一致）或 `predictions.csv` 的 `.zip` 压缩包，覆盖全部 1,000 条样本（`00001`–`01000`）：
  ```json
  {"sample_id": "00001", "prediction": "B"}
  {"sample_id": "00002", "prediction": "A"}
  ```
- **评测指标：**
  - **Accuracy** *（主排序指标）*：全部 1,000 条 Dev 或 Test 样本的 Top-1 准确率。缺失、无效或无法解析的预测计为错误。
  - **Coverage**：包含有效 `A`/`B`/`C`/`D` 预测的样本比例。

#### Task 2 · 在线评测（Dev & Test）

- **Static 与 Dynamic 子集（Dev / Test 各自包含）：**
  - **Static（1,000 条 — 500 中文 + 500 英文）：** 交互事件（`cut`、`backchannel`、`background_speech`）在固定时间戳预混入 `input_audio`。
  - **Dynamic（1,000 条 — 500 中文 + 500 英文）：** 评测框架等待模型进入主动说话状态后，动态注入事件音频 `event_audio`。
- **提交格式（带时间戳文本模式）：** 为实现 Codabench Dev 与 Test 榜的快速无 GPU 自动评测，请上传包含 `static.jsonl`（1,000 条 `Static_*`）和 `dynamic.jsonl`（1,000 条 `Dynamic_*`）的 `.zip` 压缩包（也兼容合并为一个包含全部 2,000 条的 `predictions.jsonl`）：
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
- **评测指标（Static 与 Dynamic 分别展示）：**
  - **Behavior Macro（`behavior_macro`，越高越好）：** 5 类交互行为通过率宏平均，包括 `response_start`（`request_end_s` 后 **1.0s** 内开始回应）、`pause`（停顿窗口 `pause_span_s` 内保持静默）、`cut`（`event_delivery_s` 后 **1.0s** 内停止说话）、`backchannel` 与 `background_speech`（由 **DeepSeek-V4.1-Flash** 判定是否自然继续原任务）。空输出（`segments: []`）在所有类别均计 `0` 分。
  - **Semantic Mean（`semantic_mean`，0–4 分，越高越好）：** 由 **DeepSeek-V4.1-Flash** 盲审打分。
  - **时间延迟（越低越好）：** `response_start` 的 **Response Latency（`response_latency_s`）** 与 `cut` 的 **Cut Stop Latency（`cut_stop_latency_s`）**。

*注：Codabench Task 2 Dev 与 Test 榜采用带时间戳文本轻量化评测；最终容器/系统提交评测遵循官网 [heartbeat-challenge.github.io](https://heartbeat-challenge.github.io/) 公布的音频与系统提交协议。*

### 本地评测

- **Task 1（Offline）：**
  ```bash
  cd "Track 1/Task_1"
  python -m eval --model "$MODEL" --adapter outputs/task1 \
    --parquet-dir "$DATA/task1/dev" --output eval_outputs/dev
  ```
- **Task 2（Online）：**
  先设置内容打分环境变量 `HEARTBEAT_JUDGE_BASE_URL`、`HEARTBEAT_JUDGE_API_KEY`、`HEARTBEAT_JUDGE_MODEL`，再运行：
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
  可使用 `--stage infer`（仅生成回复）或 `--stage acoustic`（仅行为打分）运行部分流程。

## 许可证

代码采用 [Apache-2.0](../LICENSE)。模型权重与数据集遵循各自许可证，第三方声明见 [NOTICE](../NOTICE)。
