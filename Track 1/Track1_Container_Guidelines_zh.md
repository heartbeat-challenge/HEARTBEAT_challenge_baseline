# HEARTBEAT Challenge 2027 · Track I 容器准备指南

[English](Track1_Container_Guidelines.md) | 简体中文

最终容器提交截止日期 — 2026 年 12 月 29 日 · [官方赛程与规则](https://heartbeat-challenge.github.io/)

请准备一个 Docker 镜像，用于复现你希望主办方核验的 **Task 1（离线评测）** 或 **Task 2（在线评测）** Test 提交结果。如果同时参加了两个任务，请分别为每个任务提供独立的运行命令与 Codabench 提交 ID；如同一镜像支持两个任务，可共用同一个镜像。

**提交说明。** [Task 1 Offline Test](https://www.codabench.org/competitions/18878/) 与 [Task 2 Online Test](https://www.codabench.org/competitions/18880/) 仍仅用于上传预测结果 ZIP 包。请提前准备好待传输的镜像；具体上传地址、精确截止时间与时区，以及单系统资源限额将另行通知。

## 1. 准备镜像

构建一个自包含的 Docker 镜像，内含推理代码、分词器、预处理工具和音频处理库（如 `ffmpeg`、`libsndfile`）、运行时依赖，以及生成所选提交时使用的完整配置。

| 环境项 | 规格说明 |
|---|---|
| 平台架构 | Linux `linux/amd64`（在 ARM 主机构建时请加 `--platform linux/amd64`） |
| GPU 硬件 | NVIDIA A100 80GB（Ampere，`sm_80`）；评测平台总计 8 张 A100 80GB（单系统配额待公布） |
| CUDA 与运行时 | 镜像内包含与宿主机 NVIDIA 驱动兼容的用户态 CUDA 库及编译扩展，请勿将宿主机驱动打包到镜像中；遵守 `CUDA_VISIBLE_DEVICES` |
| 网络环境 | 全离线运行（`--network none`）；运行期禁止下载文件或调用外部 API |
| 目录挂载 | 建议将 `/input` 和可选的 `/weights` 以只读方式挂载（`:ro`），将结果写入 `/output`，临时文件写入 `/tmp` |

Track I 官方基线环境为 Python 3.12、PyTorch 2.8.0（Task 2 ASR 使用 `qwen-asr==0.0.6`），仅供参考，欢迎使用其他兼容环境。请固定依赖版本并确保镜像在干净环境下可直接启动。

官方基线所用参考模型版本如下（参赛者可使用符合官方规则的其他开源模型）：

| 组件 | 仓库 | 版本（Revision） |
|---|---|---|
| Realtime-Venus-Audio | `inclusionAI/Realtime-Venus` | `a1d95d3ac61416c8db34736b152241396850a6ed` |
| Task 2 ASR | `Qwen/Qwen3-ASR-1.7B` | `7278e1e70fe206f11671096ffdd38061171dd6e5` |
| Task 2 强制对齐 | `Qwen/Qwen3-ForcedAligner-0.6B` | `c7cbfc2048c462b0d63a45797104fc9db3ad62b7` |

**权重与离线执行。** 允许再分发时，请将模型权重、Adapter、自定义代码及参考音频打包到镜像中；否则请写明精确版本与 `/weights:ro` 只读挂载方式。建议设置 `HF_HUB_OFFLINE=1` 和 `TRANSFORMERS_OFFLINE=1`，或严格从本地路径加载。

Task 2 须直接生成语音输出。若后处理使用本地 ASR 或强制对齐提取带时间戳文本，请将相关依赖与权重打包到镜像中或注明离线挂载方式。如推理与后处理使用两个独立 Python 环境，请全部打包到镜像中并由单条运行命令自动串联。

**运行接口。** 每个任务提供一条非交互运行命令，运行成功时退出码为 `0`。请勿依赖 `--privileged`、宿主机网络或交互式 TTY；如需 `--shm-size` 或额外环境变量，请在 README 中注明。

**镜像打包与运行规范。** 请固定镜像标签（避免使用 `:latest`），严禁在镜像及其分层中包含密钥、私有数据、缓存预测结果或评测标签，并记录镜像摘要（digest）或归档文件 SHA-256。评分由主办方统一执行，镜像仅负责生成预测结果（Task 2 还须同时保存输出音频与交互日志）。

```bash
# 可选：将镜像导出为 tar 归档文件，并验证 SHA-256 校验和。
docker save -o heartbeat-team-v1.tar heartbeat-team:v1
sha256sum heartbeat-team-v1.tar > heartbeat-team-v1.tar.sha256
sha256sum -c heartbeat-team-v1.tar.sha256
```

## 2. 复现推理流程

从 Hugging Face 下载 [Track I Test 输入数据](https://huggingface.co/inclusionAI/Realtime-Venus/tree/main/data/HEARTBEAT_Challenge/track1/test)。两个任务均提供 WAV 音频和 UTF-8 编码的 JSONL 清单文件。注意：Test 数据所在版本（`4446d79a…`）与上方 `Realtime-Venus-Audio` 权重版本（`a1d95d3a…`）不同，请勿混用。

以下为建议的本地测试接口示例。请将示例镜像标签替换为你的镜像；若路径或参数不同，请在 README 中写明实际运行命令。

### Task 1 · 离线评测

按 `Task1/manifest.jsonl` 逐条独立处理每个样本，通过 `input_audio` 读取 `audio/` 下对应的 16 kHz WAV 文件。请原样保留 `instruction`、`question` 及 `choices` 中的四个选项（`A`–`D`）。允许自定义提示模板或系统提示词，但整个 Task 1 须使用同一套固定配置，不得按样本或题型切换提示词。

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

参考：[Task 1 Test 数据](https://huggingface.co/inclusionAI/Realtime-Venus/tree/main/data/HEARTBEAT_Challenge/track1/test/Task1) · [Task 1 基线指南](https://github.com/heartbeat-challenge/HEARTBEAT_challenge_baseline/blob/main/Track%201/Task_1/README_zh.md)

### Task 2 · 在线评测

以全双工流式方式运行 **Static** 和 **Dynamic** 两个子集，仅使用截至当前时刻已接收的输入音频。允许自定义系统提示词，但整个 Task 2 须使用同一个固定系统提示词（仅在 Dynamic 样本中注入提供的 `history.json`），不得按事件类别或样本 ID 切换提示词。

- **Static（`static/manifest.jsonl`）：** 按原样流式输入 24 kHz 的 `input.wav`（`history_supplied_to_model: false`）。交互事件（`cut`、`backchannel`、`background_speech`）已按固定时间戳预混入音频中，勿重复注入或额外添加对话历史。
- **Dynamic（`dynamic/manifest.jsonl`）：** 加载提供的 `history.json` 并流式输入 24 kHz 的 `current_user.wav`。对含 `event.wav` 的样本，严格按 `dynamic_spec`（片段起止、最短已播时长、最短待播放音频时长、等待超时与事件后时长）执行，仅在助手语音**实际处于播放状态**时动态注入事件，并将实际注入时刻记录为 `event_delivery_s`。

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

参考：[Task 2 Test 数据](https://huggingface.co/inclusionAI/Realtime-Venus/tree/main/data/HEARTBEAT_Challenge/track1/test/Task2) · [Task 2 基线指南](https://github.com/heartbeat-challenge/HEARTBEAT_challenge_baseline/blob/main/Track%201/Task_2/README_zh.md)

上述示例允许容器使用本机所有可用 GPU。正式评测时的 GPU 配额将另行公布。

## 3. 检查输出文件

输出 UTF-8 编码的 JSON Lines（每条原始 Test ID 一行），原样保留所有 `sample_id`，每个 ID 仅出现一次。

### Task 1 · 离线评测

输出覆盖全部 **1,000** 条样本（`00001`–`01000`）的 `predictions.jsonl`，保留前导零，每条给出单个大写选项字母（`A`、`B`、`C` 或 `D`）。（Codabench 亦兼容 `predictions.csv`。）

```json
{"sample_id":"00001","prediction":"B"}
```

### Task 2 · 在线评测

分别输出覆盖全部 **1,000** 条 `Static_*` 的 `static.jsonl` 与全部 **1,000** 条 `Dynamic_*` 的 `dynamic.jsonl`（各含 500 条中文与 500 条英文），或合并为一个包含全部 2,000 条样本的 `predictions.jsonl`。

每条记录须包含 `sample_id` 和按时间顺序排列的助手语音片段列表 `segments`。每个片段包含 `start_s`、`end_s` 和 `text`。起止时间均以秒为单位，使用从 `0.0` 开始的同一会话时间轴。若助手未输出语音，则填写 `"segments": []`。

Dynamic 预测示例（占位 ID）：

```json
{"sample_id":"Dynamic_EN_00000","segments":[{"start_s":8.45,"end_s":11.72,"text":"You can start by checking the router settings."}],"event_delivery_s":11.28}
```

- **Dynamic 的 `event_delivery_s`：** 填写同一时间轴上的实际事件注入时刻（秒）；若该样本无事件或未在 `arm_timeout_s` 超时前触发，填 `null`。
- **Static 的 `event_delivery_s`：** 可省略或填 `null`，评分程序会自动采用参考事件起始时刻。

**核验用音频与交互日志。** 请与预测文件一并保存生成的助手 WAV 音频及逐样本交互日志，按 `sample_id` 对应，保留足以核验语音播放与事件注入的时间信息（如适用，一并保存动态注入后的实际输入音频）。容器内 `/output/`（对应宿主机 `output/task2/`）建议目录结构如下：

```text
/output/
├── static.jsonl
├── dynamic.jsonl
├── audio/          # 按 sample_id 命名的助手生成 WAV 音频
└── logs/           # 逐样本时间与交互日志（如 run.json）
```

上传至 Codabench 的 ZIP 仅包含预测 JSONL 文件，生成音频与交互日志请勿包含在 ZIP 包中，保留供主办方容器核验使用。

请将复现生成的预测结果与所选 Codabench 提交进行比对，并说明因非确定性推理导致的合理差异。详见 [Track I 提交与评分指南](https://github.com/heartbeat-challenge/HEARTBEAT_challenge_baseline/blob/main/Track%201/README_zh.md#codabench)。

## 4. 附一份简短 README

请为每个参赛任务复制并填写以下清单：

```text
团队名称与 Codabench 用户名：
参赛任务（Task 1 离线评测 / Task 2 在线评测）与 Test 提交 ID：
镜像标签与镜像摘要（digest）或归档文件 SHA-256：
镜像加载说明：
容器平台与 CUDA 运行时版本：
基础模型仓库 ID 与完整版本 SHA：
自定义模型权重 / Adapter 位置、挂载方式及 SHA-256 校验和（如适用）：
完整推理命令：
所需 Docker 参数（如 --shm-size）、环境变量及额外挂载：
输入与输出路径：
解码参数与随机种子：
仅 Task 2 — 流式参数、时间基准（媒体时钟 / 播放时钟）与动态事件注入策略：
仅 Task 2 — 生成音频与交互日志路径（含音频格式与采样率）：
仅 Task 2 — 本地 ASR / 强制对齐模型 ID、完整版本 SHA 及挂载说明（如适用）：
GPU 型号、数量、单卡峰值显存、内存与磁盘占用：
镜像体积、外部挂载权重大小与临时磁盘峰值占用：
完整 Test 集预计运行耗时：
与原提交预测结果的预期差异说明（如有）：
```

交付前，请使用**空输出目录**运行文档中记录的完整命令，确认无需人工干预即可从零生成新的预测结果（Task 2 还须生成对应的音频与日志）。
