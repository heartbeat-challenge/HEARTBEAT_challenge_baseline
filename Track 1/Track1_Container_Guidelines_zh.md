# HEARTBEAT Challenge 2027 · Track I 容器准备指南

[English](Track1_Container_Guidelines.md) | 简体中文

**最终容器提交截止日期 — 2026 年 12 月 29 日** · [官方赛程与规则](https://heartbeat-challenge.github.io/)

请准备一个 Docker 镜像，用来复现你希望主办方核验的 **Task 1（离线评测）** 或 **Task 2（在线评测）** Test 提交结果。如果两个任务都参加了，请分别提供各自的运行命令和 Codabench 提交 ID（两个任务可以共用同一个镜像）。

**提交说明。** [Task 1 Offline Test](https://www.codabench.org/competitions/18878/) 和 [Task 2 Online Test](https://www.codabench.org/competitions/18880/) 依然只用来上传预测结果的 ZIP 包。请在截止日期前将最终 Docker 镜像推送到 [Docker Hub](https://hub.docker.com/)，并在提交给组委会的 README 中注明镜像地址和版本标签。具体截止时间、时区和资源限制将另行通知。

## 1. 准备镜像

把跑推理所需的全部东西都装进 Docker 镜像里：推理代码、分词器、音频处理库（如 `ffmpeg`、`libsndfile`）、Python 依赖，以及你选定那次提交对应的完整配置。

| 项目 | 需要注意的地方 |
|---|---|
| 系统架构 | Linux `linux/amd64`（如果是在 Mac Apple Silicon / ARM 机器上构建，请加上 `--platform linux/amd64`） |
| 显卡环境 | 需兼容 NVIDIA A100 80GB（Ampere，`sm_80`）；评测机器共 8 张 A100 80GB（每队分配卡数另行通知） |
| CUDA | 镜像里装好代码所需的 CUDA 库和编译扩展即可，不要打包宿主机显卡驱动；按 `CUDA_VISIBLE_DEVICES` 用卡，别写死卡号 |
| 网络 | 必须能完全离线运行（`--network none`），跑推理时不联网、不下载、不调外部 API |
| 目录挂载 | 建议 `/input`（和可选的 `/weights`）只读挂载（`:ro`），结果写到 `/output`，临时文件写到 `/tmp` |

依赖版本尽量锁死，并确认镜像从零启动能直接跑通。（基线依赖和参考模型版本见 [Task 1](https://github.com/heartbeat-challenge/HEARTBEAT_challenge_baseline/blob/main/Track%201/Task_1/README_zh.md) 和 [Task 2](https://github.com/heartbeat-challenge/HEARTBEAT_challenge_baseline/blob/main/Track%201/Task_2/README_zh.md) 基线指南；也欢迎使用其他符合比赛规则的开源模型和环境。）

- **权重与离线运行：** 如果协议允许，直接把模型权重、LoRA、自定义代码和参考音频打进镜像；如果不能打进去，写清楚模型名称/具体版本和挂载路径（比如 `/weights:ro`）。建议加上 `HF_HUB_OFFLINE=1` 和 `TRANSFORMERS_OFFLINE=1`，或直接从本地路径加载。
- **Task 2 语音与后处理：** 模型必须直接输出语音。如果后面还用本地 ASR 或强制对齐把语音转成带时间戳的文字，相关模型和依赖也要打进镜像（或写明离线挂载方式）；如果推理和 ASR 用了两个不同的 Python 环境，都放进镜像里，并用一条命令自动串联跑完。
- **运行规范：** 每个任务只给一条非交互命令，正常跑完返回退出码 `0`（不要用 `--privileged` 或交互式终端；如需 `--shm-size` 或环境变量，在 README 里写明）。给镜像起一个明确的版本号（如 `heartbeat-team:v1`，别用 `:latest`），不要把 API Key、私有数据、缓存结果或测试标签打进镜像。评分由主办方统一跑，镜像只需要生成预测结果（Task 2 还要保存输出音频和日志）。

## 2. 复现推理流程

从 [Task 1 Test 数据](https://huggingface.co/inclusionAI/Realtime-Venus/tree/main/data/HEARTBEAT_Challenge/track1/test/Task1) 和 [Task 2 Test 数据](https://huggingface.co/inclusionAI/Realtime-Venus/tree/main/data/HEARTBEAT_Challenge/track1/test/Task2) 获取官方测试输入。下面是**建议的本地运行方式**——把镜像名换成你自己的即可；如果你的路径或参数不同，在 README 里写明实际命令就行。

### Task 1 · 离线评测

按 `manifest.jsonl` 逐条独立处理每条样本和对应音频（`input_audio`），不要改动原本的 `instruction`、`question` 和四个选项（`A`–`D`）。可以自定义提示词模板或系统提示词，但整个 Task 1 必须用同一套固定配置，不要按样本或题型切换。

```bash
mkdir -p output/task1
docker run --rm --gpus all --network none \
  -v "$PWD/Task1:/input:ro" \
  -v "$PWD/output/task1:/output" \
  heartbeat-team:v1 --task 1 --input /input/manifest.jsonl \
  --output /output/predictions.jsonl
```

### Task 2 · 在线评测

同时跑 **Static**（`static/manifest.jsonl`）和 **Dynamic**（`dynamic/manifest.jsonl`）两个子集。按流式全双工方式边听边回，只能用当前时刻之前已经输入的音频，不能偷看后面的内容。整个 Task 2 使用同一个固定系统提示词（只有 Dynamic 样本会加载 `history.json`），不要按事件类别或样本 ID 切换。

- **Static：** 直接流式输入 `input.wav`（`history_supplied_to_model: false`），打断/附和等事件已经提前混在音频里了。
- **Dynamic：** 先加载 `history.json`，再流式输入 `current_user.wav`。带 `event.wav` 的样本要按 `dynamic_spec` 在模型**正在出声播放**时把事件插进去，并把实际插入时间记成 `event_delivery_s`。

```bash
mkdir -p output/task2
docker run --rm --gpus all --network none \
  -v "$PWD/Task2:/input:ro" \
  -v "$PWD/output/task2:/output" \
  heartbeat-team:v1 --task 2 --input /input \
  --output /output
```

注：示例里的 `--gpus all` 只是跑本机测试用的，不代表正式评测时的卡数配额。

## 3. 检查输出文件

输出 UTF-8 编码的 JSON Lines（每条测试样本一行），`sample_id` 要和原始测试集完全一致，不能漏也不能重复。

- **Task 1（`predictions.jsonl`）：** 包含全部 **1,000** 条样本（`00001`–`01000`，保留前导零），每条填一个大写字母（`A`、`B`、`C` 或 `D`）。（Codabench 也支持 `predictions.csv`。）
  ```json
  {"sample_id":"00001","prediction":"B"}
  ```
- **Task 2（`static.jsonl` 和 `dynamic.jsonl`，或合并为一个 `predictions.jsonl`）：** 包含全部 **1,000** 条 `Static_*` 和 **1,000** 条 `Dynamic_*`（共 2,000 条）。每行包含 `sample_id` 和按时间顺序排好的语音片段 `segments`（每段含 `start_s`、`end_s`、`text`，起止时间单位为秒、从 `0.0` 开始；没说话填 `"segments": []`）。Dynamic 样本的 `event_delivery_s` 填实际插入时间（没事件或超时没触发填 `null`）；Static 可以不填或填 `null`。
  ```json
  {"sample_id":"Dynamic_EN_00000","segments":[{"start_s":8.45,"end_s":11.72,"text":"You can start by checking the router settings."}],"event_delivery_s":11.28}
  ```
- **Task 2 核验用音频与日志：** 除了 JSONL，还要在 `/output/` 下把生成的助手 WAV 音频（如 `/output/audio/`）和逐样本交互/时间日志（如 `/output/logs/`）按 `sample_id` 存下来，方便主办方核对真实播放和事件时机。传到 Codabench 的 ZIP 里只放 JSONL 就行。

把复现出来的预测文件和你在 Codabench 选定的提交对比一下，如果推理有随机性，提前说明可能存在的小幅波动。详见 [Track I 提交与评分指南](https://github.com/heartbeat-challenge/HEARTBEAT_challenge_baseline/blob/main/Track%201/README_zh.md#codabench)。

## 4. 附一份简短 README

每个参赛任务复制并填好下面这份清单就行：

```text
队伍名称、Codabench 用户名、参赛任务（Task 1 / Task 2）及 Test 提交 ID：
Docker Hub 镜像地址（含版本标签）及完整的 docker pull 命令：
基础模型与具体版本（若权重未打进镜像，写明挂载方式）：
完整运行命令（含所需的 --shm-size 或环境变量）：
解码参数与随机种子（如有随机波动可顺带说明）：
仅 Task 2 — 输出 WAV / 日志路径，以及本地 ASR / 对齐模型（如使用）：
所需显卡数量、峰值显存与完整 Test 集预计耗时：
```

交付前，请用**空输出目录**把文档里的命令完整跑一遍，确认不用人工干预就能直接生成全新的预测文件（Task 2 还要同时生成音频和日志）。

## 5. 将镜像推送到 Docker Hub

在 Docker Hub 创建仓库。将下方的 `your-namespace/your-repo` 替换为自己的命名空间和仓库名，将 `heartbeat-team:v1` 替换为已通过复现测试的本地镜像。每个提交版本请使用不同的标签。

```bash
docker login
docker tag heartbeat-team:v1 your-namespace/your-repo:v1
docker push your-namespace/your-repo:v1
docker pull your-namespace/your-repo:v1
```

请把完整的 `docker pull` 命令和对应的 Codabench Test 提交 ID 一起写入 README。提交后请保留该版本，复现结束前不要覆盖标签或删除镜像。若使用私有仓库，请提前确保组委会有拉取权限。请勿在 README 或镜像中包含密码或访问令牌。
