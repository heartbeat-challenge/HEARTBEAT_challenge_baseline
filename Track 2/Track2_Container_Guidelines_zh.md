# HEARTBEAT Challenge 2027 · Track II 容器镜像准备指南

[English](Track2_Container_Guidelines.md) | 简体中文

**最终镜像提交截止日期为 2026 年 12 月 29 日** · [官方日程与比赛规则](https://heartbeat-challenge.github.io/)

请准备一个 Docker 镜像，供组委会复现你指定的 Audio 或 Video Test 提交结果。如果两个子赛道都参加了，请分别提供运行命令和对应的 Codabench 提交 ID。只要镜像支持两个子赛道，就可以共用同一个镜像。

**提交方式**　[Audio Test](https://www.codabench.org/competitions/18789/) 和 [Video Test](https://www.codabench.org/competitions/18790/) 页面仅接收预测结果 ZIP 文件。请在截止日期前将最终 Docker 镜像推送到 [Docker Hub](https://hub.docker.com/)，并在提交给组委会的 README 中注明镜像地址和版本标签。具体截止时间、时区和资源限制将另行通知。

## 1. 准备镜像

- 镜像应包含推理代码、分词器、预处理工具、运行依赖，以及生成所选提交结果时使用的准确配置。请固定镜像版本，并记录Docker Hub 镜像摘要。
- 如果许可证允许再分发，请将模型权重和所有适配器一并打包。否则，请注明准确的模型版本，并说明如何单独挂载权重。请在干净的环境中验证推理过程无需临时下载文件。
- 镜像及其各层均不得包含访问凭据、私有数据、预先计算的预测结果或评测标签。镜像只负责生成预测结果，评分由组委会统一执行。

## 2. 复现流式推理

按时间顺序处理每条音视频，只能使用截至当前 chunk 已经可用的媒体内容。在指定时刻输入该样本的原始问题，保留原文，不得改写、删减或添加内容。选手可以自定义系统提示词（system prompt），但同一子赛道内须使用统一的系统提示词，不得根据子任务、音频类型或任务等级切换提示词。

请按[官方 Test 数据下载说明](https://github.com/heartbeat-challenge/HEARTBEAT_challenge_baseline/blob/main/Track%202/README_zh.md#下载-test-输入)获取 Parquet 文件。以下命令供本地测试参考。如果镜像使用其他路径或参数，请在 README 中提供可直接执行的完整命令。

```bash
# 导出 Audio Test 数据后，在 Track 2 目录下运行。
# 请将示例镜像标签替换为自己的镜像标签。
mkdir -p output/audio
docker run --rm --gpus all --network none \
  -v "$PWD/downloads/audio_test/export/parquet/track2/task2_audio/test:/input:ro" \
  -v "$PWD/output/audio:/output" \
  heartbeat-team:v1 --task audio --input /input/00000/data.parquet \
  --output /output/predictions.jsonl
```

运行 Video 时，请将输入目录改为 `downloads/video_test/export/parquet/track2/task1_video/test`，创建并挂载输出目录 `output/video`，并将任务参数改为 `--task video`。示例中的 `--gpus all` 允许容器访问本机所有可用 GPU，比赛实际分配的 GPU 数量将另行公布。

## 3. 检查输出

请使用 UTF-8 编码的 JSON Lines 格式，每个原始 Test ID 单独占一行。Audio 须覆盖全部 **938 个 ID**，Video 须覆盖全部 **1,000 个 ID**，每个 ID 恰好出现一次。按时间顺序保留所有 chunk，包括聆听期间的 chunk。同一次提交须统一 chunk 时长，每条音视频的最后一个 chunk 可以较短。

以下示例展示一段 4 秒音频的一行预测结果。

```json
{"id":"example_only","chunks":[{"input_start":0,"input_end":2,"text":"","is_listen":true,"end_of_turn":false},{"input_start":2,"input_end":4,"text":"The bell rang.","is_listen":false,"end_of_turn":true}]}
```

请将重新生成的预测结果与指定的 Codabench 提交结果进行比较。如推理过程存在随机性，请说明预期差异。详见 [Track II 提交与评分指南](https://github.com/heartbeat-challenge/HEARTBEAT_challenge_baseline/blob/main/Track%202/README_zh.md#codabench)。

## 4. 附上简短的 README

请为每个参赛子赛道分别复制并填写以下信息。

```text
团队名称及 Codabench 用户名：
子赛道及 Test 提交 ID：
Docker Hub 镜像地址（含版本标签）及完整的 docker pull 命令：
模型权重位置及挂载方法（如适用）：
完整推理命令：
输入和输出路径：
Chunk 时长、解码设置及随机种子：
GPU 型号、数量、单卡显存峰值、内存及磁盘空间需求：
完整 Test 集预计推理时间：
与已提交预测结果的预期差异（如有）：
```

提交前，请使用空的输出目录运行 README 中的命令，确保无需人工干预即可生成新的预测文件。

## 5. 将镜像推送到 Docker Hub

在 Docker Hub 创建仓库。将下方的 `your-namespace/your-repo` 替换为自己的命名空间和仓库名，将 `heartbeat-team:v1` 替换为已通过复现测试的本地镜像。每个提交版本请使用不同的标签。

```bash
docker login
docker tag heartbeat-team:v1 your-namespace/your-repo:v1
docker push your-namespace/your-repo:v1
docker pull your-namespace/your-repo:v1
```

请把完整的 `docker pull` 命令和对应的 Codabench Test 提交 ID 一起写入 README。提交后请保留该版本，复现结束前不要覆盖标签或删除镜像。若使用私有仓库，请提前确保组委会有拉取权限。请勿在 README 或镜像中包含密码或访问令牌。
