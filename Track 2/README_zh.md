# HEARTBEAT Track 2 Baseline

[English](README.md) | 简体中文

本目录提供 HEARTBEAT Challenge Track 2 的训练与开发集评测代码，基于 [Realtime-Venus](https://huggingface.co/inclusionAI/Realtime-Venus) 对音频和视频任务进行 LoRA 微调。

| 任务 | 模型 | 训练配置 |
|---|---|---|
| Audio | Venus Audio | [audio.yaml](configs/audio.yaml) |
| Video | Venus Omni | [video.yaml](configs/video.yaml) |

[训练代码](train/)负责准备 Parquet 数据和启动微调，[评测代码](eval/)负责流式推理和 Dev 评分。

## 安装

从仓库根目录进入基线目录，安装训练和评测共用的依赖。

```bash
cd "Track 2"
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

安装 [FFmpeg](https://ffmpeg.org/download.html)，确保终端能运行 `ffmpeg` 和 `ffprobe`。

## 模型准备

使用 Venus 下载脚本获取模型：

```bash
VENUS_REVISION=a1d95d3ac61416c8db34736b152241396850a6ed
hf download inclusionAI/Realtime-Venus download_models.py \
  --revision "$VENUS_REVISION" --local-dir models
python models/download_models.py --model audio --local-dir models \
  --revision "$VENUS_REVISION"
```

`--model audio` 下载 Venus Audio，`--model omni` 下载 Venus Omni，`--model all` 下载两者。下载器会将模型及共享的 `config.yaml` 保存到 `models/`。

## 数据准备

在 `Track 2/` 下运行所选任务的命令，将训练集下载并导出为 Parquet。下方训练命令使用相应的导出目录。

**Audio**

```bash
python ../data.py --track 2 --task task2_audio --split train --format parquet --output-dir downloads/audio
```

**Video**

```bash
python ../data.py --track 2 --task task1_video --split train --format parquet --output-dir downloads/video
```

各任务的 Parquet 字段见[数据集字段说明](https://huggingface.co/inclusionAI/Realtime-Venus/blob/main/data/HEARTBEAT_Challenge/fields/README_zh.md)。

## 训练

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

默认使用 8 张 GPU 训练 1 个 epoch，LoRA rank 为 128。训练结果保存在 `--output` 指定目录，包含 LoRA adapter、checkpoint 和训练指标。

使用 `--config` 指定自定义配置；小规模试跑可添加 `--limit 16 --max-steps 2`，并使用新的准备目录和输出目录。断点续训时，使用 `--resume-from-checkpoint` 指定同一输出目录下的 checkpoint。

## 评测

### Codabench

Audio Test 和 Video Test 均已开放报名和提交。两个公开 Dev 榜继续接受提交，各自按选手的最高 **Joint F1** 排名。

| 赛道 | 公开 Dev 榜 | Dev 样本数 | Test 榜 |
|---|---|---:|---|
| Audio | [Audio Dev](https://www.codabench.org/competitions/18747/) | 1,200 | [Audio Test](https://www.codabench.org/competitions/18789/) |
| Video | [Video Dev](https://www.codabench.org/competitions/18748/) | 1,000 | [Video Test](https://www.codabench.org/competitions/18790/) |

**报名邮箱要求。** 无论参加 Audio 还是 Video，你的 Codabench 账号都必须使用报名 HEARTBEAT Challenge 时填写的邮箱。主办方会核对报名记录，邮箱不一致的申请将不予通过。

1. **报名。** 登录 Codabench，打开要参加的比赛，在 **My Submissions** 勾选同意比赛条款，点击 **Register**，等待主办方审核。请为每个要参加的 Dev 或 Test 比赛单独报名。
2. **准备预测文件。** Dev 提交可参考 Dev 比赛页面 **Get Started → Files** 中的示例。Test 数据请用下方命令导出。所选赛道和分集的每个 ID 各占一行，包含各 chunk 的起止时间和模型输出。
3. **提交到对应的 Dev 或 Test 榜。** 在 **My Submissions** 上传 ZIP，压缩包根目录只放一个 UTF-8 文件，命名为 `predictions.jsonl` 或 `predictions.txt`，两者均使用 JSON Lines 格式。平台自动评分，需要文本裁判的题目由主办方统一调用。每位选手在**每场比赛每个 UTC 自然日最多提交 3 次**。状态显示 **Finished** 后，可在 **Results** 查看排行榜。

### 下载 Test 输入

在 `Track 2` 目录下运行。Audio 有 938 条，Video 有 1,000 条。

```bash
python -m pip install -r ../requirements-data.txt
python ../data.py --track 2 --task task2_audio --split test --output-dir downloads/audio_test
python ../data.py --track 2 --task task1_video --split test --output-dir downloads/video_test
```

导出的 Parquet 位于各输出目录的 `export/parquet/track2/<task>/test/00000/data.parquet`，包含 ID、媒体和带时间的问题，不含参考答案。请使用原始 ID 在 Codabench 提交预测。

已下载 Hugging Face 的 `.bin` 文件时，请按原文件名放入对应输出目录下的 `packed/data/HEARTBEAT_Challenge/track2/<task>/test/`。工具会校验并复用文件。

### 本地评测

从 `Track 2/` 运行对应任务的一条命令。程序下载公开 Dev 数据，加载训练好的 LoRA adapter 进行流式推理，按任务自动评分。

Audio 和 Video 均使用 DeepSeek Flash（`deepseek-flash`）作为文本裁判。只有时间匹配成功且需要文本裁判的回答才会调用 API。本地评测两个任务共用一个 DeepSeek API key。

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

已有 Dev Parquet 可加 `--parquet-dir PATH`。用 `--limit 5` 小规模试跑，用 `--output DIR` 选择输出目录。中断后用相同参数加 `--resume` 继续。

总分保存在 `eval_outputs/<task>/metrics.json`，逐样本结果保存在 `metrics.cases.json`。

### 评分规则

#### 时间匹配

Audio 和 Video 使用同一条时间线。从起点达到提问时刻的第一个 chunk 开始，评分器合并同一回答的文本片段，并以**第一个非空文本 chunk 的起点**作为回答时间。每次回答结束时标记 `end_of_turn: true`，即使这个 chunk 的文本为空也生效。相邻非空文本 chunk 的起点相隔超过 2 秒，也会切分回答。

评分器在 **±3 秒**内按时间差从小到大配对。每个回答和每个标注事件最多配对一次。配对确定后，再按下表评内容。需要 LLM 评分时，文本裁判读取问题、参考答案和选手的完整回答。同义转述和与参考原文相同的回答都经过这一流程。

#### Audio

公开 Dev 有 **1,200 题、1,447 个标注事件**，涵盖 Sound、Speech、Music 和 Mixed。L1 全部只评时间。L2、L3 由评分器按每道题的配置选择评分方式，选手只需提交各 chunk 的输出。下表按等级和评分方式列出公开 Dev 的题目。

| 等级 | 任务 | Dev 题数 | 评分方式 | 得分条件与示例 |
|---|---|---:|---|---|
| L1 | 声学线索触发 | 557 | 只评时间 | 在指定声音出现时发出提醒。例如题目要求第一次听到狗叫就提醒，匹配到该次狗叫即得分。 |
| L2 | 条件触发提醒 | 157 | 只评时间 | 在条件满足时提醒。例如音乐停止时发出提醒。 |
| L2 | 回答声音事件、语音内容或线索间的关系 | 322 | LLM，1–5 分 | 回答需说清题目要求的事件。例如“轮胎尖啸后紧接着一声碰撞”说明了两种声音及其先后顺序。 |
| L3 | 满足前后文条件后提醒 | 34 | 只评时间 | 在指定变化发生时提醒。例如鼓点中断后，在完整节拍恢复时发出提醒。 |
| L3 | 规则计数 | 37 | 数值匹配 | 报出截至当前的累计次数，评分器从回答中提取一个明确的非负整数，与本次标注计数比较。第二次消音提示音可答 `2`、“第二声”或 “the second beep”。 |
| L3 | 根据上下文作答 | 93 | LLM，1–5 分 | 准确传达参考答案中的关键信息。例如题目要求转述受访者的回答，要等他说完相关内容，再报告他表达的意思。 |

Audio 的 LLM 评分达到 **3/5** 即通过。计数题可以直接在回答文本中报数。评分器也支持按预设标签或别名匹配，使用这类规则时，基线通过 `answer_format` 向模型提供可选标签。公开 Dev 的规则题全部采用计数。

#### Video

公开 Dev 有 **1,000 题、3,354 个标注事件**。Dev 和 Test 的九类任务使用相同的评分规则。基线直接提供 Video 原题，模型可用中文或英文自然作答，无需额外的 `answer_format` 字段。

| 等级 | 任务 | Dev 题数 | 评分方式 | 得分条件与示例 |
|---|---|---:|---|---|
| L1 | 即时事件提醒 | 124 | 只评时间 | 指定事件发生时提醒。例如有人叫 Chloe 停下时发出提醒。 |
| L1 | 目标定位 | 111 | LLM，1 或 5 分 | 指出目标所在的九宫格区域。“画面中央”和 “in the middle of the frame” 都表示 `center`。 |
| L1 | 快照计数 | 126 | LLM，1 或 5 分 | 报出触发时刻指定对象的数量。例如“3 号门前有两辆公交车”回答的是 2 辆。 |
| L1 | 实时状态变化 | 91 | LLM，1–5 分 | 说清指定主体的新状态和题目要求的变化方向。床变成沙发时，“现在是沙发了”可以得分，方向说反会失分。只有问题和参考描述无法确定新状态时，裁判才参考可选的 `state_to`。 |
| L2 | 语义条件提醒 | 121 | 只评时间 | 当内容满足指定条件时提醒。例如发言人谈到公司如何支持退伍军人时发出提醒。 |
| L2 | 累计计数 | 121 | LLM，1 或 5 分 | 报出截至当前目标事件发生的总次数。例如“这是第六次提到 tomato”。 |
| L2 | 事件叙述 | 92 | LLM，1–5 分 | 描述匹配时刻发生的事件，并包含题目要求的细节，如人物动作或同时听到的话。 |
| L3 | 去重计数 | 103 | LLM，1 或 5 分 | 报出截至当前出现的不同实体数。例如“这是第三位不同的人”，同一人再次出现不增加计数。 |
| L3 | 步骤指导 | 111 | LLM，1–5 分 | 在相应时刻给出当前步骤。例如指导睡袋防水时，说明应把垃圾袋铺在收纳袋内。 |

Video 定位和计数答对给 **5 分**，答错给 **1 分**。九宫格的上排为「左上、上中、右上」，中排为「左中、中央、右中」，下排为「左下、下中、右下」。状态变化、事件叙述和步骤指导达到 **3/5** 即通过。

计数支持阿拉伯数字、中英文数词和明确的序数，按题目所问的数量判断。累计或去重计数以参考答案明确给出的总数为准。参考只描述事件时，准确转述该事件，或给出对应的标注计数，均可得分。给出错误总数或相互矛盾的信息会失分。

#### 指标与汇总

| 指标 | 哪些配对计为命中 |
|---|---|
| Time F1 | 回答与标注事件在 ±3 秒内成功配对。 |
| Joint F1（主指标） | 在上述配对中，通过该任务的内容判断。只评时间的任务直接计为命中。 |
| Joint F1 (no early) | 在 Joint F1 命中的配对中，回答时间等于或晚于标注时间。 |

多报一个回答计一个假阳性，漏掉一个事件计一个假阴性。时间匹配成功但内容错误时，Joint F1 同时计一个假阳性和一个假阴性。每项指标先在各组内汇总事件并计算 F1，再等权平均。Audio 的分组是三个等级，Video 的分组是九类任务。

可用仓库内的[示例参考答案](examples/references.jsonl)和[示例预测](examples/predictions.jsonl)单独试跑评分器。先用上面设置的 DeepSeek API key 为 Video 定位示例生成裁判结果，再计算指标。

```bash
python -m eval.judge --references examples/references.jsonl --predictions examples/predictions.jsonl \
  --output eval_outputs/example/judge
python -m eval.score --references examples/references.jsonl --predictions examples/predictions.jsonl --judgments eval_outputs/example/judge/judgments.jsonl --output eval_outputs/example/metrics.json
```

## 许可证

代码采用 [Apache-2.0](../LICENSE)。模型与数据集遵循各自的许可证，第三方声明见 [NOTICE](../NOTICE)。
