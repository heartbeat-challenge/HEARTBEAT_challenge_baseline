# HEARTBEAT Track I Task 2：全双工语音对话

[English](README.md) · [简体中文](README_zh.md)

本目录包含 Task 2 的训练和评测代码。

## 1. 安装环境

需要 Python 3.12 和支持 CUDA 的 PyTorch。

```bash
cd Task2
python -m pip install -r requirements.txt
```

评测还需要安装 ASR 依赖：

```bash
python -m pip install -r requirements-asr.txt
```

## 2. 下载模型

```bash
# 被测模型
bash download_model.sh models
MODEL="$PWD/models/Realtime-Venus-Audio"

# 评测用的语音识别和对齐模型
ASR_ROOT="$PWD/models"
hf download Qwen/Qwen3-ASR-1.7B --revision 7278e1e70fe206f11671096ffdd38061171dd6e5 --local-dir "$ASR_ROOT/asr"
hf download Qwen/Qwen3-ForcedAligner-0.6B --revision c7cbfc2048c462b0d63a45797104fc9db3ad62b7 --local-dir "$ASR_ROOT/aligner"
```

## 3. 推理框架

评测时用到的 MiniCPM-o-Demo 已经放在 `runtime/MiniCPM-o-Demo` 里，不需要再单独下载。

它基于官方仓库 [OpenBMB/MiniCPM-o-Demo](https://github.com/OpenBMB/MiniCPM-o-Demo) 的 `47709a9` 版本，我们在上面加了一个补丁 [patches/minicpm-task2.patch](patches/minicpm-task2.patch)，主要用来支持加载 LoRA 权重。

可以用下面的命令检查文件是否完整：

```bash
DEMO="$PWD/runtime/MiniCPM-o-Demo"
python -m eval.runtime --duplex-repo "$DEMO"
```

如果想自己从官方仓库重新生成一份，运行：

```bash
python scripts/setup_runtime.py /path/to/new/MiniCPM-o-Demo
```

几点说明：

- LoRA 权重需要是标准的 PEFT 格式，也就是包含 `adapter_config.json` 和 `adapter_model.safetensors` 两个文件。暂不支持 DoRA、rsLoRA 和量化模型。
- 评测不会用到模型的 delegate 功能。

## 4. 准备数据

先按照 [Track 1 数据说明](../README_zh.md#数据准备) 下载数据，然后设置数据路径：

```bash
DATA="$PWD/../../downloads/track1/task2/export/parquet/track1"
```

## 5. 训练

```bash
python -m train --model "$MODEL" --parquet-dir "$DATA/task2/train" \
  --prepared-dir prepared/train --output outputs/task2
```

训练参数在 [configs/task2.yaml](configs/task2.yaml) 里。如果训练中断了，可以加 `--resume-from-checkpoint 检查点路径` 接着训。

## 6. 评测

在开发集上评测训练好的模型：

```bash
for subset in static dynamic; do
  python -m eval --subset "$subset" --model "$MODEL" --adapter outputs/task2 \
    --parquet-dir "$DATA/task2/dev/$subset" --output eval_outputs/dev \
    --duplex-repo "$DEMO" --asr-model "$ASR_ROOT/asr" --aligner "$ASR_ROOT/aligner"
done
```

如果你有带标签的测试集：

```bash
for subset in static dynamic; do
  python -m eval --subset "$subset" --model "$MODEL" --adapter outputs/task2 \
    --test-manifest "$TEST/task2/test/$subset/manifest.jsonl" --test-labels "$TEST_LABELS/$subset" \
    --output eval_outputs/test --duplex-repo "$DEMO" \
    --asr-model "$ASR_ROOT/asr" --aligner "$ASR_ROOT/aligner"
done
```

### 常见用法

- **想评测原始模型（没训练过的）**：把命令里的 `--adapter outputs/task2` 删掉就行。
- **只想跑一部分流程**：
  - `--stage infer`：只让模型生成回复，不打分。
  - `--stage acoustic`：生成回复，并对接话、停顿、打断等行为打分。
  - 不加 `--stage`：除了上面的行为打分，还会调用大模型给回复内容打分。
- **ASR 装在单独环境里**：加上 `--asr-python 你的ASR环境的python路径`。
- **内容打分**：需要先设置三个环境变量，分别是打分模型的接口地址 `HEARTBEAT_JUDGE_BASE_URL`、密钥 `HEARTBEAT_JUDGE_API_KEY` 和模型名 `HEARTBEAT_JUDGE_MODEL`。

### 打分规则

- 用户说完话后，模型要在 **1 秒内** 开始回答；用户打断模型后，模型要在 **1 秒内** 停下来。
- 行为分和内容分是分开算的。
- 评测时会把模型的回复音频切成每段 24 秒，分别做语音识别，用来确定每个字说出的时间。如果某一段识别出的时间不正常，只会丢掉这一段，同一句回复里其他正常的部分仍然会用来打分。
