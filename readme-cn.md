# OpenVLA：开源视觉-语言-动作模型

[![arXiv](https://img.shields.io/badge/arXiv-2406.09246-df2a2a.svg?style=for-the-badge)](https://arxiv.org/abs/2406.09246)
[![HF Models](https://img.shields.io/badge/%F0%9F%A4%97-Models-yellow?style=for-the-badge)](https://huggingface.co/openvla/openvla-7b)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2.0-EE4C2C.svg?style=for-the-badge&logo=pytorch)](https://pytorch.org/get-started/locally/)
[![Python](https://img.shields.io/badge/python-3.10-blue?style=for-the-badge)](https://www.python.org)
[![License](https://img.shields.io/github/license/TRI-ML/prismatic-vlms?style=for-the-badge)](LICENSE)

[**快速开始**](#快速开始) | [**预训练 VLA**](#预训练-vla) | [**安装**](#安装) | [**基于 LoRA 的 OpenVLA 微调**](#基于-lora-的-openvla-微调) | [**完整微调 OpenVLA**](#完整微调-openvla) |
[**从零训练 VLA**](#从零训练-vla) | [**评测 OpenVLA**](#评测-openvla) | [**项目网站**](https://openvla.github.io/)

<hr style="border: 2px solid gray;"></hr>

## 最新动态

- [2025-03-03] 发布 OFT（Optimized Fine-Tuning）配方，相比常规微调，OFT 推理速度提升 25–50 倍、成功率更高、可处理多图像输入与高频双臂控制，同时保持连续动作表示。详见 [项目页](https://openvla-oft.github.io/)。
- [2025-01-16] 发布 FAST 动作分词器。相较 OpenVLA 256-bin 离散动作，FAST 可以把动作块压缩成更少 token，在离散控制场景中将推理速度提升至多 15×。[项目页](https://www.physicalintelligence.company/research/fast)。
- [2024-10-15] README 新增 [VLA 性能排障](#vla-性能排障) 部分，分享微调后性能不佳的调试建议。
- [2024-09-04] 论文（arXiv v2）补充 LIBERO 仿真基准微调实验，并在 [LIBERO 仿真评测](#libero-仿真基准评测) 添加复现实验步骤。
- [2024-08-14] 新增 [评测 OpenVLA](#评测-openvla) 章节，介绍 BridgeData V2 WidowX 机器人评测流程。
- [2024-07-08] 新增 [基于 LoRA 的微调](#基于-lora-的-openvla-微调) 与 [完整微调](#完整微调-openvla) 章节。
- [2024-06-13] 项目首次公开。

<hr style="border: 2px solid gray;"></hr>

OpenVLA 是一个用于训练/微调视觉-语言-动作模型（VLA）的简单可扩展代码库，主要面向通用机器人操作：

- **数据集混合**：原生支持 RLDS（Reinforcement Learning Dataset Standard）格式的任意数据集，可直接拼接 [Open X-Embodiment](https://robotics-transformer-x.github.io/) 混合。
- **易于扩展**：借助 PyTorch FSDP 与 Flash-Attention，可以高效训练 10 亿～340 亿参数的架构，并灵活组合骨干网络。
- **完备微调能力**：提供全量、部分、LoRA 等多种微调方式及脚本示例。

OpenVLA 构建于 [Prismatic VLMs](https://github.com/TRI-ML/prismatic-vlms) 之上。

## 快速开始

我们基于 HuggingFace `transformers` AutoClasses 提供轻量推理接口。例如在 [BridgeData V2](https://rail-berkeley.github.io/bridgedata/) WidowX 环境中零样本加载 `openvla-7b`：

```python
# 安装最小依赖（torch、transformers、timm、tokenizers 等）
# > pip install -r https://raw.githubusercontent.com/openvla/openvla/main/requirements-min.txt
from transformers import AutoModelForVision2Seq, AutoProcessor
from PIL import Image
import torch

# 加载 Processor 与 VLA
processor = AutoProcessor.from_pretrained("openvla/openvla-7b", trust_remote_code=True)
vla = AutoModelForVision2Seq.from_pretrained(
    "openvla/openvla-7b",
    attn_implementation="flash_attention_2",  # 可选，需安装 flash_attn
    torch_dtype=torch.bfloat16,
    low_cpu_mem_usage=True,
    trust_remote_code=True,
).to("cuda:0")

# 准备图像与提示
image: Image.Image = get_from_camera(...)
prompt = "In: What action should the robot take to {<INSTRUCTION>}?\nOut:"

# 生成动作（7 自由度；对 BridgeData V2 需要反归一化）
inputs = processor(prompt, image).to("cuda:0", dtype=torch.bfloat16)
action = vla.predict_action(**inputs, unnorm_key="bridge_orig", do_sample=False)

# 执行
robot.act(action, ...)
```

想要微调新任务/新机型，可参考 [LoRA 微调脚本](./vla-scripts/finetune.py)，支持含量化的低秩适配（LoRA，依赖 [HuggingFace PEFT](https://huggingface.co/docs/peft/en/index)）。如需部署，可使用 [REST API 服务脚本](./vla-scripts/deploy.py)，方便与现有机器人控制栈集成，无需在机器人上部署大模型算力。

## 预训练 VLA

我们在 [HuggingFace](https://huggingface.co/openvla) 发布两款模型，包含 checkpoint、配置与 model card：

- [`openvla-7b`](https://huggingface.co/openvla/openvla-7b)：论文主力模型，基于 Prismatic `prism-dinosiglip-224px` VLM（DINOv2+SigLIP 视觉骨干 + Llama-2 LLM）。在 Open X-Embodiment 97 万条轨迹的混合数据（详见 [“Open-X Magic Soup++”](./prismatic/vla/datasets/rlds/oxe/mixtures.py)）上训练。
- [`openvla-v01-7b`](https://huggingface.co/openvla/openvla-7b-v01)：早期版本，基于 Prismatic `siglip-224px`（单独 SigLIP 视觉骨干 + Vicuña v1.5）。训练数据与 [Octo](https://github.com/octo-models/octo) 相同，但训练 GPU 时长较少（混合详见 “Open-X Magic Soup”）。

**许可说明**：代码以 MIT 许可发布。但预训练模型继承底层基座模型（如 Llama-2）的限制，因此需要遵守 [Llama Community License](https://ai.meta.com/llama/license/)。

---

## 安装

> **提示**：以下步骤面向大规模预训练或分布式微调。如仅需推理或轻量微调，可直接参考前文示例。

项目开发于 Python 3.10（兼容 ≥3.8），要求 PyTorch 2.2.*（[安装指南](https://pytorch.org/get-started/locally/)）。当前版本在以下依赖上测试最充分：

- PyTorch 2.2.0、torchvision 0.17.0、transformers 4.40.1、tokenizers 0.19.1、timm 0.9.10、flash-attn 2.5.5

**2024-05-21 更新**：鉴于 `transformers`、`timm`、`tokenizers` 后续版本存在回归问题，我们暂时固定上述版本，待补充测试后再放宽。

安装步骤：

```bash
# 创建并激活 Conda 环境
conda create -n openvla python=3.10 -y
conda activate openvla

# 安装 PyTorch（根据自己硬件在 https://pytorch.org/get-started/locally/ 选择命令）
conda install pytorch torchvision torchaudio pytorch-cuda=12.4 -c pytorch -c nvidia -y  # 需按需调整

# 克隆并安装 OpenVLA
git clone https://github.com/openvla/openvla.git
cd openvla
pip install -e .

# 安装 Flash Attention 2（https://github.com/Dao-AILab/flash-attention）
pip install packaging ninja
ninja --version; echo $?  # 若返回 0 说明 ninja 可用
pip install "flash-attn==2.5.5" --no-build-isolation
```

若安装遇到问题，请在 GitHub 提交 issue。

**说明**：完整训练/验证脚本位于 `vla-scripts/`。`scripts/` 目录保留自原始 prismatic-vlms，主要面向视觉条件语言模型；现有 OpenVLA 模型仅生成动作，无法用 `scripts/generate.py` 生成自然语言。

## 基于 LoRA 的 OpenVLA 微调

> **2025-03-03 更新**：推荐优先尝试新的 OFT 流程，能以更高成功率与更快推理速度获得策略。[项目页](https://openvla-oft.github.io/)。

本节介绍如何通过 Hugging Face `transformers` + LoRA 对 `openvla-7b` 等模型微调。主脚本是 `vla-scripts/finetune.py`（如需全量微调，见下节）。

以下示例在 [BridgeData V2](https://rail-berkeley.github.io/bridgedata/) 上进行 LoRA 微调，使用单张 80GB A100 GPU（如 GPU 内存 ≥27GB，可通过缩减 batch 并增加梯度累计在更小 GPU 上运行）。

1. 下载 BridgeData V2：

```bash
cd <数据集根目录>
wget -r -nH --cut-dirs=4 --reject="index.html*" https://rail.eecs.berkeley.edu/datasets/bridge_release/data/tfds/bridge_dataset/
mv bridge_dataset bridge_orig   # 必须重命名，否则运行时会报错
```

2. 运行 LoRA 微调脚本（`--batch_size 16` + `--grad_accumulation_steps 1` 约需 72GB 显存；若显存不够，可减少 batch、增大累计步数。若多卡训练，设置 `torchrun --nproc-per-node` 为 GPU 数）：

```bash
torchrun --standalone --nnodes 1 --nproc-per-node 1 vla-scripts/finetune.py \
  --vla_path "openvla/openvla-7b" \
  --data_root_dir <数据集根目录> \
  --dataset_name bridge_orig \
  --run_root_dir <日志/ckpt 目录> \
  --adapter_tmp_dir <保存 LoRA 权重的临时目录> \
  --lora_rank 32 \
  --batch_size 16 \
  --grad_accumulation_steps 1 \
  --learning_rate 5e-4 \
  --image_aug <True/False> \
  --wandb_project <项目名> \
  --wandb_entity <实体名> \
  --save_steps <每多少梯度步保存一次>
```

若不启用图像增广（`--image_aug False`），训练日志会看到接近 100% 的 `action_accuracy`，因为 `openvla-7b` 预训练时已覆盖 BridgeData V2 及更多数据。

想在其他数据上微调，可从 [Open X-Embodiment](https://robotics-transformer-x.github.io/) 下载（示例脚本：[prepare_open_x.sh](https://github.com/moojink/rlds_dataset_mod/blob/main/prepare_open_x.sh)）。若使用自定义数据集，可：

1. 将数据转换成 RLDS（推荐，参考 [rlds_dataset_builder](https://github.com/kpertsch/rlds_dataset_builder)），直接复用脚本；或
2. 自行实现 PyTorch Dataset 封装（示例见 `vla-scripts/finetune.py` 注释）。

对于 RLDS 方案，转换完需在 [configs.py](prismatic/vla/datasets/rlds/oxe/configs.py#L54) 注册新数据集配置，并在 [transforms.py](prismatic/vla/datasets/rlds/oxe/transforms.py#L828) 实现标准化函数，然后即可使用同一脚本训练。

如遇问题，请查看 [VLA 排障](#vla-排障) 或在 [OpenVLA Issues](https://github.com/openvla/openvla/issues?q=) 搜索/新建 issue。

## 完整微调 OpenVLA

> **2025-03-03 更新**：同样推荐优先尝试 OFT 流程。

本节介绍如何使用 PyTorch FSDP + Prismatic 训练脚本对全部 75 亿参数进行全量微调（需较大算力，如单节点 8×A100）。LoRA 若无法满足需求时再考虑此方案。

示例：在 BridgeData V2 上全量微调 `openvla-7b-prismatic` checkpoint：

```bash
torchrun --standalone --nnodes 1 --nproc-per-node 8 vla-scripts/train.py \
  --pretrained_checkpoint <openvla/openvla-7b-prismatic 的 ckpt 文件路径，例如 step-295000-epoch-40-loss=0.2200.pt> \
  --vla.type prism-dinosiglip-224px+mx-bridge \
  --data_root_dir <数据集根目录> \
  --run_root_dir <日志/ckpt 目录> \
  --run_id <可选，用于 W&B> \
  --image_aug <True/False> \
  --wandb_project <项目名> \
  --wandb_entity <实体名> \
  --save_interval <每多少梯度步保存一次> \
  --is_resume False
```

`--is_resume False` 表示从预训练 checkpoint 微调，而非恢复中断任务。若训练中断，需要：

- 将 `--pretrained_checkpoint` 指向最新 ckpt；
- 设置 `--is_resume True`，并指定 `--resume_step`、`--resume_epoch`（例如 checkpoint `step-010000-epoch-20-loss=0.0160.pt` => `resume_step=10000`、`resume_epoch=20`）。

同样地，BridgeData V2 上会看到近 100% 动作 token 准确率，因为预训练集合已覆盖。

要换用其他数据，可参考 LoRA 部分的下载/转换流程。若使用新混合，需要额外改动：

- [`prismatic/conf/vla.py`](prismatic/conf/vla.py)：新增实验配置（继承 `VLAConfig`），并在底部 `VLARegistry` 注册。务必设定唯一 `vla_id`，根据硬件调整 `expected_world_size`、`per_device_batch_size`、`global_batch_size`、`shuffle_buffer_size` 等。
- [`prismatic/vla/datasets/rlds/oxe/mixtures.py`](prismatic/vla/datasets/rlds/oxe/mixtures.py)：在 `OXE_NAMED_MIXTURES` 中添加新的数据混合。
- [`prismatic/vla/datasets/rlds/oxe/transforms.py`](prismatic/vla/datasets/rlds/oxe/transforms.py)：实现新数据集的变换函数并注册到 `OXE_STANDARDIZATION_TRANSFORMS`。
- [`prismatic/vla/datasets/rlds/oxe/configs.py`](prismatic/vla/datasets/rlds/oxe/configs.py)：在 `OXE_DATASET_CONFIGS` 中描述观测/动作空间。

完成上述步骤即可运行 `vla-scripts/train.py` 开始全量微调，记得将 `--vla.type` 设为刚添加的 `vla_id`。

微调完成后，需要将 Prismatic checkpoint 转为 HuggingFace `transformers` 兼容格式，参考下节。

如遇问题，参见 [VLA 排障](#vla-排障) 或 GitHub Issues。

### 将 Prismatic 模型转换至 HuggingFace

若使用 Prismatic 代码库训练（例如全量微调），需将最终 checkpoint 转换成 HuggingFace AutoClasses 可加载的格式。假设训练目录为 `PRISMATIC_RUN_DIR`，其中 `checkpoints` 下有 `step-xxxx.pt`。转换脚本 [convert_openvla_weights_to_hf.py](vla-scripts/extern/convert_openvla_weights_to_hf.py) 需要 `latest-checkpoint.pt`，可创建符号链接：

```bash
cd PRISMATIC_RUN_DIR/checkpoints
ln -s <你的 checkpoint 文件名> latest-checkpoint.pt
```

然后执行转换：

```bash
python vla-scripts/extern/convert_openvla_weights_to_hf.py \
    --openvla_model_path_or_id <PRISMATIC_RUN_DIR> \
    --output_hf_model_local_path <转换后输出目录>
```

转换完成后即可像官方 checkpoint 一样使用 AutoClasses。由于这是本地模型，需要先将 OpenVLA 注册到 AutoClasses（若已上传 HF Hub 则不需要）：

```python
import torch
from transformers import AutoConfig, AutoImageProcessor, AutoModelForVision2Seq, AutoProcessor

from prismatic.extern.hf.configuration_prismatic import OpenVLAConfig
from prismatic.extern.hf.modeling_prismatic import OpenVLAForActionPrediction
from prismatic.extern.hf.processing_prismatic import PrismaticImageProcessor, PrismaticProcessor

AutoConfig.register("openvla", OpenVLAConfig)
AutoImageProcessor.register(OpenVLAConfig, PrismaticImageProcessor)
AutoProcessor.register(OpenVLAConfig, PrismaticProcessor)
AutoModelForVision2Seq.register(OpenVLAConfig, OpenVLAForActionPrediction)

processor = AutoProcessor.from_pretrained("<转换后目录>", trust_remote_code=True)
vla = AutoModelForVision2Seq.from_pretrained(
    "<转换后目录>",
    attn_implementation="flash_attention_2",
    torch_dtype=torch.bfloat16,
    low_cpu_mem_usage=True,
    trust_remote_code=True,
).to("cuda:0")
```

## 从零训练 VLA

我们提供在 [Open X-Embodiment](https://robotics-transformer-x.github.io/) 数据集（可选子集）上预训练 VLA 的完整流程。如遇问题请参考 [VLA 排障](#vla-排障)。

### 预训练数据

我们按照 [prepare_open_x.sh](https://github.com/moojink/rlds_dataset_mod/blob/main/prepare_open_x.sh) 下载并预处理 OXE 数据集成 RLDS 格式。详细混合及权重见 [mixtures.py](./prismatic/vla/datasets/rlds/oxe/mixtures.py)。

- **重要**：OXE 中的 BridgeData V2 版本较旧（截至 2023-12-20）。请改从 [官网](https://rail.eecs.berkeley.edu/datasets/bridge_release/data/tfds/bridge_dataset/) 下载，并放在 `bridge_orig/`，在代码中将 `bridge` 替换为 `bridge_orig`。

### 训练配置与脚本

训练入口为 [`vla-scripts/train.py`](vla-scripts/train.py)，通过 [`draccus`](https://pypi.org/project/draccus) 提供 dataclass 风格配置。现有配置位于 [`prismatic/conf/vla.py`](prismatic/conf/vla.py)，自定义配置后可用 `--vla.type` 指定。

训练使用 PyTorch FSDP，可通过 `torchrun` 启动，例如使用 Prismatic DINO-SigLIP 224px 骨干、在单节点 8 卡上训练：

```bash
torchrun --standalone --nnodes 1 --nproc-per-node 8 vla-scripts/train.py \
  --vla.type "prism-dinosiglip-224px+mx-bridge" \
  --data_root_dir <OXE 数据根目录> \
  --run_root_dir <日志/ckpt 目录> \
  --wandb_project "<项目名>" \
  --wandb_entity "<实体名>"
```

### VLA 排障

常见问题及解决方案：

```bash
FileNotFoundError: ... Could not load dataset info from fractal20220817_data/0.1.0/dataset_info.json
```

- 解决：将 `tensorflow-datasets` 降级到 `4.9.3`（`pip install tensorflow-datasets==4.9.3`）。

```bash
AttributeError: 'DLataset' object has no attribute 'traj_map'. Did you mean: 'flat_map'?
```

- 解决：升级 `dlimp`（必要时 `pip install --no-deps --force-reinstall git+https://github.com/moojink/dlimp_openvla`）。

---

## 评测 OpenVLA

### BridgeData V2 WidowX 评测

#### 环境准备

1. 克隆 [BridgeData V2 WidowX 控制器](https://github.com/rail-berkeley/bridge_data_robot)，安装 `widowx_envs`：

```bash
git clone https://github.com/rail-berkeley/bridge_data_robot.git
cd bridge_data_robot
pip install -e widowx_envs
```

2. 安装 [`edgeml`](https://github.com/youliangtan/edgeml)：

```bash
git clone https://github.com/youliangtan/edgeml.git
cd edgeml
pip install -e .
```

3. 按 `bridge_data_robot` README 搭建 Bridge WidowX Docker 容器。

#### 启动评测

推荐采用 server-client 方式：

1. 终端 A：启动 WidowX Docker：

```bash
cd bridge_data_robot
./generate_usb_config.sh
USB_CONNECTOR_CHART=$(pwd)/usb_connector_chart.yml docker compose up --build robonet
```

2. 终端 B：运行 WidowX 机器人服务：

```bash
cd bridge_data_robot
docker compose exec robonet bash -lic "widowx_env_service --server"
```

3. 终端 C：在 OpenVLA 仓库运行策略评测：

```bash
cd openvla
python experiments/robot/bridge/run_bridgev2_eval.py \
  --model_family openvla \
  --pretrained_checkpoint openvla/openvla-7b
```

若遇到 `ModuleNotFoundError: No module named 'moviepy.editor'` 等错误，可在 `bridge_data_robot/widowx_envs/requirements.txt` 中把 `moviepy` 替换为 `moviepy==1.0.3`，再重新构建 Docker。

### LIBERO 仿真基准评测

在论文 v2（[arXiv](https://arxiv.org/abs/2406.09246)）附录 E 中，我们讨论了在 [LIBERO](https://libero-project.github.io/main.html) 仿真基准上的微调。以下给出结果与复现步骤。

#### 微调结果

| 方法 | LIBERO-Spatial | LIBERO-Object | LIBERO-Goal | LIBERO-Long | 平均 |
| --- | --- | --- | --- | --- | --- |
| Diffusion Policy from scratch | 78.3 ± 1.1% | **92.5 ± 0.7%** | 68.3 ± 1.2% | 50.5 ± 1.3% | 72.4 ± 0.7% |
| Octo fine-tuned | 78.9 ± 1.0% | 85.7 ± 0.9% | **84.6 ± 0.9%** | 51.1 ± 1.3% | 75.1 ± 0.6% |
| OpenVLA fine-tuned (ours) | **84.7 ± 0.9%** | 88.4 ± 0.8% | 79.2 ± 1.0% | **53.7 ± 1.3%** | **76.5 ± 0.6%** |

每个成功率为 3 个随机种子 × 500 rollout 的均值（10 个任务 × 50 次）。

#### 设置

1. 克隆并安装 [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO)：

```bash
git clone https://github.com/Lifelong-Robot-Learning/LIBERO.git
cd LIBERO
pip install -e .
```

2. 安装额外依赖：

```bash
cd openvla
pip install -r experiments/robot/libero/libero_requirements.txt
```

3. （可选）下载我们微调使用的 LIBERO RLDS 数据（约 10GB，包含 Spatial、Object、Goal、10）：

```bash
git clone git@hf.co:datasets/openvla/modified_libero_rlds
```

生成脚本见 [regenerate_libero_dataset.py](experiments/robot/libero/regenerate_libero_dataset.py)，RLDS 转换脚本参见 [rlds_dataset_builder](https://github.com/moojink/rlds_dataset_builder)。

#### 启动评测

我们分别对 LIBERO-Spatial/Object/Goal/10 做 r=32 LoRA 微调，对应 checkpoint 已上传：

- [openvla/openvla-7b-finetuned-libero-spatial](https://huggingface.co/openvla/openvla-7b-finetuned-libero-spatial)
- [openvla/openvla-7b-finetuned-libero-object](https://huggingface.co/openvla/openvla-7b-finetuned-libero-object)
- [openvla/openvla-7b-finetuned-libero-goal](https://huggingface.co/openvla/openvla-7b-finetuned-libero-goal)
- [openvla/openvla-7b-finetuned-libero-10](https://huggingface.co/openvla/openvla-7b-finetuned-libero-10)

运行以下命令之一即可自动下载对应 checkpoint：

```bash
# LIBERO-Spatial
python experiments/robot/libero/run_libero_eval.py \
  --model_family openvla \
  --pretrained_checkpoint openvla/openvla-7b-finetuned-libero-spatial \
  --task_suite_name libero_spatial \
  --center_crop True

# LIBERO-Object
python experiments/robot/libero/run_libero_eval.py \
  --model_family openvla \
  --pretrained_checkpoint openvla/openvla-7b-finetuned-libero-object \
  --task_suite_name libero_object \
  --center_crop True

# LIBERO-Goal
python experiments/robot/libero/run_libero_eval.py \
  --model_family openvla \
  --pretrained_checkpoint openvla/openvla-7b-finetuned-libero-goal \
  --task_suite_name libero_goal \
  --center_crop True

# LIBERO-10（Long）
python experiments/robot/libero/run_libero_eval.py \
  --model_family openvla \
  --pretrained_checkpoint openvla/openvla-7b-finetuned-libero-10 \
  --task_suite_name libero_10 \
  --center_crop True
```

注意：

- 默认 500 次试验（10 任务 × 50 episode），可用 `--num_trials_per_task`、`--seed` 调整。
- **务必设置 `--center_crop True`**：训练时对每张图随机裁 90% 区域，推理时取中心裁剪保持一致。
- 结果默认本地记录，可通过 `--use_wandb True`、`--wandb_project`、`--wandb_entity` 上传 W&B。
- 论文结果基于 **Python 3.10.13、PyTorch 2.2.0、transformers 4.40.1、flash-attn 2.5.5**、**NVIDIA A100**，并对三个随机种子取均值。更换硬件或版本可能导致细微差异。

若遇问题请提 Issue。

---

## 仓库结构

- `prismatic/`：核心库，负责模型加载、训练、数据预处理等。
- `vla-scripts/`：训练、微调、部署脚本。
- `experiments/`：在真实/仿真机器人环境中运行策略的代码。
- `LICENSE`：MIT 许可证。
- `Makefile`：顶层 Makefile（默认提供 lint 任务，可扩展）。
- `pyproject.toml`：依赖与工具配置。
- `README.md`：英文说明。

---

# VLA 性能排障

若在目标机器人数据集上微调后性能不佳，可按以下流程检查。

**注意**：OpenVLA 通常需要在目标域的小型演示数据集（约 100 个 demo）上微调。若直接零样本部署在训练外的任务上，效果有限。

### 基础自检

- **回放演示轨迹**：用微调数据中的轨迹驱动真实机器人，确保任务可完成，验证采集流程正确。
- **重现训练指标**：微调完毕后，在推理管线中加载模型，把微调数据的图像送入（仿佛来自机器人），确认能复现训练日志中的 token 准确率 / L1 误差，验证推理管线无误。

### 数据采集最佳实践

若上述自检通过，则问题多半源于数据质量：

- **控制频率 5–10Hz**：OpenVLA 未使用动作分块，高频（如 50Hz）数据会让模型难以学习。可考虑下采样到 5Hz，并确认机器人仍能完成任务。
- **避免停顿/微小动作**：若演示中存在大量“基本不动”的帧，推理时模型容易卡住。请以连续、平滑的动作演示。
- **覆盖足够多样性**：若期望模型在不同初始条件下表现稳定，数据中也应包含这些变化。
- **演示策略一致**：不强制要求，但建议保持动作顺序与策略一致（如从同一侧接近物体、步骤顺序固定），能降低数据多峰性，简化建模。

---

## 引用

若本项目对你有帮助，请引用我们的论文：

```bibtex
@article{kim24openvla,
    title={OpenVLA: An Open-Source Vision-Language-Action Model},
    author={{Moo Jin} Kim and Karl Pertsch and Siddharth Karamcheti and Ted Xiao and Ashwin Balakrishna and Suraj Nair and Rafael Rafailov and Ethan Foster and Grace Lam and Pannag Sanketi and Quan Vuong and Thomas Kollar and Benjamin Burchfiel and Russ Tedrake and Dorsa Sadigh and Sergey Levine and Percy Liang and Chelsea Finn},
    journal = {arXiv preprint arXiv:2406.09246},
    year={2024}
}
```
