# 配置文件模板（默认三件套）

生成配置时逐字使用以下模板结构，仅替换 `<>` 占位符和按决策表修改的参数值。字段顺序与命名保持一致，**路径部分全部来自 SKILL.md §0 的环境探测结果**。

## 占位符对照表

模板里的路径占位符在生成时替换为用户的真实路径。**这些目录由 §0 探测或用户确认得到，不要硬编码**：

| 占位符 | 含义 | 示例形态 |
|---|---|---|
| `<MODELS_DIR>` | 存放 Anima 三个权重文件的目录 | `D:/models/anima` |
| `<TRAINER_DIR>` | Anima-Standalone-Trainer 的安装目录 | `D:/tools/Anima-Standalone-Trainer` |
| `<CONFIG_DIR>` | 训练配置（三件套）的落盘目录 | `D:/lora/train_configs` |
| `<OUTPUT_DIR>` | LoRA 权重与日志的输出目录 | `D:/lora/output` |
| `<DATASETS_DIR>` | 数据集根目录 | `D:/lora/datasets` |
| `<VENV_ACTIVATE>` | Python 虚拟环境激活脚本的完整路径 | 见模板 4 |
| `<name>` | 本次训练的小写名，与数据集目录同名 | `mychar` |

**路径书写规则**：TOML 里**一律用 `/` 正斜杠**（反斜杠在 TOML 字符串里是转义字符，Windows 路径会解析出错）。启动脚本里可用平台的常规写法。

**模型三件**（文件名以用户实际拥有的为准，Anima Base v1.0 的常见形态）：

| 文件 | 作用 |
|---|---|
| `anima-base-v1.0.safetensors` | DiT 主权重（~2B） |
| `qwen_3_06b_base.safetensors` | Qwen3-0.6B 文本编码器 |
| `qwen_image_vae.safetensors` | Qwen-Image VAE |

> 若用户的文件名不同，**按实际文件名写**，不要照抄上表。

**默认只生成三件**：训练主配置 + 数据集配置 + 启动脚本。采样提示词 `sample_prompts.txt` 与主配置里的 `[sample_arguments]` 是**可选项**——仅当用户明确提出要训练中采样时才加入（未要求就不要写，checkpoint 对比训练后离线做即可，见 SKILL.md §2 第 4 步）。

## 模板 1：训练主配置 `<name>_lora_stage1.toml`

```toml
[model_arguments]
dit_path = "<MODELS_DIR>/anima-base-v1.0.safetensors"
qwen3_path = "<MODELS_DIR>/qwen_3_06b_base.safetensors"
vae_path = "<MODELS_DIR>/qwen_image_vae.safetensors"

[dataset_arguments]
dataset_config = "<CONFIG_DIR>/<name>/dataset_<name>.toml"
cache_latents_to_disk = true
cache_text_encoder_outputs = true
cache_text_encoder_outputs_to_disk = true

[training_arguments]
output_dir = "<OUTPUT_DIR>/<name>_lora"
output_name = "<name>_lora"
save_model_as = "safetensors"
save_precision = "bf16"
max_train_epochs = <EPOCHS>
save_every_n_epochs = <SAVE_EVERY>
logging_dir = "<OUTPUT_DIR>/<name>_lora/logs"
log_with = "tensorboard"
learning_rate = <LR>
text_encoder_lr = 0
llm_adapter_lr = 0
optimizer_type = "AdamW8bit"
optimizer_args = ["weight_decay=0.01"]
lr_scheduler = "cosine"
lr_warmup_steps = <WARMUP>
max_grad_norm = 1.0
mixed_precision = "bf16"
gradient_checkpointing = true
gradient_accumulation_steps = <GRAD_ACCUM>
flash_attn = <FLASH_ATTN>
max_data_loader_n_workers = <WORKERS>
persistent_data_loader_workers = false
seed = 42

[anima_arguments]
timestep_sample_method = "logit_normal"
discrete_flow_shift = 3.0

[network_arguments]
network_module = "networks.lora_anima"
network_dim = <RANK>
network_alpha = <RANK>
network_train_unet_only = true
```

### 占位符取值规则

| 占位符 | 规则 |
|---|---|
| `<FLASH_ATTN>` | **按 §0 探测结果**：确认已装 → `true`；未装或不确定 → `false`。不是效果参数，不参与 A/B |
| `<WORKERS>` | Windows 默认 0；Linux 可 2~4。小数据集不值得开多 worker |
| `<GRAD_ACCUM>` | 默认 1；小显存且梯度噪声大时 2 |

### 可选替换块（仅在决策表要求时使用）

**Prodigy 路线**（替换 optimizer 三行）：

```toml
optimizer_type = "Prodigy"
learning_rate = 1.0
optimizer_args = ["weight_decay=0.1", "decouple=true", "use_bias_correction=true", "d_coef=1.0"]
```

**用 Steps 控制训练长度**（替换 `max_train_epochs` / `save_every_n_epochs`；Progressive Resolution 场景必须用这套）：

```toml
max_train_steps = <TOTAL_STEPS>
save_every_n_steps = <SAVE_EVERY_STEPS>
```

**显存救急**（OOM 时逐级加，不加不写）：

```toml
blocks_to_swap = <N>            # 8→16 逐步试
```

**训练中采样**（**仅用户明确要求时**插入到 `[anima_arguments]` 与 `[network_arguments]` 之间，同时按模板 3 生成 sample_prompts.txt）：

```toml
[sample_arguments]
sample_prompts = "<CONFIG_DIR>/<name>/sample_prompts.txt"
sample_every_n_epochs = <SAMPLE_EVERY>
```

**多数据文件夹差异化 repeats**：在 dataset TOML 里加 subset，不在主配置里体现。

## 模板 2：数据集配置 `dataset_<name>.toml`

```toml
[general]
enable_bucket = true
bucket_no_upscale = true
min_bucket_reso = <MIN_BUCKET>
max_bucket_reso = <MAX_BUCKET>
bucket_reso_steps = 64
shuffle_caption = false
keep_tokens = 1
```

取值规则：

| 占位符 | 规则 |
|---|---|
| `<RES>` | 按显存档位：8GB → 1024；12GB+ 可试 1536 |
| `<MIN_BUCKET>` / `<MAX_BUCKET>` | resolution=1024 → 640 / 1024；resolution=1536 → 640 / 1536 |
| subsets | 每个实际存在的子文件夹一个块；**不存在于磁盘的子文件夹不要写**（先扫描确认） |
| num_repeats | 按 decisions.md §5；多文件夹时可差异化加权（核心集 repeat 高，普通集 1） |
| `shuffle_caption` | **固定 false**：trainer 在 `cache_text_encoder_outputs=true` 时 assert 强制要求（写 true 会直接中止训练） |
| `keep_tokens` | 固定 1（shuffle 已禁用，此项惰性，保留以兼容 UI 惯例） |

```toml
[[datasets]]
resolution = [<RES>, <RES>]
batch_size = <BATCH>
caption_extension = ".txt"

  [[datasets.subsets]]
  image_dir = "<DATASETS_DIR>/<name>/<subdir1>"
  num_repeats = <REPEATS1>

  [[datasets.subsets]]
  image_dir = "<DATASETS_DIR>/<name>/<subdir2>"
  num_repeats = <REPEATS2>
```

> 注意：`bucket_no_upscale = true` 时 min/max bucket 可能被 sd-scripts 忽略（bucket 由原图尺寸参与决定），写上无害但不要向用户承诺边界严格生效。
>
> 单目录平铺的数据集只写一个 subset（`image_dir` 直接指向数据集目录）；**不要为了凑结构编造子文件夹**。

## 模板 3：采样提示词 `sample_prompts.txt`（可选，用户明确要求训练中采样时才生成）

> checkpoint 质量对比默认在**训练完成后离线做**（对保存的各 checkpoint 用同一组固定 prompt + 固定 seed 推理对比），不需要训练中采样。只有用户明确提出"训练中采样"时才写本文件并加上模板 1 的 `[sample_arguments]` 块。

格式规范：`@触发词, 标签..., --w <宽> --h <高> --d <seed>`

```
@<trigger>, 1girl, <训练集相似内容的描述> --w <W> --h <H> --d 42
@<trigger>, 1boy, <训练集少见的男性内容> --w <W> --h <H> --d 42
@<trigger>, <动物/非人物内容> --w <W> --h <H> --d 42
@<trigger>, <训练集没有的场景/题材> --w <W> --h <H> --d 42
@<trigger>, <训练集相似内容但不同构图/服装> --w <W> --h <H> --d 42
```

编写规则：

1. 3~5 条，每条一行；必须**全部同 seed**（`--d 42`）以便跨 checkpoint 对比
2. 人物 LoRA：以相似内容为主 + 1 条新服装/新场景
3. 风格 LoRA：**必须**包含训练集没有的题材（男性/动物/建筑/机械），这是泛化检查
4. 尺寸 `--w/--h`：小显存默认 512×512；测竖构图用 512×768
5. 标签风格与训练集 caption 一致（训练集是 danbooru 标签就用标签）
6. 不写质量词堆砌（masterpiece/best quality），与打标原则一致（见 `anima-style-lora-caption` skill）

## 模板 4：启动脚本

### Windows `train_<name>.bat`

```bat
@echo off
setlocal
cd /d "%~dp0"

echo Activating Python environment...
call "<VENV_ACTIVATE>"

echo Setting PYTORCH_CUDA_ALLOC_CONF...
set PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo Starting <name> LoRA Stage 1 training...
python "<TRAINER_DIR>/anima_train_network.py" --config_file "<CONFIG_DIR>/<name>/<name>_lora_stage1.toml"

echo Training finished.
pause
```

- `<VENV_ACTIVATE>`：venv 的激活脚本，形如 `<TRAINER_DIR>/venv/Scripts/Activate.bat`；若用户直接用系统 Python 或 conda，改成对应的激活方式（conda 用 `call conda activate <env>`）
- `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` 减少显存碎片，**不占显存预算，建议保留**
- `.bat` 用 CRLF 换行；一行 `--config_file` 不要换行拆开

### Linux `train_<name>.sh`

```sh
#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"

source "<VENV_ACTIVATE>"

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

python "<TRAINER_DIR>/anima_train_network.py" --config_file "<CONFIG_DIR>/<name>/<name>_lora_stage1.toml"

echo "Training finished."
```

> **静默崩溃提醒**：启动脚本不检查退出码，进程被系统杀死时不会有 traceback，只会看到 "Training finished."。诊断方法见 troubleshooting.md §6。

## 文件命名与路径总表

| 文件 | 路径 |
|---|---|
| 训练配置 | `<CONFIG_DIR>/<name>/<name>_lora_stage1.toml` |
| 数据集配置 | `<CONFIG_DIR>/<name>/dataset_<name>.toml` |
| 采样提示词 | `<CONFIG_DIR>/<name>/sample_prompts.txt`（**可选，默认不生成**） |
| 启动脚本 | `<CONFIG_DIR>/<name>/train_<name>.bat`（或 `.sh`） |
| 输出目录 | `<OUTPUT_DIR>/<name>_lora/`（日志在其 `logs\`） |
| 数据集 | `<DATASETS_DIR>/<name>/`（含子目录或平铺） |

`<name>` 约定：与数据集目录同名；大小写跟随目录。
