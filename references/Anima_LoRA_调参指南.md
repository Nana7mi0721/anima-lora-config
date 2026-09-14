# Anima LoRA 调参指南

> 基于 Anima-Standalone-Trainer（gazingstars123）+ Anima Base v1.0 底模
> 参数行为已对照 trainer 源码（`library/anima_train_utils.py`、`networks/lora_anima.py`）与 sd-scripts 文档核实
> 结合 Civitai 官方入门教程与社区训练案例整理
> 版本：2026-08

---

## 关于路径

文中配置示例使用以下目录占位符，**把它们替换成你自己的目录即可**（路径按 TOML 规范统一用 `/` 正斜杠）：

| 占位符 | 含义 |
|---|---|
| `<MODELS_DIR>` | 存放底模权重（DiT / Qwen3 文本编码器 / VAE）的目录 |
| `<CONFIG_DIR>` | 存放训练配置（训练 TOML、dataset TOML、`sample_prompts.txt`）的目录，通常按产物名分子目录 `<CONFIG_DIR>/<name>/` |
| `<OUTPUT_DIR>` | 训练产物（LoRA 权重、日志）的输出根目录，示例中产物落在 `<OUTPUT_DIR>/<name>_lora` |
| `<DATASETS_DIR>` | 训练图片与 caption 的根目录，每个数据集一个子目录 `<DATASETS_DIR>/<name>/`，子文件夹（subset）再按角色/内容划分 |

具体取值由你的安装位置决定，例如 `<MODELS_DIR>` 可能是 `D:/models/anima`，`<DATASETS_DIR>` 可能是 `D:/datasets`——指南不预设任何绝对路径。

---

## 目录

1. [基础事实：Anima 与 Trainer](#一基础事实anima-与-trainer)
2. [核心概念：先建立正确的调参模型](#二核心概念先建立正确的调参模型)
3. [参数决策流程（六步法）](#三参数决策流程六步法)
4. [核心参数详解](#四核心参数详解)
5. [按训练目标的配置模板](#五按训练目标的配置模板)
6. [数据集与 Caption 设计](#六数据集与-caption-设计)
7. [实验方法](#七实验方法)
8. [排障诊断](#八排障诊断)
9. [小显存（8GB）专属策略](#九小显存8gb专属策略)
10. [附录](#十附录)

---

# 一、基础事实：Anima 与 Trainer

## 1.1 Anima 底模是什么

| 项目 | 事实 |
|---|---|
| 发布方 | Circlestone Labs × Comfy Org |
| 架构 | ~2B 参数 DiT（基于 Cosmos Predict-2 2B） |
| 文本编码器 | Qwen3-0.6B (base)，另有 T5 token IDs 双路输入，默认各 512 token |
| VAE | Qwen-Image VAE |
| 训练范式 | **Rectified Flow（flow matching）**，不是 SD1.5/SDXL 的 epsilon 噪声预测 |
| 显存需求 | 推理最低 8GB |

文本条件路径：`Qwen3 tokenizer → Qwen3 encoder → LLM Adapter → DiT cross-attention`。社区存在 2.9B 扩层变体，但官方底模是 2B；本指南以 Anima Base v1.0（`anima-base-v1.0.safetensors`）为准。

**Flow matching 的含义**：训练时构造 `x_t = (1-t)·x₀ + t·ε`，模型学习预测 `ε - x₀`（速度方向），而不是 SDXL 的噪声残差。timestep 采样方式和 `discrete_flow_shift` 直接决定模型主要在哪个 flow 区间学习。

## 1.2 Anima-Standalone-Trainer 是什么

- 基于 sd-scripts 构建的独立 Anima LoRA 训练环境，支持 Windows / Linux，带 Web UI（localhost:3000），当前只支持 LoRA 训练
- 命令行入口：`anima_train_network.py --config_file <训练TOML>`
- README 明确提示：部分继承自 sd-scripts 的功能可能尚未完整支持，高级选项先小规模验证再用

## 1.3 ⚠️ 与 SDXL 通用经验的差异（不要照抄的部分）

以下是**源码核实**过的差异点，从其他模型教程抄来的参数可能无效甚至适得其反：

| SDXL 教程常见做法 | Anima 上的实际情况 |
|---|---|
| `noise_offset`（0.05~0.1） | **无效**。参数能被接受（来自 sd-scripts 基础库），但 Anima flow matching 损失路径不调用它 |
| `min_snr_gamma`（5~8） | **无效**。同上，flow matching 路径不使用 SNR 加权 |
| `weighting_scheme = logit_normal` | **无效**。Anima 只支持 `sigma_sqrt` / `cosmap` / `none`，其他值静默回退为 none |
| subset 级 `caption_dropout_rate` | **有效但机制不同**：trainer 会取所有 subset 的最大值并迁移为全局 embedding-level caption dropout（日志显示 `Migrating subset caption dropout rate`），与 TE 缓存兼容。Anima 没有 SDXL 式逐 batch 随机丢 caption 的行为 |
| `shuffle_caption = true` | **不可用**。trainer 在 `cache_text_encoder_outputs` 开启时 assert 强制要求 shuffle=false（Anima 标准配方即缓存全开），写 true 直接中止训练 |
| `keep_tokens` | 有效但惰性：shuffle 被禁用后它没有实际作用，保留无害 |
| SDXL LR 直接套用 | 不适用。DiT + flow matching 的 LR 尺度不同，参考本指南第 4.1 节 |

---

# 二、核心概念：先建立正确的调参模型

## 2.1 学习强度公式

LoRA 的最终效果大致由三个因子共同决定：

```
学习强度 ≈ 学习率(LR) × 有效训练次数 × LoRA容量(Rank)
有效训练次数 ≈ 图片数 × Repeats × Epochs
```

**过拟合不是"训练了 20 epoch 就会发生"，而是 数据量 × repeats × steps × LR × rank 共同作用的结果。**

## 2.2 每图曝光次数（最实用的训练量度量）

不要用"训练几个 epoch"思考，用每张图平均被看了多少次：

```
E_图 ≈ steps × global_batch ÷ (图片数 × repeats)
```

例：100 张图、batch=1、repeat=1、steps=2000 → 每图约 20 次曝光。

| 每图曝光 | 含义 |
|---:|---|
| 5~10 | 很保守，效果弱 |
| 10~20 | **常用起点** |
| 20~30 | 强学习 |
| 30~50 | 高风险区 |
| 50+ | 很容易开始记忆训练集 |

反向用法：先定目标曝光，再反推 steps。如 100 张图目标 15~25 次 → steps ≈ 1500~2500（batch=1, repeat=1）。

## 2.3 步数换算

```
steps/epoch ≈ (图片数 × repeats) ÷ global_batch
global_batch = per-GPU batch × GPU 数 × gradient_accumulation_steps
```

## 2.4 效果参数 vs 工程参数（第一原则）

| 类别 | 参数 | 目标 |
|---|---|---|
| **效果参数** | 数据、Caption、Resolution、Rank、LR、Steps、Repeats、Dropout、Timestep、Flow Shift | 决定模型学到什么 |
| **工程参数** | Gradient Checkpointing、Flash Attention、Cache、Blocks to Swap、Offload、Torch Compile、Workers | 决定能不能跑、跑多快 |

**永远不要用工程参数"调画风"，也不要在效果 A/B 实验中同时改工程参数。**

## 2.5 参数重要性分级

| 等级 | 参数 |
|---|---|
| A（决定性） | 数据集质量与结构、Caption、Resolution、Batch、Repeats、LR、Steps、Rank/Alpha |
| B（重要） | Optimizer、Scheduler、Warmup、Timestep sampling、Flow Shift |
| C（辅助） | Dropout、Weight Decay、Validation |
| D（工程） | Cache、Checkpointing、Flash Attention、Offload、Multi-GPU |

**1~A 级参数决定了绝大多数实际结果。** 遇到"LoRA 不像"时，先查数据与 caption，不要先动 Flow Shift / Scheduler / Optimizer。

---

# 三、参数决策流程（六步法）

```
第1步 数据集      → 决定 Resolution 和一切的上限
第2步 显存        → 决定 Resolution / Batch / 工程开关
第3步 Rank/Alpha  → 由数据量和概念复杂度决定
第4步 LR          → 由目标类型和 Rank 决定
第5步 Steps       → 由每图曝光目标反推
第6步 冻结其余     → timestep/shift/正则化第一轮不动
```

## 第 1 步：数据集决定一切

| 数据原始尺寸 | 建议 Resolution |
|---|---|
| 主体在 1024 左右 | 1024 |
| 主体 1536/2048+ 且显存允许 | 1536 |
| 大量 512 小图 | 仍 1024，但开 `bucket_no_upscale`，并接受小图信息量有限（resize 不创造信息） |

## 第 2 步：显存决定 Batch 和工程开关

| 显存 | 建议 |
|---|---|
| 8GB | Resolution 1024、batch 1、grad_accum 1、checkpointing ON、双缓存 ON |
| 12~16GB | 可试 batch 2 或 Resolution 1536 |
| 24GB+ | batch 2~4 或 1536 起步 |

## 第 3 步：Rank 由数据量和复杂度决定

| 数据量 | Rank / Alpha |
|---|---|
| 10~30 张 | 16 / 16 |
| 30~100 张 | 16 或 32 / = Rank |
| 100+ 张 | 32 / 32 |
| 复杂概念（人物+服装+风格混合、200+ 张） | 32~64，并同步压低 LR |

## 第 4 步：LR 由目标类型决定（见 4.1）

## 第 5 步：Steps 用曝光量反推（见 2.2）

## 第 6 步：第一轮固定项

```
timestep_sample_method = logit_normal
discrete_flow_shift    = 3.0
network_dropout        = 0
weight_decay           = 0.01
optimizer              = AdamW8bit
scheduler              = cosine
warmup                 = 100
```

等基线稳定后，再按"一次只改一个变量"做二阶实验。

---

# 四、核心参数详解

以下 TOML key 名与 trainer 实际接受的一致（[training_arguments] / [network_arguments] / [anima_arguments] 分节）。

## 4.1 Learning Rate（`learning_rate`）

每一次梯度更新改变多少 LoRA 权重。

| 现象 | 判断 |
|---|---|
| 训练几百步变化剧烈、风格突然很重、构图绑定、strength 稍高就炸 | LR 太高 |
| 1500~2000 步后 LoRA 仍然很弱 | LR 太低，或 steps 不够，或 rank 太小，或 caption 有问题 |

**按目标类型的起步区间（AdamW8bit + cosine）：**

| 目标类型 | LR 起步区间 | 典型单值 |
|---|---|---|
| 人物/角色 | 5e-5 ~ 1.5e-4 | 1e-4 |
| 画师风格 | 3e-5 ~ 1e-4 | 5e-5 ~ 8e-5 |
| 服装 | 5e-5 ~ 1e-4 | — |
| 物体/概念 | 5e-5 ~ 1e-4 | — |
| 场景/环境 | 3e-5 ~ 8e-5 | — |

调整方法：学太猛 → 1e-4 → 7e-5 → 5e-5 逐级降；学不动 → 1e-4 → 1.5e-4 → 2e-4 逐级升。

> 注：Civitai 官方教程推荐 Prodigy 优化器（此时 `learning_rate = 1`，见 4.2），两种方案都可行，但不要混用两套 LR 语义。

## 4.2 Optimizer（`optimizer_type`）

**首选 AdamW8bit**：成熟、稳定、显存友好，与本指南全部 LR 经验配套。搭配 `optimizer_args = ["weight_decay=0.01"]`。

**替代方案 Prodigy**（Civitai 官方教程路线）：自动估算有效学习率，免去 LR 搜索。

```toml
optimizer_type = "Prodigy"
learning_rate = 1.0
optimizer_args = ["weight_decay=0.1", "decouple=true", "use_bias_correction=true", "d_coef=1.0"]
```

注意：Prodigy 是**独立体系**，`learning_rate=1` 不是"1.0 那么大的学习率"；d_coef 控制激进程度。切换后与其他经验值不可直接比较。

其余（AdamW / PagedAdamW / Lion / Muon / ScheduleFree 等）：显存富余或实验需要再研究，新手不要一上来碰。

## 4.3 Scheduler（`lr_scheduler`）与 Warmup（`lr_warmup_steps`）

- **cosine**：首选。前期快、后期慢，适合"先建概念后精修"。UI 默认。
- constant / constant_with_warmup：备选，constant 后期学习仍猛，易过拟合。

Warmup 经验值：总步数的 2%~10%。

| 总步数 | warmup |
|---:|---:|
| 1000 | 20~100 |
| 3000 | 60~200 |
| 5000 | 100~300 |

不要出现 warmup = 总步数一半的情况。

## 4.4 Weight Decay（`optimizer_args` 中 `weight_decay`）

默认 0.01。易过拟合可试 0.02~0.05（Prodigy 路线下常用 0.1）。**它不是解决过拟合的主要手段**——过拟合的第一处方是减 steps / 降 LR / 降 Rank / 修数据。

## 4.5 Rank（`network_dim`）与 Alpha（`network_alpha`）

Rank 是 LoRA 容量（能记多少），不是学习强度（改多快）。**两个不同维度，不要混着调。**

scale = alpha / rank。UI 默认与推荐做法：**alpha = rank**（16/16、32/32），实验最容易解释。alpha = rank/2（如 32/16）也合法，效果偏柔，但会引入额外变量。

| Rank | 定位 |
|---:|---|
| 8 | 极轻量：单一简单概念 |
| 16 | **通用首选**：普通人物、简单风格 |
| 32 | 复杂人物/画风/服装/场景常用 |
| 64 | 大容量：大型混合概念、200+ 张数据 |
| 128 | 通常没必要，容易变成记忆训练集 |

**Rank–LR 联动（重要）**：容量与强度必须匹配，防止"高容量+高LR+多步数"三连击导致过拟合。

| Rank | LR 上限参考 |
|---:|---|
| 8~16 | 8e-5 ~ 1.5e-4 |
| 32 | 5e-5 ~ 1e-4 |
| 64 | 3e-5 ~ 8e-5 |

**Rank 调整的判断**：LoRA 弱时按 steps → LR → rank 顺序排查，不要直接 16 → 128。脸部学不好时先查数据（发型剧变/侧脸过多/分辨率差），rank 加大只是"更努力地记住脏数据"。

## 4.6 Network Dropout（`network_dropout`）

默认 0。作用是训练时随机关闭部分 LoRA 通道，抑制过拟合、提高泛化。

- 常规：0
- 小数据集（10~15 张）明显过拟合：0.05，顽固时 0.1
- **不要**一上来 0.3/0.5，会把小容量 LoRA 的学习信号削掉
- 风格 LoRA 比人物 LoRA 更值得 A/B 测试（0 vs 0.05）
- 高级：`network_args` 中另有 `rank_dropout` / `module_dropout`，语义类似，留给二阶实验

## 4.7 训练哪个部件

| 参数 | 推荐值 | 说明 |
|---|---|---|
| `network_train_unet_only` | **true** | 冻结 Text Encoder，只训 DiT 侧。90% 的场景都该开 |
| `text_encoder_lr` | 0 | TE 冻结时置 0 |
| `llm_adapter_lr` | 0 | LLM Adapter 冻结。社区案例亦用 0 |

只有当目标是"让特殊 token 获得全新语义绑定"时才考虑训练 TE；那会显著增加显存、难度与过拟合风险。

## 4.8 Epochs vs Steps（训练长度管理）

**正式实验统一用 steps 思考**（不同数据集下"10 epoch"根本不是一个训练量）。trainer 支持 `max_train_steps` 或 `max_train_epochs` 二选一。

⚠️ **Progressive Resolution 的坑**（issue #46）：多分辨率调度曾出现数据集被重复展开、epoch 步数膨胀 4 倍的事故。若使用 Progressive Resolution，**必须用 `max_train_steps` 控制**并核对控制台输出的 `total optimization steps`，不要信 epoch。小显存档位第一轮建议直接 OFF。

按数据量推荐总步数（起点区间，非标准）：

| 数据量 | 总 steps |
|---|---:|
| 10~20 张 | 300~1000 |
| 20~40 张 | 800~2000 |
| 40~80 张 | 1200~3000 |
| 80~200 张 | 2000~5000 |
| 200+ 张 | 3000~8000 |

**保存策略**：`save_every_n_epochs` 或按 step 保存，每 250~500 步一存。最后一个 checkpoint 往往不是最好的——要找的是"哪一步开始自然、哪一步开始锁死"。

## 4.9 Repeats（dataset TOML 中 `num_repeats`）

一张图在一个 epoch 中被看到的次数。**它本质是"数据权重"，不是"训练增强"。**

| 数据量 | repeats |
|---|---|
| 10~20 张 | 4~8 |
| 20~50 张 | 2~4 |
| 50~100 张 | 1~2 |
| 100+ 张 | 1 |

**不要同时拉高 repeats 和 epochs**：20 张 × repeat 8 × 30 epoch = 4800 次曝光，完全不是"小训练"。

**subset 差异化加权（trainer 的强大功能）**：多个 `[[datasets.subsets]]` 可以给不同文件夹不同 repeats，实现朴素的数据加权：

```toml
# 核心风格 20 张 × repeat 5 = 100 次曝光/epoch
# 普通作品 100 张 × repeat 1 = 100 次曝光/epoch → 两组权重均衡
[[datasets.subsets]]
image_dir = "<DATASETS_DIR>/xxx/main"
num_repeats = 5
[[datasets.subsets]]
image_dir = "<DATASETS_DIR>/xxx/p"
num_repeats = 1
```

权重看 `图片数 × repeats` 的乘积，不要只看 repeat 数字。

## 4.10 Batch（`batch_size`）与 Gradient Accumulation（`gradient_accumulation_steps`）

- batch：一次前向/反向处理的图片数（dataset TOML 里，可按分辨率分别指定）
- grad accumulation：累积 N 次梯度再更新一次，等效放大 batch

8GB：**batch=1，grad_accum=1 或 2**。不要为 batch=2 牺牲分辨率或稳定性。

⚠️ sd-scripts 官方文档明确：batch=1×1600 步 ≠ batch=4×400 步，增大 batch 可能欠拟合，LR 不随之线性换算。grad accumulation 不是"免费大 batch"，它改变优化动态。

## 4.11 Resolution 与 Bucket

Resolution 不是"把图硬拉到 N×N"，而是在 AR bucketing 下作为 bucket 的基准面积。

| 参数 | 推荐值 | 说明 |
|---|---|---|
| `resolution` | 1024（8GB 档位主战场） | 1536 的 latent 面积是 1024 的 2.25 倍，显存/attention 压力远不止 +50% |
| `enable_bucket` | true | 混合宽高比必开，避免拉伸破坏构图（风格 LoRA 尤其怕这个） |
| `bucket_reso_steps` | 64 | bucket 粒度，不要动 |
| `bucket_no_upscale` | true | 小图不强行放大，省显存省磁盘避免插值痕迹 |
| `min_bucket_reso` / `max_bucket_reso` | 640 / 1024（随 resolution） | 注意：开启 no_upscale 后这两个边界可能被忽略（sd-scripts 明确行为），bucket 由原图尺寸参与决定 |

**什么时候值得 1536**：目标特征是超细线条/微小纹理/极细五官，且 1024 实测丢细节时。Resolution 应由"想让 LoRA 学什么尺度的特征"决定，不只是原图分辨率。

## 4.12 Anima 特有：Timestep 采样与 Flow Shift

`[anima_arguments]` 节：

```toml
[anima_arguments]
timestep_sample_method = "logit_normal"   # logit_normal | uniform
discrete_flow_shift    = 3.0              # t' = t·s / (1 + (s-1)·t)
# sigmoid_scale = 1.0                     # logit_normal 的分布陡峭度，默认不动
# weighting_scheme = "none"               # 仅 sigma_sqrt | cosmap | none
```

- **logit_normal**（默认，推荐）：timestep 分布集中在中间区域。社区案例与 UI 默认一致。
- **discrete_flow_shift**：改变 timestep 分布的偏移。shift=1 不偏移；3 是 UI 默认与社区常用起点。**它不是"学习变快"的旋钮**，shift 过高（>5）可能细节不稳、构图泛化变差。第一轮固定 3.0，二阶实验再 A/B 2/3/4。
- **weighting_scheme**：决定不同 timestep 的 loss 权重（与 timestep 采样是两回事）。默认 none（全 1），一般不动。

## 4.13 Cache（缓存）

| 参数 | 推荐 | 说明 |
|---|---|---|
| `cache_latents_to_disk` | **true** | VAE 只编码一次，训练直读 latent。无脑开 |
| `cache_text_encoder_outputs_to_disk` | **true** | TE 冻结时预计算 caption embedding。配合 unet_only 必开 |
| `cache_text_encoder_outputs` | true | 同上（内存缓存开关） |

例外：需要每步随机像素级增强（color_aug / random_crop）时 latent cache 不成立——见 6.6。Anima 的 embedding-level caption dropout 已做缓存兼容，不需为此关缓存。

## 4.14 显存工程参数

| 参数 | 推荐 | 说明 |
|---|---|---|
| `mixed_precision` | bf16 | 现代 NVIDIA 显卡（Ampere 及以后）支持 bf16；出现兼容问题才退 fp16 |
| `gradient_checkpointing` | **true** | 用计算换显存，8GB 档位必开 |
| `flash_attn` | 视环境而定：**已装则 true，未装写 false** | 省显存提速，不是效果参数，不参与 A/B。Windows 无官方轮子，用社区预编译（mjun0812/flash-attention-prebuild-wheels releases），**python/torch/cuda 三者必须与你的 venv 对齐**；FA3 轮子不适用 Blackwell 架构（如 50 系），这类卡装 FA2。一个已验证组合：flash-attn 2.8.3 + 对应 torch/cuda；不确定时保守取 false |
| blocks_to_swap | 0 | OOM 时才逐步加（VRAM↔RAM 搬运，额外吃 PCIe 带宽与系统内存；系统内存偏小的机器尤其明显） |
| activation offload | none | 同上，救命开关不默认开 |
| torch compile | false | 测试期 OFF（拖慢启动、复杂化 debug）；正式长训练可 ON |
| `max_data_loader_n_workers` | 0~4 | Windows + 小数据集 0~2 足够 |
| `persistent_data_loader_workers` | 缓存全开时可 false | 大 epoch 数且未缓存时 true 减少 epoch 间等待 |

**OOM 处理链（按序执行，不要跳步）**：

```
确认 batch=1 → 确认 resolution 1024 → gradient_checkpointing ON
→ flash_attn ON → blocks_to_swap 逐步加 → activation offload
→ 最后才考虑降 resolution
（不要先降 Rank——Rank 对显存的贡献远小于 Resolution/Activation）
```

## 4.15 Sampling（`[sample_arguments]`）：可选，默认关闭

**默认不配置训练中采样**——`[sample_arguments]` 与 `sample_prompts.txt` 都是可选项。训练中每个 epoch 采样会打断训练并额外耗时（参考量级：8GB 档位每张 512 图约 15~30 秒，5 条 prompt × 10 epoch 约多花 15~25 分钟，实际随显卡与分辨率变化）；checkpoint 的质量对比**完全可以训练完成后离线做**：对保存的各 checkpoint 用同一组固定 prompt + 固定 seed 在推理端生成对比图即可，效果相同且不占训练时间。

**仅当用户明确要求"训练中采样"时才加入**：

```toml
[sample_arguments]
sample_prompts = "<CONFIG_DIR>/<name>/sample_prompts.txt"
sample_every_n_epochs = 2
```

sample_prompts 格式（与 trainer 兼容）：

```text
@触发词, 1girl, black dress, standing, looking at viewer --w 512 --h 512 --d 42
```

- 固定同一组 prompt + 同 seed + 同尺寸，每个 checkpoint 之间**只变模型**，比较才有意义
- 风格 LoRA 的对比 prompt 应覆盖五类：训练集相似内容 / 训练集没见过的男性 / 动物 / 非人物场景 / 幻想机械——只有"陌生内容也能稳定出风格"才算真学到了风格

**Validation**：100+ 张数据可开 `validation_split = 0.1`、每 500 步验证一次（`max_validation_steps = 10` 控制每次验证成本）。train loss 降而 val loss 平/升 = 开始记忆训练集。但 validation loss 不能替代视觉判断——风格可能"变平均"而 loss 更低。

---

# 五、按训练目标的配置模板

以下模板默认：AdamW8bit 路线、小显存（8GB）单卡、1024 分辨率。各类型**只改少数几个参数**，其余与通用基线一致。

## 5.1 通用基线（所有类型出发）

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
max_train_epochs = 10
save_every_n_epochs = 2
logging_dir = "<OUTPUT_DIR>/<name>_lora/logs"
log_with = "tensorboard"
learning_rate = 1e-4
text_encoder_lr = 0
llm_adapter_lr = 0
optimizer_type = "AdamW8bit"
optimizer_args = ["weight_decay=0.01"]
lr_scheduler = "cosine"
lr_warmup_steps = 100
max_grad_norm = 1.0
mixed_precision = "bf16"
gradient_checkpointing = true
gradient_accumulation_steps = 1
flash_attn = false          # 已安装 flash-attn 时改 true（见 4.14）
max_data_loader_n_workers = 0
persistent_data_loader_workers = false
seed = 42

[anima_arguments]
timestep_sample_method = "logit_normal"
discrete_flow_shift = 3.0

[network_arguments]
network_module = "networks.lora_anima"
network_dim = 16
network_alpha = 16
network_train_unet_only = true
```

> `network_module` 必须是 `networks.lora_anima`（Anima 专用 LoRA 实现），不要用通用 `networks.lora`。

## 5.2 各目标类型差异表

| 参数 | 人物/角色 | 画师风格 | 服装 | 物体/概念 | 场景/环境 |
|---|---|---|---|---|---|
| Rank/Alpha | 16 | **32** | 16~32 | 16~32 | 32 |
| LR | 5e-5~1.5e-4 | **3e-5~8e-5** | 5e-5~1e-4 | 5e-5~1e-4 | 3e-5~8e-5 |
| Steps | 1k~2.5k | **2k~4k** | 1.5k~3.5k | 1k~3k | 2.5k~5k |
| Repeats | 1~4 | **1~2** | 1~3 | 1~3 | 1 |
| Dropout | 0 | 0~0.05 | 0~0.05 | 0 | 0~0.05 |
| 数据多样性要求 | 中 | **极高** | 高 | 中 | 高 |
| Caption 要求 | 高 | 高 | 很高（解耦角色/服装） | 高 | 很高 |

## 5.3 人物/角色 LoRA

目标：身份特征稳定（脸、发型、标志性服装）。

- 数据 20~80 张即可起步，质量 > 数量；脸部图占比要高，表情/角度/光照多样
- Caption：**固有属性**（触发词+发色瞳色）每张都写；**变化因素**（姿势/服装/场景）必须逐张写出来——这是让模型分清"哪些属于角色、哪些属于场景"的关键
- 坏 caption 示例：`girl, anime, beautiful, masterpiece`（没有区分度）
- 好示例：`@mychar, 1girl, long silver hair, red eyes, black dress, standing, outdoor`
- 典型轮次：50 张、repeat 2、batch 1 → 每 epoch 100 步；总 1500~2500 步
- face crop 增强对人物可用（风格 LoRA 不用）

## 5.4 画师风格 LoRA

目标：从大量不同内容中抽取跨内容稳定的视觉规律（线条/色彩/光影/五官画法/材质）。**风格 LoRA ≠ 人物 LoRA 放大版。**

- 数据：推荐 50~200 张，**多样性比数量重要**。最危险的是"80% 白发少女+60% 蓝背景"——LoRA 会学成"白发少女+蓝背景+该画师线条"
- 数据分层：核心代表作 20~40 张（repeat 2）/ 普通作品 50~100 张（repeat 1）/ 泛化作品（男性、动物、建筑、风景）20~50 张（repeat 1）
- Caption：**触发词 + 内容描述**。内容要解耦（不同角色、不同题材、不同构图都写清楚）；审美词（masterpiece/best quality）谨慎——它们与触发词强共现时会纠缠
- LR 5e-5 起步（比人物低），steps 更多（每图 10~30 次曝光）
- 验收标准：不是"风格最强"，而是**陌生内容上仍保持风格且不污染内容语义**；一个好的风格 LoRA 应该 0.6 有风格、1.0 明显、1.3 仍可用

## 5.5 服装 LoRA

- Caption 必须清楚区分 角色/服装/姿势/环境 四层，否则"这个角色穿这衣服"会学成"这角色=这衣服"
- 覆盖不同角色穿同一服装的数据最有价值

## 5.6 物体/概念 LoRA

- 单一物体（武器/玩具/产品）：Rank 16、LR 1e-4、1k~2.5k 步即可
- 复杂设计语言（机甲体系/建筑风格）：接近风格 LoRA 配置（Rank 32、低 LR、多步数）
- 透明背景素材可考虑 alpha mask

## 5.7 场景/环境 LoRA

- 空间关系复杂：Rank 32、LR 3e-5~8e-5、2500~5000 步
- 构图多样（远/中/近景、横/竖构图）是数据集第一要求

---

# 六、数据集与 Caption 设计

## 6.1 数量 ≠ 信息量：去相关

数据集 A（200 张但 150 张同角色、120 张半身、100 张蓝背景）对风格学习可能**不如**数据集 B（80 张覆盖人物/风景/动物/建筑/男女/远近）。判断标准：

> 数据集中哪些东西始终一致（→ 会被学进去），哪些不断变化（→ 需要写进 caption 让模型归因给 prompt）？

## 6.2 数据质量优先级

```
清晰 > 代表性 > 多样性 > 数量
```

- 必删：同图不同裁剪/放大/截图/水印版/压缩版（重复图=隐式加权，风格 LoRA 会把特定构图当风格）
- 但也不要只留"最精美 20 张"——那学到的是"代表作"而非"整体风格分布"
- 统计"独立视觉信息数量"，不要只数文件数

## 6.3 风格数据集的多样性矩阵（自检表）

| 维度 | 要求 |
|---|---|
| 性别/年龄 | 多样 |
| 主体类型 | 人物/动物/物体/环境 |
| 镜头 | 近/中/远 |
| 姿势/构图 | 多样 |
| 背景 | 室内/室外 |
| 光照/色调 | 多样 |
| 画面复杂度 | 多样 |

## 6.4 Caption 三层结构

```
第1层 触发词     @artist_x（每张都有，永远放最前）
第2层 主体       1girl / 1boy / city / wolf / robot
第3层 主要内容   发色服装姿势场景镜头（写"变化因素"）
```

- 原则：**caption 描述内容，LoRA 学习共同视觉规律**
- 判断某个特征要不要写进 caption：**"我未来希望通过 prompt 独立控制它吗？"** 想控制 → 写；想让 LoRA 学 → 不写（如画师的粗黑线+低饱和阴影特征应留在图里让触发词吸收）
- 触发词选择：不常用、不与常用词冲突、简短稳定（`@myartist` 这种好于 `art`/`style`）；`@` 前缀是 Civitai 教程推荐的防碰撞做法
- tag 风格 caption（danbooru 标签）：Anima 下 `shuffle_caption` 必须 false（与 TE 缓存硬性不兼容，见 1.3）；防 tag 顺序绑定改用 caption dropout（0.05）与触发词前置
- 质量词（masterpiece/best quality）：除非确认在你的体系里有用，否则不要每张都写——它们会和触发词纠缠

## 6.5 增强决策表

| 增强 | 人物 | 风格 | 物体 | 场景 |
|---|---|---|---|---|
| flip_aug | 可试 | 谨慎（有方向性构图/文字/logo 时有害） | 可试 | 关 |
| color_aug | 偶尔 | **关**（会摧毁画师色彩体系） | 看目标 | 关 |
| random_crop | 偶尔 | **关**（破坏构图学习） | 可试 | 关 |
| face_crop_aug_range | 可试 | 关 | 无意义 | 无意义 |

⚠️ color_aug / random_crop 与 latent cache **天然冲突**（同一图每次产生不同 latent）。缓存全开的干净基线应全部关闭增强。

## 6.6 真正值得做的不是"增强"而是"补数据"

50 张原图 + random crop，不如真正补 30 张不同构图的作品。对风格学习，真实多样性 > 随机变换。

---

# 七、实验方法

## 7.1 单变量原则

```
错误：实验A(rank16, lr1e-4, shift3, 1024) vs 实验B(rank32, lr2e-4, shift5, 1536)
     → A/B 谁好你根本不知道为什么

正确：基线(rank16, lr1e-4) → 只改 rank → 只改 lr → 只改 steps
```

不要同时改变"容量"（Rank）和"强度"（LR/Steps）。

## 7.2 推荐实验矩阵（以风格 LoRA 为例）

| 实验 | Rank | LR | Steps | 变量 |
|---|---:|---:|---:|---|
| A | 16 | 5e-5 | 2000 | 基线 |
| B | 32 | 5e-5 | 2000 | 只改 Rank |
| C | 32 | 7e-5 | 2000 | 只改 LR |
| D | 32 | 5e-5 | 3000 | 只改 Steps |

第二轮测 dropout（0 vs 0.05），第三轮才碰 flow shift（2/3/4）。

## 7.3 Checkpoint 挑选

典型曲线（人物 LoRA）：

```
500  弱
1000 不错
1500 非常像
2000 脸开始固定
2500 姿态背景锁死 → 最佳点在 1200~1800
```

保存间隔 250~500 步；训练完成后，对保存的各 checkpoint 用**固定 prompt + 固定 seed** 在推理端离线生成对比图（同一组 prompt 只变模型），选"自然且未锁死"的那个。不必依赖训练中采样（见 4.15）。

## 7.4 LoRA Strength 检验

训练完成后在推理端测 strength 0.6 / 0.8 / 1.0 / 1.2：

- 好的 LoRA：0.6 有风格，1.0 明显，1.3 仍可用（曲线平缓）
- 坏的 LoRA：0.5 没感觉、1.0 突然爆炸（太集中、泛化差）
- **不要用 strength 补偿训练失败**：需要 1.5 才明显 = 训练不足，应回去加 steps/LR；0.5 就炸 = 过拟合，回去减 steps/LR/修数据

## 7.5 实验记录表

| Run | 数据 | Repeat | Res | Rank | LR | Steps | Dropout | 最佳ckpt | 泛化 |
|---|---:|---:|---|---:|---|---:|---:|---:|---|
| A | 100 | 1 | 1024 | 16 | 5e-5 | 1500 | 0 | 1000 | 好 |
| B | 100 | 1 | 1024 | 32 | 5e-5 | 1500 | 0 | 1250 | 好 |

十几次后你会拥有自己的 Anima 参数经验——比网上找"神秘最佳参数"可靠得多。

---

# 八、排障诊断

## 8.1 症状 → 第一检查

| 现象 | 第一检查 |
|---|---|
| LoRA 很弱 | Steps / LR |
| LoRA 太强 | Steps / LR |
| 训练集内容很像、陌生内容不像 | 数据多样性 / Rank / Steps |
| 风格和固定角色/构图绑死 | 数据集 / Caption |
| 训练很慢 | Cache / Attention / DataLoader |
| OOM | 见 4.14 处理链 |
| loss 很好但图不好 | 采样对比 / 数据集 |
| 不同 prompt 都画成训练集样子 | 风格-内容纠缠（见 8.2） |

## 8.2 风格-内容纠缠专项

**症状**：LoRA 激活后老头长出少女脸、白天 beach 变霓虹夜景、所有输出带训练集的固定构图/色调/角色模板。

**原因**：数据集里某个内容特征与画师风格强共现（90% 白发女孩 → white_hair 与 artist 绑定）。

**处方（按优先级）**：
1. 补反例数据：男性/老人/动物/建筑/机械/风景（让模型发现白发不是共同因素）
2. caption 解耦：把变化因素全部写清楚
3. 删除重复构图图
4. 降 steps / LR
5. 以上都做了才考虑 dropout 0.05

## 8.3 "LoRA 太弱"处方链（按序，一次一步）

```
① 加 Steps（1500→2500）
② 加 LR（1e-4→1.5e-4）
③ 加 Rank（16→32）
④ 检查 caption 是否过度描述（把该学的东西都"说"掉了）
⑤ 检查数据质量
```

## 8.4 "LoRA 太强/过拟合"处方链

```
① 减 Steps（3000→2000，或直接选早的 checkpoint）
② 降 LR（1e-4→5e-5）
③ 降 Rank（32→16）
④ dropout 0→0.05
⑤ 检查 caption（很多"过拟合"真正的来源）
⑥ weight_decay 0.01→0.05（最后的手段）
```

## 8.5 训练启动后无报错直接退出（静默崩溃）

启动脚本（.bat）通常不检查 errorlevel，进程被系统杀死时不会有 traceback，只会看到"Training finished."。诊断方法：查 Windows 事件日志的应用程序错误（APPCRASH）。

**一个已确认的案例**：`python.exe` 在 `torch_cpu.dll` 中报 c0000005 访问冲突，发生在 DiT 加载阶段。机理：trainer 以 **fp32 在 CPU 侧构建 2B 参数 DiT（系统内存峰值 ≈ 8~9GB）**，当**系统内存总量偏小**（例如 16GB 级）且空闲不足时会被系统杀死。同一环境此前多次成功 → 说明这是**间歇性的内存压力问题，而非配置错误**。

处方（按序）：
1. 关闭大内存程序（浏览器多标签等），保证空闲内存 ≥ 9GB 后重跑
2. 复现则用 WER 事件日志确认崩溃模块（`torch_cpu.dll` = torch 层问题，与训练配置无关）
3. 仍复现：重建 venv 到一个已知稳定的组合 **Python 3.12 + torch 2.7.0+cu128**（flash-attn 轮子需同步换为 torch2.7 版本）

## 8.6 调参优先级总链（结果不好时永远按这个顺序排查）

```
① 数据集质量 → ② Caption → ③ Resolution → ④ Repeats/总Steps
→ ⑤ LR → ⑥ Rank → ⑦ Dropout/Weight Decay
→ ⑧ Timestep/Flow Shift → ⑨ 高级模块LR → ⑩ 多卡/工程参数
```

**1~6 决定绝大多数结果。** 不要一遇问题就去动 Flow Shift / Scheduler / Optimizer / Alpha。

---

# 九、小显存（8GB）专属策略

> 本章适用于 **8GB 显存档位**（本指南已验证的最小档）。显存更大时不必照搬，可直接放宽 Resolution/Batch（见第 3 章第 2 步的档位表）。

## 9.1 固定项（锁死不动）

```text
Resolution = 1024        Batch = 1       Grad Accumulation = 1
bf16       Gradient Checkpointing = ON
Cache Latents = ON       Cache Text Encoder = ON
AdamW8bit  Rank = 16~32
```

## 9.2 核心思路

- 8GB 的主要资源应该给 resolution / activation，而不是 Rank——Rank 不是最大的显存敌人，Resolution 和 Activation 才是
- 1536 的 latent 面积是 1024 的 2.25 倍，只有"超细线条/纹理是核心且 1024 实测丢失"时才试
- 优先"多次小实验 + 多存 checkpoint"，不要一次 1536+batch2+rank64 硬顶
- OOM 按第 4.14 节处理链逐级加开关
- **系统内存也是约束**：DiT 加载在 CPU 侧以 fp32 构建 2B 参数模型，内存峰值 ≈ 8~9GB——系统内存总量偏小（16GB 级）时，训练前应关闭大内存程序，否则可能在加载阶段被系统静默杀死（见 8.5）

## 9.3 Windows 专项

- `max_data_loader_n_workers = 0~2`（Windows 进程启动开销大，小数据集不值得开多 worker）
- 训练用 .bat 设置 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` 可减少显存碎片

---

# 十、附录

## 10.1 高级参数（二阶实验再碰）

`[training_arguments]` 支持分模块学习率；`[network_arguments]` 的 `network_args` 支持分模块 Rank：

```toml
# 分模块 LR（None=跟基础LR，0=冻结，数值=独立LR）
self_attn_lr = 1e-4      # 自注意力：图像内部 token 关系
cross_attn_lr = 5e-5     # 交叉注意力：文本条件→图像
mlp_lr = 5e-5            # MLP：特征变换容量
mod_lr = 2e-5            # AdaLN 调制：timestep/条件调制

# 分模块 Rank（network_args）
network_args = [ "self_attn_dim=32", "cross_attn_dim=32", "mlp_dim=16", "mod_dim=8" ]
```

适用场景：已确认某类模块学得太激进/不够时的二阶优化。**第一轮基线不要碰**（项目 README 提示部分高级功能可能不完整）。

## 10.2 常用 TOML key 速查

| 节 | key | 常用值 |
|---|---|---|
| model_arguments | dit_path / qwen3_path / vae_path | 本地模型路径 |
| dataset_arguments | dataset_config | dataset TOML 路径 |
| dataset_arguments | cache_latents_to_disk / cache_text_encoder_outputs(_to_disk) | true |
| training_arguments | learning_rate / optimizer_type / optimizer_args / lr_scheduler / lr_warmup_steps | 见第 4 节 |
| training_arguments | max_train_epochs 或 max_train_steps / save_every_n_epochs | 见 4.8 |
| training_arguments | mixed_precision / gradient_checkpointing / gradient_accumulation_steps / flash_attn | bf16 / true / 1 / false |
| anima_arguments | timestep_sample_method / discrete_flow_shift | logit_normal / 3.0 |
| sample_arguments | sample_prompts / sample_every_n_epochs | **可选，默认不写**（用户明确要求训练中采样时才加；见 4.15） |
| network_arguments | network_module / network_dim / network_alpha / network_train_unet_only | networks.lora_anima / 16 / 16 / true |
| dataset TOML general | enable_bucket / bucket_no_upscale / bucket_reso_steps / min_bucket_reso / max_bucket_reso / shuffle_caption / keep_tokens | true / true / 64 / 640 / 1024 / false / 1 |
| dataset TOML datasets | resolution / batch_size / caption_extension | [1024,1024] / 1 / ".txt" |
| dataset TOML subsets | image_dir / num_repeats | 路径 / 1 |

**无效/勿用 key**：`noise_offset`、`min_snr_gamma`（Anima flow matching 下无效）、`weighting_scheme = "logit_normal"`（非法值，静默回退 none）。

## 10.3 事实来源

- trainer 源码：`Anima-Standalone-Trainer/library/anima_train_utils.py`（timestep/flow/weighting/分模块LR 参数定义）、`networks/lora_anima.py`（分模块 dim/ dropout）、`anima_train_network.py`
- Anima-Standalone-Trainer README 与 issues（#46 Progressive Resolution 步数膨胀）
- Civitai：《A Complete Beginner's Guide to Local Anima LoRA Training》（@ 触发词、Prodigy 方案、dim 分级、batch 按显存）
- HuggingFace `circlestone-labs/Anima` 模型卡（2B / Cosmos Predict-2 / Qwen3-0.6B）
- sd-scripts 文档（batch≠LR 换算、bucket 行为、keep_tokens）
