---
name: anima-lora-config
description: 根据 Anima LoRA 训练集结构（图片数/子文件夹/caption 风格/触发词）和训练目标（人物/画师风格/服装/物体/场景）生成 Anima-Standalone-Trainer 的训练配置三件套（训练 TOML + dataset TOML + 启动脚本；训练中采样为可选项，仅用户明确要求时才额外编写 sample_prompts.txt），并给出 checkpoint 挑选计划与调参建议。用户要求"写 Anima LoRA 训练配置/调参/生成训练 TOML/配一个 LoRA 训练"时使用。
---

# SKILL：Anima LoRA 训练配置生成器

针对 Anima-Standalone-Trainer（gazingstars123，基于 sd-scripts）+ Anima Base v1.0 底模（~2B DiT + Qwen3-0.6B 文本编码器 + Qwen-Image VAE，Rectified Flow）。

> **本 skill 不含任何预设的本地路径或硬件假设。** 所有环境相关值（安装位置、模型路径、显存、已装组件）必须在第 1 步**探测或向用户确认**后使用。下面所有出现的 `<PLACEHOLDER>` 都由这一步的结果填充。

## §0 环境探测（生成配置前必须完成）

不要假设用户环境。按顺序获取以下信息——**能从磁盘探测的自己去探测，探测不到的必须问用户，不许填默认值后假装已知**：

| 项 | 获取方式 | 影响 |
|---|---|---|
| **操作系统** | 探测或询问 | Windows/Linux 决定启动脚本形态与 DataLoader worker 建议 |
| **trainer 安装路径** | 找 `anima_train_network.py` 所在目录 | 启动脚本的 python 入口与工作目录 |
| **Python 环境** | trainer 目录下是否有 `venv/`；或用户指定 | 启动脚本如何激活环境 |
| **模型三件路径** | 问用户：DiT / Qwen3 / VAE 三个权重文件的实际位置 | `[model_arguments]` 三个路径 |
| **数据集根目录** | 问用户，或从现有 caption/图片位置推断 | dataset TOML 的 `image_dir` |
| **配置输出目录** | 问用户希望配置写到哪里 | 三件套的落盘位置 |
| **GPU 显存** | 询问（或 `nvidia-smi`） | Resolution / Batch / 工程开关，见 decisions.md §7 |
| **系统内存** | 询问 | 内存不足会让 DiT 加载阶段崩溃，见 troubleshooting.md §6 |
| **flash-attn 是否可用** | 探测 venv 中是否已安装；不确定则按 false 生成 | `flash_attn` 取值；**不确定时取保守值 false**，并告知用户如何确认与启用 |

探测到的结论要在生成配置前用一句话向用户复述确认（尤其模型路径与显存档位），避免基于错误前提生成一整套配置。

## §1 资产文件（按需读取，勿一次全读）

| 文件 | 触发时机 |
|---|---|
| `assets/templates.md` | **每次生成配置前必读**：配置文件模板、占位符对照与格式规范 |
| `assets/decisions.md` | 数据量/目标类型定 Rank、LR、Steps、Repeats 需要完整决策表时读 |
| `assets/parameters.md` | 用户询问某个参数含义、或需要调整非默认参数时读 |
| `assets/troubleshooting.md` | 用户报告训练结果问题（太弱/太强/过拟合/纠缠/OOM）时读 |
| `references/Anima_LoRA_调参指南.md` | 需要向用户解释原理、或用户想要完整参考文档时指向它 |

路径相对本 SKILL.md 所在目录：`assets/<file>`、`references/<file>`，不依赖任何绝对路径或安装位置。

## §2 工作流（五步，不得跳步）

### 第 1 步：收集输入

先做 §0 环境探测，再确认以下训练相关信息（用户没说清的要问；数据集在本地时**自己扫描目录核实**，不要只信用户口述）：

| 输入项 | 获取方式 |
|---|---|
| 训练目标类型 | 问用户：人物/角色、画师风格、服装、物体概念、场景环境、混合概念 |
| 数据集路径与结构 | 扫描用户给的数据集目录：子文件夹划分、每个子文件夹图片数 |
| Caption 风格 | 抽查 2~3 个 .txt：danbooru 标签还是自然语言？触发词是什么？是否过度描述/缺失变化因素 |
| 触发词 | 从 caption 首位提取；没有则建议一个（不常用词 + `@` 前缀） |
| 显卡/显存 | 见 §0；按档位调整 |
| 已安装组件 | 见 §0；flash-attn 探测结果决定 `flash_attn` 取值 |
| 期望 LoRA 强度定位 | 可选问：强绑定（人物还原）vs 柔性可叠加（弱风格） |

### 第 2 步：判定目标类型与数据档位

按 §3 的表把「目标类型 × 图片数」映射到参数档位。图片数用**去相关后的有效数量**估计：同图多裁剪/同角色高度重复的图，按打折扣的数量算（风格 LoRA 尤其要扣）。

### 第 3 步：查决策表定参

按优先级顺序定参（每一步只被上一步结果决定）：

```
① 数据质量/多样性结论 → 是否建议先补数据
② 显存 → Resolution / Batch / 工程开关
③ 目标类型 × 图片数 → Rank/Alpha、Repeats
④ 目标类型 → LR
⑤ 目标曝光次数（人物 10~25，风格 10~30）→ 反推 Steps / Epochs
⑥ 其余全部冻结为基线值（timestep=logit_normal, shift=3.0, dropout=0,
   wd=0.01, AdamW8bit, cosine, warmup=100）
```

完整决策表见 `assets/decisions.md`。

### 第 4 步：生成配置三件套（默认）

读 `assets/templates.md`，按模板生成三个文件，写入用户指定的配置目录 `<CONFIG_DIR>/<name>/`（`<name>` 用数据集/触发词小写名）：

1. `<name>_lora_stage1.toml` —— 训练主配置
2. `dataset_<name>.toml` —— 数据集配置（每个子文件夹一个 subset）
3. `train_<name>.bat`（Windows）或 `train_<name>.sh`（Linux）—— 启动脚本

**采样是可选项，默认不写**：用户未明确提出训练中采样时，不生成 `sample_prompts.txt`，主配置里也不写 `[sample_arguments]`。checkpoint 质量对比默认在训练完成后离线做（固定 prompt + 固定 seed 推理各 checkpoint）。仅当用户明确提出"训练中采样/训练时出图"时，才加第 4 个文件 `sample_prompts.txt`（3~5 条固定采样 prompt，含训练集相似内容 + 至少 1 条训练集没有的内容用于泛化检查）并在主配置插入 `[sample_arguments]` 块。

**格式硬约束（违反即配置无效或行为异常）：**
- 路径全部用 `/` 正斜杠（TOML 转义），具体路径来自 §0 探测结果
- `network_module = "networks.lora_anima"`，不是 `networks.lora`
- `network_train_unet_only = true`、`text_encoder_lr = 0`、`llm_adapter_lr = 0`
- **禁止输出** `noise_offset`、`min_snr_gamma`（Anima flow matching 下无效）
- **禁止输出** `weighting_scheme = "logit_normal"`（非法值，静默回退 none；合法值仅 sigma_sqrt/cosmap/none，默认不写）
- `lr_warmup_steps` ≈ 总步数的 2%~10%
- Steps 与 Epochs 二选一：给 `max_train_epochs` + `save_every_n_epochs`（多数用户习惯），但**换算并告知对应的总步数**；若使用 Progressive Resolution 则必须改用 `max_train_steps`
- `shuffle_caption = false`（**固定**，任何 caption 风格）：trainer 源码在 `cache_text_encoder_outputs` 开启时 assert 强制要求 shuffle=false（`is_text_encoder_output_cacheable()`），Anima 标准配方下 shuffle 不可用；`keep_tokens = 1` 保留（无 shuffle 时惰性无害）
- caption 是 tag 风格时 `caption_extension = ".txt"`

### 第 5 步：输出说明

生成文件后，附上：

1. **参数一览表**：本次每个非基线参数的值和理由（一句话）
2. **总步数换算**：`steps/epoch = Σ(子文件夹图片数 × repeats) ÷ global_batch`，总 steps = 每图曝光 × 图片数 ÷ global_batch
3. **Checkpoint 挑选计划**：保存间隔、预期最佳区间、训练后离线对比用的固定 prompt + seed 组（3~5 条，对话中给出即可，不落盘——除非用户要求训练中采样）
4. **第二轮实验建议**：基于首轮可能结果给出 1~2 个单变量实验（如 rank 16→32 或 lr ±50%）
5. **数据改进建议**：扫描中发现的 caption 问题、多样性缺口、重复图嫌疑

> 打标/caption 的具体规则（该写什么、不该写什么、标签怎么规范化）不在本 skill 范围内，由 `anima-style-lora-caption` skill 负责；本 skill 只在第 5 步给数据集层面的改进提示。

## §3 精简决策表（最常用组合）

默认：AdamW8bit + cosine + warmup 100 + wd 0.01 + bf16 + grad_accum 1 + 1024 分辨率 + bucket 开 + no_upscale 开。

### 目标类型 × 建议参数

| 参数 | 人物/角色 | 画师风格 | 服装 | 物体/概念 | 场景/环境 |
|---|---|---|---|---|---|
| Rank/Alpha | 16 | **32** | 16~32 | 16~32 | 32 |
| LR | 1e-4 | 5e-5~8e-5 | 7e-5~1e-4 | 7e-5~1e-4 | 5e-5~8e-5 |
| 目标每图曝光 | 10~25 | 10~30 | 10~25 | 10~25 | 10~30 |
| Repeats | 1~4 | 1~2 | 1~3 | 1~3 | 1 |
| Dropout | 0 | 0~0.05 | 0~0.05 | 0 | 0~0.05 |

### 图片数 → Rank / Repeats

| 有效图片数 | Rank/Alpha | Repeats |
|---|---|---|
| 10~30 | 16 | 4~8（目标曝光换算优先） |
| 30~100 | 16（人物）/ 32（风格） | 1~2 |
| 100+ | 32（复杂概念 64+压低 LR） | 1 |

### 显存 → 工程配置

| 显存 | Resolution | Batch | 必开 |
|---|---|---|---|
| 8GB | 1024 | 1 | grad_ckpt、双缓存；OOM 时按 blocks_to_swap → activation_offload 链 |
| 12~16GB | 1024~1536 | 1~2 | grad_ckpt、缓存 |
| 24GB+ | 1536 可选 | 2~4 | 缓存 |

> 完整档位与 OOM 处理链见 `assets/decisions.md` §7 与 `assets/troubleshooting.md` §5。

### 步数换算（batch=1 时）

```
steps/epoch ≈ 图片数×repeats；总steps ≈ 图片数 × repeats × epochs
总steps目标 = 目标每图曝光 × 图片数 ÷ global_batch
```

示例：100 张、repeat 1、batch 1、目标 20 次曝光 → 总 2000 steps → 若每 epoch 100 步则 20 epoch（通常设 max_train_epochs，save_every 2）。

## §4 输出示例（对话中如何呈现）

生成文件后不要粘贴整个 TOML（用户自己会打开文件），对话中只给：

- 建了哪些文件（完整路径列表）
- 参数决策表（Markdown 表格：参数 | 值 | 理由）
- 步数换算与 checkpoint 挑选计划
- 第二轮实验建议
- 数据改进建议（如有）

## §5 红线（任何时候不得违反）

1. 不照搬 SDXL 教程参数：`noise_offset`/`min_snr_gamma` 对 Anima 无效
2. 不同时改"容量"（Rank）和"强度"（LR/Steps）的实验建议
3. 不在第一轮配置里启用 Progressive Resolution、分模块 LR/Rank、dropout>0.1、shift≠3
4. LR 建议必须与 Rank 联动（rank↑ 则 lr↓，见 decisions.md 联动表）
5. 风格 LoRA 必须提醒：数据多样性 > 数量；凡做采样对比（训练中或训练后离线），prompt 必须含训练集外内容
6. **不假设用户环境**：路径、显存、已装组件一律来自 §0 探测或用户确认；探测不到就问，不填默认值冒充已知
7. 若用户提供的旧配置里含 `noise_offset` / `min_snr_gamma`，指出这是对 Anima 无效的参数（可删除）
