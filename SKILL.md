---
name: anima-lora-config
description: 根据 Anima LoRA 训练集结构（图片数/子文件夹/caption 风格/触发词）和训练目标（人物/画师风格/服装/物体/场景）生成 Anima-Standalone-Trainer 的训练配置三件套（训练 TOML + dataset TOML + 启动脚本；训练中采样为可选项，仅用户明确要求时才额外编写 sample_prompts.txt），并给出 checkpoint 挑选计划与调参建议。用户要求"写 Anima LoRA 训练配置/调参/生成训练 TOML/配一个 LoRA 训练"时使用。
---

# SKILL：Anima LoRA 训练配置生成器

针对 Anima-Standalone-Trainer（gazingstars123，基于 sd-scripts）+ Anima Base v1.0 底模（~2B DiT + Qwen3-0.6B 文本编码器 + Qwen-Image VAE，Rectified Flow）。

> **本 skill 不含任何预设的本地路径或硬件假设。** 所有环境相关值（安装位置、模型路径、显存、已装组件）通过 §0 的**一次性探测 + 本地缓存**获得，之后每次生成配置直接复用缓存，不再重复探测。

## §0 环境准备（首次探测一次，之后复用缓存）

### 0.1 先查缓存：`assets/env.local.json`

**每次开始生成配置前，第一步是读 `assets/env.local.json`**（路径相对本 SKILL.md）。

| 缓存状态 | 动作 |
|---|---|
| **存在且可用** | 直接采用其中的值，**跳过探测**；只向用户复述关键项（模型路径、显存档位）确认一句，然后进入 §2 第 1 步 |
| **不存在** | 走 §0.2 首次探测流程 |
| **存在但已过期/用户说环境变了** | 走 §0.3 重新探测 |

⚠️ `env.local.json` 是**本机专属缓存，已被 `.gitignore` 排除**，不会随 skill 一起分发。每个用户/每台机器各有一份自己的。**不要把它提交到公开仓库**（里面有本地绝对路径）。

### 0.2 首次探测流程（缓存不存在时执行一次）

按顺序做三件事：

**① 运行探测脚本**（只用标准库，跨平台）：

```bash
python assets/probe_env.py --trainer-dir "<trainer 安装目录>" --models-dir "<模型目录>"
```

- 加 `--json-only` 拿机器可读输出；不加则输出人类可读摘要
- 不知道 trainer 在哪时，用 `--search-root <根目录>`（可重复）让它自己找
- 脚本**不会写任何文件**，只打印结果——便于你先审阅

**② 补齐脚本探测不到的信息**（脚本只能看磁盘和硬件，看不了这些）：

| 项 | 为什么脚本给不出 | 怎么问 |
|---|---|---|
| **数据集根目录** | 取决于用户习惯 | 问用户，或从用户给的图片路径推断 |
| **配置输出目录** | 同上 | 问用户希望配置写到哪里 |
| **模型文件是否就是这三个** | 文件名可能不同，脚本按关键词猜的 | 把脚本识别结果给用户确认一遍 |
| **trainer 目录是否选对** | 可能装了多份 | 复述路径让用户确认 |

**③ 写入缓存**：把结果整理成 §0.4 的结构写入 `assets/env.local.json`，并向用户展示一张摘要表确认无误。写完告诉用户「以后不再重复探测；环境变了可以用 `--force` 或删掉该文件重探」。

### 0.3 何时重新探测

- 用户明确说环境变了（换了显卡、重装 trainer、升级了 torch）
- 生成配置时报错指向路径不存在（说明 trainer/模型被移动了）
- 缓存里的路径在磁盘上已不存在
- 用户主动要求刷新

重新探测 = 重跑 §0.2，覆盖写 `env.local.json`。

### 0.4 缓存文件结构（`assets/env.local.json`）

```json
{
  "_comment": "本机环境缓存，由 anima-lora-config skill 首次运行时生成；已被 .gitignore 排除，不要提交",
  "probed_at": "2026-09-14",
  "skill_schema": 1,
  "os": { "system": "Windows", "release": "11", "machine": "AMD64" },
  "ram_gb": 15.8,
  "gpus": [
    { "name": "NVIDIA GeForce RTX 5060 Laptop GPU", "vram_mib": 8151, "vram_gb": 8.0, "driver": "596.60" }
  ],
  "vram_tier": "8GB",
  "paths": {
    "trainer_dir": "E:/LoRA_Train/Anima-Standalone-Trainer",
    "venv_activate": "E:/LoRA_Train/Anima-Standalone-Trainer/venv/Scripts/Activate.bat",
    "python": "E:/LoRA_Train/Anima-Standalone-Trainer/venv/Scripts/python.exe",
    "models_dir": "E:/LoRA_Train/models",
    "dit": "E:/LoRA_Train/models/anima-base-v1.0.safetensors",
    "qwen3": "E:/LoRA_Train/models/qwen_3_06b_base.safetensors",
    "vae": "E:/LoRA_Train/models/qwen_image_vae.safetensors",
    "datasets_dir": "<用户确认>",
    "config_dir": "<用户确认>",
    "output_dir": "<用户确认>"
  },
  "runtime": {
    "python_version": "3.14.7",
    "torch": "2.13.0+cu132",
    "cuda": "13.2",
    "cuda_available": true,
    "flash_attn": "2.8.3"
  },
  "flags": {
    "flash_attn": true,
    "os_family": "windows",
    "max_data_loader_n_workers": 0
  },
  "notes": "用户补充的说明，例如已知的间歇性崩溃、特殊环境注意事项"
}
```

**由缓存直接派生、不要再问用户的值**：

| 缓存字段 | 派生结果 |
|---|---|
| `flags.flash_attn` | TOML 里的 `flash_attn`（`runtime.flash_attn` 非空即 true） |
| `vram_tier` / `gpus[0].vram_gb` | Resolution / Batch / grad_accum，见 decisions.md §7 |
| `flags.os_family` | 启动脚本用 `.bat` 还是 `.sh`；`max_data_loader_n_workers` |
| `flags.max_data_loader_n_workers` | TOML 里直接填 |
| `paths.*` | 三件套里的所有路径，替换模板占位符 |
| `ram_gb` | 内存不足风险提示（见 troubleshooting.md §6）与 `low_ram` 判断 |

**`notes` 字段的用途**：把「这台机器特有、但探测不出来」的已知问题记在这里，避免每次重新踩。例如间歇性加载崩溃、必须关掉的程序、特殊代理设置等。诊断出新问题后**追加**进去。

### 0.5 手工维护

`env.local.json` 是普通 JSON，用户可以手工编辑（例如脚本没识别对模型文件名、或想固定一个 `datasets_dir`）。**改完不需要重跑探测**——缓存是权威来源。若用户手工改了，尊重用户的值并提醒一次可能的不一致。

### 0.6 探测不到且无缓存时

首次探测若某项拿不到（例如非 NVIDIA 显卡、找不到 trainer），**必须问用户**，不许填默认值后假装已知。拿到答案后同样写进缓存。

### 0.7 探测项与用途对照（首次探测时的清单）

| 项 | 获取方式 | 影响 |
|---|---|---|
| **操作系统** | 脚本自动 | Windows/Linux 决定启动脚本形态与 DataLoader worker 建议 |
| **trainer 安装路径** | 脚本按 `--trainer-dir` / `--search-root` 找 `anima_train_network.py` | 启动脚本的 python 入口与工作目录 |
| **Python 环境** | 脚本探测 `venv/` / `.venv/` | 启动脚本如何激活环境 |
| **模型三件路径** | 脚本扫 `--models-dir`，**需用户确认文件名** | `[model_arguments]` 三个路径 |
| **数据集根目录** | **问用户** | dataset TOML 的 `image_dir` |
| **配置输出目录** | **问用户** | 三件套的落盘位置 |
| **GPU 显存** | 脚本经 `nvidia-smi` 探测 | Resolution / Batch / 工程开关，见 decisions.md §7 |
| **系统内存** | 脚本自动（Windows/Linux/macOS 各一套） | 内存不足会让 DiT 加载阶段崩溃，见 troubleshooting.md §6 |
| **flash-attn 是否可用** | 脚本在 trainer 的解释器里 import 探测 | `flash_attn` 取值；**取不到时按 false 生成**，并告知用户如何确认与启用 |

探测结论写入缓存前，要用一句话向用户复述确认（尤其模型路径与显存档位），避免基于错误前提生成一整套配置。

## §1 资产文件（按需读取，勿一次全读）

| 文件 | 触发时机 |
|---|---|
| `assets/env.local.json` | **每次开始前第一个读**：本机环境缓存（首次运行由 §0 生成；已 gitignore） |
| `assets/probe_env.py` | **仅首次探测或环境变化时运行**：探测脚本，只读不写 |
| `assets/templates.md` | **每次生成配置前必读**：配置文件模板、占位符对照与格式规范 |
| `assets/decisions.md` | 数据量/目标类型定 Rank、LR、Steps、Repeats 需要完整决策表时读 |
| `assets/parameters.md` | 用户询问某个参数含义、或需要调整非默认参数时读 |
| `assets/troubleshooting.md` | 用户报告训练结果问题（太弱/太强/过拟合/纠缠/OOM）时读 |
| `references/Anima_LoRA_调参指南.md` | 需要向用户解释原理、或用户想要完整参考文档时指向它 |

路径相对本 SKILL.md 所在目录：`assets/<file>`、`references/<file>`，不依赖任何绝对路径或安装位置。

## §2 工作流（五步，不得跳步）

### 第 0 步：取环境（读缓存，通常 1 秒）

读 `assets/env.local.json`。命中就直接用，**不要重复探测**；未命中才走 §0.2 首次探测。详见 §0。

### 第 1 步：收集输入

环境已由第 0 步解决，本步只确认训练相关信息（用户没说清的要问；数据集在本地时**自己扫描目录核实**，不要只信用户口述）：

| 输入项 | 获取方式 |
|---|---|
| 训练目标类型 | 问用户：人物/角色、画师风格、服装、物体概念、场景环境、混合概念 |
| 数据集路径与结构 | 扫描用户给的数据集目录：子文件夹划分、每个子文件夹图片数 |
| Caption 风格 | 抽查 2~3 个 .txt：danbooru 标签还是自然语言？触发词是什么？是否过度描述/缺失变化因素 |
| 触发词 | 从 caption 首位提取；没有则建议一个（不常用词 + `@` 前缀） |
| 显卡/显存 | **来自第 0 步缓存**（`vram_tier`），按档位调整 |
| 已安装组件 | **来自第 0 步缓存**（`flags.flash_attn`） |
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
6. **不假设用户环境**：路径、显存、已装组件一律来自 §0 的 `env.local.json` 缓存或用户确认；缓存未命中就探测，探测不到就问，**不填默认值冒充已知**
7. 若用户提供的旧配置里含 `noise_offset` / `min_snr_gamma`，指出这是对 Anima 无效的参数（可删除）
8. **`env.local.json` 不得提交到公开仓库**（含本地绝对路径，已被 `.gitignore` 排除）；不要把它的内容贴进 issue/日志
9. **缓存命中时不要重复探测**：每次开局都跑一遍 `probe_env.py` 既慢又无意义；只有 §0.3 列出的情况才重探
