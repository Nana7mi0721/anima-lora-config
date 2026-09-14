# anima-lora-config

一个 Claude Skill / Agent Skill，用于为 [Anima](https://huggingface.co/circlestone-labs/Anima) 底模生成 LoRA 训练配置。

给它一个数据集和训练目标，它产出**训练配置三件套**（训练主配置 TOML + 数据集配置 TOML + 启动脚本），并附上总步数换算、checkpoint 挑选计划与第二轮实验建议。

## 适用环境

- 训练器：[Anima-Standalone-Trainer](https://github.com/gazingstars123/Anima-Standalone-Trainer)（基于 sd-scripts）
- 底模：Anima Base v1.0（~2B DiT + Qwen3-0.6B 文本编码器 + Qwen-Image VAE，Rectified Flow）
- 平台：Windows / Linux 均可（模板提供 `.bat` 与 `.sh` 两种启动脚本）

**本 skill 不预设任何路径或硬件。** 所有环境相关值（训练器位置、模型权重路径、显存、已装组件）都会先探测或向你确认，再生成配置。

## 安装

把本仓库放到你的 skill 目录下即可，例如：

```
<skills-dir>/anima-lora-config/
├── SKILL.md
├── assets/
│   ├── templates.md
│   ├── decisions.md
│   ├── parameters.md
│   └── troubleshooting.md
└── references/
    └── Anima_LoRA_调参指南.md
```

不同 Agent 框架的 skill 目录位置与安装方式不同，请查阅你所用框架的文档。核心要求是 `SKILL.md` 位于 skill 根目录，且其 YAML frontmatter 中的 `name` / `description` 被框架识别。

## 它做什么

| 步骤 | 内容 |
|---|---|
| 0 | **取环境**：读 `assets/env.local.json` 缓存；未命中则探测一次并写入缓存 |
| 1 | 扫描数据集：子文件夹结构、图片数、caption 风格、触发词 |
| 2 | 按目标类型（人物/画风/服装/物体/场景）× 图片数查决策表定参 |
| 3 | 生成配置三件套 |
| 4 | 输出参数决策表、步数换算、checkpoint 计划、第二轮实验建议 |

## 环境探测只做一次

首次运行时，skill 会调用 `assets/probe_env.py` 探测你的环境（OS、内存、GPU 显存、trainer 路径、venv、Python/torch/CUDA 版本、flash-attn 是否可用、模型权重位置），把结果**写入 `assets/env.local.json`**。

之后每次生成配置都直接读这份缓存，**不再重复探测**。

```
python assets/probe_env.py --trainer-dir "<trainer 目录>" --models-dir "<模型目录>"
python assets/probe_env.py --search-root D:/tools        # 不知道 trainer 在哪时
```

- 脚本只用 Python 标准库，跨平台（Windows / Linux / macOS）
- **它不写任何文件**，只打印结果，便于你先审阅
- `env.local.json` 是**本机专属**的，已被 `.gitignore` 排除，不会随 skill 分发
- 想手工填或修改（例如模型文件名没被自动识别）直接编辑 JSON 即可，改完无需重探
- 环境变了（换显卡、重装 trainer、升级 torch）就重跑一次探测覆盖缓存
- 结构示例见 `assets/env.local.example.json`

## 关键设计

- **不假设环境**：路径与硬件来自一次性探测 + 缓存；探测不到就问，不填默认值冒充已知
- **决策表驱动**：Rank / LR / Steps / Repeats 都有明确映射与联动约束，不靠猜
- **红线约束**：禁止生成对 Anima 无效的参数（`noise_offset` / `min_snr_gamma`）、禁止容量与强度同时改的实验建议
- **训练中采样默认为关**：checkpoint 质量对比默认在训练后离线做

## 配套文档

- `references/Anima_LoRA_调参指南.md` —— 完整的参数原理与调参方法论，可独立阅读

标签/caption 怎么写不在本 skill 范围内，见配套 skill **anima-style-lora-caption**。

## 目录结构

```
SKILL.md                       工作流总纲（环境缓存 + 五步）
assets/env.local.json          本机环境缓存（首次运行生成；gitignore，不随仓库分发）
assets/env.local.example.json  缓存结构示例
assets/probe_env.py            环境探测脚本（只读，不写文件）
assets/templates.md            配置文件模板 + 占位符对照
assets/decisions.md            完整决策表（Rank/LR/Steps/Repeats/显存）
assets/parameters.md           TOML 逐项参数字典
assets/troubleshooting.md      排障手册（症状 → 原因 → 处方）
references/
  Anima_LoRA_调参指南.md        参考文档
```

## 许可

MIT，见 [LICENSE](LICENSE)。
