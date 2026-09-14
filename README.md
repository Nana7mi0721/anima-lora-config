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
| 1 | 探测/确认环境：训练器路径、模型三件路径、显存、flash-attn 可用性 |
| 2 | 扫描数据集：子文件夹结构、图片数、caption 风格、触发词 |
| 3 | 按目标类型（人物/画风/服装/物体/场景）× 图片数查决策表定参 |
| 4 | 生成配置三件套 |
| 5 | 输出参数决策表、步数换算、checkpoint 计划、第二轮实验建议 |

## 关键设计

- **不假设环境**：路径与硬件探测不到就问，不填默认值冒充已知
- **决策表驱动**：Rank / LR / Steps / Repeats 都有明确映射与联动约束，不靠猜
- **红线约束**：禁止生成对 Anima 无效的参数（`noise_offset` / `min_snr_gamma`）、禁止容量与强度同时改的实验建议
- **训练中采样默认为关**：checkpoint 质量对比默认在训练后离线做

## 配套文档

- `references/Anima_LoRA_调参指南.md` —— 完整的参数原理与调参方法论，可独立阅读

标签/caption 怎么写不在本 skill 范围内，见配套 skill **anima-style-lora-caption**。

## 目录结构

```
SKILL.md                       工作流总纲（五步）
assets/templates.md            配置文件模板 + 占位符对照
assets/decisions.md            完整决策表（Rank/LR/Steps/Repeats/显存）
assets/parameters.md           TOML 逐项参数字典
assets/troubleshooting.md      排障手册（症状 → 原因 → 处方）
references/
  Anima_LoRA_调参指南.md        参考文档
```

## 许可

MIT，见 [LICENSE](LICENSE)。
