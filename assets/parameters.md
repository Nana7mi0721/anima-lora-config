# 参数字典（Anima-Standalone-Trainer TOML 逐项）

按 TOML 节组织。**默认**指 trainer/UI 或本 skill 基线的取值。参数行为对照 Anima-Standalone-Trainer 源码（`library/anima_train_utils.py`、`library/train_util.py`、`networks/lora_anima.py`）核实过。

> 路径类参数（模型权重、数据集、输出）没有通用默认值——一律来自 SKILL.md §0 的环境探测结果。

## [model_arguments]

| key | 取值 | 说明 |
|---|---|---|
| dit_path | 用户的实际路径 | Anima DiT 权重（anima-base-v1.0.safetensors，~2B） |
| qwen3_path | 用户的实际路径 | Qwen3-0.6B base 文本编码器权重 |
| vae_path | 用户的实际路径 | Qwen-Image VAE 权重 |

> 三个路径以用户磁盘上的真实文件为准。文件名不一致时按实际写，不要照抄示例名。

## [dataset_arguments]

| key | 默认 | 何时改 |
|---|---|---|
| dataset_config | 指向 dataset TOML | 每次按 name 生成 |
| cache_latents_to_disk | true | 需要每步像素级随机增强时才关（罕见） |
| cache_text_encoder_outputs | true | 训练 Text Encoder 时才关 |
| cache_text_encoder_outputs_to_disk | true | 同上 |

## [training_arguments]

### 学习率组

| key | 默认 | 说明与调整 |
|---|---|---|
| learning_rate | 1e-4（基线） | 每 step 的参数更新幅度。按 decisions.md §4 |
| text_encoder_lr | 0 | TE 冻结时置 0；仅"新语义绑定"类训练才非 0 |
| llm_adapter_lr | 0 | LLM Adapter 冻结（社区案例同为 0） |
| optimizer_type | AdamW8bit | 成熟省显存；替代 Prodigy（lr=1, wd=0.1, decouple=true） |
| optimizer_args | ["weight_decay=0.01"] | 易过拟合可 0.02~0.05（Prodigy 路线 0.1） |
| lr_scheduler | cosine | 前快后慢；constant 备选 |
| lr_warmup_steps | 100 | ≈ 总步数 2%~10%，短训练 20~100，长训练 100~300 |
| max_grad_norm | 1.0 | 梯度裁剪阈值，不动 |

### 训练长度组

| key | 默认 | 说明 |
|---|---|---|
| max_train_epochs | 按换算 | epoch 模式；与 max_train_steps 二选一 |
| max_train_steps | （不写） | step 模式；Progressive Resolution 必须用这个（epoch 步数会膨胀，issue #46） |
| save_every_n_epochs | 2 | 保存点间隔约 250~500 步为宜 |
| save_every_n_steps | （不写） | step 模式用 |
| seed | 42 | A/B 实验必须固定 |

### 精度与显存组

| key | 默认 | 说明 |
|---|---|---|
| mixed_precision | bf16 | Ampere 及更新的显卡首选；兼容问题才 fp16；float32 不用于训练 |
| gradient_checkpointing | true | 用计算换显存，小显存必开 |
| gradient_accumulation_steps | 1 | 等效放大 batch 但改变优化动态；小显存梯度噪时 2 |
| flash_attn | **按探测结果**：确认已装 → true；否则 false | 不是效果参数，不参与 A/B；报 ImportError 时改回 false。Windows 无官方轮子，可用社区预编译轮子，**python/torch/cuda 三者必须与本机环境对齐**；老架构显卡不适用 FA3，用 FA2 |
| blocks_to_swap | 0（不写） | OOM 救急：transformer block 移到 RAM，逐级 8→16 |
| activation_offload | none（不写） | OOM 救急；需 gradient_checkpointing |
| low_ram | （不写） | 系统 RAM 不足才考虑（把模型常驻 VRAM 省 RAM） |
| torch_compile | false（不写） | 长训练提速、首步慢；调试期禁用 |
| max_data_loader_n_workers | Windows 0~2；Linux 2~4 | 小数据集开多 worker 收益小 |
| persistent_data_loader_workers | false | 缓存全开收益小；未缓存且 epoch 多时 true |

### Anima 无效参数（禁止生成）

| key | 状态 |
|---|---|
| noise_offset | sd-scripts 参数存在但 Anima flow matching 路径不调用，无效 |
| min_snr_gamma | 同上（SNR 加权只适用于 epsilon/v-prediction） |

用户提供的旧配置若含这两项，问及时指出可删除。

## [anima_arguments]

| key | 默认 | 说明 |
|---|---|---|
| timestep_sample_method | logit_normal | logit_normal（t 集中中间区）/ uniform（均匀）；默认不动 |
| discrete_flow_shift | 3.0 | t' = t·s/(1+(s-1)t)，改变 timestep 分布偏移。1=不偏移，3=UI 默认与社区常用；>5 谨慎。二阶实验才 A/B 2/3/4 |
| sigmoid_scale | 1.0（不写） | logit_normal 陡峭度 |
| weighting_scheme | none（不写） | **仅** sigma_sqrt / cosmap / none 合法；写 logit_normal 会静默回退 none。不同 timestep 的 loss 权重，与 timestep 采样是两回事 |

## [sample_arguments]（可选，默认整个 section 不写）

训练中采样的代价：每 epoch 打断训练并逐张生成（每张 512 图约几十秒量级，5 条 × 10 epoch 会明显拉长总时长，具体取决于显卡）。checkpoint 对比默认训练后离线做，**仅在用户明确要求训练中采样时才写入**。

| key | 默认 | 说明 |
|---|---|---|
| sample_prompts | 指向 sample_prompts.txt | 训练中定期采样；文件格式见下 |
| sample_every_n_epochs | 2 | 与保存节奏对齐 |

## [network_arguments]

| key | 默认 | 说明 |
|---|---|---|
| network_module | networks.lora_anima | **必须**；通用 networks.lora 不适用于 Anima DiT |
| network_dim | 16 | LoRA rank，容量；见 decisions.md §3 |
| network_alpha | =dim | scale=alpha/rank；alpha=rank 最易解释 |
| network_train_unet_only | true | 冻结 TE 只训 DiT；90% 场景必开 |
| network_dropout | 0（不写） | 随机关闭 LoRA 通道抗过拟合；小数据过拟合 0.05，顽固 0.1；>0.1 禁止首轮使用 |
| network_weights | （不写） | 从已有 LoRA 初始化续训（只载权重）；"usually not needed" |
| resume_state | （不写） | 连优化器/步数一起恢复，与 network_weights 不同 |
| network_args | （不写） | 分模块高级配置，见下 |

### network_args 高级项（二阶实验，首轮禁用）

```toml
network_args = [ "self_attn_dim=32", "cross_attn_dim=32", "mlp_dim=16", "mod_dim=8",
                 "llm_adapter_dim=16", "rank_dropout=0", "module_dropout=0" ]
```

- self_attn：图像内部 token 关系；cross_attn：文本→图像；mlp：特征变换；mod：AdaLN 调制
- 对应分模块 LR（training_arguments 里）：`self_attn_lr` / `cross_attn_lr` / `mlp_lr` / `mod_lr`（None=跟基础 LR，0=冻结，数值=独立 LR）

## dataset TOML

### [general]

| key | 默认 | 说明 |
|---|---|---|
| enable_bucket | true | 混合宽高比必开；全数据集同尺寸可关但没必要 |
| bucket_no_upscale | true | 小图不放大；开启后 min/max bucket 可能被忽略（sd-scripts 行为） |
| bucket_reso_steps | 64 | bucket 粒度，不动 |
| min_bucket_reso | 640 | 下限 |
| max_bucket_reso | =resolution | 上限 |
| shuffle_caption | **false（固定）** | trainer 在 `cache_text_encoder_outputs=true` 时 assert 强制要求 false（源码 `is_text_encoder_output_cacheable()`），写 true 直接中止训练 |
| keep_tokens | 1 | shuffle 已禁用，此项惰性；保留以兼容 UI 惯例 |

### [[datasets]]

| key | 默认 | 说明 |
|---|---|---|
| resolution | [1024, 1024] | bucket 基准面积；按显存档位选择 |
| batch_size | 1 | 可按分辨率分别指定 batch（进阶） |
| caption_extension | ".txt" | 与实际 caption 文件扩展名一致 |

### [[datasets.subsets]]

| key | 默认 | 说明 |
|---|---|---|
| image_dir | — | 用户的实际数据集路径（生成前必须扫描确认存在） |
| num_repeats | 1 | 该子文件夹图片每 epoch 重复次数；差异化加权见 decisions.md §5 |
| caption_dropout_rate | 0（不写） | **写 subset 或顶层均有效**：trainer 取全部 subset 的最大值迁移为全局 embedding-level caption dropout（缓存兼容，日志提示 `Migrating subset caption dropout rate`）。风格 LoRA / 小数据抗纠缠可用 0.05 |
| is_reg | 不写 | 正则化数据集标记，本 skill 工作流不用 |

## sample_prompts.txt 格式（可选文件，用户明确要求训练中采样时才生成）

```
@触发词, tag, tag, ... --w 512 --h 512 --d 42
```

- `--w/--h` 宽高（小显存默认 512）；`--d` 固定 seed；全部行同 seed
- 其他可用后缀：`--s <steps>` `--g <cfg>`（有默认值，一般不写）
