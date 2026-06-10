# 技术汇报：基于 DINOv3 的 RADIO 大模型极片自监督预训练方案

## 1. 框架选型：为什么选择 DINOv3 适配 RADIO

针对极片缺陷检测任务，我们评估了 DINOv2、MAE 等自监督框架，最终选择 DINOv3 作为 RADIO 基础权重的预训练底座，主要基于以下架构兼容性与任务需求：

*   **RoPE (旋转位置编码) 解决分辨率外推问题：**
    极片缺陷检测需要高分辨率输入（1008x1008）。DINOv2 等框架使用绝对位置编码（APE），在跨分辨率（从 224 插值到 1008）时会产生空间表征失真。DINOv3 原生采用 RoPE，能够保证在高分辨率下序列长度大幅增加时，维持稳定的相对位置特征表达。
*   **Storage Tokens (Register Tokens) 的架构级对齐：**
    RADIO 预训练权重依赖 4 个额外的 Register Tokens 来吸纳冗余背景信息，防止 CLS Token 特征崩塌。DINOv3 的 Vision Transformer 源码原生支持配置任意数量的 `storage_tokens`，这使得我们可以无损加载并保留 RADIO 的特征提取机制，无需魔改 Transformer 底层代码。
*   **iBOT 与局部特征学习：**
    DINOv3 的 iBOT（掩码图像建模）机制配合 Sinkhorn-Knopp 中心化，强制模型基于上下文重建被掩码的局部 Patch 特征。这种机制高度契合工业检测中对微小局部缺陷（如划痕、针孔）的特征学习需求。

---

## 2. 工程实现与代码重构

为了实现 RADIO 权重向 DINOv3 的迁移，并适配真实的极片数据集，我们完成了以下核心代码修改：

1. **权重转换与参数映射 (`convert_radio_to_dinov3.py`)：**
    开发了专门的转换脚本。通过构建 DINOv3 空模型获取 State Dict 结构，实现了 RADIO 参数的精准映射。在转换过程中，主动丢弃了 RADIO 的绝对位置编码（以启用 RoPE），并将 4 个 Register Tokens 正确重定向至 DINOv3 的 `storage_tokens` 参数中。两个易被忽视的关键点：(a) **Patch Embed 的算子差异已被正确处理**——RADIO 用 `Im2Patches`(rearrange `b c (py yy)(px xx)->b(py px)(c yy xx)`) + `Linear(3·16²→768)`，DINOv3 用 `Conv2d`；脚本用 `value.view(768,3,16,16)` 重排，因两者内存布局均为 `(c, yy, xx)`，该 reshape 是**布局等价、转换正确**的。(b) **丢弃 APE 改用 RoPE 是安全的，不会导致不收敛**——RADIO 并非普通 APE 模型，其 `ViTPatchGenerator` 采用 **CPE（cropped position embedding）** 训练（每步对 `pos_embed` 随机 `grid_sample` 缩放/裁剪），骨干天生对位置信号的强扰动免疫，故迁移到 DINOv3 的 RoPE（同样自带 `shift/jitter/rescale_coords` 位置增强）时，语义权重平滑迁移、仅需少量 epoch 重新适应"旋转相对位置"，不会发散。
2. **数据加载器扩展 (`dinov3/data/loaders.py`)：**
    原版 DINOv3 的数据流硬编码了 ImageNet 等标准数据集的解析逻辑。我们重写了 `_parse_dataset_str`，新增了对原生 `torchvision.datasets.ImageFolder` 的支持。该修改使得模型可以直接读取包含 10 万张异构、无标注极片图像的底层目录，无需额外的数据预处理流。
3. **针对高分辨率的超参与位置编码 (`radio_electrode_1008.yaml`)：**
    1008 分辨率下 patch 网格为 63×63，Sequence Length 达到 3969。**需要澄清一个常见误解：DINOv3 的 RoPE 在前向中把坐标归一化到 [-1, 1]（与输入分辨率无关），跨分辨率的"外推"问题由归一化本身解决，并不依赖增大 RoPE base 周期。** 经核实，仓库内全部 6 个官方 config（含专门的高分辨率适配 `dinov3_vit7b16_high_res_adapt.yaml`）**一律使用 `pos_embed_rope_base: 100`**；它们处理高分辨率靠的是 `pos_embed_rope_rescale_coords: 2`（坐标尺度增强），而非加大 base。据此本配置已设为 `pos_embed_rope_base: 100.0` + `pos_embed_rope_rescale_coords: 2`，与官方高分辨率适配配方对齐。（过大的 base 如 10000 会让多数频率分量旋转角度几乎不变 → 削弱位置区分能力，对极片局部缺陷定位不利。）另需说明：**RoPE 无任何可学习参数（`periods` 为 `register_buffer`），旋转从第一步起即确定，不存在"RoPE 参数从零收敛"的过程**。学习率方面，本配置未提供 `schedules` 块，训练走 `build_schedulers`（v1），直接以 `optim.lr: 1e-4` 作为峰值学习率；此路径下 `scaling_rule` 不参与计算（无论填 `none` 还是 `sqrt_wrt_1024` 都不影响 v1 的 lr），`base_lr` 为不被任何代码读取的孤儿键。

---

## 3. 集群部署：8 卡 H20 (96GB) 上的高分辨率训练策略

在 1008x1008 分辨率下，序列长度 $N=3969$，由于 Attention 计算的 $O(N^2)$ 复杂度，常规训练会导致严重的显存溢出（OOM）。为此，我们在软硬件配置上实施了以下显存优化策略：

1. **FlashAttention 算子级显存优化：**
    在 1008 分辨率下，如果按传统 Attention 展开，会生成 3969x3969 的巨大注意力矩阵，直接撑爆显存。DINOv3 底层完全接入了 FlashAttention (SDPA) 算子。该硬件级算子在 GPU SRAM 中分块计算注意力并立即累加，**在物理显存（HBM）中从未真正实例化过这个庞大的 NxN 矩阵**，从根本上化解了长序列显存危机。
2. **FSDP 与单层激活重算 (Per-Block Activation Checkpointing)：**
    DINOv3 废弃了老旧的 `block_chunks` 概念，转而在 `ac_compile_parallelize.py` 中，通过 PyTorch 2.x 的 `fully_shard` 和 `checkpoint_wrapper` 为 **每一个 Transformer Block 独立套上了 FSDP 和激活重算机制**（代码直接 `for block in model.blocks` 逐块包裹）。这意味着在算完一层后，其庞大的中间激活值会立即被丢弃，直到反向传播时再重新计算，彻底杜绝了深层网络显存堆积。**正因 `block_chunks` 已被弃用，配置中必须保持 `block_chunks: 0`**：设为 >0 不省任何显存（省显存由 SDPA + FSDP2 + AC 三者承担，与 block_chunks 无关），反而会把 `self.chunked_blocks` 翻成 `True`，去踩 `param_groups.py:48` 针对扁平命名 blocks 的层号误算分支（`int('attn')` 报错或层级 lr 计算错误）。
3. **混合精度与吞吐量平衡（按当前 `radio_electrode_1008.yaml` 实测口径）：**
    本配置采用 `param_dtype: bf16`、`reduce_dtype: fp32`、`sharding_strategy: SHARD_GRAD_OP`。**注意：bf16 而非 fp16** —— bf16 动态范围更大，自监督训练（含 Sinkhorn-Knopp/KoLeo）下数值更稳，无需 grad scaler。**单卡优先、可平滑扩展的启动接口**：`run_dinov3_pretrain.sh` 已改为环境变量驱动，默认 `NGPU=1`、`BATCH_PER_GPU=1`（直接 `./run_dinov3_pretrain.sh` 即可单卡烟测），扩到多卡大 batch 只需 `NGPU=8 BATCH_PER_GPU=8 ./run_dinov3_pretrain.sh`（全局 batch=64）。实现机制（均经源码核实）：① DINOv3 训练循环**无梯度累积**，`global_batch = batch_size_per_gpu × world_size`，故大 batch 完全由 `NGPU × BATCH_PER_GPU` 决定；② `batch_size_per_gpu` 通过命令行 dotlist `train.batch_size_per_gpu=...` 注入——train.py 的 `opts`(REMAINDER) 经 `OmegaConf.from_cli` 最后合并、优先级最高，覆盖 yaml 默认值。⚠️ **收敛红线**：单卡 `BATCH_PER_GPU=1` 仅用于跑通流程；DINO 的 Sinkhorn-Knopp 中心化与 KoLeo（`koleo_loss_weight: 0.1`，batch 内最近邻）需要 batch 内多样本，global batch=1 时 KoLeo 退化、SSL 学不动。**正式训练必须**用 8×H20(96GB) 并把全局 batch 提到合理量级（如 32–64）。另注：v1 调度器不随 batch 自动缩放 lr，切大 batch 后如需可手动上调 `optim.lr`。
