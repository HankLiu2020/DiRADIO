#!/bin/bash
set -e

# 确保在 conda 环境中运行此脚本
# conda activate your_env

# ============================================================================
# 可调接口（环境变量驱动）：默认单卡 bs=1，可直接 ./run_dinov3_pretrain.sh 跑通烟测；
# 切多卡大 batch 只需在命令前覆盖环境变量，例如：
#     NGPU=8 BATCH_PER_GPU=8 ./run_dinov3_pretrain.sh     # 全局 batch = 8*8 = 64
#     NGPU=8 BATCH_PER_GPU=4 ./run_dinov3_pretrain.sh     # 全局 batch = 32
#
# 说明：DINOv3 训练循环【没有梯度累积】(train.py: global_batch = batch_size_per_gpu * world_size)，
# 所以全局 batch 完全由 NGPU * BATCH_PER_GPU 决定。
# batch 通过命令行 dotlist 覆盖 (train.batch_size_per_gpu=...) 注入——
# train.py 的 opts(REMAINDER) 经 OmegaConf.from_cli 最后合并，优先级最高，会覆盖 yaml 里的值。
# ============================================================================
# 本脚本位于仓库根(dinov3/)内，请在仓库根目录执行：./run_dinov3_pretrain.sh
cd "$(dirname "$0")"                                              # 切到脚本所在目录(=仓库根)，保证相对路径稳定
NGPU=${NGPU:-1}                                                   # GPU 卡数，默认 1（单卡先跑通）
BATCH_PER_GPU=${BATCH_PER_GPU:-1}                                 # 单卡 batch，默认 1（1008 分辨率防 OOM）
CONFIG=${CONFIG:-configs/radio_electrode_1008.yaml}              # 训练配置（相对仓库根）
OUTPUT_DIR=${OUTPUT_DIR:-./output/dinov3_electrode_1008}         # 输出目录

export PYTHONPATH=.                                               # 让 dinov3 包可被 import

echo "1. Converting RADIO weights to DINOv3 (RoPE/storage_tokens) format..."
python convert_radio_to_dinov3.py \
    --input C-RADIOv3-B/model.safetensors \
    --output radio_as_dinov3_init.pth \
    --config ${CONFIG}

echo "2. Starting DINOv3 Pre-training: NGPU=${NGPU}, BATCH_PER_GPU=${BATCH_PER_GPU}, GLOBAL_BATCH=$((NGPU * BATCH_PER_GPU))"
# 注意：1008x1008 显存吃紧。若单卡 OOM，把 BATCH_PER_GPU 保持 1；显存主要靠 SDPA + FSDP2 + 逐块激活重算扛。
# 提醒：本配置走 v1 调度器(无 schedules 块)，lr 不随 batch 自动缩放；切大 batch 后如需可手动调高 optim.lr。
torchrun --nproc_per_node=${NGPU} \
    -m dinov3.train.train \
    --config-file ${CONFIG} \
    --output-dir ${OUTPUT_DIR} \
    train.batch_size_per_gpu=${BATCH_PER_GPU}

echo "Training pipeline finished."
