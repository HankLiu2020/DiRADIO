#!/bin/bash

# 1. 运行权重转换脚本 (确保您所在的环境已安装 torch 和 safetensors)
echo "Converting RADIO weights to DINOv2 format..."
python convert_radio_to_dinov2.py \
    --input C-RADIOv3-B/model.safetensors \
    --output radio_as_dinov2_init.pth

# 2. 进入 dinov2 目录并配置 PYTHONPATH
cd dinov2
export PYTHONPATH=.

# 3. 启动 DINOv2 自监督训练
# 注意：这里设定了单卡运行(--nproc_per_node=1)
# 训练配置文件使用了我们定制的 radio_domain_pretrain.yaml
echo "Starting Domain Adaptive Pre-training..."
torchrun --nproc_per_node=1 \
    -m dinov2.train.train \
    --config-file configs/radio_domain_pretrain.yaml \
    --output-dir ./output/radio_domain_pretrain \
    --options train.initial_checkpoint=../radio_as_dinov2_init.pth

echo "Training finished or interrupted."
