import torch
import torch.nn as nn
from safetensors.torch import load_file
import argparse
import sys
import os

# 把 dinov3 加到环境里，方便直接调它的原装代码建模型
sys.path.append(os.path.join(os.path.dirname(__file__), 'dinov3'))
from omegaconf import OmegaConf
from dinov3.configs import get_default_config
from dinov3.models import build_model
from dinov3.layers.dino_head import DINOHead


# [关键代码审查发现] DINOv3 的 init_fsdp_model_from_checkpoint 使用了严格模式(strict=True，见
# dinov3/checkpointer/checkpointer.py:296 的 model.load_state_dict，无 strict=False)，并且它把
# checkpoint 加载进的是 SSLMetaArch.student —— 一个 nn.ModuleDict({"backbone","dino_head","ibot_head"})
# (见 ssl_meta_arch.py:129)。因此 checkpoint["teacher"] 的 key 必须是
#   backbone.* / dino_head.* / ibot_head.*
# 而不是裸的 ViT key(blocks.0.* / cls_token ...)。
# 旧版本直接存裸 ViT state_dict 会因「缺前缀 + 缺 head 键 + 缺 layerscale gamma」在 strict 加载时崩溃。
#
# 最稳妥且与训练侧 100% 对齐的做法：用框架自己的 build_model + DINOHead，按【同一份配置】
# 把 self.student 的结构原样复刻出来、正确初始化，再把 RADIO 权重注入到 backbone.* 槽位。
# 这样 strict 加载既能通过，又能作为安全网：一旦 RADIO 的 key/shape 对不上会大声报错，
# 而不是静默地拿随机权重去训练。
def build_student_like_state_dict(config_path):
    print(f"2. Building DINOv3 student (backbone + dino_head + ibot_head) from config: {config_path}")
    cfg = OmegaConf.merge(get_default_config(), OmegaConf.load(config_path))

    # backbone：与 build_model_from_cfg 完全相同的参数(layerscale/qkv_bias/rope/n_storage_tokens...)，
    # 但用真实 CPU device(而非 meta)，以便注入并保存真实张量。
    img_size = (
        cfg.crops.global_crops_size
        if isinstance(cfg.crops.global_crops_size, int)
        else max(cfg.crops.global_crops_size)
    )
    student_backbone, _teacher_backbone, embed_dim = build_model(
        cfg.student, only_teacher=False, img_size=img_size, device=None
    )
    # 显式初始化：未被 RADIO 命中的 backbone 参数必须是正常初始化值，否则 build_model 里的
    # torch.empty 残留垃圾会在 strict 覆盖后流入训练 → NaN/发散。
    student_backbone.init_weights()

    # 两个 head：严格复刻 ssl_meta_arch.py 里的构造参数(其余参数用 DINOHead 默认值)
    dino_head = DINOHead(
        in_dim=embed_dim,
        out_dim=cfg.dino.head_n_prototypes,
        hidden_dim=cfg.dino.head_hidden_dim,
        bottleneck_dim=cfg.dino.head_bottleneck_dim,
        nlayers=cfg.dino.head_nlayers,
    )
    dino_head.init_weights()
    ibot_head = DINOHead(
        in_dim=embed_dim,
        out_dim=cfg.ibot.head_n_prototypes,
        hidden_dim=cfg.ibot.head_hidden_dim,
        bottleneck_dim=cfg.ibot.head_bottleneck_dim,
        nlayers=cfg.ibot.head_nlayers,
    )
    ibot_head.init_weights()

    student = nn.ModuleDict(
        {"backbone": student_backbone, "dino_head": dino_head, "ibot_head": ibot_head}
    )
    state = student.state_dict()  # key 形如 backbone.* / dino_head.* / ibot_head.*
    n_backbone = sum(1 for k in state if k.startswith("backbone."))
    print(f"   embed_dim={embed_dim}, total keys={len(state)}, backbone keys={n_backbone}")
    return cfg, state, embed_dim


def convert_weights(input_path, output_path, config_path):
    print(f"1. Loading RADIO safetensors from {input_path}...")
    radio_state = load_file(input_path)

    cfg, dino_state, embed_dim = build_student_like_state_dict(config_path)
    patch_size = int(cfg.student.patch_size)
    n_storage = int(cfg.student.n_storage_tokens)

    missing_or_skipped = []
    matched_keys = 0

    def inject(target, value):
        """只在 key 存在且 shape 匹配时注入，保证后续 strict 加载不会因 shape 不符而崩。"""
        nonlocal matched_keys
        if target in dino_state and dino_state[target].shape == value.shape:
            dino_state[target] = value
            matched_keys += 1
            return True
        return False

    print("3. Injecting RADIO weights into DINOv3 student.backbone.* ...")
    for key, value in radio_state.items():
        if not key.startswith("radio_model.model."):
            continue

        new_key = key.replace("radio_model.model.", "")
        new_key = new_key.replace(".grandma", ".gamma")

        if "patch_generator" in new_key:
            if "embedder.weight" in new_key:
                # RADIO 用 Im2Patches(rearrange c yy xx) + Linear(3*p*p -> D)，权重 [D, 3*p*p]；
                # DINOv3 用 Conv2d，权重 [D, 3, p, p]。两者内存布局均为 (c, yy, xx)，view 等价。
                if not inject("backbone.patch_embed.proj.weight",
                              value.view(embed_dim, 3, patch_size, patch_size)):
                    missing_or_skipped.append(key)
                continue
            elif "embedder.bias" in new_key:
                if not inject("backbone.patch_embed.proj.bias", value):
                    missing_or_skipped.append(key)
                continue
            elif "pos_embed" in new_key:
                # 丢弃 RADIO 的绝对位置编码(APE)；DINOv3 用 RoPE(无可学习参数，已在构造时初始化)。
                continue
            elif "cls_token" in new_key and "token" in new_key:
                # RADIO 的 ClsToken.token 形状是 2D [num_cls+num_registers, D](见 C-RADIOv3-B/cls_token.py:34，
                # 运行时才 unsqueeze(0))。第 0 行是 cls，其余是 register。
                # DINOv3 的 cls_token 形状是 [1,1,D]，storage_tokens 形状是 [1,n_storage,D]。
                if value.dim() == 2 and value.shape[0] >= 1:
                    inject("backbone.cls_token", value[0:1, :].unsqueeze(0))  # -> [1,1,D]
                    if value.shape[0] >= 1 + n_storage and n_storage > 0:
                        inject("backbone.storage_tokens",
                               value[1:1 + n_storage, :].unsqueeze(0))        # -> [1,n_storage,D]
                elif value.dim() == 3 and value.shape[1] >= 1:
                    inject("backbone.cls_token", value[:, 0:1, :])
                    if value.shape[1] >= 1 + n_storage and n_storage > 0:
                        inject("backbone.storage_tokens", value[:, 1:1 + n_storage, :])
                else:
                    missing_or_skipped.append(key)
                continue
            else:
                missing_or_skipped.append(key)
                continue

        # 其余(blocks.* / norm.* 等)：RADIO 与 DINOv3 命名一致，加 backbone. 前缀直接注入
        if not inject("backbone." + new_key, value):
            missing_or_skipped.append(key)

    print(f"\nSuccessfully injected {matched_keys} keys from RADIO.")
    if missing_or_skipped:
        print(f"Skipped {len(missing_or_skipped)} RADIO keys (name/shape mismatch), e.g.:")
        for k in missing_or_skipped[:10]:
            print("   -", k)

    # 安全网：如果几乎没匹配上，说明 RADIO 的 key 前缀/命名与假设不符，
    # 此时绝不能继续(否则等于拿随机权重训练)。ViT-B 至少应命中上百个 block 权重。
    n_radio = sum(1 for k in radio_state if k.startswith("radio_model.model."))
    assert matched_keys >= 50, (
        f"只匹配到 {matched_keys} 个 RADIO 权重(RADIO 共 {n_radio} 个 radio_model.model.* 键)。"
        f"很可能 key 前缀/命名不符——请检查 safetensors 的实际 key 后再转换，不要拿随机权重去训练！"
    )

    # init_fsdp_model_from_checkpoint 取 ["teacher"]；其余两个键保持兼容
    final_dict = {"model": dino_state, "teacher": dino_state, "student": dino_state}
    torch.save(final_dict, output_path)
    print(f"Weights strictly matched (backbone.* injected, heads init) and ready for DINOv3: {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=str, default="C-RADIOv3-B/model.safetensors")
    parser.add_argument("--output", type=str, default="radio_as_dinov3_init.pth")
    parser.add_argument("--config", type=str,
                        default="configs/radio_electrode_1008.yaml",
                        help="训练配置(决定 backbone/head 结构，必须与训练用的一致)")
    args = parser.parse_args()
    convert_weights(args.input, args.output, args.config)
