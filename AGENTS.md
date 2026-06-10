# DINOv3 Framework Porting for RADIO Backbone - Agent Knowledge Base

## Context and Objective
This repository contains a framework for porting the RADIO (Resolution-Agnostic Dense Image Orientation) vision foundation model backbone to the **DINOv3 self-supervised learning pipeline**. 
The specific goal is to perform **domain-adaptive pre-training** on a dataset of 100,000 unlabelled, high-resolution (1008x1008) industrial defect/electrode images.

This document serves as a handover guide for AI agents and human engineers to understand the architectural modifications, current state, known issues, and necessary steps to successfully execute the training run.

---

## 1. Architectural Modifications (RADIO -> DINOv3)

To fit the RADIO model into the DINOv3 framework, several core architectural changes were made. Agents must be aware of these when debugging or modifying the model:

### 1.1 Positional Embeddings: Absolute to RoPE
*   **RADIO** traditionally relies on learned absolute positional embeddings (`pos_embed`).
*   **DINOv3** utilizes **Rotary Position Embeddings (RoPE)** (2D axial).
*   **Modification:** In `convert_radio_to_dinov3.py`, the absolute positional embeddings from RADIO are intentionally **discarded** (`continue` on `pos_embed`). The DINOv3 model is configured in `configs/radio_electrode_1008.yaml` to use RoPE.
*   **⚠️ CORRECTION for downstream agents (verified against source):** DINOv3's RoPE (`dinov3/layers/rope_position_encoding.py`) **normalizes coordinates to [-1, 1] inside `forward` regardless of input resolution** — so cross-resolution "extrapolation" is already handled by the normalization, NOT by the RoPE base. The earlier rationale "*larger base is crucial for 1008 extrapolation*" is **wrong**: `base` only sets the frequency spread (`periods ∈ [1, base]`); a large base like `10000` makes most frequency components nearly constant → **weaker spatial discrimination**, which hurts fine-grained defect localization. **Keep the DINOv3 default `pos_embed_rope_base: 100.0`.** Also note: RoPE here has **no learnable parameters** (`periods` is a `register_buffer`), so there is nothing to "train from scratch" — the config comment "RoPE learns from zero" is a misconception.
*   **Why discarding APE does not break convergence:** RADIO is NOT a vanilla APE model — its `ViTPatchGenerator` trains with **CPE (cropped position embedding)**: every step it randomly `grid_sample`s/scales/crops `pos_embed` (`vit_patch_generator.py:205-235`). Its attention blocks are therefore already robust to heavily perturbed position signals, so swapping APE→RoPE (DINOv3 RoPE also has built-in `shift/jitter/rescale_coords` position augmentation) transfers smoothly; loss is elevated for a few epochs then converges. The real convergence risk is the global batch size, NOT the RoPE swap (see new section below).

### 1.2 Token Architecture: Class Token + Storage Tokens
*   RADIO handles extra tokens (like class tokens or registers) differently.
*   DINOv3 explicitly separates a single `cls_token` and multiple `storage_tokens` (registers used to dump artifact features and smooth attention maps).
*   **Modification:** `convert_radio_to_dinov3.py` parses the `cls_token` from RADIO. If RADIO has multiple tokens (e.g., shape `[1, 5, 768]`), the script correctly splits them: the first token becomes the DINOv3 `cls_token`, and the remaining 4 become the `storage_tokens` (`n_storage_tokens: 4`).

### 1.3 High-Resolution Augmentation Strategy
*   **Modification:** `radio_electrode_1008.yaml` defines a custom crop strategy. Global macro-crops are set to `1008x1008` to match the target industrial defect scale, while local micro-crops are scaled to `224x224`. 

---

## 2. Training Requirements

To successfully launch this pre-training run, the following environment and data requirements must be met:

1.  **Hardware (Critical):** 1008x1008 inputs with a ViT-Base backbone (approx. 3969 tokens per image) require massive VRAM. High-end GPUs (e.g., 80GB A100/H100/H20) are mandatory. FSDP (Fully Sharded Data Parallel) is enabled by default.
2.  **Data Structure:** The 100k industrial images must be placed at `/Users/hank/data/electrode_100k/` in an `ImageFolder` compatible format (e.g., inside an `unlabeled/` sub-directory).
3.  **Prior Checkpoints:** The original RADIO safetensors must exist at `C-RADIOv3-B/model.safetensors` so `convert_radio_to_dinov3.py` can generate `radio_as_dinov3_init.pth`.

---

## 3. Current Bugs & Run-Blocking Issues (Action Items for Agents)

⚠️ **ATTENTION AGENTS: The current framework WILL FAIL to run or will run incorrectly due to the following unresolved bugs. You must fix these before executing the training.**

### [FIXED] Bug 1: Silently Ignored Pre-trained Weights
*   **Location:** `dinov3/configs/radio_electrode_1008.yaml` & `dinov3/train/ssl_meta_arch.py`
*   **Issue:** The config used `student.pretrained_weights: '../radio_as_dinov3_init.pth'` to specify the RADIO weights. However, `SSLMetaArch.init_weights()` only checks for `cfg.student.resume_from_teacher_chkpt`.
*   **Fix Applied:** Changed the key in `radio_electrode_1008.yaml` from `pretrained_weights` to `resume_from_teacher_chkpt: '../radio_as_dinov3_init.pth'`.

### [CORRECTED] Bug 2: `block_chunks` is deprecated dead code — must be `0`, not `4`
*   **Location:** `dinov3/configs/radio_electrode_1008.yaml`, `dinov3/models/vision_transformer.py`, `dinov3/train/param_groups.py`
*   **Issue (re-diagnosed):** `block_chunks` is a **DINOv2-era** concept (grouping blocks into `nn.Sequential` `BlockChunk`s for the old FairScale FSDP wrapping). DINOv3 abandoned it: `dinov3/fsdp/ac_compile_parallelize.py` iterates `model.blocks` directly to apply per-block `fully_shard` (FSDP2), `checkpoint_wrapper` (activation recompute) and `torch.compile`. The forward pass (`vision_transformer.py:231,274`) is a flat `for blk in self.blocks` and **never reads `chunked_blocks`** — so `block_chunks` provides **zero** memory benefit. Memory is handled by three other pillars: **SDPA/FlashAttention** (kills the O(N²) attention matrix), **FSDP2 per-block sharding**, and **per-block activation checkpointing**.
*   **The real danger of `block_chunks: 4`:** it sets `self.chunked_blocks = True` while `self.blocks` stays a flat `ModuleList`. Then `param_groups.py:48` (`elif chunked_blocks and "blocks." in name`) runs `int(name…split(".")[2])` on flat-named params like `blocks.5.attn.qkv.weight` → `int("attn")` → **ValueError, or wrong layer-wise LR decay**. (`DinoVisionTransformer` does define `self.n_blocks`, so this branch IS reachable.)
*   **Fix Applied:** Set **`block_chunks: 0`** in the config (added as a default key `block_chunks: 0` in `ssl_default_config.yaml`, parsed in `DinoVisionTransformer.__init__`). With `0`, `chunked_blocks=False` — identical to stock DINOv3 behavior. **Do NOT set it back to a positive value.**
*   **Note on OOM:** `batch_size_per_gpu: 1` was kept conservative for 1008-res, but the actual OOM defense is SDPA + FSDP2 + AC, not `block_chunks`. See the new convergence section about why bs=1 is itself a problem.

### [FIXED] Bug 3: Invalid Command Line Override in Shell Script
*   **Location:** `run_dinov3_pretrain.sh`
*   **Issue:** The shell script tried to pass `--options train.initial_checkpoint=../radio_as_dinov3_init.pth`.
*   **Fix Applied:** Removed this CLI override. The training now relies correctly on the YAML config.

### [FIXED] Bug 4: OmegaConf Struct Validation Crash at Startup
*   **Location:** `dinov3/configs/radio_electrode_1008.yaml` & `dinov3/configs/ssl_default_config.yaml`
*   **Issue:** The user config introduced many keys that do **not** exist in `ssl_default_config.yaml`, including:
    - `compute_precision.grad_scaler`, `compute_precision.teacher.*`, `compute_precision.student.*` (the default config uses flat `param_dtype`/`reduce_dtype`/`sharding_strategy`)
    - `train.cell_augmentation` (not in default)
    - `student.drop_path_uniform` (not in default)
    - `student.block_chunks` (not in default)
    - `optim.base_lr` (not in default; the code reads `optim.lr`)
    
    The `setup_config()` function calls `OmegaConf.set_struct(default_cfg, True)` before merging configs. With struct mode enabled, any key in the user config that is absent from the default config will raise `omegaconf.errors.ConfigAttributeError`, **crashing the program at startup before any training begins**.
*   **Fix Applied:** Rewrote `radio_electrode_1008.yaml` to remove all non-existent keys. The `compute_precision` section now uses the flat structure matching the default config. Orphan keys (`cell_augmentation`, `drop_path_uniform`, `base_lr`, `grad_scaler`) have been removed entirely.
*   **⚠️ Agent Warning:** If you need to add new config keys in the future, you MUST first add them to `ssl_default_config.yaml`, otherwise OmegaConf struct validation will crash.

### [FIXED] Bug 5: `ibot.separate_head: false` Assertion Failure
*   **Location:** `dinov3/train/ssl_meta_arch.py` line 40
*   **Issue:** `SSLMetaArch.__init__()` contains a hard assertion: `assert cfg.ibot.separate_head is True`. The user config had `separate_head: false`, which would trigger an immediate `AssertionError` crash.
*   **Fix Applied:** Changed to `separate_head: true` in the config.

### [FIXED] Bug 6: `centering: "centering"` Assertion Failure
*   **Location:** `dinov3/train/ssl_meta_arch.py` line 41
*   **Issue:** `SSLMetaArch.__init__()` contains a hard assertion: `assert cfg.train.centering == "sinkhorn_knopp"`. The user config had `centering: "centering"`, which would trigger an immediate `AssertionError` crash.
*   **Fix Applied:** Changed to `centering: "sinkhorn_knopp"` in the config.

### [FIXED] Bug 7: Learning Rate = 0.0 (Model Will Not Learn)
*   **Location:** `dinov3/configs/radio_electrode_1008.yaml` & `dinov3/train/train.py`
*   **Issue:** The config had two learning rate keys:
    ```yaml
    optim:
      base_lr: 0.0001  # ← orphan key, not read by any code
      lr: 0.           # ← this is what CosineScheduler actually uses
      scaling_rule: none
    ```
    The `build_schedulers()` function in `train.py` (line 109) reads `cfg.optim["lr"]` as the `base_value` for `CosineScheduler`. With `lr: 0.` and `scaling_rule: none` (which bypasses all scaling logic), the learning rate schedule would be constant zero throughout training. **The model would perform 100 epochs of gradient updates with lr=0, learning absolutely nothing.**
*   **Fix Applied:** Set `lr: 0.0001` directly and removed the orphan `base_lr` key. Changed `scaling_rule` to `sqrt_wrt_1024` (the default) so the standard DINOv3 LR scaling is applied.

### Minor Issue 8: `convert_radio_to_dinov3.py` Dictionary Format
*   **Issue:** The converter saves the state dict as `{"model": dino_state, "teacher": dino_state, "student": dino_state}`. `init_fsdp_model_from_checkpoint` in `checkpointer.py` might expect standard formats. However, it looks like `checkpointer.py` (line 277) specifically looks for `chkpt = torch.load(checkpoint_path, map_location="cpu")["teacher"]`, so this format is actually correct. Just be aware of this hardcoded key extraction if loading fails.

---

## 4. Verified Findings & Active Cautions (for downstream agents)

These were confirmed by reading the actual source — treat as ground truth over older prose above.

### 4.1 File locations (the converter & launcher live ONE LEVEL UP)
The pipeline scripts are **not** inside `dinov3/`; they are in the parent dir `/Users/hank/Downloads/MVB_alter_backbone/`:
*   `convert_radio_to_dinov3.py` — RADIO→DINOv3 weight converter.
*   `run_dinov3_pretrain.sh` — env-var-driven launcher: runs the converter, then `cd dinov3` and `torchrun … dinov3.train.train`. Knobs (with defaults): `NGPU=1`, `BATCH_PER_GPU=1`, `CONFIG=configs/radio_electrode_1008.yaml`, `OUTPUT_DIR=./output/...`. Single-card smoke test = just `./run_dinov3_pretrain.sh`; 8-card big-batch = `NGPU=8 BATCH_PER_GPU=8 ./run_dinov3_pretrain.sh`.
*   `C-RADIOv3-B/model.safetensors` — source RADIO weights.
The config path `resume_from_teacher_chkpt: '../radio_as_dinov3_init.pth'` is **correct** because the launcher `cd dinov3` first, so `../` resolves to the parent dir where the converter wrote the file.

### 4.2 ⚠️ RUN-BLOCKING: global batch size = 1 will not train; how to scale (verified)
`batch_size_per_gpu: 1` + single GPU = **global batch 1**, at which DINO's Sinkhorn-Knopp centering and KoLeo (`koleo_loss_weight: 0.1`) degenerate → SSL learns nothing. **Verified mechanics for scaling:**
*   **No gradient accumulation exists** in the train loop: `global_batch = cfg.train.batch_size_per_gpu * distributed.get_world_size()` (`train.py:421`). So big batch comes ONLY from `nproc_per_node × batch_size_per_gpu`.
*   **CLI override works:** `train.py` has a positional `opts` arg (`nargs=argparse.REMAINDER`) merged LAST via `OmegaConf.from_cli` in `configs/config.py:80,89` (highest priority). So appending `train.batch_size_per_gpu=8` to the `torchrun … train` command overrides the yaml. The launcher already does this from `$BATCH_PER_GPU`.
*   For a real run: target 8×H20(96GB), e.g. `NGPU=8 BATCH_PER_GPU=8` → global 64. Note the v1 scheduler (no `schedules` block) does NOT auto-scale lr with batch; bump `optim.lr` manually if needed.

### 4.3 RoPE base — set to `100` (verified against ALL official configs)
**Every** official DINOv3 config uses `pos_embed_rope_base: 100`, including the high-resolution config `dinov3/configs/train/dinov3_vit7b16_high_res_adapt.yaml`. High-resolution robustness is achieved via `pos_embed_rope_rescale_coords: 2`, NOT by enlarging base. The RADIO config now matches this (`base: 100.0` + `rescale_coords: 2`). RoPE has no learnable params; do not raise base for "higher resolution" — coords are normalized to [-1,1] regardless of resolution (§1.1).

### 4.4 Patch-embed conversion is layout-correct
RADIO uses `Im2Patches`+`Linear(3·16²→768)`; DINOv3 uses `Conv2d`. The converter's `value.view(768,3,16,16)` is valid because both follow `(c, yy, xx)` ordering. Do not "fix" this reshape.

### 4.5 Report vs. code discrepancies (now reconciled in the technical report)
The earlier technical report claimed fp16 / 8-card / bs=8 / global=64 / `scaling_rule: none`. The actual config is **bf16 + fp32**, the launcher is **single-GPU**, `batch_size_per_gpu: 1`, and `scaling_rule` is irrelevant on the v1 scheduler path (no `schedules` block ⇒ `optim.lr: 1e-4` is used directly). `dinov3_technical_report.md` has been corrected accordingly.

### 4.6 ⚠️ CRITICAL (FIXED): converter output was incompatible with the strict loader
`init_weights()` loads `resume_from_teacher_chkpt` via `init_fsdp_model_from_checkpoint` → `model.load_state_dict(...)` with **strict=True** (default; `checkpointer/checkpointer.py:296`), into `self.student`, which is `nn.ModuleDict({"backbone","dino_head","ibot_head"})` (`ssl_meta_arch.py:129`). The loaded dict therefore MUST have keys `backbone.* / dino_head.* / ibot_head.*`.
*   **The old `convert_radio_to_dinov3.py` saved a bare `vit_base().state_dict()`** (keys like `cls_token`, `blocks.0...`, no prefix, no head keys), built with `vit_base(n_storage_tokens=4, qkv_bias=False)` (layerscale defaulted to None ⇒ **no `ls1.gamma/ls2.gamma`** even though training uses `layerscale_init=1e-5`). Strict load ⇒ **RuntimeError (missing+unexpected keys) at startup**. It also indexed the RADIO cls token as 3-D (`value[:,0:1,:]`) while RADIO's `ClsToken.token` is **2-D `[N, D]`** (`C-RADIOv3-B/cls_token.py:34`) ⇒ IndexError.
*   **Fix applied (parent dir `convert_radio_to_dinov3.py`, backup `.bak`):** the converter now reconstructs `self.student` faithfully via the framework's own `build_model(cfg.student, ...)` + two `DINOHead`s (mirroring `ssl_meta_arch.py`), calls `init_weights()` on each (so non-matched params get proper init, not `torch.empty` garbage), then injects RADIO weights into the `backbone.*` slots with **per-key shape guards**, handles the 2-D cls/storage split correctly, and **asserts ≥50 keys matched** (loud failure instead of silently training from random weights if the RADIO key prefix differs). It takes a `--config` arg (default `dinov3/configs/radio_electrode_1008.yaml`) so backbone/head dims always match training. Strict loading is now an asset: a mismatch fails loudly.

### 4.7 ⚠️ BLOCKING (environment): RADIO weights are Git-LFS pointer stubs
`C-RADIOv3-B/model.safetensors` and `C-RADIOv3-B/c-radio_v3-b_half.pth.tar` are **134-byte Git-LFS pointer files**, not real weights (the real safetensors is ~393 MB). Running the converter on the stub will fail. **Before converting:** fetch the real weights, e.g. `cd C-RADIOv3-B && git lfs pull` (or download C-RADIOv3-B from HuggingFace). The converter's matched-keys assertion will also catch this case.

### 4.8 Data layout requirement (ImageFolder)
`dataset_path: ImageFolder:root=/Users/hank/data/electrode_100k`. The SSL collate (`collate_data_and_cast`) reads `sample[0]["global_crops"]` and ignores the label, so `(image, label)` from `ImageFolder` is compatible. BUT `torchvision.ImageFolder` requires **class sub-directories** under `root` — put the 100k images inside e.g. `…/electrode_100k/unlabeled/`. Images placed directly in `root` ⇒ 0 classes ⇒ 0 samples ⇒ crash.

---
**End of Handover Document**
