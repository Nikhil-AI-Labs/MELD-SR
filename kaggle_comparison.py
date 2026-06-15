"""
Championship SR — Kaggle Comparison & Paper Figures Script
============================================================
Run 4× super-resolution with ALL approaches and compare:

  1. HAT    (expert alone)
  2. DAT    (expert alone)
  3. NAFNet (expert alone)
  4. Simple Average (pixel-level mean of HAT+DAT+NAFNet)
  5. FreqFusion (our fusion model)

For each approach:
  - Full metrics on DIV2K val (PSNR, SSIM, LPIPS, DISTS, NIQE, MUSIQ, MANIQA, CLIP-IQA)
  - NTIRE Total Score

For the paper:
  - 3 selected images with side-by-side comparison (LR / HAT / DAT / NAFNet / Avg / Ours / HR)
  - Zoomed-in crop patches for visual detail comparison
  - Metrics table printed + saved as CSV/TXT

Designed for Kaggle with 2×T4 GPUs.

Author: NTIRE SR Team
"""

# ============================================================================
# Cell 1: Setup & Install Dependencies
# ============================================================================
import subprocess, sys
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q",
                       "pyiqa", "scikit-image", "opencv-python-headless", "einops"])

# ============================================================================
# Cell 2: Imports
# ============================================================================
import os
import time
import glob
import csv
import json
import torch
import numpy as np
import cv2
from PIL import Image
from tqdm import tqdm
from pathlib import Path

# ============================================================================
# Cell 3: Configuration  — EDIT THESE FOR YOUR KAGGLE SETUP
# ============================================================================

# Clone repo if it doesn't exist yet
REPO_URL = "https://github.com/Nikhil-AI-Labs/image-super-resolution-2.git"
PROJECT_ROOT = "/kaggle/working/image-super-resolution-2"

if not os.path.exists(PROJECT_ROOT):
    print("Cloning repository...")
    subprocess.run(["git", "clone", REPO_URL, PROJECT_ROOT], check=True)
    print("✓ Repository cloned.")
else:
    print(f"✓ Repository already exists: {PROJECT_ROOT}")

# Checkpoint (included in repo)
CHECKPOINT_PATH = os.path.join(
    PROJECT_ROOT,
    "checkpoints", "phase5_single_gpu",
    "championship_sr_phase5_single_gpu",
    "best_epoch0050_psnr30.05.pth"
)

# ==================== Dataset Paths ====================
# DIV2K validation set — upload to Kaggle as a dataset
# Typical structure:
#   /kaggle/input/div2k-val/DIV2K_valid_LR_bicubic/X4/
#   /kaggle/input/div2k-val/DIV2K_valid_HR/

TEST_LR_DIR = "/kaggle/input/datasets/hailong1610/df2k-with-bicubic-x4/dataset/DIV2K_valid_LR_bicubic_X4"
TEST_HR_DIR = "/kaggle/input/datasets/hailong1610/df2k-with-bicubic-x4/dataset/DIV2K_valid_HR"

# ==================== Output Paths ====================
OUTPUT_BASE = "/kaggle/working/results"
OUTPUT_DIRS = {
    "hat":     os.path.join(OUTPUT_BASE, "hat"),
    "dat":     os.path.join(OUTPUT_BASE, "dat"),
    "nafnet":  os.path.join(OUTPUT_BASE, "nafnet"),
    "average": os.path.join(OUTPUT_BASE, "simple_average"),
    "fusion":  os.path.join(OUTPUT_BASE, "fusion"),
}
METRICS_DIR  = os.path.join(OUTPUT_BASE, "metrics")
FIGURES_DIR  = os.path.join(OUTPUT_BASE, "paper_figures")

# Pretrained expert weights
PRETRAINED_DIR = "/kaggle/input/sr-pretrained-weights/pretrained"

# Model config (must match training)
MODEL_CONFIG = {
    "scale": 4,
    "num_experts": 3,
    "fusion_dim": 64,
    "num_heads": 4,
    "refine_depth": 4,
    "refine_channels": 64,
    "num_bands": 3,
    "block_size": 8,
    "enable_hierarchical": True,
    "enable_multi_domain_freq": True,
    "enable_lka": True,
    "enable_edge_enhance": True,
    "enable_dynamic_selection": True,
    "enable_cross_band_attn": True,
    "enable_adaptive_bands": True,
    "enable_multi_resolution": True,
    "enable_collaborative": True,
}

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ==================== TTA Toggle ====================
# Set to True for best quality (+0.1-0.2 dB, 8× slower)
# Set to False for fast inference (no TTA)
USE_TTA = False

# 3 images to use for paper comparison (indices into sorted LR list)
# Pick images with diverse content: textures, edges, smooth regions
PAPER_COMPARISON_INDICES = [0, 14, 72]  # 0801, 0815, 0873

# ============================================================================
# Cell 4: Add project to path & import
# ============================================================================
sys.path.insert(0, PROJECT_ROOT)

from src.models.enhanced_fusion import CompleteEnhancedFusionSR
from src.models import expert_loader


# ============================================================================
# Cell 5: Image Utilities
# ============================================================================

def load_image(path: str) -> torch.Tensor:
    """Load image → [1, 3, H, W] float32 in [0, 1]."""
    img = Image.open(path).convert("RGB")
    img_np = np.array(img).astype(np.float32) / 255.0
    return torch.from_numpy(img_np).permute(2, 0, 1).unsqueeze(0)


def save_image(tensor: torch.Tensor, path: str):
    """Save tensor [1,3,H,W] or [3,H,W] as PNG."""
    if tensor.dim() == 4:
        tensor = tensor.squeeze(0)
    tensor = tensor.clamp(0, 1)
    img_np = (tensor.permute(1, 2, 0).cpu().numpy() * 255.0).round().astype(np.uint8)
    Image.fromarray(img_np).save(path, format="PNG")


def get_sorted_images(directory: str) -> list:
    """Get sorted list of image files."""
    exts = ("*.png", "*.jpg", "*.jpeg", "*.bmp", "*.tif")
    paths = []
    for ext in exts:
        paths.extend(glob.glob(os.path.join(directory, ext)))
    return sorted(paths)


def get_hr_path_for_lr(lr_path: str, hr_dir: str) -> str:
    """Map LR filename (e.g. '0801x4.png') to HR ('0801.png')."""
    lr_name = os.path.basename(lr_path)
    hr_name = lr_name.replace("x4", "")
    hr_path = os.path.join(hr_dir, hr_name)
    if os.path.exists(hr_path):
        return hr_path
    hr_path2 = os.path.join(hr_dir, lr_name)
    return hr_path2 if os.path.exists(hr_path2) else None


# ============================================================================
# Cell 6: Model Building
# ============================================================================

def build_expert_ensemble(device="cuda"):
    """Build ExpertEnsemble with HAT, DAT, NAFNet."""
    print("=" * 60)
    print("LOADING EXPERT MODELS")
    print("=" * 60)

    ensemble = expert_loader.ExpertEnsemble(
        upscale=MODEL_CONFIG["scale"],
        device=device,
    )

    expert_paths = {
        "hat":    os.path.join(PRETRAINED_DIR, "hat", "HAT-L_SRx4_ImageNet-pretrain.pth"),
        "dat":    os.path.join(PRETRAINED_DIR, "dat", "DAT_x4.pth"),
        "nafnet": os.path.join(PRETRAINED_DIR, "nafnet", "NAFNet-SIDD-width64.pth"),
    }

    for name, path in expert_paths.items():
        status = "✓ Found" if os.path.exists(path) else "⚠ Missing"
        print(f"  {status} {name}: {os.path.basename(path)}")

    results = ensemble.load_all_experts(checkpoint_paths=expert_paths, freeze=True)
    for name, success in results.items():
        print(f"  {name}: {'✓ loaded' if success else '⚠ random init'}")

    return ensemble


def build_fusion_model(ensemble, device="cuda"):
    """Build the full fusion model."""
    print("\n" + "=" * 60)
    print("BUILDING FUSION MODEL")
    print("=" * 60)

    model = CompleteEnhancedFusionSR(
        expert_ensemble=ensemble,
        num_experts=MODEL_CONFIG["num_experts"],
        num_bands=MODEL_CONFIG["num_bands"],
        block_size=MODEL_CONFIG["block_size"],
        upscale=MODEL_CONFIG["scale"],
        fusion_dim=MODEL_CONFIG["fusion_dim"],
        num_heads=MODEL_CONFIG["num_heads"],
        refine_depth=MODEL_CONFIG["refine_depth"],
        refine_channels=MODEL_CONFIG["refine_channels"],
        enable_hierarchical=MODEL_CONFIG["enable_hierarchical"],
        enable_multi_domain_freq=MODEL_CONFIG["enable_multi_domain_freq"],
        enable_lka=MODEL_CONFIG["enable_lka"],
        enable_edge_enhance=MODEL_CONFIG["enable_edge_enhance"],
        enable_dynamic_selection=MODEL_CONFIG["enable_dynamic_selection"],
        enable_cross_band_attn=MODEL_CONFIG["enable_cross_band_attn"],
        enable_adaptive_bands=MODEL_CONFIG["enable_adaptive_bands"],
        enable_multi_resolution=MODEL_CONFIG["enable_multi_resolution"],
        enable_collaborative=MODEL_CONFIG["enable_collaborative"],
    ).to(device)

    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Total params:     {total:>12,}")
    print(f"  Trainable params: {trainable:>12,}")
    return model


def load_fusion_checkpoint(model, checkpoint_path, device="cuda"):
    """Load fusion-only checkpoint (experts loaded separately)."""
    print("\n" + "=" * 60)
    print("LOADING FUSION CHECKPOINT")
    print("=" * 60)

    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    ckpt_state = ckpt.get("model_state_dict", ckpt)
    model_state = model.state_dict()

    loaded = 0
    for key, param in ckpt_state.items():
        clean_key = key
        for prefix in ['module.', 'model.']:
            if clean_key.startswith(prefix):
                clean_key = clean_key[len(prefix):]
        if clean_key in model_state and param.shape == model_state[clean_key].shape:
            model_state[clean_key] = param
            loaded += 1

    model.load_state_dict(model_state, strict=False)
    epoch = ckpt.get("epoch", "?")
    metrics = ckpt.get("metrics", {})
    print(f"  ✓ Loaded {loaded} tensors (epoch {epoch})")
    if metrics:
        for k, v in metrics.items():
            val = f"{v:.4f}" if isinstance(v, float) else str(v)
            print(f"    {k}: {val}")

    if loaded == 0:
        raise RuntimeError("0 weights loaded from checkpoint!")
    return ckpt


# ============================================================================
# Cell 7: Tiled Inference + TTA
# ============================================================================

def tiled_forward(model_fn, lr_img, tile_size=64, overlap=8, scale=4, device="cuda"):
    """Tiled inference with raised-cosine blending."""
    _, _, h, w = lr_img.shape
    sr_h, sr_w = h * scale, w * scale

    sr_output = torch.zeros(1, 3, sr_h, sr_w, device=device)
    weight_map = torch.zeros(1, 1, sr_h, sr_w, device=device)

    step = tile_size - overlap

    y_pos = list(range(0, h - tile_size + 1, step))
    if y_pos[-1] + tile_size < h:
        y_pos.append(h - tile_size)

    x_pos = list(range(0, w - tile_size + 1, step))
    if x_pos[-1] + tile_size < w:
        x_pos.append(w - tile_size)

    for y in y_pos:
        for x in x_pos:
            lr_tile = lr_img[:, :, y:y+tile_size, x:x+tile_size]
            torch.cuda.empty_cache()
            sr_tile = model_fn(lr_tile)

            sy, sx = y * scale, x * scale
            st = tile_size * scale

            wy = torch.ones(st, device=device)
            wx = torch.ones(st, device=device)
            blend = min(overlap * scale, st // 4)
            if blend > 0:
                ramp = torch.linspace(0, 1, blend, device=device)
                if y > 0: wy[:blend] = ramp
                if y + tile_size < h: wy[-blend:] = 1 - ramp
                if x > 0: wx[:blend] = ramp
                if x + tile_size < w: wx[-blend:] = 1 - ramp

            weight = (wy.unsqueeze(1) * wx.unsqueeze(0)).unsqueeze(0).unsqueeze(0)
            sr_output[:, :, sy:sy+st, sx:sx+st] += sr_tile * weight
            weight_map[:, :, sy:sy+st, sx:sx+st] += weight

    return sr_output / weight_map.clamp(min=1e-8)


def forward_with_tta(model_fn, lr_img, use_tiling=False, tile_size=128,
                     overlap=32, scale=4, device="cuda"):
    """8x geometric self-ensemble TTA (memory-safe, CPU accumulation)."""
    outputs = []
    for hflip in [False, True]:
        for rot in [0, 1, 2, 3]:
            img_t = lr_img.clone()
            if hflip:
                img_t = torch.flip(img_t, [3])
            if rot > 0:
                img_t = torch.rot90(img_t, rot, [2, 3])

            if use_tiling:
                sr_t = tiled_forward(model_fn, img_t, tile_size, overlap, scale, device)
            else:
                sr_t = model_fn(img_t)

            if rot > 0:
                sr_t = torch.rot90(sr_t, -rot, [2, 3])
            if hflip:
                sr_t = torch.flip(sr_t, [3])

            outputs.append(sr_t.detach().cpu())
            del sr_t, img_t
            torch.cuda.empty_cache()

    return torch.stack(outputs, dim=0).float().mean(dim=0).to(device)


def safe_forward(model_fn, lr_img, use_tta=True, device="cuda"):
    """Forward with OOM-safe tiling fallback."""
    if use_tta:
        try:
            torch.cuda.empty_cache()
            return forward_with_tta(model_fn, lr_img, use_tiling=False, device=device)
        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                torch.cuda.empty_cache()
                print("    ⚠ OOM → tiled TTA (128px)")
                try:
                    return forward_with_tta(model_fn, lr_img, use_tiling=True,
                                           tile_size=128, overlap=32, device=device)
                except RuntimeError as e2:
                    if "out of memory" in str(e2).lower():
                        torch.cuda.empty_cache()
                        print("    ⚠ OOM → tiled TTA (96px)")
                        return forward_with_tta(model_fn, lr_img, use_tiling=True,
                                               tile_size=96, overlap=24, device=device)
                    raise
            raise
    else:
        try:
            torch.cuda.empty_cache()
            return model_fn(lr_img)
        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                torch.cuda.empty_cache()
                print("    ⚠ OOM → tiled (128px)")
                return tiled_forward(model_fn, lr_img, tile_size=128, overlap=32, device=device)
            raise


# ============================================================================
# Cell 8: PSNR & SSIM (Y-channel, border=4)
# ============================================================================

def calculate_psnr_ssim(sr_path: str, hr_path: str, border: int = 4):
    """PSNR/SSIM on Y channel (standard SR evaluation protocol)."""
    from skimage.metrics import structural_similarity

    sr_img = cv2.imread(sr_path, cv2.IMREAD_UNCHANGED)
    hr_img = cv2.imread(hr_path, cv2.IMREAD_UNCHANGED)

    if sr_img is None or hr_img is None:
        return 0.0, 0.0

    sr_img = cv2.cvtColor(sr_img, cv2.COLOR_BGR2RGB)
    hr_img = cv2.cvtColor(hr_img, cv2.COLOR_BGR2RGB)

    min_h = min(sr_img.shape[0], hr_img.shape[0])
    min_w = min(sr_img.shape[1], hr_img.shape[1])
    sr_img = sr_img[:min_h, :min_w, :]
    hr_img = hr_img[:min_h, :min_w, :]

    if border > 0:
        sr_img = sr_img[border:-border, border:-border, :]
        hr_img = hr_img[border:-border, border:-border, :]

    sr_y = cv2.cvtColor(sr_img, cv2.COLOR_RGB2YCrCb)[:, :, 0].astype(np.float64)
    hr_y = cv2.cvtColor(hr_img, cv2.COLOR_RGB2YCrCb)[:, :, 0].astype(np.float64)

    mse = np.mean((sr_y - hr_y) ** 2)
    psnr = float('inf') if mse == 0 else 10 * np.log10(255.0 ** 2 / mse)
    ssim = structural_similarity(sr_y, hr_y, data_range=255.0)

    return psnr, ssim


# ============================================================================
# Cell 9: Full IQA Metrics
# ============================================================================

class SRMetrics:
    """pyiqa-based metrics: LPIPS, DISTS, NIQE, MUSIQ, MANIQA, CLIP-IQA."""

    def __init__(self, device="cuda"):
        import pyiqa
        self.device = device
        self.metrics = {}
        for name in ['lpips', 'dists', 'niqe', 'musiq', 'maniqa', 'clipiqa']:
            try:
                self.metrics[name] = pyiqa.create_metric(name, device=device)
            except Exception as e:
                print(f"  ⚠ Failed to load {name}: {e}")
        print(f"  Loaded {len(self.metrics)} pyiqa metrics")

    def compute(self, sr_tensor, hr_tensor=None):
        result = {}
        sr = sr_tensor.to(self.device)
        hr = hr_tensor.to(self.device) if hr_tensor is not None else None

        if hr is not None and sr.shape != hr.shape:
            mh, mw = min(sr.shape[2], hr.shape[2]), min(sr.shape[3], hr.shape[3])
            sr = sr[:, :, :mh, :mw]
            hr = hr[:, :, :mh, :mw]

        try:
            if hr is not None:
                if 'lpips' in self.metrics:
                    result['LPIPS'] = self.metrics['lpips'](sr, hr).item()
                if 'dists' in self.metrics:
                    result['DISTS'] = self.metrics['dists'](sr, hr).item()
            if 'niqe' in self.metrics:
                result['NIQE'] = self.metrics['niqe'](sr).item()
            if 'musiq' in self.metrics:
                result['MUSIQ'] = self.metrics['musiq'](sr).item()
            if 'maniqa' in self.metrics:
                result['MANIQA'] = self.metrics['maniqa'](sr).item()
            if 'clipiqa' in self.metrics:
                result['CLIP-IQA'] = self.metrics['clipiqa'](sr).item()
        except Exception as e:
            print(f"  ⚠ Metric error: {e}")

        return result


def compute_ntire_total_score(avg):
    """NTIRE-style weighted total score."""
    total = 0.0
    components = {}
    if 'LPIPS' in avg:
        s = 1 - avg['LPIPS']; total += s; components['LPIPS'] = s
    if 'DISTS' in avg:
        s = 1 - avg['DISTS']; total += s; components['DISTS'] = s
    if 'NIQE' in avg:
        s = max(0, (10 - avg['NIQE']) / 10); total += s; components['NIQE'] = s
    if 'CLIP-IQA' in avg:
        s = avg['CLIP-IQA']; total += s; components['CLIP-IQA'] = s
    if 'MANIQA' in avg:
        s = avg['MANIQA']; total += s; components['MANIQA'] = s
    if 'MUSIQ' in avg:
        s = avg['MUSIQ'] / 100; total += s; components['MUSIQ'] = s
    return total, components


# ============================================================================
# Cell 10: Run Inference for a Single Approach
# ============================================================================

@torch.no_grad()
def run_single_approach(
    approach_name: str,
    model_fn,
    lr_paths: list,
    output_dir: str,
    hr_dir: str,
    device: str = "cuda",
    use_tta: bool = True,
):
    """
    Run inference for one approach on all images.

    Args:
        approach_name: Name (e.g. "hat", "dat", "fusion")
        model_fn: Callable that takes [1,3,H,W] → [1,3,H*4,W*4]
        lr_paths: Sorted list of LR image paths
        output_dir: Where to save SR outputs
        hr_dir: HR ground-truth directory
        device: Device
        use_tta: Whether to use 8x TTA

    Returns:
        List of (filename, psnr, ssim, elapsed)
    """
    print(f"\n{'='*60}")
    tta_label = "with 8x TTA" if use_tta else "NO TTA"
    print(f"INFERENCE: {approach_name.upper()} ({tta_label})")
    print(f"{'='*60}")

    os.makedirs(output_dir, exist_ok=True)
    results = []
    total_time = 0
    skipped = 0

    for i, lr_path in enumerate(tqdm(lr_paths, desc=approach_name)):
        img_name = os.path.basename(lr_path)
        out_path = os.path.join(output_dir, img_name)

        # Resume support
        if os.path.exists(out_path):
            skipped += 1
            continue

        lr_img = load_image(lr_path).to(device)

        t0 = time.time()
        sr_img = safe_forward(model_fn, lr_img, use_tta=use_tta, device=device)
        elapsed = time.time() - t0
        total_time += elapsed

        save_image(sr_img, out_path)

        # Quick PSNR
        hr_path = get_hr_path_for_lr(lr_path, hr_dir)
        psnr_val, ssim_val = 0.0, 0.0
        if hr_path:
            psnr_val, ssim_val = calculate_psnr_ssim(out_path, hr_path)

        results.append((img_name, psnr_val, ssim_val, elapsed))

        del sr_img, lr_img
        torch.cuda.empty_cache()

        if i < 2 or (i + 1) % 25 == 0:
            tqdm.write(f"  {img_name}: {elapsed:.1f}s | PSNR {psnr_val:.2f} dB")

    processed = len(lr_paths) - skipped
    avg_time = total_time / processed if processed else 0
    print(f"  Done: {processed} processed, {skipped} skipped, avg {avg_time:.1f}s/img")

    return results


# ============================================================================
# Cell 11: Generate Simple Average Images
# ============================================================================

def generate_simple_average(
    hat_dir: str, dat_dir: str, nafnet_dir: str,
    output_dir: str, hr_dir: str,
):
    """
    Create pixel-level average of HAT + DAT + NAFNet outputs.
    This is the "naive ensemble" baseline for the paper.
    """
    print(f"\n{'='*60}")
    print("GENERATING SIMPLE AVERAGE (HAT + DAT + NAFNet)")
    print(f"{'='*60}")

    os.makedirs(output_dir, exist_ok=True)

    hat_imgs = get_sorted_images(hat_dir)
    results = []

    for hat_path in tqdm(hat_imgs, desc="Averaging"):
        img_name = os.path.basename(hat_path)
        out_path = os.path.join(output_dir, img_name)

        if os.path.exists(out_path):
            continue

        dat_path = os.path.join(dat_dir, img_name)
        naf_path = os.path.join(nafnet_dir, img_name)

        if not os.path.exists(dat_path) or not os.path.exists(naf_path):
            print(f"  ⚠ Missing expert output for {img_name}")
            continue

        # Load all three as float32 numpy arrays
        hat_img = np.array(Image.open(hat_path).convert("RGB")).astype(np.float32)
        dat_img = np.array(Image.open(dat_path).convert("RGB")).astype(np.float32)
        naf_img = np.array(Image.open(naf_path).convert("RGB")).astype(np.float32)

        # Ensure same shape (crop to min)
        min_h = min(hat_img.shape[0], dat_img.shape[0], naf_img.shape[0])
        min_w = min(hat_img.shape[1], dat_img.shape[1], naf_img.shape[1])
        hat_img = hat_img[:min_h, :min_w, :]
        dat_img = dat_img[:min_h, :min_w, :]
        naf_img = naf_img[:min_h, :min_w, :]

        # Simple pixel average
        avg_img = ((hat_img + dat_img + naf_img) / 3.0).round().clip(0, 255).astype(np.uint8)
        Image.fromarray(avg_img).save(out_path, format="PNG")

        # Quick PSNR
        hr_path = get_hr_path_for_lr(hat_path, hr_dir)
        if hr_path:
            psnr_val, ssim_val = calculate_psnr_ssim(out_path, hr_path)
            results.append((img_name, psnr_val, ssim_val))

    if results:
        avg_psnr = np.mean([r[1] for r in results])
        avg_ssim = np.mean([r[2] for r in results])
        print(f"  Simple Average — PSNR: {avg_psnr:.2f} dB, SSIM: {avg_ssim:.4f}")

    return results


# ============================================================================
# Cell 12: Compute Full Metrics for One Approach
# ============================================================================

@torch.no_grad()
def compute_metrics_for_approach(
    approach_name: str,
    sr_dir: str,
    hr_dir: str,
    iqa: SRMetrics,
    device: str = "cuda",
):
    """Compute all metrics for one approach."""
    print(f"\n  Computing metrics for: {approach_name}")

    sr_paths = get_sorted_images(sr_dir)
    sr_paths = [p for p in sr_paths if "comparison" not in os.path.basename(p)]

    all_results = {}

    for sr_path in tqdm(sr_paths, desc=f"  {approach_name} metrics"):
        img_name = os.path.basename(sr_path)

        sr_tensor = load_image(sr_path).to(device)

        hr_path = get_hr_path_for_lr(sr_path, hr_dir)
        hr_tensor = load_image(hr_path).to(device) if hr_path else None

        metrics = {}
        if hr_path:
            psnr, ssim = calculate_psnr_ssim(sr_path, hr_path)
            metrics['psnr'] = psnr
            metrics['ssim'] = ssim

        iqa_metrics = iqa.compute(sr_tensor, hr_tensor)
        metrics.update(iqa_metrics)
        all_results[img_name] = metrics

        del sr_tensor
        if hr_tensor is not None:
            del hr_tensor
        torch.cuda.empty_cache()

    # Average
    all_keys = sorted(set(k for v in all_results.values() for k in v.keys()))
    avg = {}
    for key in all_keys:
        vals = [v[key] for v in all_results.values() if key in v]
        if vals:
            avg[key] = np.mean(vals)

    total_score, components = compute_ntire_total_score(avg)
    avg['Total Score'] = total_score

    return all_results, avg


# ============================================================================
# Cell 13: Save All Metrics
# ============================================================================

def save_all_metrics(all_approach_metrics: dict, metrics_dir: str):
    """
    Save comparison metrics for all approaches.

    Args:
        all_approach_metrics: {approach_name: (per_image_dict, avg_dict)}
        metrics_dir: Output directory
    """
    print(f"\n{'='*60}")
    print("SAVING METRICS")
    print(f"{'='*60}")

    os.makedirs(metrics_dir, exist_ok=True)

    # ---- 1. Summary comparison table ----
    summary_path = os.path.join(metrics_dir, "comparison_summary.txt")
    with open(summary_path, 'w') as f:
        f.write("Championship SR — Method Comparison\n")
        f.write("=" * 80 + "\n\n")

        # Gather all metric keys across approaches
        all_keys = set()
        for _, (_, avg) in all_approach_metrics.items():
            all_keys.update(avg.keys())
        all_keys = sorted(all_keys)

        # Header
        approaches = list(all_approach_metrics.keys())
        header = f"{'Metric':<16}" + "".join(f"{a:>14}" for a in approaches)
        f.write(header + "\n")
        f.write("─" * len(header) + "\n")

        for key in all_keys:
            row = f"{key:<16}"
            for approach in approaches:
                _, avg = all_approach_metrics[approach]
                val = avg.get(key, float('nan'))
                row += f"{val:>14.4f}"
            f.write(row + "\n")

        f.write("\n")

    print(f"  ✓ Summary: {summary_path}")

    # ---- 2. Print the table ----
    print(f"\n  {'Metric':<16}", end="")
    for a in all_approach_metrics:
        print(f"{a:>14}", end="")
    print()
    print("  " + "─" * (16 + 14 * len(all_approach_metrics)))

    all_keys = set()
    for _, (_, avg) in all_approach_metrics.items():
        all_keys.update(avg.keys())

    for key in sorted(all_keys):
        print(f"  {key:<16}", end="")
        for approach in all_approach_metrics:
            _, avg = all_approach_metrics[approach]
            val = avg.get(key, float('nan'))
            print(f"{val:>14.4f}", end="")
        print()

    # ---- 3. Per-approach CSVs ----
    for approach, (per_image, avg) in all_approach_metrics.items():
        csv_path = os.path.join(metrics_dir, f"{approach}_per_image.csv")
        if per_image:
            keys = sorted(set(k for v in per_image.values() for k in v.keys()))
            with open(csv_path, 'w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(['Filename'] + keys)
                for fname in sorted(per_image.keys()):
                    vals = per_image[fname]
                    row = [fname] + [f"{vals.get(k, ''):.6f}" if isinstance(vals.get(k, ''), float)
                                     else str(vals.get(k, '')) for k in keys]
                    writer.writerow(row)
        print(f"  ✓ {approach} CSV: {csv_path}")

    # ---- 4. JSON (all data) ----
    json_path = os.path.join(metrics_dir, "all_metrics.json")
    json_data = {}
    for approach, (per_image, avg) in all_approach_metrics.items():
        json_data[approach] = {
            "averages": {k: float(v) for k, v in avg.items()},
            "per_image": {k: {mk: float(mv) for mk, mv in v.items()} for k, v in per_image.items()},
        }
    with open(json_path, 'w') as f:
        json.dump(json_data, f, indent=2)
    print(f"  ✓ JSON: {json_path}")


# ============================================================================
# Cell 14: Paper Comparison Figure — All Methods Side by Side
# ============================================================================

def generate_paper_comparison(
    lr_dir: str, hr_dir: str,
    output_dirs: dict,
    indices: list,
    save_dir: str,
    all_approach_metrics: dict = None,
):
    """
    Generate paper-quality comparison figures.

    Creates for each selected image:
      Full image: LR | HAT | DAT | NAFNet | Average | Ours | HR
      Zoomed crop: same layout but on a cropped region for detail

    Args:
        lr_dir: LR image directory
        hr_dir: HR image directory
        output_dirs: Dict of {approach_name: sr_output_dir}
        indices: Image indices to compare
        save_dir: Where to save figures
        all_approach_metrics: Optional metric dict for annotation
    """
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    import matplotlib.gridspec as gridspec

    os.makedirs(save_dir, exist_ok=True)

    lr_paths = get_sorted_images(lr_dir)

    # The display order for the paper
    method_order = ['hat', 'dat', 'nafnet', 'average', 'fusion']
    method_labels = {
        'hat':     'HAT',
        'dat':     'DAT',
        'nafnet':  'NAFNet',
        'average': 'Simple Avg',
        'fusion':  'Ours (FreqFusion)',
    }

    for img_idx in indices:
        if img_idx >= len(lr_paths):
            print(f"  ⚠ Index {img_idx} out of range (max {len(lr_paths)-1})")
            continue

        lr_path = lr_paths[img_idx]
        img_name = os.path.basename(lr_path)
        img_base = img_name.replace("x4.png", "").replace("x4", "").replace(".png", "")

        print(f"\n  Generating comparison for: {img_name}")

        # Load LR
        lr_img = np.array(Image.open(lr_path).convert("RGB"))

        # Load HR
        hr_path = get_hr_path_for_lr(lr_path, hr_dir)
        hr_img = np.array(Image.open(hr_path).convert("RGB")) if hr_path else None

        # Load all method outputs
        method_imgs = {}
        for method in method_order:
            if method in output_dirs:
                sr_path = os.path.join(output_dirs[method], img_name)
                if os.path.exists(sr_path):
                    method_imgs[method] = np.array(Image.open(sr_path).convert("RGB"))

        if not method_imgs:
            print(f"    ⚠ No method outputs found for {img_name}")
            continue

        # ---- Figure 1: Full image comparison ----
        num_cols = 2 + len(method_imgs)  # LR + methods + HR
        fig, axes = plt.subplots(1, num_cols, figsize=(4 * num_cols, 4))

        col = 0

        # LR (upscaled for visual size matching)
        lr_upscaled = np.array(Image.fromarray(lr_img).resize(
            (lr_img.shape[1] * 4, lr_img.shape[0] * 4), Image.BICUBIC))
        axes[col].imshow(lr_upscaled)
        axes[col].set_title("LR (Bicubic ↑4×)", fontsize=10, fontweight='bold')
        axes[col].axis('off')
        col += 1

        # Method outputs
        for method in method_order:
            if method not in method_imgs:
                continue
            axes[col].imshow(method_imgs[method])
            label = method_labels.get(method, method)

            # Add PSNR annotation if available
            subtitle = ""
            if all_approach_metrics and method in all_approach_metrics:
                per_image, _ = all_approach_metrics[method]
                if img_name in per_image and 'psnr' in per_image[img_name]:
                    p = per_image[img_name]['psnr']
                    s = per_image[img_name].get('ssim', 0)
                    subtitle = f"\nPSNR: {p:.2f} / SSIM: {s:.4f}"

            axes[col].set_title(f"{label}{subtitle}", fontsize=9,
                              fontweight='bold' if method == 'fusion' else 'normal',
                              color='darkgreen' if method == 'fusion' else 'black')
            axes[col].axis('off')
            col += 1

        # HR
        if hr_img is not None:
            axes[col].imshow(hr_img)
            axes[col].set_title("HR (Ground Truth)", fontsize=10, fontweight='bold')
            axes[col].axis('off')

        plt.suptitle(f"4× Super Resolution Comparison — {img_base}",
                    fontsize=13, fontweight='bold', y=1.02)
        plt.tight_layout()

        full_path = os.path.join(save_dir, f"comparison_full_{img_base}.png")
        plt.savefig(full_path, dpi=200, bbox_inches='tight', pad_inches=0.1)
        plt.close()
        print(f"    ✓ Full comparison: {full_path}")

        # ---- Figure 2: Zoomed crop comparison ----
        # Pick a crop region (center-ish, interesting area)
        if hr_img is not None:
            h, w = hr_img.shape[:2]
            # Take a 256×256 crop from the center-right area (usually has detail)
            crop_h, crop_w = 256, 256
            cy = h // 2 - crop_h // 2
            cx = int(w * 0.6) - crop_w // 2
            cy = max(0, min(cy, h - crop_h))
            cx = max(0, min(cx, w - crop_w))

            fig2, axes2 = plt.subplots(1, num_cols, figsize=(4 * num_cols, 4))

            col = 0
            # LR crop (scaled coordinates)
            lr_cy, lr_cx = cy // 4, cx // 4
            lr_ch, lr_cw = crop_h // 4, crop_w // 4
            lr_crop = lr_img[lr_cy:lr_cy+lr_ch, lr_cx:lr_cx+lr_cw]
            lr_crop_up = np.array(Image.fromarray(lr_crop).resize(
                (crop_w, crop_h), Image.BICUBIC))
            axes2[col].imshow(lr_crop_up)
            axes2[col].set_title("LR (Bicubic ↑4×)", fontsize=10, fontweight='bold')
            axes2[col].axis('off')
            col += 1

            for method in method_order:
                if method not in method_imgs:
                    continue
                crop = method_imgs[method][cy:cy+crop_h, cx:cx+crop_w]
                axes2[col].imshow(crop)
                label = method_labels.get(method, method)

                subtitle = ""
                if all_approach_metrics and method in all_approach_metrics:
                    per_image, _ = all_approach_metrics[method]
                    if img_name in per_image and 'psnr' in per_image[img_name]:
                        p = per_image[img_name]['psnr']
                        subtitle = f"\n{p:.2f} dB"

                axes2[col].set_title(f"{label}{subtitle}", fontsize=9,
                                   fontweight='bold' if method == 'fusion' else 'normal',
                                   color='darkgreen' if method == 'fusion' else 'black')
                axes2[col].axis('off')
                col += 1

            hr_crop = hr_img[cy:cy+crop_h, cx:cx+crop_w]
            axes2[col].imshow(hr_crop)
            axes2[col].set_title("HR (Ground Truth)", fontsize=10, fontweight='bold')
            axes2[col].axis('off')

            plt.suptitle(f"Zoomed Detail — {img_base} (crop {crop_w}×{crop_h})",
                        fontsize=13, fontweight='bold', y=1.02)
            plt.tight_layout()

            crop_path = os.path.join(save_dir, f"comparison_crop_{img_base}.png")
            plt.savefig(crop_path, dpi=200, bbox_inches='tight', pad_inches=0.1)
            plt.close()
            print(f"    ✓ Crop comparison: {crop_path}")

    # ---- Figure 3: Combined metrics bar chart ----
    if all_approach_metrics:
        fig3, axes3 = plt.subplots(2, 4, figsize=(20, 8))
        axes3 = axes3.flatten()

        metric_list = ['psnr', 'ssim', 'LPIPS', 'DISTS', 'NIQE', 'MUSIQ', 'MANIQA', 'CLIP-IQA']
        lower_better = {'LPIPS', 'DISTS', 'NIQE'}

        for ax_idx, metric_name in enumerate(metric_list):
            ax = axes3[ax_idx]
            approaches = list(all_approach_metrics.keys())
            values = []
            for a in approaches:
                _, avg = all_approach_metrics[a]
                values.append(avg.get(metric_name, 0))

            colors = []
            for a in approaches:
                if a == 'fusion':
                    colors.append('#2ecc71')  # Green for our method
                elif a == 'average':
                    colors.append('#e67e22')  # Orange for average baseline
                else:
                    colors.append('#3498db')  # Blue for individual experts

            bars = ax.bar(
                [method_labels.get(a, a) for a in approaches],
                values, color=colors, edgecolor='white', linewidth=0.5
            )

            # Add value labels on bars
            for bar, val in zip(bars, values):
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                       f'{val:.3f}', ha='center', va='bottom', fontsize=8)

            direction = "↓ lower better" if metric_name in lower_better else "↑ higher better"
            ax.set_title(f"{metric_name}\n({direction})", fontsize=10, fontweight='bold')
            ax.tick_params(axis='x', rotation=30, labelsize=8)
            ax.grid(axis='y', alpha=0.3)

        plt.suptitle("Super Resolution Quality Metrics — Method Comparison",
                    fontsize=14, fontweight='bold')
        plt.tight_layout()

        chart_path = os.path.join(save_dir, "metrics_bar_chart.png")
        plt.savefig(chart_path, dpi=200, bbox_inches='tight')
        plt.close()
        print(f"\n  ✓ Metrics bar chart: {chart_path}")


# ============================================================================
# Cell 15: Main Execution
# ============================================================================

def main():
    """Full pipeline: run all methods, compute metrics, generate paper figures."""

    # ---- Reproducibility ----
    torch.manual_seed(42)
    np.random.seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    print("╔══════════════════════════════════════════════════════════════════╗")
    print("║  Championship SR — Full Comparison Pipeline (Kaggle)            ║")
    print("╚══════════════════════════════════════════════════════════════════╝")
    print()
    print(f"  Device:     {DEVICE}")
    print(f"  LR dir:     {TEST_LR_DIR}")
    print(f"  HR dir:     {TEST_HR_DIR}")
    print(f"  Output:     {OUTPUT_BASE}")
    print()

    # Create all output directories
    for d in list(OUTPUT_DIRS.values()) + [METRICS_DIR, FIGURES_DIR]:
        os.makedirs(d, exist_ok=True)

    lr_paths = get_sorted_images(TEST_LR_DIR)
    print(f"  Found {len(lr_paths)} LR images\n")

    # ==================================================================
    # STEP 1: Build expert ensemble (shared by all approaches)
    # ==================================================================
    ensemble = build_expert_ensemble(DEVICE)

    # ==================================================================
    # STEP 2: Run individual experts
    # ==================================================================
    print("\n" + "▓" * 60)
    tta_str = "ON (+0.1-0.2 dB, 8× slower)" if USE_TTA else "OFF (fast)"
    print(f"  PHASE 1: Individual Expert Inference  [TTA: {tta_str}]")
    print("▓" * 60)

    # Inference for individual models and simple average removed per user request.

    # ==================================================================
    # STEP 4: Run fusion model
    # ==================================================================
    print("\n" + "▓" * 60)
    print("  PHASE 3: Fusion Model Inference")
    print("▓" * 60)

    fusion_model = build_fusion_model(ensemble, DEVICE)
    load_fusion_checkpoint(fusion_model, CHECKPOINT_PATH, DEVICE)
    fusion_model.eval()

    run_single_approach(
        "Fusion (Ours)", fusion_model, lr_paths,
        OUTPUT_DIRS["fusion"], TEST_HR_DIR, DEVICE, use_tta=USE_TTA,
    )

    # Free model memory for metrics
    del fusion_model
    torch.cuda.empty_cache()

    # ==================================================================
    # STEP 5: Compute ALL metrics for ALL approaches
    # ==================================================================
    print("\n" + "▓" * 60)
    print("  PHASE 4: Full Metrics Computation")
    print("▓" * 60)

    iqa = SRMetrics(device=DEVICE)
    all_approach_metrics = {}

    # Only compute metrics for fusion model
    for approach in ["fusion"]:
        sr_dir = OUTPUT_DIRS[approach]
        per_image, avg = compute_metrics_for_approach(
            approach, sr_dir, TEST_HR_DIR, iqa, DEVICE
        )
        all_approach_metrics[approach] = (per_image, avg)

    # ==================================================================
    # STEP 6: Save metrics
    # ==================================================================
    save_all_metrics(all_approach_metrics, METRICS_DIR)

    # ==================================================================
    # STEP 7: Generate paper comparison figures
    # ==================================================================
    print("\n" + "▓" * 60)
    print("  PHASE 5: Paper Comparison Figures")
    print("▓" * 60)

    generate_paper_comparison(
        lr_dir=TEST_LR_DIR,
        hr_dir=TEST_HR_DIR,
        output_dirs=OUTPUT_DIRS,
        indices=PAPER_COMPARISON_INDICES,
        save_dir=FIGURES_DIR,
        all_approach_metrics=all_approach_metrics,
    )

    # ==================================================================
    # Final Summary
    # ==================================================================
    print("\n" + "=" * 60)
    print("✓ ALL DONE!")
    print("=" * 60)
    print(f"\n  Results:         {OUTPUT_BASE}/")
    print(f"  Metrics:         {METRICS_DIR}/")
    print(f"  Paper figures:   {FIGURES_DIR}/")
    print()
    print("  Generated files:")
    print(f"    - comparison_summary.txt (method comparison table)")
    print(f"    - all_metrics.json (full metrics data)")
    print(f"    - {{method}}_per_image.csv (per-image metrics)")
    print(f"    - comparison_full_*.png (full image comparisons)")
    print(f"    - comparison_crop_*.png (zoomed detail comparisons)")
    print(f"    - metrics_bar_chart.png (metrics visualization)")


if __name__ == "__main__":
    main()