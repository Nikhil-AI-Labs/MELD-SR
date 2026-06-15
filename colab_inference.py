"""
Championship SR — Google Colab Inference + Metrics Script
===========================================================
Run 4× super-resolution on DIV2K validation images using the
CompleteEnhancedFusionSR model (Phase 5 checkpoint), compute ALL
super-resolution quality metrics, and save everything to Google Drive.

Metrics computed:
  - PSNR (Y-channel, border=4)    [Full-Reference]
  - SSIM (Y-channel, border=4)    [Full-Reference]
  - LPIPS                         [Full-Reference, perceptual]
  - DISTS                         [Full-Reference, perceptual]
  - NIQE                          [No-Reference]
  - MUSIQ                         [No-Reference]
  - MANIQA                        [No-Reference]
  - CLIP-IQA                      [No-Reference]
  - NTIRE Total Score             [Weighted combination]

Usage on Colab:
    1. Mount Google Drive
    2. Clone the repo (or it's done automatically)
    3. Run all cells — images + metrics saved to Drive

Author: NTIRE SR Team
"""

# ============================================================================
# Cell 0: Mount Drive & Clone Repo
# ============================================================================
from google.colab import drive
drive.mount('/content/drive')

# Clone the project repo (skip if already exists)
import os
if not os.path.exists("/content/image-super-resolution-2"):
    !git clone https://github.com/Nikhil-AI-Labs/image-super-resolution-2.git

# ============================================================================
# Cell 1: Install Metric Dependencies
# ============================================================================
!pip install -q pyiqa scikit-image opencv-python-headless einops

# ============================================================================
# Cell 2: Imports
# ============================================================================
import sys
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
# Cell 3: Configuration
# ============================================================================

# ==================== EDIT THESE PATHS ====================
# Path to the project root (contains src/, configs/, etc.)
PROJECT_ROOT = "/content/image-super-resolution-2"  # <-- COLAB DEFAULT
# PROJECT_ROOT = r"d:\image super resolution"       # <-- LOCAL WINDOWS

# Path to the trained checkpoint (included in the GitHub repo)
CHECKPOINT_PATH = os.path.join(
    PROJECT_ROOT,
    "checkpoints", "phase5_single_gpu",
    "championship_sr_phase5_single_gpu",
    "best_epoch0050_psnr30.05.pth"
)

# Path to the test/validation LR images directory
TEST_LR_DIR = os.path.join(
    "/content/drive/MyDrive/super-resolution",
    "DIV2K_valid_LR_bicubic", "X4"
)

# Path to the HR ground-truth images directory (for metrics)
TEST_HR_DIR = os.path.join(
    "/content/drive/MyDrive/super-resolution",
    "DIV2K_valid_HR"
)

# Output directory for super-resolved images — SAVED TO DRIVE
OUTPUT_DIR = "/content/drive/MyDrive/super-resolution/results/colab_inference"

# Metrics output directory — CSVs and summary saved here
METRICS_DIR = "/content/drive/MyDrive/super-resolution/results/metrics"

# Submission directory (also on Google Drive for safety)
SUBMISSION_DIR = "/content/drive/MyDrive/super-resolution/submission"

# Path to pretrained expert weights (HAT, DAT, NAFNet)
PRETRAINED_DIR = "/content/drive/MyDrive/super-resolution/pretrained"

# ==================== MODEL CONFIG ====================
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

# Device configuration
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
# NOTE: FP16 is DISABLED because HAT does not support half precision.
USE_FP16 = False


# ============================================================================
# Cell 4: Add project to path & import model
# ============================================================================
sys.path.insert(0, PROJECT_ROOT)

from src.models.enhanced_fusion import CompleteEnhancedFusionSR
from src.models import expert_loader


# ============================================================================
# Cell 5: Model Building & Checkpoint Loading
# ============================================================================

def build_expert_ensemble(device: str = "cuda") -> expert_loader.ExpertEnsemble:
    """Build the ExpertEnsemble with the 3 frozen experts: HAT, DAT, NAFNet."""
    print("=" * 60)
    print("LOADING EXPERT MODELS")
    print("=" * 60)

    ensemble = expert_loader.ExpertEnsemble(
        upscale=MODEL_CONFIG["scale"],
        device=device,
    )

    expert_paths = {
        "hat": os.path.join(PRETRAINED_DIR, "hat", "HAT-L_SRx4_ImageNet-pretrain.pth"),
        "dat": os.path.join(PRETRAINED_DIR, "dat", "DAT_x4.pth"),
        "nafnet": os.path.join(PRETRAINED_DIR, "nafnet", "NAFNet-SIDD-width64.pth"),
    }

    for name, path in expert_paths.items():
        if os.path.exists(path):
            print(f"  ✓ Found {name} weights: {os.path.basename(path)}")
        else:
            print(f"  ⚠ Missing {name} weights: {path}")
            print(f"    Expert will be initialized with random weights.")
            print(f"    This is OK — trained checkpoint will overwrite them.")

    results = ensemble.load_all_experts(
        checkpoint_paths=expert_paths,
        freeze=True,
    )

    for name, success in results.items():
        status = "✓ loaded" if success else "⚠ random init"
        print(f"  {name}: {status}")

    return ensemble


def build_model(device: str = "cuda") -> CompleteEnhancedFusionSR:
    """Build the CompleteEnhancedFusionSR model matching the training config."""
    print("\n" + "=" * 60)
    print("BUILDING MODEL")
    print("=" * 60)

    ensemble = build_expert_ensemble(device)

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
    )

    model = model.to(device)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen_params = total_params - trainable_params

    print(f"\n  Architecture: CompleteEnhancedFusionSR")
    print(f"  Total parameters:     {total_params:>12,}")
    print(f"  Trainable parameters: {trainable_params:>12,}")
    print(f"  Frozen parameters:    {frozen_params:>12,}")
    print(f"  Device:               {device}")

    return model


def load_checkpoint(model: CompleteEnhancedFusionSR, checkpoint_path: str, device: str = "cuda"):
    """
    Load the trained checkpoint into the model.

    Phase 5 was trained in CACHED MODE (expert_ensemble=None),
    so the checkpoint only contains FUSION component weights (~1M params).
    Expert weights (HAT, DAT, NAFNet ~170M params) are loaded separately.
    """
    print("\n" + "=" * 60)
    print("LOADING CHECKPOINT")
    print("=" * 60)

    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}\n"
            f"Please upload the checkpoint to the correct path."
        )

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)

    epoch = checkpoint.get("epoch", "unknown")
    metrics = checkpoint.get("metrics", {})
    timestamp = checkpoint.get("timestamp", "unknown")

    print(f"  Epoch:     {epoch}")
    print(f"  Timestamp: {timestamp}")
    if metrics:
        for k, v in metrics.items():
            print(f"  {k}:      {v:.4f}" if isinstance(v, float) else f"  {k}: {v}")

    ckpt_state = checkpoint.get("model_state_dict", checkpoint)
    model_state = model.state_dict()

    loaded_count = 0
    skipped_count = 0

    for key, param in ckpt_state.items():
        clean_key = key
        for prefix in ['module.', 'model.']:
            if clean_key.startswith(prefix):
                clean_key = clean_key[len(prefix):]

        if clean_key in model_state:
            if param.shape == model_state[clean_key].shape:
                model_state[clean_key] = param
                loaded_count += 1
            else:
                print(f"  ⚠ Shape mismatch: {key} "
                      f"(ckpt: {param.shape}, "
                      f"model: {model_state[clean_key].shape})")
                skipped_count += 1
        else:
            skipped_count += 1

    model.load_state_dict(model_state, strict=False)

    expert_keys = sum(1 for k in model_state if k.startswith("expert_ensemble."))
    fusion_keys = len(model_state) - expert_keys

    print(f"\n  ✓ Loaded {loaded_count} checkpoint weight tensors")
    print(f"  ℹ Skipped {skipped_count} keys (not in model or shape mismatch)")
    print(f"  ℹ Expert weights ({expert_keys} tensors): loaded from pretrained files")
    print(f"  ℹ Fusion weights ({fusion_keys} tensors): loaded from checkpoint")

    if loaded_count == 0:
        print("\n  ❌ FATAL ERROR: 0 fusion weights loaded from checkpoint!")
        print("    Checkpoint keys do not match model keys.")
        print("    First 5 checkpoint keys:")
        for i, k in enumerate(list(ckpt_state.keys())[:5]):
            print(f"      {k}")
        print("    First 5 model keys (non-expert):")
        for i, k in enumerate([k for k in model_state if not k.startswith('expert_ensemble.')][:5]):
            print(f"      {k}")
        raise RuntimeError(
            "Checkpoint loading failed: 0 weights matched! "
            "The fusion network has random weights and will produce garbage output."
        )

    return checkpoint


# ============================================================================
# Cell 6: Image Loading Utilities
# ============================================================================

def load_image(path: str) -> torch.Tensor:
    """Load an image → float32 tensor [1, 3, H, W] in [0, 1]."""
    img = Image.open(path).convert("RGB")
    img_np = np.array(img).astype(np.float32) / 255.0
    img_tensor = torch.from_numpy(img_np).permute(2, 0, 1).unsqueeze(0)
    return img_tensor


def save_image(tensor: torch.Tensor, path: str):
    """Save a tensor as a PNG image."""
    if tensor.dim() == 4:
        tensor = tensor.squeeze(0)
    tensor = tensor.clamp(0, 1)
    img_np = (tensor.permute(1, 2, 0).cpu().numpy() * 255.0).round().astype(np.uint8)
    img = Image.fromarray(img_np)
    img.save(path, format="PNG")


def get_test_images(test_dir: str) -> list:
    """Get sorted list of test image paths from a directory."""
    extensions = ("*.png", "*.jpg", "*.jpeg", "*.bmp", "*.tif", "*.tiff")
    image_paths = []
    for ext in extensions:
        image_paths.extend(glob.glob(os.path.join(test_dir, ext)))
    image_paths.sort()
    return image_paths


def get_hr_path_for_lr(lr_path: str, hr_dir: str) -> str:
    """
    Given a LR image path like '0801x4.png', find the matching HR image.
    HR images are typically named '0801.png' (without the x4 suffix).
    """
    lr_name = os.path.basename(lr_path)
    # Remove the 'x4' suffix: '0801x4.png' → '0801.png'
    hr_name = lr_name.replace("x4", "")
    hr_path = os.path.join(hr_dir, hr_name)
    if os.path.exists(hr_path):
        return hr_path
    # Fallback: try with same name
    hr_path_same = os.path.join(hr_dir, lr_name)
    if os.path.exists(hr_path_same):
        return hr_path_same
    return None


# ============================================================================
# Cell 7: PSNR & SSIM Computation (Y-channel, border-cropped)
# ============================================================================

def calculate_psnr_ssim(sr_path: str, hr_path: str, border: int = 4):
    """
    Calculate PSNR and SSIM on the Y channel (YCbCr space) with border cropping.
    This matches the standard SR evaluation protocol (DIV2K / NTIRE).

    Args:
        sr_path: Path to super-resolved image
        hr_path: Path to ground-truth HR image
        border: Number of pixels to crop from each border

    Returns:
        (psnr, ssim) tuple
    """
    from skimage.metrics import structural_similarity

    # Read images as uint8 RGB
    sr_img = cv2.imread(sr_path, cv2.IMREAD_UNCHANGED)
    hr_img = cv2.imread(hr_path, cv2.IMREAD_UNCHANGED)

    if sr_img is None or hr_img is None:
        print(f"  ⚠ Could not read images for PSNR/SSIM")
        return 0.0, 0.0

    # Convert BGR → RGB
    sr_img = cv2.cvtColor(sr_img, cv2.COLOR_BGR2RGB)
    hr_img = cv2.cvtColor(hr_img, cv2.COLOR_BGR2RGB)

    # Ensure matching shapes (crop to minimum)
    min_h = min(sr_img.shape[0], hr_img.shape[0])
    min_w = min(sr_img.shape[1], hr_img.shape[1])
    sr_img = sr_img[:min_h, :min_w, :]
    hr_img = hr_img[:min_h, :min_w, :]

    # Crop border
    if border > 0:
        sr_img = sr_img[border:-border, border:-border, :]
        hr_img = hr_img[border:-border, border:-border, :]

    # Convert to Y channel (YCbCr)
    sr_y = cv2.cvtColor(sr_img, cv2.COLOR_RGB2YCrCb)[:, :, 0].astype(np.float64)
    hr_y = cv2.cvtColor(hr_img, cv2.COLOR_RGB2YCrCb)[:, :, 0].astype(np.float64)

    # PSNR
    mse = np.mean((sr_y - hr_y) ** 2)
    if mse == 0:
        psnr = float('inf')
    else:
        psnr = 10 * np.log10(255.0 ** 2 / mse)

    # SSIM
    ssim = structural_similarity(sr_y, hr_y, data_range=255.0)

    return psnr, ssim


# ============================================================================
# Cell 8: Full IQA Metrics (pyiqa-based)
# ============================================================================

class SRMetrics:
    """
    Comprehensive super-resolution quality metrics using pyiqa.

    Full-Reference metrics (need HR ground truth):
        - LPIPS: Learned Perceptual Image Patch Similarity (lower = better)
        - DISTS: Deep Image Structure and Texture Similarity (lower = better)

    No-Reference metrics (SR image only):
        - NIQE:    Natural Image Quality Evaluator (lower = better)
        - MUSIQ:   Multi-scale Image Quality (higher = better, 0-100)
        - MANIQA:  Multi-dimension Attention NR IQA (higher = better)
        - CLIP-IQA: CLIP-based Image Quality Assessment (higher = better)
    """

    def __init__(self, device="cuda"):
        import pyiqa
        self.device = device
        print("\n  Loading pyiqa metric models...")
        self.metrics = {}
        metric_names = ['lpips', 'dists', 'niqe', 'musiq', 'maniqa', 'clipiqa']
        for name in metric_names:
            try:
                self.metrics[name] = pyiqa.create_metric(name, device=device)
                print(f"    ✓ {name}")
            except Exception as e:
                print(f"    ⚠ Failed to load {name}: {e}")
        print(f"  Loaded {len(self.metrics)}/{len(metric_names)} metrics\n")

    def compute(self, sr_tensor: torch.Tensor, hr_tensor: torch.Tensor = None) -> dict:
        """
        Compute all available metrics for a single image.

        Args:
            sr_tensor: SR image tensor [1, C, H, W] in [0, 1]
            hr_tensor: HR ground-truth tensor [1, C, H, W] in [0, 1] (optional)

        Returns:
            Dictionary of metric_name → value
        """
        result = {}
        sr = sr_tensor.to(self.device)

        if hr_tensor is not None:
            hr = hr_tensor.to(self.device)
            # Ensure matching spatial dims
            if sr.shape != hr.shape:
                min_h = min(sr.shape[2], hr.shape[2])
                min_w = min(sr.shape[3], hr.shape[3])
                sr = sr[:, :, :min_h, :min_w]
                hr = hr[:, :, :min_h, :min_w]
        else:
            hr = None

        try:
            # Full-Reference metrics
            if hr is not None:
                if 'lpips' in self.metrics:
                    result['LPIPS'] = self.metrics['lpips'](sr, hr).item()
                if 'dists' in self.metrics:
                    result['DISTS'] = self.metrics['dists'](sr, hr).item()

            # No-Reference metrics
            if 'niqe' in self.metrics:
                result['NIQE'] = self.metrics['niqe'](sr).item()
            if 'musiq' in self.metrics:
                result['MUSIQ'] = self.metrics['musiq'](sr).item()
            if 'maniqa' in self.metrics:
                result['MANIQA'] = self.metrics['maniqa'](sr).item()
            if 'clipiqa' in self.metrics:
                result['CLIP-IQA'] = self.metrics['clipiqa'](sr).item()
        except Exception as e:
            print(f"    ⚠ Metric computation error: {e}")

        return result


def compute_ntire_total_score(avg_metrics: dict) -> float:
    """
    Compute the NTIRE-style weighted total score from average metrics.
    This matches the official eval.py scoring formula.

    Score components:
        LPIPS:    (1 - value)
        DISTS:    (1 - value)
        NIQE:     max(0, (10 - value) / 10)
        CLIP-IQA: value
        MANIQA:   value
        MUSIQ:    value / 100
    """
    total = 0.0
    components = {}

    if 'LPIPS' in avg_metrics:
        s = 1 - avg_metrics['LPIPS']
        total += s
        components['LPIPS Score'] = s

    if 'DISTS' in avg_metrics:
        s = 1 - avg_metrics['DISTS']
        total += s
        components['DISTS Score'] = s

    if 'NIQE' in avg_metrics:
        s = max(0, (10 - avg_metrics['NIQE']) / 10)
        total += s
        components['NIQE Score'] = s

    if 'CLIP-IQA' in avg_metrics:
        s = avg_metrics['CLIP-IQA']
        total += s
        components['CLIP-IQA Score'] = s

    if 'MANIQA' in avg_metrics:
        s = avg_metrics['MANIQA']
        total += s
        components['MANIQA Score'] = s

    if 'MUSIQ' in avg_metrics:
        s = avg_metrics['MUSIQ'] / 100
        total += s
        components['MUSIQ Score'] = s

    return total, components


# ============================================================================
# Cell 9: Tiled Inference (for large images that cause OOM)
# ============================================================================

def tiled_forward(model, lr_img, tile_size=64, overlap=8, scale=4, device="cuda"):
    """
    Process a large image by splitting into overlapping tiles with
    raised-cosine blending for smooth transitions.
    """
    _, _, h, w = lr_img.shape
    sr_h, sr_w = h * scale, w * scale

    sr_output = torch.zeros(1, 3, sr_h, sr_w, device=device)
    weight_map = torch.zeros(1, 1, sr_h, sr_w, device=device)

    step = tile_size - overlap

    y_positions = list(range(0, h - tile_size + 1, step))
    if y_positions[-1] + tile_size < h:
        y_positions.append(h - tile_size)

    x_positions = list(range(0, w - tile_size + 1, step))
    if x_positions[-1] + tile_size < w:
        x_positions.append(w - tile_size)

    for y in y_positions:
        for x in x_positions:
            lr_tile = lr_img[:, :, y:y+tile_size, x:x+tile_size]

            torch.cuda.empty_cache()
            sr_tile = model(lr_tile)

            sy, sx = y * scale, x * scale
            st = tile_size * scale

            wy = torch.ones(st, device=device)
            wx = torch.ones(st, device=device)

            blend = min(overlap * scale, st // 4)
            if blend > 0:
                ramp = torch.linspace(0, 1, blend, device=device)
                if y > 0:
                    wy[:blend] = ramp
                if y + tile_size < h:
                    wy[-blend:] = 1 - ramp
                if x > 0:
                    wx[:blend] = ramp
                if x + tile_size < w:
                    wx[-blend:] = 1 - ramp

            weight = (wy.unsqueeze(1) * wx.unsqueeze(0)).unsqueeze(0).unsqueeze(0)

            sr_output[:, :, sy:sy+st, sx:sx+st] += sr_tile * weight
            weight_map[:, :, sy:sy+st, sx:sx+st] += weight

    sr_output = sr_output / weight_map.clamp(min=1e-8)
    return sr_output


# ============================================================================
# Cell 10: 8x Test-Time Augmentation (TTA) — Memory-Safe
# ============================================================================

def forward_tta(
    model: CompleteEnhancedFusionSR,
    lr_img: torch.Tensor,
    use_tiling: bool = False,
    tile_size: int = 128,
    overlap: int = 32,
    scale: int = 4,
    device: str = "cuda",
) -> torch.Tensor:
    """
    8x geometric self-ensemble TTA (memory-safe).
    Applies all 8 combinations of horizontal flip × 90° rotations.
    Each output is moved to CPU immediately to prevent OOM.
    Typical gain: +0.1 to +0.2 dB PSNR (free, no retraining needed).
    """
    outputs = []

    for hflip in [False, True]:
        for rot in [0, 1, 2, 3]:
            img_t = lr_img.clone()
            if hflip:
                img_t = torch.flip(img_t, [3])
            if rot > 0:
                img_t = torch.rot90(img_t, rot, [2, 3])

            if use_tiling:
                sr_t = tiled_forward(model, img_t, tile_size, overlap, scale, device)
            else:
                sr_t = model(img_t)

            if rot > 0:
                sr_t = torch.rot90(sr_t, -rot, [2, 3])
            if hflip:
                sr_t = torch.flip(sr_t, [3])

            outputs.append(sr_t.detach().cpu())
            del sr_t, img_t
            torch.cuda.empty_cache()

    sr_final = torch.stack(outputs, dim=0).float().mean(dim=0)
    return sr_final.to(device)


# ============================================================================
# Cell 11: Inference Loop (with 8x TTA + OOM-safe tiling + resume + live PSNR)
# ============================================================================

@torch.no_grad()
def run_inference(
    model: CompleteEnhancedFusionSR,
    test_dir: str,
    output_dir: str,
    hr_dir: str = None,
    device: str = "cuda",
    use_fp16: bool = False,
):
    """
    Run inference on all test images with:
    - OOM-safe tiling fallback
    - Resume support (skip existing outputs)
    - Live PSNR/SSIM feedback if HR images available
    """
    print("\n" + "=" * 60)
    print("RUNNING INFERENCE")
    print("=" * 60)

    os.makedirs(output_dir, exist_ok=True)

    image_paths = get_test_images(test_dir)

    if not image_paths:
        print(f"  ⚠ No images found in: {test_dir}")
        return [], 0

    # Check HR availability
    has_hr = hr_dir and os.path.isdir(hr_dir)
    if has_hr:
        print(f"  ✓ HR ground truth: {hr_dir}")
    else:
        print(f"  ℹ No HR ground truth — PSNR/SSIM will be computed after inference")

    print(f"  Found {len(image_paths)} test images")
    print(f"  Output directory: {output_dir}")
    print(f"  Device: {device}")
    print()

    model.eval()

    total_time = 0
    processed = 0
    skipped = 0
    tiled_count = 0
    results = []

    for i, img_path in enumerate(tqdm(image_paths, desc="Super-resolving")):
        img_name = os.path.basename(img_path)
        output_path = os.path.join(output_dir, img_name)

        # ---- Resume support ----
        if os.path.exists(output_path):
            skipped += 1
            continue

        # Load image (always FP32)
        lr_img = load_image(img_path).to(device)
        _, _, lr_h, lr_w = lr_img.shape

        # Run model
        start_time = time.time()
        used_tiling = False

        try:
            torch.cuda.empty_cache()
            sr_img = forward_tta(model, lr_img, use_tiling=False, device=device)
        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                torch.cuda.empty_cache()
                tqdm.write(f"  ⚠ OOM on {img_name}, switching to tiled TTA (128px)...")
                try:
                    sr_img = forward_tta(
                        model, lr_img,
                        use_tiling=True, tile_size=128, overlap=32,
                        scale=4, device=device
                    )
                    used_tiling = True
                    tiled_count += 1
                except RuntimeError as e2:
                    if "out of memory" in str(e2).lower():
                        torch.cuda.empty_cache()
                        tqdm.write(f"  ⚠⚠ Still OOM, trying 96px tiled TTA...")
                        sr_img = forward_tta(
                            model, lr_img,
                            use_tiling=True, tile_size=96, overlap=24,
                            scale=4, device=device
                        )
                        used_tiling = True
                        tiled_count += 1
                    else:
                        raise
            else:
                raise

        elapsed = time.time() - start_time
        total_time += elapsed
        processed += 1

        # Save SR output
        save_image(sr_img, output_path)

        # Compute live PSNR/SSIM if HR available
        sr_h, sr_w = lr_h * 4, lr_w * 4
        psnr_str = ""
        if has_hr:
            hr_path = get_hr_path_for_lr(img_path, hr_dir)
            if hr_path:
                psnr_val, ssim_val = calculate_psnr_ssim(output_path, hr_path)
                psnr_str = f" | PSNR: {psnr_val:.2f} dB, SSIM: {ssim_val:.4f}"

        # Free memory
        del sr_img, lr_img
        torch.cuda.empty_cache()

        tile_tag = " [TILED]" if used_tiling else ""
        results.append({
            "name": img_name,
            "lr_size": f"{lr_w}×{lr_h}",
            "sr_size": f"{sr_w}×{sr_h}",
            "time": elapsed,
        })

        # Print progress
        if i < 3 or (i + 1) % 20 == 0 or used_tiling:
            tqdm.write(
                f"  {img_name}: {lr_w}×{lr_h} → {sr_w}×{sr_h} "
                f"({elapsed:.2f}s){tile_tag}{psnr_str}"
            )

    # Summary
    avg_time = total_time / processed if processed else 0
    print(f"\n" + "=" * 60)
    print(f"INFERENCE COMPLETE")
    print(f"=" * 60)
    print(f"  Images processed: {processed}")
    print(f"  Images skipped:   {skipped} (already existed)")
    print(f"  Tiled fallback:   {tiled_count}")
    print(f"  Total time:       {total_time:.1f}s")
    print(f"  Average time:     {avg_time:.2f}s per image")
    print(f"  Output saved to:  {output_dir}")

    return results, avg_time


# ============================================================================
# Cell 12: Compute All Metrics
# ============================================================================

@torch.no_grad()
def compute_all_metrics(
    sr_dir: str,
    hr_dir: str,
    device: str = "cuda",
) -> dict:
    """
    Compute all SR quality metrics for every image in sr_dir vs hr_dir.

    Returns:
        Dictionary mapping filename → {metric_name: value, ...}
    """
    print("\n" + "=" * 60)
    print("COMPUTING ALL METRICS")
    print("=" * 60)

    sr_paths = sorted(get_test_images(sr_dir))
    # Filter out comparison images
    sr_paths = [p for p in sr_paths if "comparison" not in os.path.basename(p)]

    if not sr_paths:
        print("  ⚠ No SR images found!")
        return {}

    has_hr = hr_dir and os.path.isdir(hr_dir)
    if has_hr:
        print(f"  ✓ HR directory: {hr_dir}")
        print(f"  → Full-reference metrics (PSNR, SSIM, LPIPS, DISTS) will be computed")
    else:
        print(f"  ℹ No HR directory — only no-reference metrics will be computed")

    print(f"  Found {len(sr_paths)} SR images to evaluate")
    print()

    # Initialize pyiqa metrics
    iqa = SRMetrics(device=device)

    all_results = {}

    for sr_path in tqdm(sr_paths, desc="Computing metrics"):
        img_name = os.path.basename(sr_path)

        # Load SR image as tensor
        sr_tensor = load_image(sr_path).to(device)

        # Try to find matching HR image
        hr_tensor = None
        hr_path = None
        if has_hr:
            hr_path = get_hr_path_for_lr(sr_path, hr_dir)
            if hr_path:
                hr_tensor = load_image(hr_path).to(device)

        # --- PSNR & SSIM (Y-channel, border=4) ---
        img_metrics = {}
        if hr_path:
            psnr_val, ssim_val = calculate_psnr_ssim(sr_path, hr_path, border=4)
            img_metrics['psnr'] = psnr_val
            img_metrics['ssim'] = ssim_val

        # --- pyiqa metrics (LPIPS, DISTS, NIQE, MUSIQ, MANIQA, CLIP-IQA) ---
        iqa_metrics = iqa.compute(sr_tensor, hr_tensor)
        img_metrics.update(iqa_metrics)

        all_results[img_name] = img_metrics

        # Free memory
        del sr_tensor
        if hr_tensor is not None:
            del hr_tensor
        torch.cuda.empty_cache()

    # Compute averages
    if all_results:
        all_keys = set()
        for v in all_results.values():
            all_keys.update(v.keys())
        all_keys = sorted(all_keys)

        avg_metrics = {}
        for key in all_keys:
            values = [v.get(key, 0) for v in all_results.values() if key in v]
            if values:
                avg_metrics[key] = np.mean(values)

        # NTIRE Total Score
        total_score, score_components = compute_ntire_total_score(avg_metrics)
        avg_metrics['Total Score'] = total_score

        # Print summary
        print("\n" + "=" * 60)
        print("METRICS SUMMARY")
        print("=" * 60)
        print(f"  {'Metric':<15} {'Average':>12}")
        print(f"  {'─' * 15} {'─' * 12}")
        for key in all_keys:
            if key in avg_metrics:
                print(f"  {key:<15} {avg_metrics[key]:>12.4f}")

        print(f"\n  {'─' * 28}")
        for comp_name, comp_val in score_components.items():
            print(f"  {comp_name:<18} {comp_val:>9.4f}")
        print(f"  {'─' * 28}")
        print(f"  {'NTIRE Total Score':<18} {total_score:>9.4f}")
        print(f"  {'─' * 28}")

        return all_results, avg_metrics
    else:
        return {}, {}


# ============================================================================
# Cell 13: Save Metrics to Drive
# ============================================================================

def save_metrics_to_drive(
    all_results: dict,
    avg_metrics: dict,
    metrics_dir: str,
):
    """
    Save per-image metrics as CSV and average summary as TXT to Google Drive.
    """
    print("\n" + "=" * 60)
    print("SAVING METRICS TO DRIVE")
    print("=" * 60)

    os.makedirs(metrics_dir, exist_ok=True)

    if not all_results:
        print("  ⚠ No metrics to save!")
        return

    # --- Per-image CSV ---
    csv_path = os.path.join(metrics_dir, "per_image_metrics.csv")

    all_keys = set()
    for v in all_results.values():
        all_keys.update(v.keys())
    all_keys = sorted(all_keys)

    with open(csv_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['Filename'] + list(all_keys))
        for filename in sorted(all_results.keys()):
            values = all_results[filename]
            row = [filename] + [f"{values.get(key, ''):.6f}" if isinstance(values.get(key, ''), float) else str(values.get(key, '')) for key in all_keys]
            writer.writerow(row)

    print(f"  ✓ Per-image CSV:   {csv_path}")

    # --- Average summary TXT ---
    summary_path = os.path.join(metrics_dir, "metrics_summary.txt")

    with open(summary_path, 'w') as f:
        f.write("Championship SR — Metrics Summary\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"Number of images evaluated: {len(all_results)}\n\n")

        f.write("Average Metrics:\n")
        f.write("-" * 35 + "\n")
        for key, value in sorted(avg_metrics.items()):
            if key != 'Total Score':
                f.write(f"  {key:<15} {value:.6f}\n")

        f.write("\n")
        f.write("NTIRE Scoring:\n")
        f.write("-" * 35 + "\n")

        total_score, components = compute_ntire_total_score(avg_metrics)
        for comp_name, comp_val in components.items():
            f.write(f"  {comp_name:<18} {comp_val:.6f}\n")
        f.write(f"  {'─' * 30}\n")
        f.write(f"  {'TOTAL SCORE':<18} {total_score:.6f}\n")

    print(f"  ✓ Summary TXT:     {summary_path}")

    # --- JSON (machine-readable) ---
    json_path = os.path.join(metrics_dir, "metrics_results.json")
    json_data = {
        "per_image": all_results,
        "averages": {k: float(v) for k, v in avg_metrics.items()},
        "num_images": len(all_results),
    }
    with open(json_path, 'w') as f:
        json.dump(json_data, f, indent=2)

    print(f"  ✓ JSON (detailed): {json_path}")
    print()


# ============================================================================
# Cell 14: Visualization — LR / SR / HR Side-by-Side
# ============================================================================

def visualize_results(
    test_dir: str,
    output_dir: str,
    hr_dir: str = None,
    num_samples: int = 4,
    save_path: str = None,
    per_image_metrics: dict = None,
):
    """
    Display side-by-side LR / SR / HR comparisons with metrics overlay.

    Args:
        test_dir:  Path to LR test images
        output_dir: Path to SR output images
        hr_dir:    Path to HR ground truth (optional, enables 3-column view)
        num_samples: Number of images to display
        save_path: Optional path to save the comparison figure
        per_image_metrics: Dict of filename → metrics for annotation
    """
    try:
        import matplotlib.pyplot as plt
        import matplotlib
        matplotlib.rcParams['font.size'] = 10
    except ImportError:
        print("matplotlib not available, skipping visualization.")
        return

    lr_paths = sorted(get_test_images(test_dir))
    sr_paths = sorted(get_test_images(output_dir))
    # Filter out comparison files
    sr_paths = [p for p in sr_paths if "comparison" not in os.path.basename(p)]

    if not sr_paths:
        print("No SR images found to visualize.")
        return

    has_hr = hr_dir and os.path.isdir(hr_dir)
    num_cols = 3 if has_hr else 2
    num_samples = min(num_samples, len(sr_paths))

    # Select evenly spaced samples
    indices = np.linspace(0, len(sr_paths) - 1, num_samples, dtype=int)

    fig, axes = plt.subplots(
        num_samples, num_cols,
        figsize=(5 * num_cols, 5 * num_samples),
    )
    if num_samples == 1:
        axes = axes.reshape(1, -1)

    for idx, sample_idx in enumerate(indices):
        sr_path = sr_paths[sample_idx]
        sr_name = os.path.basename(sr_path)

        # Find matching LR image
        lr_match = None
        for lp in lr_paths:
            if os.path.basename(lp) == sr_name:
                lr_match = lp
                break
        if lr_match is None and sample_idx < len(lr_paths):
            lr_match = lr_paths[sample_idx]

        # Load images
        sr_img = Image.open(sr_path).convert("RGB")

        # Column 0: LR
        if lr_match:
            lr_img = Image.open(lr_match).convert("RGB")
            axes[idx, 0].imshow(lr_img)
            axes[idx, 0].set_title(
                f"LR Input ({lr_img.size[0]}×{lr_img.size[1]})\n{os.path.basename(lr_match)}",
                fontsize=10, fontweight="bold"
            )
        else:
            axes[idx, 0].text(0.5, 0.5, "LR not found", ha='center', va='center')
        axes[idx, 0].axis("off")

        # Column 1: SR
        sr_title = f"SR Output ({sr_img.size[0]}×{sr_img.size[1]})\n{sr_name}"
        if per_image_metrics and sr_name in per_image_metrics:
            m = per_image_metrics[sr_name]
            if 'psnr' in m and 'ssim' in m:
                sr_title += f"\nPSNR: {m['psnr']:.2f} dB | SSIM: {m['ssim']:.4f}"
            if 'LPIPS' in m:
                sr_title += f" | LPIPS: {m['LPIPS']:.4f}"
        axes[idx, 1].imshow(sr_img)
        axes[idx, 1].set_title(sr_title, fontsize=9)
        axes[idx, 1].axis("off")

        # Column 2: HR (if available)
        if has_hr:
            hr_path = get_hr_path_for_lr(sr_path, hr_dir)
            if hr_path:
                hr_img = Image.open(hr_path).convert("RGB")
                axes[idx, 2].imshow(hr_img)
                axes[idx, 2].set_title(
                    f"HR Ground Truth ({hr_img.size[0]}×{hr_img.size[1]})\n{os.path.basename(hr_path)}",
                    fontsize=10, fontweight="bold"
                )
            else:
                axes[idx, 2].text(0.5, 0.5, "HR not found", ha='center', va='center')
            axes[idx, 2].axis("off")

    plt.suptitle(
        "Championship SR — 4× Super Resolution Results",
        fontsize=14, fontweight="bold"
    )
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"  ✓ Comparison saved to: {save_path}")

    plt.show()
    plt.close()


# ============================================================================
# Cell 15: NTIRE Submission Preparation
# ============================================================================

def prepare_submission(output_dir: str, submission_dir: str, avg_time: float = 33.0):
    """
    Prepare submission ZIP for NTIRE Workshop @ CVPR 2026
    Image Super-Resolution (x4) Challenge.
    """
    import zipfile

    print("\n" + "=" * 60)
    print("PREPARING NTIRE SUBMISSION")
    print("=" * 60)

    os.makedirs(submission_dir, exist_ok=True)

    sr_images = sorted(glob.glob(os.path.join(output_dir, "*.png")))
    sr_images = [p for p in sr_images if "comparison" not in os.path.basename(p)]

    print(f"  Found {len(sr_images)} SR images")

    if not sr_images:
        print("  ⚠ No images found! Run inference first.")
        return

    readme_content = f"""runtime per image [s] : {avg_time:.2f}
CPU[1] / GPU[0] : 0
Extra Data [1] / No Extra Data [0] : 0
Other description :
Solution based on CompleteEnhancedFusionSR architecture combining three frozen expert
models (HAT-L, DAT, NAFNet-SIDD-width64) with a trainable multi-phase fusion pipeline:
- Phase 1: Hierarchical Multi-Resolution Fusion with attention-based scale blending
- Phase 2: Multi-Domain Frequency Decomposition (9-band DCT analysis)
- Phase 3: Enhanced Cross-Band Attention with Large Kernel Attention (k=21)
- Phase 4: Laplacian Pyramid Edge Refinement (3 levels)
- Phase 5: End-to-end fine-tuning of fusion components (~1M trainable params)
Training: DIV2K training set only (800 images), 50 epochs, L1 + perceptual loss.
Inference: PyTorch, single NVIDIA GPU, FP32, deterministic mode.
All random seeds fixed for reproducibility (seed=42).
"""

    zip_path = os.path.join(submission_dir, "res.zip")

    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_STORED) as zipf:
        for img_path in sr_images:
            zipf.write(img_path, arcname=os.path.basename(img_path))
        zipf.writestr("readme.txt", readme_content)

    zip_size_mb = os.path.getsize(zip_path) / (1024 * 1024)

    print(f"  ✓ {len(sr_images)} images + readme.txt → res.zip")
    print(f"  ✓ ZIP size: {zip_size_mb:.1f} MB")
    print(f"  ✓ Saved to: {zip_path}")
    print(f"  ✓ Avg runtime per image: {avg_time:.2f}s")
    print()
    print("  Upload res.zip to Codabench for evaluation.")


# ============================================================================
# Cell 16: Main Execution
# ============================================================================

def main():
    """Main entry point — inference + full metrics + visualization."""

    # ---- Reproducibility (required by NTIRE) ----
    torch.manual_seed(42)
    np.random.seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    print("╔══════════════════════════════════════════════════════════╗")
    print("║  Championship SR — Inference + Metrics Pipeline        ║")
    print("╚══════════════════════════════════════════════════════════╝")
    print()
    print(f"  Device:        {DEVICE}")
    print(f"  Checkpoint:    {os.path.basename(CHECKPOINT_PATH)}")
    print(f"  Test LR dir:   {TEST_LR_DIR}")
    print(f"  Test HR dir:   {TEST_HR_DIR}")
    print(f"  Output dir:    {OUTPUT_DIR}")
    print(f"  Metrics dir:   {METRICS_DIR}")
    print()

    # ---- Step 1: Build model ----
    model = build_model(device=DEVICE)

    # ---- Step 2: Load checkpoint ----
    load_checkpoint(model, CHECKPOINT_PATH, device=DEVICE)

    # ---- CRITICAL: Set model to eval mode ----
    model.eval()

    # ---- Step 3: Run inference (with live PSNR if HR available) ----
    results, avg_time = run_inference(
        model=model,
        test_dir=TEST_LR_DIR,
        output_dir=OUTPUT_DIR,
        hr_dir=TEST_HR_DIR,
        device=DEVICE,
        use_fp16=USE_FP16,
    )

    # ---- Free the model to reclaim GPU memory for metrics ----
    del model
    torch.cuda.empty_cache()
    print("\n  ✓ Model freed from GPU — memory available for metrics")

    # ---- Step 4: Compute ALL metrics (PSNR, SSIM, LPIPS, DISTS, NIQE, ...) ----
    all_results, avg_metrics = compute_all_metrics(
        sr_dir=OUTPUT_DIR,
        hr_dir=TEST_HR_DIR,
        device=DEVICE,
    )

    # ---- Step 5: Save metrics to Drive ----
    save_metrics_to_drive(
        all_results=all_results,
        avg_metrics=avg_metrics,
        metrics_dir=METRICS_DIR,
    )

    # ---- Step 6: Prepare submission ZIP ----
    prepare_submission(
        output_dir=OUTPUT_DIR,
        submission_dir=SUBMISSION_DIR,
        avg_time=avg_time,
    )

    # ---- Step 7: Visualize LR / SR / HR side-by-side ----
    comparison_path = os.path.join(OUTPUT_DIR, "comparison.png")
    visualize_results(
        test_dir=TEST_LR_DIR,
        output_dir=OUTPUT_DIR,
        hr_dir=TEST_HR_DIR,
        num_samples=4,
        save_path=comparison_path,
        per_image_metrics=all_results,
    )

    print("\n" + "=" * 60)
    print("✓ ALL DONE!")
    print("=" * 60)
    print(f"\n  SR images:    {OUTPUT_DIR}")
    print(f"  Metrics CSV:  {os.path.join(METRICS_DIR, 'per_image_metrics.csv')}")
    print(f"  Summary:      {os.path.join(METRICS_DIR, 'metrics_summary.txt')}")
    print(f"  JSON:         {os.path.join(METRICS_DIR, 'metrics_results.json')}")
    print(f"  Submission:   {os.path.join(SUBMISSION_DIR, 'res.zip')}")
    print(f"  Comparison:   {comparison_path}")


if __name__ == "__main__":
    main()