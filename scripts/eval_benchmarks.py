"""
Benchmark Evaluation Script for CompleteEnhancedFusionSR
=========================================================
Evaluates the trained model on standard SR benchmark datasets:
  - Set5, Set14, BSD100, Urban100, Manga109

Computes comprehensive metrics:
  Full-Reference: PSNR↑, SSIM↑ (Y-channel), LPIPS↓, DISTS↓
  No-Reference:   NIQE↓, MUSIQ↑, MANIQA↑, CLIP-IQA↑
  Total Score:    NTIRE-style weighted combination

Usage:
    # Evaluate on all benchmarks
    python scripts/eval_benchmarks.py --checkpoint checkpoints/phase5_single_gpu/championship_sr_phase5_single_gpu/best_epoch0050_psnr30.05.pth
    
    # Evaluate on specific datasets
    python scripts/eval_benchmarks.py --checkpoint best.pth --datasets Set5 Set14
    
    # With TTA for +0.1-0.2 dB gain
    python scripts/eval_benchmarks.py --checkpoint best.pth --tta
    
    # Save SR images
    python scripts/eval_benchmarks.py --checkpoint best.pth --save-images

Author: NTIRE SR Team
"""

import os
import sys
import csv
import argparse
import yaml
import torch
import torch.nn.functional as F
import cv2
import numpy as np
import time
from pathlib import Path
from tqdm import tqdm
from collections import OrderedDict

# Add project root to path
PROJECT_ROOT = str(Path(__file__).parent.parent)
sys.path.insert(0, PROJECT_ROOT)

from src.models.expert_loader import ExpertEnsemble
from src.models.enhanced_fusion import CompleteEnhancedFusionSR

# =============================================================================
# Dataset paths — RELATIVE to project root
# =============================================================================
BENCHMARK_DATASETS = OrderedDict({
    'Set5':      {'lr': 'dataset/Set5/LRbicx4',     'hr': 'dataset/Set5/GTmod12'},
    'Set14':     {'lr': 'dataset/Set14/LRbicx4',    'hr': 'dataset/Set14/GTmod12'},
    'BSD100':    {'lr': 'dataset/BSD100/LRbicx4',   'hr': 'dataset/BSD100/GTmod12'},
    'Urban100':  {'lr': 'dataset/Urban100/LRbicx4', 'hr': 'dataset/Urban100/GTmod12'},
    'Manga109':  {'lr': 'dataset/Manga109/LRbicx4', 'hr': 'dataset/Manga109/GTmod12'},
})


def find_hr_path(hr_dir, lr_name):
    """Find matching HR image for given LR filename."""
    # Direct match
    hr_path = os.path.join(hr_dir, lr_name)
    if os.path.exists(hr_path):
        return hr_path
    
    # Remove x4 suffix
    for pattern in ['x4', '_x4', '_X4', 'X4']:
        hr_name = lr_name.replace(pattern, '')
        hr_path = os.path.join(hr_dir, hr_name)
        if os.path.exists(hr_path):
            return hr_path
    
    # Try stem matching
    stem = Path(lr_name).stem
    for suffix in ['x4', '_x4', 'X4', '_X4']:
        if suffix in stem:
            clean_stem = stem.replace(suffix, '')
            for ext in ['.png', '.jpg', '.bmp', '.tif']:
                hr_path = os.path.join(hr_dir, clean_stem + ext)
                if os.path.exists(hr_path):
                    return hr_path
    
    return None


def load_image_as_tensor(path, device='cpu'):
    """Load image to [1, 3, H, W] float tensor in [0, 1]."""
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    img_rgb = img[:, :, ::-1]
    tensor = torch.from_numpy(img_rgb.transpose(2, 0, 1).copy()).float().unsqueeze(0) / 255.0
    return tensor.to(device)


# =============================================================================
# Tiled inference for OOM fallback
# =============================================================================
def tiled_forward(model, lr_img, tile_size=64, overlap=8, scale=4, device="cuda"):
    """Process large image by splitting into overlapping tiles with blending."""
    _, _, h, w = lr_img.shape
    sr_h, sr_w = h * scale, w * scale
    
    sr_output = torch.zeros(1, 3, sr_h, sr_w, device=device)
    weight_map = torch.zeros(1, 1, sr_h, sr_w, device=device)
    
    step = tile_size - overlap
    y_positions = list(range(0, max(1, h - tile_size + 1), step))
    if y_positions[-1] + tile_size < h:
        y_positions.append(h - tile_size)
    x_positions = list(range(0, max(1, w - tile_size + 1), step))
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
                if y > 0: wy[:blend] = ramp
                if y + tile_size < h: wy[-blend:] = 1 - ramp
                if x > 0: wx[:blend] = ramp
                if x + tile_size < w: wx[-blend:] = 1 - ramp
            
            weight = (wy.unsqueeze(1) * wx.unsqueeze(0)).unsqueeze(0).unsqueeze(0)
            sr_output[:, :, sy:sy+st, sx:sx+st] += sr_tile * weight
            weight_map[:, :, sy:sy+st, sx:sx+st] += weight
    
    return sr_output / weight_map.clamp(min=1e-8)


# =============================================================================
# 8x TTA (geometric self-ensemble)
# =============================================================================
def forward_with_tta(model, lr_img, device="cuda", use_tiling=False):
    """8x geometric self-ensemble TTA — +0.1 to +0.2 dB gain."""
    outputs = []
    for hflip in [False, True]:
        for rot in [0, 1, 2, 3]:
            img_t = lr_img.clone()
            if hflip:
                img_t = torch.flip(img_t, [3])
            if rot > 0:
                img_t = torch.rot90(img_t, rot, [2, 3])
            
            if use_tiling:
                sr_t = tiled_forward(model, img_t, tile_size=128, overlap=32, device=device)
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


# =============================================================================
# Model loading
# =============================================================================
def load_model(checkpoint_path, device):
    """Load the CompleteEnhancedFusionSR model from checkpoint."""
    print("\n" + "=" * 70)
    print("LOADING MODEL")
    print("=" * 70)
    
    # Load expert ensemble
    pretrained_dir = os.path.join(PROJECT_ROOT, "pretrained")
    ensemble = ExpertEnsemble(upscale=4, device=device)
    
    expert_paths = {
        "hat": os.path.join(pretrained_dir, "hat", "HAT-L_SRx4_ImageNet-pretrain.pth"),
        "dat": os.path.join(pretrained_dir, "dat", "DAT_x4.pth"),
        "nafnet": os.path.join(pretrained_dir, "nafnet", "NAFNet-SIDD-width64.pth"),
    }
    
    print("\nLoading expert models...")
    ensemble.load_all_experts(checkpoint_paths=expert_paths, freeze=True)
    
    # Build fusion model
    model = CompleteEnhancedFusionSR(
        expert_ensemble=ensemble,
        num_experts=3,
        num_bands=3,
        block_size=8,
        upscale=4,
        fusion_dim=64,
        num_heads=4,
        refine_depth=4,
        refine_channels=64,
        enable_hierarchical=True,
        enable_multi_domain_freq=True,
        enable_lka=True,
        enable_edge_enhance=True,
        enable_dynamic_selection=True,
        enable_cross_band_attn=True,
        enable_adaptive_bands=True,
        enable_multi_resolution=True,
        enable_collaborative=True,
    ).to(device)
    
    # Load checkpoint
    print(f"\nLoading checkpoint: {checkpoint_path}")
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    
    # Extract model weights (EMA shadow preferred)
    state_dict = None
    if 'ema_state_dict' in ckpt:
        ema_data = ckpt['ema_state_dict']
        if isinstance(ema_data, dict) and 'shadow' in ema_data:
            state_dict = ema_data['shadow']
            print("  Using EMA shadow weights (best quality)")
        else:
            state_dict = ema_data
            print("  Using EMA weights")
    
    if state_dict is None:
        for key in ['model_state_dict', 'params_ema', 'params', 'state_dict', 'model']:
            if key in ckpt:
                state_dict = ckpt[key]
                print(f"  Using {key}")
                break
        if state_dict is None:
            state_dict = ckpt
    
    state_dict = OrderedDict(
        (k.replace('module.', ''), v) for k, v in state_dict.items()
    )
    
    model_state = model.state_dict()
    loaded = 0
    for key in state_dict:
        if key in model_state and state_dict[key].shape == model_state[key].shape:
            model_state[key] = state_dict[key]
            loaded += 1
    model.load_state_dict(model_state, strict=False)
    print(f"  Loaded {loaded} fusion params")
    
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Trainable params: {trainable:,}")
    
    model.eval()
    return model


# =============================================================================
# Metrics initialization
# =============================================================================
def initialize_metrics(device):
    """Initialize all IQA metrics."""
    print("\nLoading IQA metrics...")
    try:
        import pyiqa
    except ImportError:
        print("ERROR: pyiqa not installed. Run: pip install pyiqa")
        sys.exit(1)
    
    metrics = OrderedDict({
        'psnr':    pyiqa.create_metric('psnr', test_y_channel=True, color_space='rgb', device=device),
        'ssim':    pyiqa.create_metric('ssim', test_y_channel=True, color_space='rgb', device=device),
        'lpips':   pyiqa.create_metric('lpips', device=device),
        'dists':   pyiqa.create_metric('dists', device=device),
        'niqe':    pyiqa.create_metric('niqe', device=device),
        'musiq':   pyiqa.create_metric('musiq', device=device),
        'maniqa':  pyiqa.create_metric('maniqa', device=device),
        'clipiqa': pyiqa.create_metric('clipiqa', device=device),
    })
    
    print(f"  Loaded {len(metrics)} metrics")
    return metrics


# =============================================================================
# Main evaluation
# =============================================================================
def main():
    parser = argparse.ArgumentParser(description='Benchmark Evaluation for CompleteEnhancedFusionSR')
    parser.add_argument('--checkpoint', type=str, required=True,
                       help='Path to model checkpoint')
    parser.add_argument('--datasets', nargs='*', default=None,
                       help='Specific datasets to evaluate (default: all)')
    parser.add_argument('--save-images', action='store_true',
                       help='Save SR output images')
    parser.add_argument('--output-dir', type=str, default='outputs/benchmark_eval',
                       help='Output directory')
    parser.add_argument('--gpu', type=int, default=0,
                       help='GPU ID')
    parser.add_argument('--tta', action='store_true',
                       help='Use 8x TTA (geometric self-ensemble)')
    args = parser.parse_args()
    
    device = f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu'
    print(f"Device: {device}")
    
    # Load model
    model = load_model(args.checkpoint, device)
    
    # Initialize metrics
    metrics = initialize_metrics(device)
    
    # Select datasets
    if args.datasets:
        datasets = OrderedDict({k: v for k, v in BENCHMARK_DATASETS.items() if k in args.datasets})
    else:
        datasets = BENCHMARK_DATASETS
    
    # Evaluate each dataset
    all_results = {}
    
    for data_name, paths in datasets.items():
        lr_dir = os.path.join(PROJECT_ROOT, paths['lr'])
        hr_dir = os.path.join(PROJECT_ROOT, paths['hr'])
        
        if not os.path.exists(lr_dir) or not os.path.exists(hr_dir):
            print(f"\nSkipping {data_name}: directories not found")
            print(f"  LR: {lr_dir}")
            print(f"  HR: {hr_dir}")
            continue
        
        img_files = sorted([f for f in os.listdir(lr_dir)
                          if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tif'))])
        if not img_files:
            continue
        
        if args.save_images:
            save_dir = os.path.join(args.output_dir, data_name)
            os.makedirs(save_dir, exist_ok=True)
        
        dataset_scores = {k: [] for k in metrics.keys()}
        
        print(f"\n{'='*60}")
        print(f"Evaluating {data_name} ({len(img_files)} images)")
        print(f"{'='*60}")
        
        for img_name in tqdm(img_files, desc=data_name):
            lr_path = os.path.join(lr_dir, img_name)
            hr_path = find_hr_path(hr_dir, img_name)
            
            if hr_path is None:
                print(f"  Warning: No HR match for {img_name}")
                continue
            
            try:
                lr_tensor = load_image_as_tensor(lr_path, device)
                hr_tensor = load_image_as_tensor(hr_path, device)
            except Exception as e:
                print(f"  Error loading {img_name}: {e}")
                continue
            
            with torch.no_grad():
                # Full image inference
                try:
                    if args.tta:
                        sr_tensor = forward_with_tta(model, lr_tensor, device=device)
                    else:
                        sr_tensor = model(lr_tensor)
                except RuntimeError as e:
                    if "out of memory" in str(e).lower():
                        torch.cuda.empty_cache()
                        tqdm.write(f"  OOM on {img_name}, using tiled inference...")
                        sr_tensor = tiled_forward(model, lr_tensor, tile_size=128, overlap=32, device=device)
                    else:
                        raise
                
                sr_tensor = sr_tensor.clamp(0, 1)
                
                # Ensure spatial dimensions match
                if sr_tensor.shape[2:] != hr_tensor.shape[2:]:
                    sr_tensor = F.interpolate(
                        sr_tensor, size=hr_tensor.shape[2:],
                        mode='bilinear', align_corners=False
                    ).clamp(0, 1)
                
                if args.save_images:
                    sr_np = (sr_tensor[0].cpu().numpy().transpose(1, 2, 0) * 255).astype(np.uint8)
                    cv2.imwrite(os.path.join(save_dir, img_name), sr_np[:, :, ::-1])
                
                # Compute all metrics
                for name, metric_fn in metrics.items():
                    try:
                        if name in ['niqe', 'musiq', 'maniqa', 'clipiqa']:
                            score = metric_fn(sr_tensor).item()
                        else:
                            score = metric_fn(sr_tensor, hr_tensor).item()
                        dataset_scores[name].append(score)
                    except Exception as e:
                        tqdm.write(f"  Warning: {name} failed for {img_name}: {e}")
                
                # Free memory
                del sr_tensor, lr_tensor, hr_tensor
                torch.cuda.empty_cache()
        
        if dataset_scores['psnr']:
            print(f"\n--- {data_name} Results ---")
            for name in metrics.keys():
                if dataset_scores[name]:
                    arrow = '↑' if name in ['psnr', 'ssim', 'musiq', 'maniqa', 'clipiqa'] else '↓'
                    print(f"  {name.upper():<10} ({arrow}): {np.mean(dataset_scores[name]):.4f}")
            print("-" * 50)
            all_results[data_name] = {k: np.mean(v) for k, v in dataset_scores.items() if v}
    
    # Summary table & CSV
    if all_results:
        print("\n" + "=" * 90)
        print("COMPLETE RESULTS")
        print("=" * 90)
        
        metric_names = list(metrics.keys())
        header = f"{'Dataset':<12}" + "".join(f"  {m.upper():<10}" for m in metric_names)
        print(header)
        print("-" * 90)
        for data_name, scores in all_results.items():
            row = f"{data_name:<12}"
            for m in metric_names:
                row += f"  {scores.get(m, 0):<10.4f}"
            print(row)
        print("=" * 90)
        
        # Save CSV
        os.makedirs(args.output_dir, exist_ok=True)
        csv_path = os.path.join(args.output_dir, 'benchmark_results.csv')
        with open(csv_path, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['Dataset'] + [m.upper() for m in metric_names])
            for data_name, scores in all_results.items():
                writer.writerow([data_name] + [f"{scores.get(m, 0):.4f}" for m in metric_names])
        print(f"\nResults saved to: {csv_path}")


if __name__ == '__main__':
    main()
