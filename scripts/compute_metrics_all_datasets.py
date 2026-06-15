"""
Comprehensive Metrics Computation for All Benchmark Datasets
=============================================================
Computes all SR quality metrics on multiple benchmark datasets and
generates comparison tables suitable for research papers.

Metrics computed:
  - PSNR (Y-channel, border=4)
  - SSIM (Y-channel, border=4)
  - LPIPS (perceptual)
  - DISTS (perceptual)
  - NIQE (no-reference)
  - MUSIQ (no-reference)
  - MANIQA (no-reference)
  - CLIP-IQA (no-reference)
  - NTIRE Total Score

Usage:
    # Evaluate on all available datasets
    python scripts/compute_metrics_all_datasets.py --checkpoint checkpoints/phase5_single_gpu/championship_sr_phase5_single_gpu/best_epoch0050_psnr30.05.pth
    
    # Evaluate on specific datasets
    python scripts/compute_metrics_all_datasets.py --checkpoint best.pth --datasets Set5 Set14 DIV2K
    
    # With TTA
    python scripts/compute_metrics_all_datasets.py --checkpoint best.pth --tta
    
    # Save SR images
    python scripts/compute_metrics_all_datasets.py --checkpoint best.pth --save-images

Output:
    - CSV file with per-image metrics
    - Summary table with average metrics per dataset
    - LaTeX table for paper (optional)

Author: NTIRE SR Team
"""

import os
import sys
import csv
import argparse
import torch
import torch.nn.functional as F
import cv2
import numpy as np
from pathlib import Path
from tqdm import tqdm
from collections import OrderedDict
from skimage.metrics import structural_similarity

PROJECT_ROOT = str(Path(__file__).parent.parent)
sys.path.insert(0, PROJECT_ROOT)

from src.models.expert_loader import ExpertEnsemble
from src.models.enhanced_fusion import CompleteEnhancedFusionSR

# =============================================================================
# Dataset configurations
# =============================================================================
BENCHMARK_DATASETS = OrderedDict({
    'Set5':      {'lr': 'dataset/Set5/LRbicx4',     'hr': 'dataset/Set5/GTmod12'},
    'Set14':     {'lr': 'dataset/Set14/LRbicx4',    'hr': 'dataset/Set14/GTmod12'},
    'BSD100':    {'lr': 'dataset/BSD100/LRbicx4',   'hr': 'dataset/BSD100/GTmod12'},
    'Urban100':  {'lr': 'dataset/Urban100/LRbicx4', 'hr': 'dataset/Urban100/GTmod12'},
    'Manga109':  {'lr': 'dataset/Manga109/LRbicx4', 'hr': 'dataset/Manga109/GTmod12'},
    'DIV2K':     {'lr': 'dataset/DF2K/val_LR',      'hr': 'dataset/DF2K/val_HR'},
})


# =============================================================================
# Image utilities
# =============================================================================
def load_image_as_tensor(path, device='cpu'):
    """Load image to [1, 3, H, W] float tensor in [0, 1]."""
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    img_rgb = img[:, :, ::-1]
    tensor = torch.from_numpy(img_rgb.transpose(2, 0, 1).copy()).float().unsqueeze(0) / 255.0
    return tensor.to(device)


def find_hr_path(hr_dir, lr_name):
    """Find matching HR image for given LR filename."""
    hr_path = os.path.join(hr_dir, lr_name)
    if os.path.exists(hr_path):
        return hr_path
    
    for pattern in ['x4', '_x4', '_X4', 'X4']:
        hr_name = lr_name.replace(pattern, '')
        hr_path = os.path.join(hr_dir, hr_name)
        if os.path.exists(hr_path):
            return hr_path
    
    stem = Path(lr_name).stem
    for suffix in ['x4', '_x4', 'X4', '_X4']:
        if suffix in stem:
            clean_stem = stem.replace(suffix, '')
            for ext in ['.png', '.jpg', '.bmp', '.tif']:
                hr_path = os.path.join(hr_dir, clean_stem + ext)
                if os.path.exists(hr_path):
                    return hr_path
    return None


# =============================================================================
# PSNR & SSIM computation (Y-channel, border-cropped)
# =============================================================================
def calculate_psnr_ssim_y_channel(sr_path, hr_path, border=4):
    """
    Calculate PSNR and SSIM on Y channel with border cropping.
    Standard SR evaluation protocol.
    """
    sr_img = cv2.imread(sr_path, cv2.IMREAD_UNCHANGED)
    hr_img = cv2.imread(hr_path, cv2.IMREAD_UNCHANGED)
    
    if sr_img is None or hr_img is None:
        return 0.0, 0.0
    
    # Convert BGR → RGB
    sr_img = cv2.cvtColor(sr_img, cv2.COLOR_BGR2RGB)
    hr_img = cv2.cvtColor(hr_img, cv2.COLOR_BGR2RGB)
    
    # Ensure matching shapes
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


# =============================================================================
# Tiled inference
# =============================================================================
def tiled_forward(model, lr_img, tile_size=64, overlap=8, scale=4, device="cuda"):
    """Process large image by splitting into overlapping tiles."""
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
# 8x TTA
# =============================================================================
def forward_with_tta(model, lr_img, device="cuda"):
    """8x geometric self-ensemble TTA."""
    outputs = []
    for hflip in [False, True]:
        for rot in [0, 1, 2, 3]:
            img_t = lr_img.clone()
            if hflip:
                img_t = torch.flip(img_t, [3])
            if rot > 0:
                img_t = torch.rot90(img_t, rot, [2, 3])
            
            try:
                sr_t = model(img_t)
            except RuntimeError as e:
                if "out of memory" in str(e).lower():
                    torch.cuda.empty_cache()
                    sr_t = tiled_forward(model, img_t, tile_size=128, overlap=32, device=device)
                else:
                    raise
            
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
    """Load CompleteEnhancedFusionSR model."""
    print("\n" + "=" * 70)
    print("LOADING MODEL")
    print("=" * 70)
    
    pretrained_dir = os.path.join(PROJECT_ROOT, "pretrained")
    ensemble = ExpertEnsemble(upscale=4, device=device)
    
    expert_paths = {
        "hat": os.path.join(pretrained_dir, "hat", "HAT-L_SRx4_ImageNet-pretrain.pth"),
        "dat": os.path.join(pretrained_dir, "dat", "DAT_x4.pth"),
        "nafnet": os.path.join(pretrained_dir, "nafnet", "NAFNet-SIDD-width64.pth"),
    }
    
    print("\nLoading expert models...")
    ensemble.load_all_experts(checkpoint_paths=expert_paths, freeze=True)
    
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
    
    print(f"\nLoading checkpoint: {checkpoint_path}")
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    
    state_dict = None
    if 'ema_state_dict' in ckpt:
        ema_data = ckpt['ema_state_dict']
        if isinstance(ema_data, dict) and 'shadow' in ema_data:
            state_dict = ema_data['shadow']
            print("  Using EMA shadow weights")
        else:
            state_dict = ema_data
    
    if state_dict is None:
        for key in ['model_state_dict', 'params_ema', 'params', 'state_dict']:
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
    print(f"  Loaded {loaded} params")
    
    model.eval()
    return model


# =============================================================================
# Initialize metrics
# =============================================================================
def initialize_metrics(device):
    """Initialize pyiqa metrics."""
    print("\nLoading IQA metrics...")
    try:
        import pyiqa
    except ImportError:
        print("ERROR: pyiqa not installed. Run: pip install pyiqa")
        sys.exit(1)
    
    metrics = OrderedDict({
        'lpips':   pyiqa.create_metric('lpips', device=device),
        'dists':   pyiqa.create_metric('dists', device=device),
        'niqe':    pyiqa.create_metric('niqe', device=device),
        'musiq':   pyiqa.create_metric('musiq', device=device),
        'maniqa':  pyiqa.create_metric('maniqa', device=device),
        'clipiqa': pyiqa.create_metric('clipiqa', device=device),
    })
    
    print(f"  Loaded {len(metrics)} pyiqa metrics")
    return metrics


# =============================================================================
# Main evaluation
# =============================================================================
def main():
    parser = argparse.ArgumentParser(description='Compute Metrics on All Benchmark Datasets')
    parser.add_argument('--checkpoint', type=str, required=True,
                       help='Path to model checkpoint')
    parser.add_argument('--datasets', nargs='*', default=None,
                       help='Specific datasets (default: all available)')
    parser.add_argument('--save-images', action='store_true',
                       help='Save SR output images')
    parser.add_argument('--output-dir', type=str, default='outputs/metrics_all_datasets',
                       help='Output directory')
    parser.add_argument('--gpu', type=int, default=0,
                       help='GPU ID')
    parser.add_argument('--tta', action='store_true',
                       help='Use 8x TTA')
    parser.add_argument('--latex', action='store_true',
                       help='Generate LaTeX table')
    args = parser.parse_args()
    
    device = f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu'
    print(f"Device: {device}")
    
    # Load model
    model = load_model(args.checkpoint, device)
    
    # Initialize metrics
    pyiqa_metrics = initialize_metrics(device)
    
    # Select datasets
    if args.datasets:
        datasets = OrderedDict({k: v for k, v in BENCHMARK_DATASETS.items() if k in args.datasets})
    else:
        datasets = BENCHMARK_DATASETS
    
    # Results storage
    all_results = {}
    per_image_results = []
    
    # Evaluate each dataset
    for data_name, paths in datasets.items():
        lr_dir = os.path.join(PROJECT_ROOT, paths['lr'])
        hr_dir = os.path.join(PROJECT_ROOT, paths['hr'])
        
        if not os.path.exists(lr_dir) or not os.path.exists(hr_dir):
            print(f"\nSkipping {data_name}: directories not found")
            continue
        
        img_files = sorted([f for f in os.listdir(lr_dir)
                          if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tif'))])
        if not img_files:
            continue
        
        if args.save_images:
            save_dir = os.path.join(args.output_dir, 'images', data_name)
            os.makedirs(save_dir, exist_ok=True)
        
        # Temporary directory for SR images (needed for PSNR/SSIM calculation)
        temp_sr_dir = os.path.join(args.output_dir, 'temp_sr', data_name)
        os.makedirs(temp_sr_dir, exist_ok=True)
        
        dataset_scores = {
            'psnr': [], 'ssim': [],
            'lpips': [], 'dists': [],
            'niqe': [], 'musiq': [], 'maniqa': [], 'clipiqa': []
        }
        
        print(f"\n{'='*60}")
        print(f"Evaluating {data_name} ({len(img_files)} images)")
        print(f"{'='*60}")
        
        for img_name in tqdm(img_files, desc=data_name):
            lr_path = os.path.join(lr_dir, img_name)
            hr_path = find_hr_path(hr_dir, img_name)
            
            if hr_path is None:
                continue
            
            try:
                lr_tensor = load_image_as_tensor(lr_path, device)
                hr_tensor = load_image_as_tensor(hr_path, device)
            except Exception:
                continue
            
            with torch.no_grad():
                # Inference
                try:
                    if args.tta:
                        sr_tensor = forward_with_tta(model, lr_tensor, device=device)
                    else:
                        sr_tensor = model(lr_tensor)
                except RuntimeError as e:
                    if "out of memory" in str(e).lower():
                        torch.cuda.empty_cache()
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
                
                # Save SR image temporarily for PSNR/SSIM calculation
                sr_save_path = os.path.join(temp_sr_dir, img_name)
                sr_np = (sr_tensor[0].cpu().numpy().transpose(1, 2, 0) * 255).astype(np.uint8)
                cv2.imwrite(sr_save_path, sr_np[:, :, ::-1])
                
                # Calculate PSNR & SSIM (Y-channel, border=4)
                psnr, ssim = calculate_psnr_ssim_y_channel(sr_save_path, hr_path, border=4)
                dataset_scores['psnr'].append(psnr)
                dataset_scores['ssim'].append(ssim)
                
                # Compute pyiqa metrics
                for name, metric_fn in pyiqa_metrics.items():
                    try:
                        if name in ['niqe', 'musiq', 'maniqa', 'clipiqa']:
                            score = metric_fn(sr_tensor).item()
                        else:
                            score = metric_fn(sr_tensor, hr_tensor).item()
                        dataset_scores[name].append(score)
                    except Exception as e:
                        tqdm.write(f"  Warning: {name} failed: {e}")
                
                # Store per-image result
                per_image_results.append({
                    'dataset': data_name,
                    'image': img_name,
                    'psnr': psnr,
                    'ssim': ssim,
                    **{name: dataset_scores[name][-1] if dataset_scores[name] else 0 
                       for name in pyiqa_metrics.keys()}
                })
                
                # Copy to final output if requested
                if args.save_images:
                    final_path = os.path.join(save_dir, img_name)
                    cv2.imwrite(final_path, sr_np[:, :, ::-1])
                
                del sr_tensor, lr_tensor, hr_tensor
                torch.cuda.empty_cache()
        
        # Compute averages for this dataset
        if dataset_scores['psnr']:
            print(f"\n--- {data_name} Results ---")
            print(f"  PSNR:      {np.mean(dataset_scores['psnr']):.4f} dB")
            print(f"  SSIM:      {np.mean(dataset_scores['ssim']):.4f}")
            print(f"  LPIPS:     {np.mean(dataset_scores['lpips']):.4f}")
            print(f"  DISTS:     {np.mean(dataset_scores['dists']):.4f}")
            print(f"  NIQE:      {np.mean(dataset_scores['niqe']):.4f}")
            print(f"  MUSIQ:     {np.mean(dataset_scores['musiq']):.4f}")
            print(f"  MANIQA:    {np.mean(dataset_scores['maniqa']):.4f}")
            print(f"  CLIP-IQA:  {np.mean(dataset_scores['clipiqa']):.4f}")
            
            # Compute NTIRE total score
            avg_metrics = {k: np.mean(v) for k, v in dataset_scores.items() if v}
            total_score = 0.0
            total_score += (1 - avg_metrics.get('lpips', 0))
            total_score += (1 - avg_metrics.get('dists', 0))
            total_score += max(0, (10 - avg_metrics.get('niqe', 0)) / 10)
            total_score += avg_metrics.get('clipiqa', 0)
            total_score += avg_metrics.get('maniqa', 0)
            total_score += avg_metrics.get('musiq', 0) / 100
            
            print(f"  Total Score: {total_score:.4f}")
            print("-" * 50)
            
            avg_metrics['total_score'] = total_score
            all_results[data_name] = avg_metrics
    
    # ==========================================================================
    # Summary table
    # ==========================================================================
    if all_results:
        print("\n" + "=" * 100)
        print("COMPLETE RESULTS SUMMARY")
        print("=" * 100)
        
        metric_names = ['psnr', 'ssim', 'lpips', 'dists', 'niqe', 'musiq', 'maniqa', 'clipiqa', 'total_score']
        header = f"{'Dataset':<12}"
        for m in metric_names:
            header += f"  {m.upper():<10}"
        print(header)
        print("-" * 100)
        
        for data_name, scores in all_results.items():
            row = f"{data_name:<12}"
            for m in metric_names:
                row += f"  {scores.get(m, 0):<10.4f}"
            print(row)
        print("=" * 100)
        
        # Save summary CSV
        os.makedirs(args.output_dir, exist_ok=True)
        summary_csv = os.path.join(args.output_dir, 'summary_results.csv')
        with open(summary_csv, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['Dataset'] + [m.upper() for m in metric_names])
            for data_name, scores in all_results.items():
                writer.writerow([data_name] + [f"{scores.get(m, 0):.4f}" for m in metric_names])
        print(f"\nSummary saved to: {summary_csv}")
        
        # Save per-image CSV
        per_image_csv = os.path.join(args.output_dir, 'per_image_results.csv')
        if per_image_results:
            with open(per_image_csv, 'w', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=per_image_results[0].keys())
                writer.writeheader()
                writer.writerows(per_image_results)
            print(f"Per-image results saved to: {per_image_csv}")
        
        # Generate LaTeX table
        if args.latex:
            latex_path = os.path.join(args.output_dir, 'results_table.tex')
            with open(latex_path, 'w') as f:
                f.write("\\begin{table}[t]\n")
                f.write("\\centering\n")
                f.write("\\caption{Quantitative comparison on benchmark datasets.}\n")
                f.write("\\label{tab:benchmark_results}\n")
                f.write("\\begin{tabular}{l" + "c" * len(metric_names) + "}\n")
                f.write("\\toprule\n")
                f.write("Dataset & " + " & ".join([m.upper() for m in metric_names]) + " \\\\\n")
                f.write("\\midrule\n")
                for data_name, scores in all_results.items():
                    row = data_name + " & " + " & ".join([f"{scores.get(m, 0):.4f}" for m in metric_names]) + " \\\\\n"
                    f.write(row)
                f.write("\\bottomrule\n")
                f.write("\\end{tabular}\n")
                f.write("\\end{table}\n")
            print(f"LaTeX table saved to: {latex_path}")


if __name__ == '__main__':
    main()
