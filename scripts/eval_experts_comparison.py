"""
Expert Models Comparison - Individual Evaluation
=================================================
Evaluates individual expert models (HAT, DAT, NAFNet) and compares them
with the fusion model to demonstrate the improvement from fusion.

This script is essential for research papers to show:
  1. Individual expert performance
  2. Simple average baseline
  3. Your fusion model improvement
  4. Ablation study results

Computes all metrics for each method:
  Full-Reference: PSNR↑, SSIM↑, LPIPS↓, DISTS↓
  No-Reference:   NIQE↓, MUSIQ↑, MANIQA↑, CLIP-IQA↑

Usage:
    # Evaluate all methods (experts + fusion)
    python scripts/eval_experts_comparison.py --checkpoint checkpoints/phase5_single_gpu/championship_sr_phase5_single_gpu/best_epoch0050_psnr30.05.pth
    
    # Evaluate on specific datasets
    python scripts/eval_experts_comparison.py --checkpoint best.pth --datasets Set5 Set14
    
    # Save SR images from all methods
    python scripts/eval_experts_comparison.py --checkpoint best.pth --save-images
    
    # Generate LaTeX comparison table
    python scripts/eval_experts_comparison.py --checkpoint best.pth --latex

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

# Dataset configurations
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


def calculate_psnr_ssim_y_channel(sr_path, hr_path, border=4):
    """Calculate PSNR and SSIM on Y channel with border cropping."""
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
    if mse == 0:
        psnr = float('inf')
    else:
        psnr = 10 * np.log10(255.0 ** 2 / mse)
    
    ssim = structural_similarity(sr_y, hr_y, data_range=255.0)
    
    return psnr, ssim


# =============================================================================
# Tiled inference for OOM handling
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


def forward_expert_safe(ensemble, expert_name, lr_tensor):
    """Run individual expert with OOM handling."""
    try:
        if expert_name == 'hat':
            return ensemble.forward_hat(lr_tensor).clamp(0, 1)
        elif expert_name == 'dat':
            return ensemble.forward_dat(lr_tensor).clamp(0, 1)
        elif expert_name == 'nafnet':
            return ensemble.forward_nafnet(lr_tensor).clamp(0, 1)
    except RuntimeError as e:
        if "out of memory" in str(e).lower():
            torch.cuda.empty_cache()
            print(f"    OOM on {expert_name}")
        return None


# =============================================================================
# Model loading
# =============================================================================
def load_models(checkpoint_path, device):
    """Load expert ensemble and fusion model."""
    print("\n" + "=" * 70)
    print("LOADING MODELS")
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
    results = ensemble.load_all_experts(checkpoint_paths=expert_paths, freeze=True)
    for name, success in results.items():
        status = "✓ loaded" if success else "✗ failed"
        print(f"  {name.upper():<10} {status}")
    
    # Build fusion model
    print("\nBuilding fusion model...")
    fusion_model = CompleteEnhancedFusionSR(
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
    
    # Load fusion checkpoint
    print(f"\nLoading fusion checkpoint: {checkpoint_path}")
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
    
    model_state = fusion_model.state_dict()
    loaded = 0
    for key in state_dict:
        if key in model_state and state_dict[key].shape == model_state[key].shape:
            model_state[key] = state_dict[key]
            loaded += 1
    fusion_model.load_state_dict(model_state, strict=False)
    print(f"  Loaded {loaded} fusion params")
    
    fusion_model.eval()
    return ensemble, fusion_model


# =============================================================================
# Initialize metrics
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
# Evaluate single method on dataset
# =============================================================================
@torch.no_grad()
def evaluate_method(method_name, method_func, lr_dir, hr_dir, device, 
                   pyiqa_metrics, save_dir=None):
    """
    Evaluate a single method (expert or fusion) on a dataset.
    
    Args:
        method_name: Name of method (e.g., 'HAT', 'Fusion')
        method_func: Function that takes lr_tensor and returns sr_tensor
        lr_dir: LR images directory
        hr_dir: HR images directory
        device: Device
        pyiqa_metrics: Dictionary of pyiqa metric functions
        save_dir: Optional directory to save SR images
        
    Returns:
        Dictionary of average metrics
    """
    img_files = sorted([f for f in os.listdir(lr_dir)
                       if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tif'))])
    
    if not img_files:
        return None
    
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
    
    # Temporary directory for SR images (needed for PSNR/SSIM)
    temp_dir = os.path.join(PROJECT_ROOT, 'temp_eval', method_name)
    os.makedirs(temp_dir, exist_ok=True)
    
    scores = {
        'psnr': [], 'ssim': [],
        'lpips': [], 'dists': [],
        'niqe': [], 'musiq': [], 'maniqa': [], 'clipiqa': []
    }
    
    for img_name in tqdm(img_files, desc=f"{method_name:<12}"):
        lr_path = os.path.join(lr_dir, img_name)
        hr_path = find_hr_path(hr_dir, img_name)
        
        if hr_path is None:
            continue
        
        try:
            lr_tensor = load_image_as_tensor(lr_path, device)
            hr_tensor = load_image_as_tensor(hr_path, device)
        except Exception:
            continue
        
        # Run method
        try:
            sr_tensor = method_func(lr_tensor)
            if sr_tensor is None:
                continue
            sr_tensor = sr_tensor.clamp(0, 1)
        except Exception as e:
            tqdm.write(f"  Error on {img_name}: {e}")
            continue
        
        # Ensure spatial dimensions match
        if sr_tensor.shape[2:] != hr_tensor.shape[2:]:
            sr_tensor = F.interpolate(
                sr_tensor, size=hr_tensor.shape[2:],
                mode='bilinear', align_corners=False
            ).clamp(0, 1)
        
        # Save SR image
        sr_save_path = os.path.join(temp_dir, img_name)
        sr_np = (sr_tensor[0].cpu().numpy().transpose(1, 2, 0) * 255).astype(np.uint8)
        cv2.imwrite(sr_save_path, sr_np[:, :, ::-1])
        
        # Copy to final output if requested
        if save_dir:
            final_path = os.path.join(save_dir, img_name)
            cv2.imwrite(final_path, sr_np[:, :, ::-1])
        
        # Calculate PSNR & SSIM (Y-channel, border=4)
        psnr, ssim = calculate_psnr_ssim_y_channel(sr_save_path, hr_path, border=4)
        scores['psnr'].append(psnr)
        scores['ssim'].append(ssim)
        
        # Compute pyiqa metrics
        for name, metric_fn in pyiqa_metrics.items():
            try:
                if name in ['niqe', 'musiq', 'maniqa', 'clipiqa']:
                    score = metric_fn(sr_tensor).item()
                else:
                    score = metric_fn(sr_tensor, hr_tensor).item()
                scores[name].append(score)
            except Exception:
                pass
        
        del sr_tensor, lr_tensor, hr_tensor
        torch.cuda.empty_cache()
    
    # Compute averages
    avg_scores = {k: np.mean(v) if v else 0.0 for k, v in scores.items()}
    return avg_scores


# =============================================================================
# Main evaluation
# =============================================================================
def main():
    parser = argparse.ArgumentParser(description='Expert Models Comparison')
    parser.add_argument('--checkpoint', type=str, required=True,
                       help='Path to fusion model checkpoint')
    parser.add_argument('--datasets', nargs='*', default=None,
                       help='Specific datasets (default: all available)')
    parser.add_argument('--save-images', action='store_true',
                       help='Save SR images from all methods')
    parser.add_argument('--output-dir', type=str, default='outputs/experts_comparison',
                       help='Output directory')
    parser.add_argument('--gpu', type=int, default=0,
                       help='GPU ID')
    parser.add_argument('--latex', action='store_true',
                       help='Generate LaTeX comparison table')
    args = parser.parse_args()
    
    device = f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu'
    print(f"Device: {device}")
    
    # Load models
    ensemble, fusion_model = load_models(args.checkpoint, device)
    
    # Initialize metrics
    pyiqa_metrics = initialize_metrics(device)
    
    # Select datasets
    if args.datasets:
        datasets = OrderedDict({k: v for k, v in BENCHMARK_DATASETS.items() if k in args.datasets})
    else:
        datasets = BENCHMARK_DATASETS
    
    # Methods to evaluate
    methods = OrderedDict({
        'Bicubic': lambda x: F.interpolate(x, scale_factor=4, mode='bicubic', align_corners=False).clamp(0, 1),
        'HAT': lambda x: forward_expert_safe(ensemble, 'hat', x),
        'DAT': lambda x: forward_expert_safe(ensemble, 'dat', x),
        'NAFNet': lambda x: forward_expert_safe(ensemble, 'nafnet', x),
        'Simple_Avg': None,  # Special handling
        'Fusion': lambda x: fusion_model(x),
    })
    
    # Results storage
    all_results = {}
    
    print("\n" + "=" * 70)
    print("EVALUATING ALL METHODS ON BENCHMARK DATASETS")
    print("=" * 70)
    
    # Evaluate each dataset
    for data_name, paths in datasets.items():
        lr_dir = os.path.join(PROJECT_ROOT, paths['lr'])
        hr_dir = os.path.join(PROJECT_ROOT, paths['hr'])
        
        if not os.path.exists(lr_dir) or not os.path.exists(hr_dir):
            print(f"\nSkipping {data_name}: directories not found")
            continue
        
        print(f"\n{'='*60}")
        print(f"Dataset: {data_name}")
        print(f"{'='*60}")
        
        dataset_results = {}
        
        # Evaluate each method
        for method_name, method_func in methods.items():
            save_dir = None
            if args.save_images:
                save_dir = os.path.join(args.output_dir, 'images', data_name, method_name)
            
            if method_name == 'Simple_Avg':
                # Special handling for simple average
                def simple_avg_func(x):
                    outputs = []
                    for expert in ['hat', 'dat', 'nafnet']:
                        out = forward_expert_safe(ensemble, expert, x)
                        if out is not None:
                            outputs.append(out)
                    if outputs:
                        return torch.stack(outputs, dim=0).mean(dim=0)
                    return F.interpolate(x, scale_factor=4, mode='bicubic', align_corners=False).clamp(0, 1)
                
                method_func = simple_avg_func
            
            results = evaluate_method(
                method_name, method_func, lr_dir, hr_dir, 
                device, pyiqa_metrics, save_dir
            )
            
            if results:
                dataset_results[method_name] = results
        
        all_results[data_name] = dataset_results
        
        # Print dataset summary
        if dataset_results:
            print(f"\n{data_name} Results:")
            print(f"{'Method':<12}  {'PSNR':<8}  {'SSIM':<8}  {'LPIPS':<8}  {'NIQE':<8}")
            print("-" * 60)
            for method, scores in dataset_results.items():
                print(f"{method:<12}  "
                      f"{scores.get('psnr', 0):<8.4f}  "
                      f"{scores.get('ssim', 0):<8.4f}  "
                      f"{scores.get('lpips', 0):<8.4f}  "
                      f"{scores.get('niqe', 0):<8.4f}")
    
    # Generate comparison tables
    if all_results:
        generate_comparison_tables(all_results, args.output_dir, args.latex)


def generate_comparison_tables(all_results, output_dir, generate_latex):
    """Generate comparison tables in CSV and optionally LaTeX format."""
    os.makedirs(output_dir, exist_ok=True)
    
    print("\n" + "=" * 100)
    print("COMPLETE COMPARISON RESULTS")
    print("=" * 100)
    
    # Get all methods and metrics
    first_dataset = list(all_results.values())[0]
    methods = list(first_dataset.keys())
    metric_names = ['psnr', 'ssim', 'lpips', 'dists', 'niqe', 'musiq', 'maniqa', 'clipiqa']
    
    # Print table for each metric
    for metric in metric_names:
        print(f"\n{metric.upper()} Comparison:")
        print(f"{'Dataset':<12}" + "".join(f"  {m:<12}" for m in methods))
        print("-" * 100)
        for data_name, dataset_results in all_results.items():
            row = f"{data_name:<12}"
            for method in methods:
                value = dataset_results.get(method, {}).get(metric, 0)
                row += f"  {value:<12.4f}"
            print(row)
    
    print("=" * 100)

    
    # Save CSV files
    # 1. Summary by method (rows=datasets, cols=methods)
    for metric in metric_names:
        csv_path = os.path.join(output_dir, f'comparison_{metric}.csv')
        with open(csv_path, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['Dataset'] + methods)
            for data_name, dataset_results in all_results.items():
                row = [data_name]
                for method in methods:
                    value = dataset_results.get(method, {}).get(metric, 0)
                    row.append(f"{value:.4f}")
                writer.writerow(row)
        print(f"\nSaved: {csv_path}")
    
    # 2. Complete results (all metrics for all methods)
    complete_csv = os.path.join(output_dir, 'complete_comparison.csv')
    with open(complete_csv, 'w', newline='') as f:
        writer = csv.writer(f)
        header = ['Dataset', 'Method'] + [m.upper() for m in metric_names]
        writer.writerow(header)
        for data_name, dataset_results in all_results.items():
            for method, scores in dataset_results.items():
                row = [data_name, method] + [f"{scores.get(m, 0):.4f}" for m in metric_names]
                writer.writerow(row)
    print(f"Saved: {complete_csv}")
    
    # 3. Generate LaTeX table
    if generate_latex:
        latex_path = os.path.join(output_dir, 'comparison_table.tex')
        with open(latex_path, 'w') as f:
            f.write("% Comparison table for all methods\n")
            f.write("\\begin{table*}[t]\n")
            f.write("\\centering\n")
            f.write("\\caption{Quantitative comparison of individual experts and fusion model.}\n")
            f.write("\\label{tab:expert_comparison}\n")
            f.write("\\resizebox{\\textwidth}{!}{%\n")
            f.write("\\begin{tabular}{l" + "c" * len(methods) + "}\n")
            f.write("\\toprule\n")
            
            # PSNR table
            f.write("\\multicolumn{" + str(len(methods) + 1) + "}{c}{\\textbf{PSNR (dB) $\\uparrow$}} \\\\\n")
            f.write("\\midrule\n")
            f.write("Dataset & " + " & ".join(methods) + " \\\\\n")
            f.write("\\midrule\n")
            for data_name, dataset_results in all_results.items():
                row = data_name + " & "
                values = [dataset_results.get(m, {}).get('psnr', 0) for m in methods]
                max_val = max(values)
                row += " & ".join([f"\\textbf{{{v:.2f}}}" if v == max_val else f"{v:.2f}" for v in values])
                row += " \\\\\n"
                f.write(row)
            
            f.write("\\midrule\n")
            f.write("\\multicolumn{" + str(len(methods) + 1) + "}{c}{\\textbf{SSIM $\\uparrow$}} \\\\\n")
            f.write("\\midrule\n")
            for data_name, dataset_results in all_results.items():
                row = data_name + " & "
                values = [dataset_results.get(m, {}).get('ssim', 0) for m in methods]
                max_val = max(values)
                row += " & ".join([f"\\textbf{{{v:.4f}}}" if v == max_val else f"{v:.4f}" for v in values])
                row += " \\\\\n"
                f.write(row)
            
            f.write("\\bottomrule\n")
            f.write("\\end{tabular}\n")
            f.write("}%\n")
            f.write("\\end{table*}\n")
        print(f"Saved: {latex_path}")


if __name__ == '__main__':
    main()
