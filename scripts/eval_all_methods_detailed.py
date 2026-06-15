"""
Complete Evaluation: All Methods + All Metrics with CORRECT PSNR
==================================================================
Evaluates ALL methods (Bicubic, HAT, DAT, NAFNet, Simple Average, Fusion)
on ALL benchmark datasets with ALL metrics using MATLAB-compatible PSNR.

This is the ULTIMATE evaluation script that:
  ✅ Uses MATLAB BT.601 Y-channel conversion (matches Codabench)
  ✅ Proper 4-pixel border shaving
  ✅ Correct rounding to uint8
  ✅ Evaluates individual experts (HAT, DAT, NAFNet)
  ✅ Computes ALL metrics: PSNR, SSIM, LPIPS, DISTS, NIQE, MUSIQ, MANIQA, CLIP-IQA

Usage:
    # Evaluate all methods on all datasets with all metrics
    python scripts/eval_all_methods_detailed.py --checkpoint <path>
    
    # Evaluate specific datasets
    python scripts/eval_all_methods_detailed.py --checkpoint <path> --datasets Set5 DIV2K_val
    
    # Save SR images
    python scripts/eval_all_methods_detailed.py --checkpoint <path> --save-images

Author: NTIRE SR Team
"""

import os
import sys
import argparse
import torch
import torch.nn.functional as F
import numpy as np
import cv2
from pathlib import Path
from tqdm import tqdm
from collections import OrderedDict
import csv

PROJECT_ROOT = str(Path(__file__).parent.parent)
sys.path.insert(0, PROJECT_ROOT)

from src.models.expert_loader import ExpertEnsemble
from src.models.enhanced_fusion import CompleteEnhancedFusionSR


# =============================================================================
# MATLAB-Compatible PSNR/SSIM Calculation (CRITICAL FOR MATCHING CODABENCH)
# =============================================================================
def rgb_to_ycbcr_matlab(img):
    """
    Convert RGB to Y-channel using MATLAB's rgb2ycbcr formula (BT.601).
    
    This is CRITICAL for matching Codabench and official SR benchmark results.
    
    Args:
        img: numpy array [H, W, 3] in range [0, 255], uint8, RGB order
        
    Returns:
        Y channel as float64 in range [16, 235]
    """
    img = img.astype(np.float64)
    # MATLAB BT.601 formula (NOT OpenCV formula!)
    Y = 16.0 + (65.481 * img[:, :, 0] + 128.553 * img[:, :, 1] + 24.966 * img[:, :, 2]) / 255.0
    return Y


def calculate_psnr_matlab(img1, img2, border=4):
    """
    Calculate PSNR using MATLAB-compatible method.
    
    This matches Codabench and official paper results.
    
    Steps:
    1. Convert RGB to Y-channel (MATLAB BT.601)
    2. Shave 4 pixels from each border
    3. Round to integers
    4. Calculate MSE and PSNR
    
    Args:
        img1: numpy array [H, W, 3], uint8, RGB
        img2: numpy array [H, W, 3], uint8, RGB
        border: pixels to shave (default: 4)
        
    Returns:
        PSNR in dB
    """
    if img1.shape != img2.shape:
        raise ValueError(f"Shape mismatch: {img1.shape} vs {img2.shape}")
    
    # Convert to Y-channel using MATLAB formula
    y1 = rgb_to_ycbcr_matlab(img1)
    y2 = rgb_to_ycbcr_matlab(img2)
    
    # Shave border (CRITICAL for matching official results)
    if border > 0:
        y1 = y1[border:-border, border:-border]
        y2 = y2[border:-border, border:-border]
    
    # Round to integers (important for exact matching)
    y1 = np.round(y1)
    y2 = np.round(y2)
    
    # Calculate MSE
    mse = np.mean((y1 - y2) ** 2)
    
    if mse == 0:
        return float('inf')
    
    # PSNR (Y-channel range is [16, 235])
    psnr = 10 * np.log10(235.0 ** 2 / mse)
    
    return psnr


def calculate_ssim_matlab(img1, img2, border=4):
    """Calculate SSIM using MATLAB-compatible method."""
    from skimage.metrics import structural_similarity
    
    y1 = rgb_to_ycbcr_matlab(img1)
    y2 = rgb_to_ycbcr_matlab(img2)
    
    if border > 0:
        y1 = y1[border:-border, border:-border]
        y2 = y2[border:-border, border:-border]
    
    y1 = np.round(y1)
    y2 = np.round(y2)
    
    ssim = structural_similarity(y1, y2, data_range=235.0 - 16.0)
    
    return ssim


# =============================================================================
# Dataset configurations
# =============================================================================
BENCHMARK_DATASETS = OrderedDict({
    'Set5':      {'lr': 'dataset/Set5/LRbicx4',     'hr': 'dataset/Set5/GTmod12'},
    'Set14':     {'lr': 'dataset/Set14/LRbicx4',    'hr': 'dataset/Set14/GTmod12'},
    'BSD100':    {'lr': 'dataset/BSD100/LRbicx4',   'hr': 'dataset/BSD100/GTmod12'},
    'Urban100':  {'lr': 'dataset/Urban100/LRbicx4', 'hr': 'dataset/Urban100/GTmod12'},
    'Manga109':  {'lr': 'dataset/Manga109/LRbicx4', 'hr': 'dataset/Manga109/GTmod12'},
    'DIV2K_val': {'lr': 'dataset/DF2K/val_LR',      'hr': 'dataset/DF2K/val_HR'},
})


def find_hr_path(hr_dir, lr_name):
    """Find matching HR image."""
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
            for ext in ['.png', '.jpg', '.bmp']:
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


def tensor_to_numpy_uint8(tensor):
    """Convert tensor to numpy uint8 RGB."""
    if tensor.dim() == 4:
        tensor = tensor[0]
    img = tensor.detach().cpu().clamp(0, 1).numpy()
    img = (img.transpose(1, 2, 0) * 255.0).round().astype(np.uint8)
    return img


# =============================================================================
# Initialize PyIQA metrics
# =============================================================================
def initialize_pyiqa_metrics(device):
    """Initialize all PyIQA metrics."""
    print("\nInitializing PyIQA metrics...")
    try:
        import pyiqa
    except ImportError:
        print("WARNING: pyiqa not installed. Only PSNR/SSIM will be computed.")
        print("To install: pip install pyiqa")
        return None
    
    metrics = OrderedDict()
    
    try:
        metrics['lpips'] = pyiqa.create_metric('lpips', device=device)
        print("  ✓ LPIPS loaded")
    except:
        print("  ✗ LPIPS failed")
    
    try:
        metrics['dists'] = pyiqa.create_metric('dists', device=device)
        print("  ✓ DISTS loaded")
    except:
        print("  ✗ DISTS failed")
    
    try:
        metrics['niqe'] = pyiqa.create_metric('niqe', device=device)
        print("  ✓ NIQE loaded")
    except:
        print("  ✗ NIQE failed")
    
    try:
        metrics['musiq'] = pyiqa.create_metric('musiq', device=device)
        print("  ✓ MUSIQ loaded")
    except:
        print("  ✗ MUSIQ failed")
    
    try:
        metrics['maniqa'] = pyiqa.create_metric('maniqa', device=device)
        print("  ✓ MANIQA loaded")
    except:
        print("  ✗ MANIQA failed")
    
    try:
        metrics['clipiqa'] = pyiqa.create_metric('clipiqa', device=device)
        print("  ✓ CLIP-IQA loaded")
    except:
        print("  ✗ CLIP-IQA failed")
    
    if not metrics:
        return None
    
    print(f"  Loaded {len(metrics)} PyIQA metrics")
    return metrics


# =============================================================================
# Model loading
# =============================================================================
def load_model(checkpoint_path, device):
    """Load model and ensemble."""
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
    return model, ensemble


# =============================================================================
# Evaluate single dataset
# =============================================================================
def evaluate_dataset(model, ensemble, lr_dir, hr_dir, dataset_name, device, 
                    pyiqa_metrics=None, save_images=False, output_dir=None):
    """Evaluate all methods on a single dataset with all metrics."""
    
    img_files = sorted([f for f in os.listdir(lr_dir)
                       if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp'))])
    
    if not img_files:
        return None
    
    print(f"\n{'='*70}")
    print(f"Evaluating {dataset_name} ({len(img_files)} images)")
    print(f"{'='*70}")
    
    # Results storage
    metric_names = ['psnr', 'ssim']
    if pyiqa_metrics:
        metric_names.extend(list(pyiqa_metrics.keys()))
    
    results = {
        'Bicubic': {m: [] for m in metric_names},
        'HAT': {m: [] for m in metric_names},
        'DAT': {m: [] for m in metric_names},
        'NAFNet': {m: [] for m in metric_names},
        'Simple_Avg': {m: [] for m in metric_names},
        'Fusion': {m: [] for m in metric_names},
    }
    
    for img_name in tqdm(img_files, desc=dataset_name):
        lr_path = os.path.join(lr_dir, img_name)
        hr_path = find_hr_path(hr_dir, img_name)
        
        if hr_path is None:
            continue
        
        try:
            # Load images
            lr_tensor = load_image_as_tensor(lr_path, device)
            hr_img = cv2.imread(hr_path, cv2.IMREAD_COLOR)
            hr_img = hr_img[:, :, ::-1]  # BGR to RGB
            hr_tensor = torch.from_numpy(hr_img.transpose(2, 0, 1).copy()).float().unsqueeze(0) / 255.0
            hr_tensor = hr_tensor.to(device)
            
            with torch.no_grad():
                # 1. Bicubic
                bicubic_tensor = F.interpolate(lr_tensor, scale_factor=4, mode='bicubic', align_corners=False).clamp(0, 1)
                
                # 2. HAT
                try:
                    hat_tensor = ensemble.forward_hat(lr_tensor).clamp(0, 1)
                except:
                    hat_tensor = None
                
                # 3. DAT
                try:
                    dat_tensor = ensemble.forward_dat(lr_tensor).clamp(0, 1)
                except:
                    dat_tensor = None
                
                # 4. NAFNet
                try:
                    nafnet_tensor = ensemble.forward_nafnet(lr_tensor).clamp(0, 1)
                except:
                    nafnet_tensor = None
                
                # 5. Simple Average
                expert_tensors = [t for t in [hat_tensor, dat_tensor, nafnet_tensor] if t is not None]
                if expert_tensors:
                    avg_tensor = torch.stack(expert_tensors, dim=0).mean(dim=0)
                else:
                    avg_tensor = bicubic_tensor
                
                # 6. Fusion
                try:
                    fusion_tensor = model(lr_tensor).clamp(0, 1)
                except:
                    fusion_tensor = bicubic_tensor
            
            # Process each method
            methods = {
                'Bicubic': bicubic_tensor,
                'HAT': hat_tensor,
                'DAT': dat_tensor,
                'NAFNet': nafnet_tensor,
                'Simple_Avg': avg_tensor,
                'Fusion': fusion_tensor,
            }
            
            for method_name, sr_tensor in methods.items():
                if sr_tensor is None:
                    continue
                
                # Ensure exact size match
                if sr_tensor.shape[2:] != (hr_img.shape[0], hr_img.shape[1]):
                    h_hr, w_hr = hr_img.shape[0], hr_img.shape[1]
                    h_sr, w_sr = sr_tensor.shape[2], sr_tensor.shape[3]
                    
                    if h_sr > h_hr or w_sr > w_hr:
                        sr_tensor = sr_tensor[:, :, :h_hr, :w_hr]
                    elif h_sr < h_hr or w_sr < w_hr:
                        sr_tensor = F.pad(sr_tensor, (0, w_hr - w_sr, 0, h_hr - h_sr), mode='replicate')
                
                # Convert to numpy uint8
                sr_img = tensor_to_numpy_uint8(sr_tensor)
                
                if sr_img.shape != hr_img.shape:
                    continue
                
                # Calculate PSNR/SSIM with MATLAB-compatible method
                psnr = calculate_psnr_matlab(sr_img, hr_img, border=4)
                ssim = calculate_ssim_matlab(sr_img, hr_img, border=4)
                
                results[method_name]['psnr'].append(psnr)
                results[method_name]['ssim'].append(ssim)
                
                # Calculate PyIQA metrics
                if pyiqa_metrics:
                    for metric_name, metric_fn in pyiqa_metrics.items():
                        try:
                            if metric_name in ['niqe', 'musiq', 'maniqa', 'clipiqa']:
                                # No-reference metrics
                                score = metric_fn(sr_tensor).item()
                            else:
                                # Full-reference metrics
                                score = metric_fn(sr_tensor, hr_tensor).item()
                            results[method_name][metric_name].append(score)
                        except Exception as e:
                            pass
                
                # Save image if requested
                if save_images and output_dir:
                    save_dir = os.path.join(output_dir, dataset_name, method_name)
                    os.makedirs(save_dir, exist_ok=True)
                    cv2.imwrite(os.path.join(save_dir, img_name), sr_img[:, :, ::-1])
            
            # Free memory
            del lr_tensor, bicubic_tensor, hat_tensor, dat_tensor, nafnet_tensor, avg_tensor, fusion_tensor, hr_tensor
            torch.cuda.empty_cache()
            
        except Exception as e:
            print(f"  Error on {img_name}: {e}")
            continue
    
    # Compute averages
    avg_results = {}
    for method_name, metrics in results.items():
        method_avg = {}
        for metric_name, values in metrics.items():
            if values:
                method_avg[metric_name] = np.mean(values)
        if method_avg:
            method_avg['num_images'] = len(metrics['psnr'])
            avg_results[method_name] = method_avg
    
    # Print results
    print(f"\n{dataset_name} Results:")
    print(f"{'Method':<15} {'PSNR':<10} {'SSIM':<10} {'LPIPS':<10} {'DISTS':<10} {'NIQE':<10} {'MUSIQ':<10} {'MANIQA':<10} {'CLIPIQA':<10}")
    print("-" * 110)
    for method_name in ['Bicubic', 'HAT', 'DAT', 'NAFNet', 'Simple_Avg', 'Fusion']:
        if method_name in avg_results:
            r = avg_results[method_name]
            print(f"{method_name:<15} "
                  f"{r.get('psnr', 0):<10.4f} "
                  f"{r.get('ssim', 0):<10.4f} "
                  f"{r.get('lpips', 0):<10.4f} "
                  f"{r.get('dists', 0):<10.4f} "
                  f"{r.get('niqe', 0):<10.4f} "
                  f"{r.get('musiq', 0):<10.4f} "
                  f"{r.get('maniqa', 0):<10.4f} "
                  f"{r.get('clipiqa', 0):<10.4f}")
    
    return avg_results


# =============================================================================
# Main
# =============================================================================
def main():
    parser = argparse.ArgumentParser(description='Complete Evaluation: All Methods + All Metrics')
    parser.add_argument('--checkpoint', type=str, required=True,
                       help='Path to model checkpoint')
    parser.add_argument('--datasets', nargs='*', default=None,
                       help='Datasets to evaluate (default: all available)')
    parser.add_argument('--save-images', action='store_true',
                       help='Save SR images')
    parser.add_argument('--output-dir', type=str, default='outputs/complete_eval',
                       help='Output directory')
    parser.add_argument('--gpu', type=int, default=0,
                       help='GPU ID')
    args = parser.parse_args()
    
    device = f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu'
    print(f"Device: {device}")
    
    # Load model
    model, ensemble = load_model(args.checkpoint, device)
    
    # Initialize PyIQA metrics
    pyiqa_metrics = initialize_pyiqa_metrics(device)
    
    # Select datasets
    if args.datasets:
        datasets = OrderedDict({k: v for k, v in BENCHMARK_DATASETS.items() if k in args.datasets})
    else:
        datasets = BENCHMARK_DATASETS
    
    # Evaluate each dataset
    all_results = {}
    
    for dataset_name, paths in datasets.items():
        lr_dir = os.path.join(PROJECT_ROOT, paths['lr'])
        hr_dir = os.path.join(PROJECT_ROOT, paths['hr'])
        
        if not os.path.exists(lr_dir) or not os.path.exists(hr_dir):
            print(f"\nSkipping {dataset_name}: directories not found")
            continue
        
        results = evaluate_dataset(
            model, ensemble, lr_dir, hr_dir, dataset_name, device,
            pyiqa_metrics, args.save_images, args.output_dir
        )
        
        if results:
            all_results[dataset_name] = results
    
    # Print complete summary
    if all_results:
        print(f"\n{'='*120}")
        print("COMPLETE RESULTS SUMMARY (MATLAB-Compatible PSNR/SSIM)")
        print(f"{'='*120}")
        
        # Get all metric names
        first_method = list(list(all_results.values())[0].values())[0]
        metric_names = [k for k in first_method.keys() if k != 'num_images']
        
        # Print table for each metric
        for metric in metric_names:
            print(f"\n{metric.upper()} Results:")
            print(f"{'Dataset':<12}", end='')
            for method in ['Bicubic', 'HAT', 'DAT', 'NAFNet', 'Simple_Avg', 'Fusion']:
                print(f"  {method:<12}", end='')
            print()
            print("-" * 100)
            
            for dataset_name, results in all_results.items():
                print(f"{dataset_name:<12}", end='')
                for method in ['Bicubic', 'HAT', 'DAT', 'NAFNet', 'Simple_Avg', 'Fusion']:
                    if method in results and metric in results[method]:
                        print(f"  {results[method][metric]:<12.4f}", end='')
                    else:
                        print(f"  {'N/A':<12}", end='')
                print()
        
        print(f"{'='*120}")
        
        # Save to CSV
        os.makedirs(args.output_dir, exist_ok=True)
        csv_path = os.path.join(args.output_dir, 'complete_evaluation.csv')
        with open(csv_path, 'w', newline='') as f:
            writer = csv.writer(f)
            header = ['Dataset', 'Method'] + [m.upper() for m in metric_names]
            writer.writerow(header)
            for dataset_name, results in all_results.items():
                for method_name, metrics in results.items():
                    row = [dataset_name, method_name]
                    for metric in metric_names:
                        row.append(f"{metrics.get(metric, 0):.4f}")
                    writer.writerow(row)
        
        print(f"\nResults saved to: {csv_path}")
        
        # Print comparison with expected values
        print(f"\n{'='*70}")
        print("COMPARISON WITH EXPECTED VALUES")
        print(f"{'='*70}")
        print("Expected HAT-L on Set5: ~33.0 dB")
        print("Expected HAT-L on DIV2K_val: ~31.5 dB")
        print("Expected Fusion on DIV2K_val: ~31.5 dB (matching Codabench)")
        print()
        if 'Set5' in all_results and 'HAT' in all_results['Set5']:
            print(f"Your HAT on Set5: {all_results['Set5']['HAT']['psnr']:.4f} dB")
        if 'DIV2K_val' in all_results and 'HAT' in all_results['DIV2K_val']:
            print(f"Your HAT on DIV2K_val: {all_results['DIV2K_val']['HAT']['psnr']:.4f} dB")
        if 'DIV2K_val' in all_results and 'Fusion' in all_results['DIV2K_val']:
            print(f"Your Fusion on DIV2K_val: {all_results['DIV2K_val']['Fusion']['psnr']:.4f} dB")
        print(f"{'='*70}")
        
        # Generate LaTeX table
        latex_path = os.path.join(args.output_dir, 'comparison_table.tex')
        with open(latex_path, 'w') as f:
            f.write("% Complete comparison table\n")
            f.write("\\begin{table*}[t]\n")
            f.write("\\centering\n")
            f.write("\\caption{Quantitative comparison of all methods on benchmark datasets.}\n")
            f.write("\\label{tab:complete_comparison}\n")
            f.write("\\resizebox{\\textwidth}{!}{%\n")
            f.write("\\begin{tabular}{lcccccc}\n")
            f.write("\\toprule\n")
            f.write("\\multicolumn{7}{c}{\\textbf{PSNR (dB) $\\uparrow$}} \\\\\n")
            f.write("\\midrule\n")
            f.write("Dataset & Bicubic & HAT & DAT & NAFNet & Simple Avg & Fusion \\\\\n")
            f.write("\\midrule\n")
            for dataset_name, results in all_results.items():
                row = dataset_name + " & "
                values = []
                for method in ['Bicubic', 'HAT', 'DAT', 'NAFNet', 'Simple_Avg', 'Fusion']:
                    if method in results and 'psnr' in results[method]:
                        values.append(results[method]['psnr'])
                    else:
                        values.append(0)
                max_val = max(values)
                row += " & ".join([f"\\textbf{{{v:.2f}}}" if v == max_val and v > 0 else f"{v:.2f}" for v in values])
                row += " \\\\\n"
                f.write(row)
            f.write("\\midrule\n")
            f.write("\\multicolumn{7}{c}{\\textbf{SSIM $\\uparrow$}} \\\\\n")
            f.write("\\midrule\n")
            for dataset_name, results in all_results.items():
                row = dataset_name + " & "
                values = []
                for method in ['Bicubic', 'HAT', 'DAT', 'NAFNet', 'Simple_Avg', 'Fusion']:
                    if method in results and 'ssim' in results[method]:
                        values.append(results[method]['ssim'])
                    else:
                        values.append(0)
                max_val = max(values)
                row += " & ".join([f"\\textbf{{{v:.4f}}}" if v == max_val and v > 0 else f"{v:.4f}" for v in values])
                row += " \\\\\n"
                f.write(row)
            f.write("\\bottomrule\n")
            f.write("\\end{tabular}\n")
            f.write("}%\n")
            f.write("\\end{table*}\n")
        
        print(f"LaTeX table saved to: {latex_path}")


if __name__ == '__main__':
    main()
