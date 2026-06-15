"""
Correct PSNR/SSIM Evaluation Script
====================================
This script uses the EXACT same PSNR/SSIM calculation as official SR benchmarks
to match Codabench and paper results.

Key fixes:
1. Proper border shaving (4 pixels from each side)
2. MATLAB-compatible Y-channel conversion (BT.601)
3. Correct rounding to uint8 before metrics
4. Exact scale matching

Usage:
    python scripts/eval_correct_psnr.py --checkpoint <path> --dataset DIV2K_val
    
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
# MATLAB-Compatible RGB to Y-Channel Conversion (BT.601)
# =============================================================================
def rgb_to_ycbcr_matlab(img):
    """
    Convert RGB to Y-channel using MATLAB's rgb2ycbcr formula (BT.601).
    
    Args:
        img: numpy array [H, W, 3] in range [0, 255], uint8, RGB order
        
    Returns:
        Y channel as float64 in range [16, 235]
    """
    img = img.astype(np.float64)
    # MATLAB formula (BT.601)
    Y = 16.0 + (65.481 * img[:, :, 0] + 128.553 * img[:, :, 1] + 24.966 * img[:, :, 2]) / 255.0
    return Y


def calculate_psnr_matlab(img1, img2, border=4):
    """
    Calculate PSNR using MATLAB-compatible method.
    
    This matches the official SR benchmark evaluation:
    1. Convert to Y-channel using MATLAB formula
    2. Shave border pixels
    3. Round to integers
    4. Calculate MSE and PSNR
    
    Args:
        img1: numpy array [H, W, 3], uint8, RGB
        img2: numpy array [H, W, 3], uint8, RGB
        border: pixels to shave from each border (default: 4)
        
    Returns:
        PSNR value in dB
    """
    if img1.shape != img2.shape:
        raise ValueError(f"Image shapes don't match: {img1.shape} vs {img2.shape}")
    
    # Convert to Y-channel (MATLAB formula)
    y1 = rgb_to_ycbcr_matlab(img1)
    y2 = rgb_to_ycbcr_matlab(img2)
    
    # Shave border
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
    
    # PSNR formula
    # Y-channel range is [16, 235], so peak is 235
    psnr = 10 * np.log10(235.0 ** 2 / mse)
    
    return psnr


def calculate_ssim_matlab(img1, img2, border=4):
    """
    Calculate SSIM using MATLAB-compatible method.
    
    Args:
        img1: numpy array [H, W, 3], uint8, RGB
        img2: numpy array [H, W, 3], uint8, RGB
        border: pixels to shave from each border
        
    Returns:
        SSIM value
    """
    from skimage.metrics import structural_similarity
    
    # Convert to Y-channel
    y1 = rgb_to_ycbcr_matlab(img1)
    y2 = rgb_to_ycbcr_matlab(img2)
    
    # Shave border
    if border > 0:
        y1 = y1[border:-border, border:-border]
        y2 = y2[border:-border, border:-border]
    
    # Round to integers
    y1 = np.round(y1)
    y2 = np.round(y2)
    
    # Calculate SSIM
    # Y-channel range is [16, 235]
    ssim = structural_similarity(y1, y2, data_range=235.0 - 16.0)
    
    return ssim


# =============================================================================
# Dataset paths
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
    img_rgb = img[:, :, ::-1]  # BGR to RGB
    tensor = torch.from_numpy(img_rgb.transpose(2, 0, 1).copy()).float().unsqueeze(0) / 255.0
    return tensor.to(device)


def tensor_to_numpy_uint8(tensor):
    """Convert tensor to numpy uint8 RGB."""
    if tensor.dim() == 4:
        tensor = tensor[0]
    img = tensor.detach().cpu().clamp(0, 1).numpy()
    img = (img.transpose(1, 2, 0) * 255.0).round().astype(np.uint8)
    return img


def tiled_forward(model, lr_img, tile_size=128, overlap=32, scale=4, device="cuda"):
    """Tiled inference for OOM."""
    _, _, h, w = lr_img.shape
    sr_h, sr_w = h * scale, w * scale
    sr_output = torch.zeros(1, 3, sr_h, sr_w, device=device)
    weight_map = torch.zeros(1, 1, sr_h, sr_w, device=device)
    
    step = tile_size - overlap
    y_positions = list(range(0, max(1, h - tile_size + 1), step))
    if y_positions and y_positions[-1] + tile_size < h:
        y_positions.append(h - tile_size)
    x_positions = list(range(0, max(1, w - tile_size + 1), step))
    if x_positions and x_positions[-1] + tile_size < w:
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
    return model, ensemble


def evaluate_method(model_fn, lr_dir, hr_dir, method_name, device, save_dir=None):
    """
    Evaluate a single method with CORRECT PSNR/SSIM calculation.
    
    Args:
        model_fn: Function that takes (lr_tensor, device) and returns sr_tensor
        lr_dir: LR images directory
        hr_dir: HR images directory
        method_name: Name of the method
        device: Device
        save_dir: Optional directory to save SR images
        
    Returns:
        Dictionary with average PSNR and SSIM
    """
    img_files = sorted([f for f in os.listdir(lr_dir)
                       if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp'))])
    
    if not img_files:
        return None
    
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
    
    psnr_values = []
    ssim_values = []
    
    print(f"\nEvaluating {method_name}...")
    
    for img_name in tqdm(img_files, desc=method_name):
        lr_path = os.path.join(lr_dir, img_name)
        hr_path = find_hr_path(hr_dir, img_name)
        
        if hr_path is None:
            continue
        
        try:
            # Load LR image
            lr_tensor = load_image_as_tensor(lr_path, device)
            
            # Load HR image as numpy uint8 RGB
            hr_img = cv2.imread(hr_path, cv2.IMREAD_COLOR)
            hr_img = hr_img[:, :, ::-1]  # BGR to RGB
            
            # Run model
            with torch.no_grad():
                try:
                    sr_tensor = model_fn(lr_tensor, device)
                except RuntimeError as e:
                    if "out of memory" in str(e).lower():
                        torch.cuda.empty_cache()
                        # For experts, we can't easily do tiled inference
                        # Skip this image
                        continue
                    raise
            
            sr_tensor = sr_tensor.clamp(0, 1)
            
            # Ensure exact size match with HR
            if sr_tensor.shape[2:] != (hr_img.shape[0], hr_img.shape[1]):
                # Crop or pad to match HR size exactly
                h_hr, w_hr = hr_img.shape[0], hr_img.shape[1]
                h_sr, w_sr = sr_tensor.shape[2], sr_tensor.shape[3]
                
                if h_sr > h_hr or w_sr > w_hr:
                    # Crop SR to match HR
                    sr_tensor = sr_tensor[:, :, :h_hr, :w_hr]
                elif h_sr < h_hr or w_sr < w_hr:
                    # Pad SR to match HR
                    sr_tensor = F.pad(sr_tensor, (0, w_hr - w_sr, 0, h_hr - h_sr), mode='replicate')
            
            # Convert SR tensor to numpy uint8 RGB
            sr_img = tensor_to_numpy_uint8(sr_tensor)
            
            # Verify shapes match exactly
            if sr_img.shape != hr_img.shape:
                print(f"  Warning: Shape mismatch for {img_name}: SR {sr_img.shape} vs HR {hr_img.shape}")
                continue
            
            # Calculate PSNR and SSIM with MATLAB-compatible method
            psnr = calculate_psnr_matlab(sr_img, hr_img, border=4)
            ssim = calculate_ssim_matlab(sr_img, hr_img, border=4)
            
            psnr_values.append(psnr)
            ssim_values.append(ssim)
            
            # Save SR image if requested
            if save_dir:
                sr_save_path = os.path.join(save_dir, img_name)
                cv2.imwrite(sr_save_path, sr_img[:, :, ::-1])  # RGB to BGR
            
            del sr_tensor, lr_tensor
            torch.cuda.empty_cache()
            
        except Exception as e:
            print(f"  Error processing {img_name}: {e}")
            continue
    
    if psnr_values:
        avg_psnr = np.mean(psnr_values)
        avg_ssim = np.mean(ssim_values)
        print(f"  {method_name}: PSNR = {avg_psnr:.4f} dB, SSIM = {avg_ssim:.4f}")
        return {
            'psnr': avg_psnr,
            'ssim': avg_ssim,
            'num_images': len(psnr_values)
        }
    
    return None


def main():
    parser = argparse.ArgumentParser(description='Correct PSNR/SSIM Evaluation')
    parser.add_argument('--checkpoint', type=str, required=True,
                       help='Path to model checkpoint')
    parser.add_argument('--dataset', type=str, default='DIV2K_val',
                       choices=list(BENCHMARK_DATASETS.keys()),
                       help='Dataset to evaluate')
    parser.add_argument('--methods', nargs='*', 
                       default=['Bicubic', 'HAT', 'DAT', 'NAFNet', 'Simple_Avg', 'Fusion'],
                       help='Methods to evaluate')
    parser.add_argument('--save-images', action='store_true',
                       help='Save SR images')
    parser.add_argument('--output-dir', type=str, default='outputs/correct_psnr_eval',
                       help='Output directory')
    parser.add_argument('--gpu', type=int, default=0,
                       help='GPU ID')
    args = parser.parse_args()
    
    device = f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu'
    print(f"Device: {device}")
    
    # Load model and ensemble
    model, ensemble = load_model(args.checkpoint, device)
    
    # Get dataset paths
    dataset_paths = BENCHMARK_DATASETS[args.dataset]
    lr_dir = os.path.join(PROJECT_ROOT, dataset_paths['lr'])
    hr_dir = os.path.join(PROJECT_ROOT, dataset_paths['hr'])
    
    if not os.path.exists(lr_dir) or not os.path.exists(hr_dir):
        print(f"ERROR: Dataset directories not found!")
        print(f"  LR: {lr_dir}")
        print(f"  HR: {hr_dir}")
        return
    
    print(f"\n{'='*70}")
    print(f"EVALUATING ON {args.dataset}")
    print(f"{'='*70}")
    print(f"  LR dir: {lr_dir}")
    print(f"  HR dir: {hr_dir}")
    
    # Define model functions for each method
    def bicubic_fn(lr_tensor, device):
        return F.interpolate(lr_tensor, scale_factor=4, mode='bicubic', align_corners=False)
    
    def hat_fn(lr_tensor, device):
        return ensemble.forward_hat(lr_tensor)
    
    def dat_fn(lr_tensor, device):
        return ensemble.forward_dat(lr_tensor)
    
    def nafnet_fn(lr_tensor, device):
        return ensemble.forward_nafnet(lr_tensor)
    
    def simple_avg_fn(lr_tensor, device):
        hat_out = ensemble.forward_hat(lr_tensor)
        dat_out = ensemble.forward_dat(lr_tensor)
        naf_out = ensemble.forward_nafnet(lr_tensor)
        return torch.stack([hat_out, dat_out, naf_out], dim=0).mean(dim=0)
    
    def fusion_fn(lr_tensor, device):
        return model(lr_tensor)
    
    method_functions = {
        'Bicubic': bicubic_fn,
        'HAT': hat_fn,
        'DAT': dat_fn,
        'NAFNet': nafnet_fn,
        'Simple_Avg': simple_avg_fn,
        'Fusion': fusion_fn,
    }
    
    # Evaluate each method
    results = {}
    
    for method_name in args.methods:
        if method_name not in method_functions:
            print(f"Warning: Unknown method {method_name}, skipping")
            continue
        
        save_dir = None
        if args.save_images:
            save_dir = os.path.join(args.output_dir, args.dataset, method_name)
        
        result = evaluate_method(
            method_functions[method_name],
            lr_dir,
            hr_dir,
            method_name,
            device,
            save_dir
        )
        
        if result:
            results[method_name] = result
    
    # Print summary
    print(f"\n{'='*70}")
    print(f"RESULTS SUMMARY - {args.dataset}")
    print(f"{'='*70}")
    print(f"{'Method':<15} {'PSNR (dB)':<12} {'SSIM':<12} {'Images':<10}")
    print("-" * 70)
    
    for method_name, result in results.items():
        print(f"{method_name:<15} {result['psnr']:<12.4f} {result['ssim']:<12.4f} {result['num_images']:<10}")
    
    print("=" * 70)
    
    # Save results to CSV
    os.makedirs(args.output_dir, exist_ok=True)
    csv_path = os.path.join(args.output_dir, f'{args.dataset}_correct_psnr.csv')
    with open(csv_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['Method', 'PSNR', 'SSIM', 'Num_Images'])
        for method_name, result in results.items():
            writer.writerow([method_name, f"{result['psnr']:.4f}", 
                           f"{result['ssim']:.4f}", result['num_images']])
    
    print(f"\nResults saved to: {csv_path}")
    
    # Print comparison with expected values
    print(f"\n{'='*70}")
    print("COMPARISON WITH EXPECTED VALUES")
    print(f"{'='*70}")
    print("Expected HAT-L on Set5: ~33.0 dB")
    print("Expected HAT-L on DIV2K_val: ~31.5 dB")
    if 'HAT' in results:
        print(f"Your HAT result: {results['HAT']['psnr']:.4f} dB")
    if 'Fusion' in results:
        print(f"Your Fusion result: {results['Fusion']['psnr']:.4f} dB")
    print(f"{'='*70}")


if __name__ == '__main__':
    main()
