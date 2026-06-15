"""
Quick Evaluation Script
=======================
Simple script to quickly evaluate your model on available datasets.
Automatically detects which datasets are available and evaluates on them.

Usage:
    python scripts/quick_eval.py --checkpoint checkpoints/phase5_single_gpu/championship_sr_phase5_single_gpu/best_epoch0050_psnr30.05.pth

Author: NTIRE SR Team
"""

import os
import sys
from pathlib import Path
import argparse
import torch
import numpy as np
from tqdm import tqdm

PROJECT_ROOT = str(Path(__file__).parent.parent)
sys.path.insert(0, PROJECT_ROOT)

# Import your existing evaluation code
from eval import IQA
from utils import utils_image as util


def find_available_datasets():
    """Automatically find available benchmark datasets."""
    datasets = {}
    
    # Check for common benchmark datasets
    possible_datasets = {
        'Set5': ('dataset/Set5/LRbicx4', 'dataset/Set5/GTmod12'),
        'Set14': ('dataset/Set14/LRbicx4', 'dataset/Set14/GTmod12'),
        'BSD100': ('dataset/BSD100/LRbicx4', 'dataset/BSD100/GTmod12'),
        'Urban100': ('dataset/Urban100/LRbicx4', 'dataset/Urban100/GTmod12'),
        'Manga109': ('dataset/Manga109/LRbicx4', 'dataset/Manga109/GTmod12'),
        'DIV2K_val': ('dataset/DF2K/val_LR', 'dataset/DF2K/val_HR'),
    }
    
    for name, (lr_path, hr_path) in possible_datasets.items():
        lr_full = os.path.join(PROJECT_ROOT, lr_path)
        hr_full = os.path.join(PROJECT_ROOT, hr_path)
        if os.path.exists(lr_full) and os.path.exists(hr_full):
            datasets[name] = {'lr': lr_full, 'hr': hr_full}
    
    return datasets


def load_model(checkpoint_path, device):
    """Load your CompleteEnhancedFusionSR model."""
    from src.models.expert_loader import ExpertEnsemble
    from src.models.enhanced_fusion import CompleteEnhancedFusionSR
    
    print("\nLoading model...")
    
    # Load expert ensemble
    pretrained_dir = os.path.join(PROJECT_ROOT, "pretrained")
    ensemble = ExpertEnsemble(upscale=4, device=device)
    
    expert_paths = {
        "hat": os.path.join(pretrained_dir, "hat", "HAT-L_SRx4_ImageNet-pretrain.pth"),
        "dat": os.path.join(pretrained_dir, "dat", "DAT_x4.pth"),
        "nafnet": os.path.join(pretrained_dir, "nafnet", "NAFNet-SIDD-width64.pth"),
    }
    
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
    print(f"Loading checkpoint: {checkpoint_path}")
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    
    # Extract state dict (handle EMA)
    if 'ema_state_dict' in ckpt:
        ema_data = ckpt['ema_state_dict']
        if isinstance(ema_data, dict) and 'shadow' in ema_data:
            state_dict = ema_data['shadow']
        else:
            state_dict = ema_data
    elif 'model_state_dict' in ckpt:
        state_dict = ckpt['model_state_dict']
    else:
        state_dict = ckpt
    
    # Remove 'module.' prefix if present
    from collections import OrderedDict
    state_dict = OrderedDict(
        (k.replace('module.', ''), v) for k, v in state_dict.items()
    )
    
    # Load weights
    model_state = model.state_dict()
    loaded = 0
    for key in state_dict:
        if key in model_state and state_dict[key].shape == model_state[key].shape:
            model_state[key] = state_dict[key]
            loaded += 1
    model.load_state_dict(model_state, strict=False)
    print(f"  Loaded {loaded} parameters")
    
    model.eval()
    return model


def evaluate_dataset(model, lr_dir, hr_dir, device, save_dir=None):
    """Evaluate model on a single dataset."""
    import cv2
    from PIL import Image
    
    # Get image files
    lr_files = sorted([f for f in os.listdir(lr_dir) 
                      if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp'))])
    
    if not lr_files:
        return None
    
    # Create save directory if needed
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
    
    # Initialize IQA
    iqa = IQA(device=device)
    
    # Results storage
    results = []
    
    # Process each image
    for lr_name in tqdm(lr_files, desc="Processing"):
        lr_path = os.path.join(lr_dir, lr_name)
        
        # Find HR path
        hr_name = lr_name.replace('x4', '')
        hr_path = os.path.join(hr_dir, hr_name)
        if not os.path.exists(hr_path):
            hr_path = os.path.join(hr_dir, lr_name)
        if not os.path.exists(hr_path):
            continue
        
        # Load LR image
        lr_img = Image.open(lr_path).convert('RGB')
        lr_tensor = torch.from_numpy(np.array(lr_img)).permute(2, 0, 1).unsqueeze(0).float() / 255.0
        lr_tensor = lr_tensor.to(device)
        
        # Inference
        with torch.no_grad():
            try:
                sr_tensor = model(lr_tensor).clamp(0, 1)
            except RuntimeError as e:
                if "out of memory" in str(e).lower():
                    print(f"  OOM on {lr_name}, skipping...")
                    continue
                raise
        
        # Save SR image if requested
        if save_dir:
            sr_path = os.path.join(save_dir, lr_name)
            sr_np = (sr_tensor[0].cpu().numpy().transpose(1, 2, 0) * 255).astype(np.uint8)
            cv2.imwrite(sr_path, sr_np[:, :, ::-1])
        else:
            # Save to temp for metrics
            temp_dir = os.path.join(PROJECT_ROOT, 'temp_eval')
            os.makedirs(temp_dir, exist_ok=True)
            sr_path = os.path.join(temp_dir, lr_name)
            sr_np = (sr_tensor[0].cpu().numpy().transpose(1, 2, 0) * 255).astype(np.uint8)
            cv2.imwrite(sr_path, sr_np[:, :, ::-1])
        
        # Load HR image
        hr_img = Image.open(hr_path).convert('RGB')
        
        # Calculate metrics
        try:
            # IQA metrics
            iqa_values = iqa.calculate_values(sr_tensor, torch.from_numpy(np.array(hr_img)).permute(2, 0, 1).unsqueeze(0).float() / 255.0)
            
            # PSNR & SSIM
            psnr, ssim = util.cal_psnr_ssim(sr_path, hr_path)
            
            if iqa_values:
                iqa_values['psnr'] = psnr
                iqa_values['ssim'] = ssim
                results.append(iqa_values)
        except Exception as e:
            print(f"  Error computing metrics for {lr_name}: {e}")
        
        # Free memory
        del lr_tensor, sr_tensor
        torch.cuda.empty_cache()
    
    # Compute averages
    if results:
        avg_results = {}
        for key in results[0].keys():
            values = [r[key] for r in results if key in r]
            if values:
                avg_results[key] = np.mean(values)
        return avg_results
    
    return None


def main():
    parser = argparse.ArgumentParser(description='Quick Evaluation')
    parser.add_argument('--checkpoint', type=str, required=True,
                       help='Path to model checkpoint')
    parser.add_argument('--save-images', action='store_true',
                       help='Save SR images')
    parser.add_argument('--output-dir', type=str, default='outputs/quick_eval',
                       help='Output directory')
    parser.add_argument('--gpu', type=int, default=0,
                       help='GPU ID')
    args = parser.parse_args()
    
    device = f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu'
    print(f"Device: {device}")
    
    # Find available datasets
    print("\nScanning for available datasets...")
    datasets = find_available_datasets()
    
    if not datasets:
        print("ERROR: No datasets found!")
        print("Please download benchmark datasets using:")
        print("  python scripts/download_benchmarks.py")
        return
    
    print(f"Found {len(datasets)} datasets: {', '.join(datasets.keys())}")
    
    # Load model
    model = load_model(args.checkpoint, device)
    
    # Evaluate each dataset
    print("\n" + "=" * 70)
    print("EVALUATION RESULTS")
    print("=" * 70)
    
    all_results = {}
    
    for dataset_name, paths in datasets.items():
        print(f"\nEvaluating {dataset_name}...")
        
        save_dir = None
        if args.save_images:
            save_dir = os.path.join(args.output_dir, dataset_name)
        
        results = evaluate_dataset(
            model, 
            paths['lr'], 
            paths['hr'], 
            device,
            save_dir
        )
        
        if results:
            all_results[dataset_name] = results
            
            print(f"\n{dataset_name} Results:")
            print(f"  PSNR:      {results.get('psnr', 0):.4f} dB")
            print(f"  SSIM:      {results.get('ssim', 0):.4f}")
            if 'LPIPS' in results:
                print(f"  LPIPS:     {results.get('LPIPS', 0):.4f}")
            if 'DISTS' in results:
                print(f"  DISTS:     {results.get('DISTS', 0):.4f}")
            if 'NIQE' in results:
                print(f"  NIQE:      {results.get('NIQE', 0):.4f}")
            if 'MUSIQ' in results:
                print(f"  MUSIQ:     {results.get('MUSIQ', 0):.4f}")
            if 'MANIQA' in results:
                print(f"  MANIQA:    {results.get('MANIQA', 0):.4f}")
            if 'CLIP-IQA' in results:
                print(f"  CLIP-IQA:  {results.get('CLIP-IQA', 0):.4f}")
    
    # Summary table
    if all_results:
        print("\n" + "=" * 70)
        print("SUMMARY TABLE")
        print("=" * 70)
        print(f"{'Dataset':<12}  {'PSNR':<8}  {'SSIM':<8}  {'LPIPS':<8}  {'NIQE':<8}")
        print("-" * 70)
        for dataset_name, results in all_results.items():
            print(f"{dataset_name:<12}  "
                  f"{results.get('psnr', 0):<8.4f}  "
                  f"{results.get('ssim', 0):<8.4f}  "
                  f"{results.get('LPIPS', 0):<8.4f}  "
                  f"{results.get('NIQE', 0):<8.4f}")
        print("=" * 70)
        
        # Save results
        import csv
        os.makedirs(args.output_dir, exist_ok=True)
        csv_path = os.path.join(args.output_dir, 'results.csv')
        with open(csv_path, 'w', newline='') as f:
            if all_results:
                fieldnames = ['Dataset'] + list(list(all_results.values())[0].keys())
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
                for dataset_name, results in all_results.items():
                    row = {'Dataset': dataset_name}
                    row.update(results)
                    writer.writerow(row)
        print(f"\nResults saved to: {csv_path}")


if __name__ == '__main__':
    main()
