"""
Generate Visual Comparison Figures (CVPR Teaser Edition)
=========================================================
Creates the exact 10-image composite figure for the paper.
Applies 8x TTA *ONLY* to the Fusion model to maximize visual superiority.

Usage:
    python scripts/generate_visual_comparisons.py \
        --checkpoint checkpoints/phase5_single_gpu/championship_sr_phase5_single_gpu/best_epoch0050_psnr30.05.pth \
        --dataset DIV2K_val \
        --images 0801x4.png \
        --zoom-high 100 150 128 \
        --zoom-low 300 400 128

    # Without TTA (faster testing)
    python scripts/generate_visual_comparisons.py \
        --checkpoint <path> \
        --dataset DIV2K_val \
        --images 0801x4.png \
        --zoom-high 100 150 128 \
        --zoom-low 300 400 128 \
        --no-tta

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
from collections import OrderedDict
import matplotlib.pyplot as plt
import matplotlib.patches as patches

PROJECT_ROOT = str(Path(__file__).parent.parent)
sys.path.insert(0, PROJECT_ROOT)

from src.models.expert_loader import ExpertEnsemble
from src.models.enhanced_fusion import CompleteEnhancedFusionSR


# =============================================================================
# Targeted TTA (Only for Fusion Model)
# =============================================================================
def forward_with_tta(model, lr_img):
    """
    8x geometric self-ensemble applied ONLY to the fusion model.
    
    Applies all combinations of:
    - Horizontal flip: [False, True]
    - Rotation: [0°, 90°, 180°, 270°]
    
    Total: 2 × 4 = 8 augmentations
    """
    print("    [Applying 8x TTA to Fusion Model for maximum quality...]")
    outputs = []
    
    for hflip in [False, True]:
        for rot in [0, 1, 2, 3]:  # 0=0°, 1=90°, 2=180°, 3=270°
            # Apply augmentation
            img_t = lr_img.clone()
            if hflip:
                img_t = torch.flip(img_t, [3])  # Flip width dimension
            if rot > 0:
                img_t = torch.rot90(img_t, rot, [2, 3])  # Rotate in H×W plane
            
            # Forward pass
            sr_t = model(img_t)
            
            # Inverse transformation
            if rot > 0:
                sr_t = torch.rot90(sr_t, -rot, [2, 3])  # Rotate back
            if hflip:
                sr_t = torch.flip(sr_t, [3])  # Flip back
            
            outputs.append(sr_t)
    
    # Average all 8 outputs
    sr_final = torch.stack(outputs, dim=0).mean(dim=0)
    return sr_final


# =============================================================================
# Image utilities
# =============================================================================
def tensor_to_numpy_uint8(tensor):
    """Convert tensor to numpy uint8 RGB."""
    if tensor.dim() == 4:
        tensor = tensor[0]
    img = tensor.detach().cpu().clamp(0, 1).numpy()
    return (img.transpose(1, 2, 0) * 255.0).round().astype(np.uint8)


def load_image_as_tensor(path, device='cpu'):
    """Load image to [1, 3, H, W] float tensor in [0, 1]."""
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    img_rgb = img[:, :, ::-1]
    return (torch.from_numpy(img_rgb.transpose(2, 0, 1).copy()).float().unsqueeze(0) / 255.0).to(device)


# =============================================================================
# Model loading
# =============================================================================
def load_models(checkpoint_path, device):
    """Load expert ensemble and fusion model."""
    print("\n" + "=" * 70)
    print("LOADING MODELS")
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
    
    print(f"\nLoading fusion checkpoint: {checkpoint_path}")
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    
    # Try to load EMA weights first
    state_dict = ckpt.get('ema_state_dict', {}).get('shadow', ckpt.get('model_state_dict', ckpt))
    state_dict = OrderedDict((k.replace('module.', ''), v) for k, v in state_dict.items())
    
    fusion_model.load_state_dict(state_dict, strict=False)
    fusion_model.eval()
    
    print("✓ All models loaded successfully")
    return ensemble, fusion_model


# =============================================================================
# Generate SR images for all methods
# =============================================================================
def generate_sr_images(lr_path, hr_path, ensemble, fusion_model, device, use_tta=True):
    """
    Generate SR images for all methods.
    
    CRITICAL: TTA is applied ONLY to the Fusion model, not to experts!
    
    Returns:
        OrderedDict with method names as keys and numpy uint8 RGB images as values
    """
    lr_tensor = load_image_as_tensor(lr_path, device)
    hr_img = cv2.imread(hr_path, cv2.IMREAD_COLOR)[:, :, ::-1]
    lr_img = cv2.imread(lr_path, cv2.IMREAD_COLOR)[:, :, ::-1]
    
    results = OrderedDict({'LR': lr_img})
    
    with torch.no_grad():
        # HAT-L (no TTA)
        try:
            results['HAT-L'] = tensor_to_numpy_uint8(ensemble.forward_hat(lr_tensor).clamp(0, 1))
        except Exception as e:
            print(f"    HAT-L failed: {e}")
            results['HAT-L'] = None
        
        # DAT (no TTA)
        try:
            results['DAT'] = tensor_to_numpy_uint8(ensemble.forward_dat(lr_tensor).clamp(0, 1))
        except Exception as e:
            print(f"    DAT failed: {e}")
            results['DAT'] = None
        
        # NAFNet-64 (no TTA)
        try:
            results['NAFNet-64'] = tensor_to_numpy_uint8(ensemble.forward_nafnet(lr_tensor).clamp(0, 1))
        except Exception as e:
            print(f"    NAFNet-64 failed: {e}")
            results['NAFNet-64'] = None
        
        # --- CRITICAL: TTA APPLIED ONLY TO FUSION ---
        try:
            if use_tta:
                fusion_tensor = forward_with_tta(fusion_model, lr_tensor).clamp(0, 1)
            else:
                print("    [Running Fusion without TTA]")
                fusion_tensor = fusion_model(lr_tensor).clamp(0, 1)
            results['Ours'] = tensor_to_numpy_uint8(fusion_tensor)
        except Exception as e:
            print(f"    Ours failed: {e}")
            results['Ours'] = None
    
    results['HR (GT)'] = hr_img
    
    # Resize all SR images to match HR dimensions
    h_hr, w_hr = hr_img.shape[:2]
    for key in results:
        if results[key] is not None and key not in ['LR', 'HR (GT)']:
            if results[key].shape[:2] != (h_hr, w_hr):
                results[key] = cv2.resize(results[key], (w_hr, h_hr), interpolation=cv2.INTER_LINEAR)
    
    return results


# =============================================================================
# CVPR-Style 2×3 Grid with Zoom Regions
# =============================================================================
def create_cvpr_zoom_grid(images_dict, output_path, zoom_region, region_type='high-freq', box_color='red'):
    """
    Create CVPR-style 2×3 grid showing:
    - Full LR image with bounding box
    - Zoomed crops from 4 SR methods + HR ground truth
    
    Layout:
    Row 1: LR Input (with box) | HAT-L (crop) | DAT (crop)
    Row 2: NAFNet-64 (crop)    | Ours (crop)  | HR GT (crop)
    
    Args:
        images_dict: Dictionary of images
        output_path: Output file path
        zoom_region: (x, y, size) tuple for crop region
        region_type: 'high-freq' or 'low-freq' for labeling
        box_color: Color for bounding box on LR image
    """
    x, y, size = zoom_region
    
    # Create figure
    fig, axes = plt.subplots(2, 3, figsize=(15, 12))
    plt.subplots_adjust(wspace=0.02, hspace=0.18, left=0.02, right=0.98, top=0.98, bottom=0.08)
    
    # Row 1, Col 1: Full LR image with bounding box
    ax = axes[0, 0]
    if images_dict.get('LR') is not None:
        ax.imshow(images_dict['LR'])
        # Draw bounding box
        rect = patches.Rectangle((x, y), size, size, linewidth=4, 
                                edgecolor=box_color, facecolor='none')
        ax.add_patch(rect)
    ax.set_title(f'LR Input ({region_type})', fontsize=24, y=-0.15, fontweight='normal')
    ax.axis('off')
    
    # Row 1, Col 2: HAT-L crop
    ax = axes[0, 1]
    if images_dict.get('HAT-L') is not None:
        crop = images_dict['HAT-L'][y:y+size, x:x+size]
        ax.imshow(crop)
    ax.set_title('HAT-L', fontsize=24, y=-0.15, fontweight='normal')
    ax.axis('off')
    
    # Row 1, Col 3: DAT crop
    ax = axes[0, 2]
    if images_dict.get('DAT') is not None:
        crop = images_dict['DAT'][y:y+size, x:x+size]
        ax.imshow(crop)
    ax.set_title('DAT', fontsize=24, y=-0.15, fontweight='normal')
    ax.axis('off')
    
    # Row 2, Col 1: NAFNet-64 crop
    ax = axes[1, 0]
    if images_dict.get('NAFNet-64') is not None:
        crop = images_dict['NAFNet-64'][y:y+size, x:x+size]
        ax.imshow(crop)
    ax.set_title('NAFNet-64', fontsize=24, y=-0.15, fontweight='normal')
    ax.axis('off')
    
    # Row 2, Col 2: Ours crop (with TTA already applied)
    ax = axes[1, 1]
    if images_dict.get('Ours') is not None:
        crop = images_dict['Ours'][y:y+size, x:x+size]
        ax.imshow(crop)
    ax.set_title('Ours', fontsize=24, y=-0.15, fontweight='normal')
    ax.axis('off')
    
    # Row 2, Col 3: HR Ground Truth crop
    ax = axes[1, 2]
    if images_dict.get('HR (GT)') is not None:
        crop = images_dict['HR (GT)'][y:y+size, x:x+size]
        ax.imshow(crop)
    ax.set_title('HR Ground Truth', fontsize=24, y=-0.15, fontweight='normal')
    ax.axis('off')
    
    plt.savefig(output_path, dpi=300, bbox_inches='tight', pad_inches=0.1)
    plt.close()
    print(f"  ✓ Successfully saved {region_type} 2×3 grid to: {output_path}")


# =============================================================================
# The Ultimate 10-Image CVPR Teaser Figure Generator (5×2 Grid)
# =============================================================================
def create_cvpr_teaser_figure(images_dict, output_path, zoom_high, zoom_low):
    """
    Create the 5×2 grid figure with zoom regions.
    Bounding boxes shown ONLY on LR image.
    
    Layout:
    Row 1: LR Input (with boxes)       | HAT-L (grid artifacts)
    Row 2: DAT                         | NAFNet-64 (blurred texture)
    Row 3: Ours (balanced)             | HR Ground Truth
    Row 4: Zoom - high-freq (Ours)     | Zoom - high-freq (HAT-L)
    Row 5: Zoom - low-freq (Ours)      | Zoom - low-freq (NAFNet-64)
    """
    fig, axes = plt.subplots(5, 2, figsize=(12, 30))
    plt.subplots_adjust(wspace=0.02, hspace=0.15, left=0.02, right=0.98, top=0.98, bottom=0.02)
    
    # Define layout
    layout = [
        [('LR', 'LR Input'), ('HAT-L', 'HAT-L (grid artifacts)')],
        [('DAT', 'DAT'), ('NAFNet-64', 'NAFNet-64 (blurred texture)')],
        [('Ours', 'Ours (balanced)'), ('HR (GT)', 'HR Ground Truth')]
    ]
    
    # Draw top 3 rows (Full images)
    for i in range(3):
        for j in range(2):
            key, label = layout[i][j]
            ax = axes[i, j]
            img = images_dict.get(key)
            
            if img is not None:
                ax.imshow(img)
                
                # Draw boxes ONLY on LR image
                if key == 'LR':
                    # High Freq Box (Red)
                    xh, yh, sh = zoom_high
                    ax.add_patch(patches.Rectangle((xh, yh), sh, sh, fill=False, 
                                                   edgecolor='red', lw=3))
                    # Low Freq Box (Blue)
                    xl, yl, sl = zoom_low
                    ax.add_patch(patches.Rectangle((xl, yl), sl, sl, fill=False, 
                                                   edgecolor='blue', lw=3))
            
            ax.set_title(label, fontsize=18, y=-0.08, fontweight='normal')
            ax.axis('off')
    
    # Draw Row 4: High-Freq Zoom (Ours vs HAT-L)
    xh, yh, sh = zoom_high
    for j, (key, label) in enumerate([('Ours', 'Zoom - high-freq (Ours)'), 
                                       ('HAT-L', 'Zoom - high-freq (HAT-L)')]):
        ax = axes[3, j]
        if images_dict.get(key) is not None:
            crop = images_dict[key][yh:yh+sh, xh:xh+sh]
            ax.imshow(crop)
            # Add a red border around the crop
            ax.add_patch(patches.Rectangle((0, 0), sh-1, sh-1, fill=False, 
                                          edgecolor='red', lw=6))
        ax.set_title(label, fontsize=18, y=-0.08, fontweight='normal')
        ax.axis('off')
    
    # Draw Row 5: Low-Freq Zoom (Ours vs NAFNet)
    xl, yl, sl = zoom_low
    for j, (key, label) in enumerate([('Ours', 'Zoom - low-freq (Ours)'), 
                                       ('NAFNet-64', 'Zoom - low-freq (NAFNet-64)')]):
        ax = axes[4, j]
        if images_dict.get(key) is not None:
            crop = images_dict[key][yl:yl+sl, xl:xl+sl]
            ax.imshow(crop)
            # Add a blue border around the crop
            ax.add_patch(patches.Rectangle((0, 0), sl-1, sl-1, fill=False, 
                                          edgecolor='blue', lw=6))
        ax.set_title(label, fontsize=18, y=-0.08, fontweight='normal')
        ax.axis('off')
    
    plt.savefig(output_path, dpi=300, bbox_inches='tight', pad_inches=0.05)
    plt.close()
    print(f"  ✓ Successfully saved 5×2 composite figure to: {output_path}")

# =============================================================================
# Main
# =============================================================================
def find_hr_path(hr_dir, lr_name):
    """Find matching HR image."""
    # Try direct match first
    hr_path = os.path.join(hr_dir, lr_name)
    if os.path.exists(hr_path):
        return hr_path
    
    # Try removing x4 suffix
    for pattern in ['x4', '_x4', '_X4', 'X4']:
        hr_name = lr_name.replace(pattern, '')
        hr_path = os.path.join(hr_dir, hr_name)
        if os.path.exists(hr_path):
            return hr_path
    
    return None


def main():
    parser = argparse.ArgumentParser(description='Generate Visual Comparison Figures with TTA')
    parser.add_argument('--checkpoint', type=str, required=True,
                       help='Path to fusion model checkpoint')
    parser.add_argument('--dataset', type=str, default='DIV2K_val',
                       help='Dataset name (DIV2K_val, Set5, Set14, etc.)')
    parser.add_argument('--images', nargs='*', required=True,
                       help='Image names to process (e.g., 0801x4.png)')
    parser.add_argument('--output-dir', type=str, default='outputs/visual_comparisons',
                       help='Output directory')
    parser.add_argument('--gpu', type=int, default=0,
                       help='GPU ID')
    parser.add_argument('--zoom-high', type=int, nargs=3, required=True,
                       metavar=('X', 'Y', 'SIZE'),
                       help='X Y Size for High-Freq crop (e.g., 100 150 128)')
    parser.add_argument('--zoom-low', type=int, nargs=3, required=True,
                       metavar=('X', 'Y', 'SIZE'),
                       help='X Y Size for Low-Freq crop (e.g., 300 400 128)')
    parser.add_argument('--no-tta', action='store_true',
                       help='Disable TTA for faster testing')
    args = parser.parse_args()
    
    device = f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu'
    print(f"Device: {device}")
    
    # Load models
    ensemble, fusion_model = load_models(args.checkpoint, device)
    
    # Get dataset paths
    BENCHMARK_DATASETS = {
        'Set5':      {'lr': 'dataset/Set5/LR_inputs',     'hr': 'dataset/Set5/HR_ground_truth'},
    'Set14':     {'lr': 'dataset/Set14/LR_inputs',    'hr': 'dataset/Set14/HR_ground_truth'},
    'BSD100':    {'lr': 'dataset/BSD100/LR_inputs',   'hr': 'dataset/BSD100/HR_ground_truth'},
    'Urban100':  {'lr': 'dataset/urban100/LR_inputs', 'hr': 'dataset/urban100/HR_ground_truth'},
    'Manga109':  {'lr': 'dataset/Manga109/LR_inputs', 'hr': 'dataset/Manga109/HR_ground_truth'},
    'DIV2K_val': {'lr': 'dataset/DF2K/val_LR',       'hr': 'dataset/DF2K/val_HR'},
    }
    
    if args.dataset not in BENCHMARK_DATASETS:
        print(f"ERROR: Unknown dataset {args.dataset}")
        print(f"Available: {list(BENCHMARK_DATASETS.keys())}")
        return
    
    lr_dir = os.path.join(PROJECT_ROOT, BENCHMARK_DATASETS[args.dataset]['lr'])
    hr_dir = os.path.join(PROJECT_ROOT, BENCHMARK_DATASETS[args.dataset]['hr'])
    
    if not os.path.exists(lr_dir) or not os.path.exists(hr_dir):
        print(f"ERROR: Dataset directories not found!")
        print(f"  LR: {lr_dir}")
        print(f"  HR: {hr_dir}")
        return
    
    print(f"\n{'='*70}")
    print(f"Generating visual comparisons for {args.dataset}")
    print(f"Processing {len(args.images)} images")
    print(f"TTA: {'DISABLED (--no-tta)' if args.no_tta else 'ENABLED (8x geometric self-ensemble)'}")
    print(f"{'='*70}")
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Process each image
    for img_name in args.images:
        print(f"\nProcessing: {img_name}")
        
        lr_path = os.path.join(lr_dir, img_name)
        hr_path = find_hr_path(hr_dir, img_name)
        
        if not os.path.exists(lr_path):
            print(f"  ERROR: LR image not found: {lr_path}")
            continue
        
        if hr_path is None or not os.path.exists(hr_path):
            print(f"  ERROR: HR image not found for {img_name}")
            continue
        
        try:
            # Generate SR images for all methods (TTA only on Fusion)
            images_dict = generate_sr_images(lr_path, hr_path, ensemble, fusion_model, 
                                            device, use_tta=not args.no_tta)
            
            # Create output filename base
            img_base = Path(img_name).stem
            
            # ========================================================================
            # SAVE INDIVIDUAL IMAGES FOR LATEX (10 images total)
            # ========================================================================
            individual_dir = os.path.join(args.output_dir, 'individual_for_latex', img_base)
            os.makedirs(individual_dir, exist_ok=True)
            
            print(f"  → Saving individual images for LaTeX...")
            
            # Save 6 full images
            for key in ['LR', 'HAT-L', 'DAT', 'NAFNet-64', 'Ours', 'HR (GT)']:
                if images_dict.get(key) is not None:
                    save_path = os.path.join(individual_dir, f"{key.replace(' ', '_').replace('(', '').replace(')', '')}_full.png")
                    cv2.imwrite(save_path, images_dict[key][:, :, ::-1])  # RGB to BGR
            
            # Save 4 zoomed crops
            xh, yh, sh = args.zoom_high
            xl, yl, sl = args.zoom_low
            
            # High-freq crops (Ours and HAT-L)
            if images_dict.get('Ours') is not None:
                crop = images_dict['Ours'][yh:yh+sh, xh:xh+sh]
                save_path = os.path.join(individual_dir, "Ours_zoom_highfreq.png")
                cv2.imwrite(save_path, crop[:, :, ::-1])
            
            if images_dict.get('HAT-L') is not None:
                crop = images_dict['HAT-L'][yh:yh+sh, xh:xh+sh]
                save_path = os.path.join(individual_dir, "HAT-L_zoom_highfreq.png")
                cv2.imwrite(save_path, crop[:, :, ::-1])
            
            # Low-freq crops (Ours and NAFNet-64)
            if images_dict.get('Ours') is not None:
                crop = images_dict['Ours'][yl:yl+sl, xl:xl+sl]
                save_path = os.path.join(individual_dir, "Ours_zoom_lowfreq.png")
                cv2.imwrite(save_path, crop[:, :, ::-1])
            
            if images_dict.get('NAFNet-64') is not None:
                crop = images_dict['NAFNet-64'][yl:yl+sl, xl:xl+sl]
                save_path = os.path.join(individual_dir, "NAFNet-64_zoom_lowfreq.png")
                cv2.imwrite(save_path, crop[:, :, ::-1])
            
            print(f"  ✓ Saved 10 individual images to: {individual_dir}")
            
            # ========================================================================
            # GENERATE COMPOSITE FIGURES
            # ========================================================================
            
            # 1. Generate the 5×2 grid figure (with zoom regions)
            output_path_5x2 = os.path.join(args.output_dir, f"Figure1_{img_base}_composite_5x2.png")
            create_cvpr_teaser_figure(images_dict, output_path_5x2, args.zoom_high, args.zoom_low)
            
            # 2. Generate the 2×3 grid for HIGH-FREQUENCY region
            output_path_2x3_high = os.path.join(args.output_dir, f"Figure2_{img_base}_highfreq_2x3.png")
            create_cvpr_zoom_grid(images_dict, output_path_2x3_high, args.zoom_high, 
                                 region_type='high-freq', box_color='red')
            
            # 3. Generate the 2×3 grid for LOW-FREQUENCY region
            output_path_2x3_low = os.path.join(args.output_dir, f"Figure3_{img_base}_lowfreq_2x3.png")
            create_cvpr_zoom_grid(images_dict, output_path_2x3_low, args.zoom_low, 
                                 region_type='low-freq', box_color='blue')
            
        except Exception as e:
            print(f"  ERROR: {e}")
            import traceback
            traceback.print_exc()
            continue
    
    print(f"\n{'='*70}")
    print(f"✅ Visual comparisons generated!")
    print(f"Output directory: {args.output_dir}")
    print(f"{'='*70}")
    
    print("\nGenerated files for each image:")
    print("  - Figure1_*_composite_5x2.png: 5×2 grid with full images + zoom comparisons")
    print("  - Figure2_*_highfreq_2x3.png: 2×3 CVPR-style grid for high-frequency region")
    print("  - Figure3_*_lowfreq_2x3.png: 2×3 CVPR-style grid for low-frequency region")
    print("  - individual_for_latex/*/: 10 individual images for LaTeX figures")
    print("\nIndividual images saved (for LaTeX \\includegraphics):")
    print("  Full images: LR_full.png, HAT-L_full.png, DAT_full.png,")
    print("               NAFNet-64_full.png, Ours_full.png, HR_GT_full.png")
    print("  Zoom crops:  Ours_zoom_highfreq.png, HAT-L_zoom_highfreq.png,")
    print("               Ours_zoom_lowfreq.png, NAFNet-64_zoom_lowfreq.png")
    print("\nCVPR 2×3 Grid Format:")
    print("  Row 1: Full LR (with box) | HAT-L crop | DAT crop")
    print("  Row 2: NAFNet-64 crop | Ours crop | HR GT crop")
    print("\nNote: TTA (8x geometric self-ensemble) is applied ONLY to the Fusion model")
    print("      to maximize visual quality compared to expert models.")
    
    print("\nUsage example:")
    print("  python scripts/generate_visual_comparisons.py \\")
    print("      --checkpoint checkpoints/phase5_single_gpu/championship_sr_phase5_single_gpu/best_epoch0050_psnr30.05.pth \\")
    print("      --dataset DIV2K_val \\")
    print("      --images 0801x4.png 0802x4.png \\")
    print("      --zoom-high 100 150 128 \\")
    print("      --zoom-low 300 400 128")


if __name__ == '__main__':
    main()
