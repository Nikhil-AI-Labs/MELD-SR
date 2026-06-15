"""
Visual Comparison Generator for Paper Figures
==============================================
Generates side-by-side comparison images for research papers showing:
  LR (Bicubic 4x), HAT, DAT, NAFNet, Simple Average, MELD-SR (Ours), Ground Truth

Creates two types of figures:
  1. Patch comparisons: 3 random 64x64 LR patches per image (256x256 HR)
  2. Full image comparisons: Full resolution side-by-side strips

Perfect for CVPR/NTIRE/ECCV paper submissions.

Usage:
    # Generate comparisons from DIV2K validation set
    python scripts/generate_paper_comparisons.py --checkpoint checkpoints/phase5_single_gpu/championship_sr_phase5_single_gpu/best_epoch0050_psnr30.05.pth
    
    # Specify which images to use
    python scripts/generate_paper_comparisons.py --checkpoint best.pth --images 0801 0802 0803
    
    # Use Set5 dataset
    python scripts/generate_paper_comparisons.py --checkpoint best.pth --dataset Set5
    
    # With TTA for best quality
    python scripts/generate_paper_comparisons.py --checkpoint best.pth --tta

Author: NTIRE SR Team
"""

import os
import sys
import argparse
import torch
import torch.nn.functional as F
import cv2
import numpy as np
from pathlib import Path
from tqdm import tqdm
from collections import OrderedDict

PROJECT_ROOT = str(Path(__file__).parent.parent)
sys.path.insert(0, PROJECT_ROOT)

from src.models.expert_loader import ExpertEnsemble
from src.models.enhanced_fusion import CompleteEnhancedFusionSR

# =============================================================================
# Dataset configurations
# =============================================================================
DATASETS = {
    'DIV2K': {
        'lr': 'dataset/DF2K/val_LR',
        'hr': 'dataset/DF2K/val_HR'
    },
    'Set5': {
        'lr': 'dataset/Set5/LRbicx4',
        'hr': 'dataset/Set5/GTmod12'
    },
    'Set14': {
        'lr': 'dataset/Set14/LRbicx4',
        'hr': 'dataset/Set14/GTmod12'
    },
    'Urban100': {
        'lr': 'dataset/Urban100/LRbicx4',
        'hr': 'dataset/Urban100/GTmod12'
    },
}


# =============================================================================
# Helpers
# =============================================================================
def load_image_as_tensor(path, device='cpu'):
    """Load image as [1, 3, H, W] float tensor in [0, 1]."""
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    img_rgb = img[:, :, ::-1]
    tensor = torch.from_numpy(img_rgb.transpose(2, 0, 1).copy()).float().unsqueeze(0) / 255.0
    return tensor.to(device)


def tensor_to_numpy(tensor):
    """Convert [1, 3, H, W] or [3, H, W] tensor to [H, W, 3] uint8 numpy (RGB)."""
    if tensor.dim() == 4:
        tensor = tensor[0]
    img = tensor.detach().cpu().clamp(0, 1).numpy()
    img = (img.transpose(1, 2, 0) * 255).astype(np.uint8)
    return img


def save_rgb(img_np, path):
    """Save RGB numpy image to file."""
    cv2.imwrite(str(path), img_np[:, :, ::-1])


def bicubic_upsample(lr_tensor, scale=4):
    """Bicubic upsampling of LR image."""
    return F.interpolate(lr_tensor, scale_factor=scale, mode='bicubic', align_corners=False).clamp(0, 1)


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
            for ext in ['.png', '.jpg', '.bmp', '.tif']:
                hr_path = os.path.join(hr_dir, clean_stem + ext)
                if os.path.exists(hr_path):
                    return hr_path
    return None


def tiled_forward(model, lr_img, tile_size=64, overlap=8, scale=4, device="cuda"):
    """Tiled inference for OOM fallback."""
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


def forward_safe(model, lr_tensor, device):
    """Run model with OOM tiled fallback."""
    try:
        return model(lr_tensor)
    except RuntimeError as e:
        if "out of memory" in str(e).lower():
            torch.cuda.empty_cache()
            print("    OOM → tiled inference")
            return tiled_forward(model, lr_tensor, tile_size=128, overlap=32, device=device)
        raise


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
            print(f"    OOM on {expert_name}, skipping")
        return None


# =============================================================================
# Load model
# =============================================================================
def load_model(checkpoint_path, device):
    """Load the CompleteEnhancedFusionSR model."""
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
# Create comparison grids
# =============================================================================
def create_patch_grid_with_context(lr_tensor, hr_tensor, ensemble, model, device,
                                   scale=4, patch_size=64, num_patches=3, seed=42):
    """
    Create paper-ready figure: Full LR image with patch boxes + zoomed patch comparisons.
    
    Layout: [Context (LR with boxes)] [HAT patch] [DAT patch] [NAFNet patch] [Avg patch] [Ours patch] [GT patch]
    """
    _, _, h_lr, w_lr = lr_tensor.shape
    rng = np.random.RandomState(seed)
    
    method_names = ['HAT', 'DAT', 'NAFNet', 'Avg', 'Ours', 'GT']
    all_row_patches = []
    box_positions = []
    
    for i in range(num_patches):
        top = rng.randint(0, max(1, h_lr - patch_size))
        left = rng.randint(0, max(1, w_lr - patch_size))
        box_positions.append((top, left))
        
        # Extract LR patch
        lr_patch = lr_tensor[:, :, top:top+patch_size, left:left+patch_size]
        
        # HR patch
        hr_top, hr_left = top * scale, left * scale
        hr_ps = patch_size * scale
        hr_patch = hr_tensor[:, :, hr_top:hr_top+hr_ps, hr_left:hr_left+hr_ps]
        
        with torch.no_grad():
            hat_out = forward_expert_safe(ensemble, 'hat', lr_patch)
            dat_out = forward_expert_safe(ensemble, 'dat', lr_patch)
            naf_out = forward_expert_safe(ensemble, 'nafnet', lr_patch)
            
            expert_list = [x for x in [hat_out, dat_out, naf_out] if x is not None]
            avg_out = torch.stack(expert_list, dim=0).mean(dim=0) if expert_list else bicubic_upsample(lr_patch, scale)
            
            try:
                fusion_out = forward_safe(model, lr_patch, device).clamp(0, 1)
            except Exception:
                fusion_out = bicubic_upsample(lr_patch, scale)
        
        row = OrderedDict()
        row['HAT'] = tensor_to_numpy(hat_out) if hat_out is not None else np.zeros((hr_ps, hr_ps, 3), dtype=np.uint8)
        row['DAT'] = tensor_to_numpy(dat_out) if dat_out is not None else np.zeros((hr_ps, hr_ps, 3), dtype=np.uint8)
        row['NAFNet'] = tensor_to_numpy(naf_out) if naf_out is not None else np.zeros((hr_ps, hr_ps, 3), dtype=np.uint8)
        row['Avg'] = tensor_to_numpy(avg_out)
        row['Ours'] = tensor_to_numpy(fusion_out)
        row['GT'] = tensor_to_numpy(hr_patch)
        
        all_row_patches.append(row)
        del lr_patch, hr_patch, hat_out, dat_out, naf_out, avg_out, fusion_out
        torch.cuda.empty_cache()
    
    # Create context image (LR upscaled with colored boxes)
    lr_up_np = tensor_to_numpy(bicubic_upsample(lr_tensor, scale))
    context_img = lr_up_np.copy()
    
    colors = [(255, 0, 0), (0, 255, 0), (0, 0, 255)]  # Red, Green, Blue
    for i, (top, left) in enumerate(box_positions):
        hr_top, hr_left = top * scale, left * scale
        hr_ps = patch_size * scale
        color = colors[i % len(colors)]
        cv2.rectangle(context_img, (hr_left, hr_top),
                     (hr_left + hr_ps, hr_top + hr_ps), color, 3)
    
    # Assemble grid
    hr_ps = patch_size * scale  # 256
    n_cols = len(method_names)
    gap = 3
    
    # Context image: resize to fit alongside patches
    ctx_h = num_patches * hr_ps + (num_patches - 1) * gap
    ctx_ratio = context_img.shape[1] / context_img.shape[0]
    ctx_w = int(ctx_h * ctx_ratio)
    if ctx_w > hr_ps * 2:
        ctx_w = hr_ps * 2
    ctx_resized = cv2.resize(context_img, (ctx_w, ctx_h), interpolation=cv2.INTER_LANCZOS4)
    
    # Canvas dimensions
    canvas_w = ctx_w + gap + n_cols * hr_ps + (n_cols - 1) * gap
    canvas_h = ctx_h + 35
    canvas = np.ones((canvas_h, canvas_w, 3), dtype=np.uint8) * 255
    
    # Place context image
    canvas[:ctx_h, :ctx_w] = ctx_resized
    
    # Place patch rows
    for r, row in enumerate(all_row_patches):
        y = r * (hr_ps + gap)
        for c, name in enumerate(method_names):
            x = ctx_w + gap + c * (hr_ps + gap)
            img = row[name]
            if img.shape[0] != hr_ps or img.shape[1] != hr_ps:
                img = cv2.resize(img, (hr_ps, hr_ps), interpolation=cv2.INTER_LANCZOS4)
            canvas[y:y+hr_ps, x:x+hr_ps] = img
    
    # Add labels
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.65
    font_thickness = 2
    
    # Context label
    text = "LR (Bicubic)"
    ts = cv2.getTextSize(text, font, font_scale, font_thickness)[0]
    cv2.putText(canvas, text, ((ctx_w - ts[0]) // 2, ctx_h + 25),
               font, font_scale, (0, 0, 0), font_thickness, cv2.LINE_AA)
    
    # Method labels
    for c, name in enumerate(method_names):
        x = ctx_w + gap + c * (hr_ps + gap)
        ts = cv2.getTextSize(name, font, font_scale, font_thickness)[0]
        text_x = x + (hr_ps - ts[0]) // 2
        cv2.putText(canvas, name, (text_x, ctx_h + 25),
                   font, font_scale, (0, 0, 0), font_thickness, cv2.LINE_AA)
    
    return canvas


def create_full_image_comparison(lr_tensor, hr_tensor, ensemble, model, device, scale=4):
    """Run all methods on full image and return dict of numpy outputs."""
    results = OrderedDict()
    
    with torch.no_grad():
        # LR bicubic
        results['LR (Bicubic)'] = tensor_to_numpy(bicubic_upsample(lr_tensor, scale))
        
        # Experts
        hat_out = forward_expert_safe(ensemble, 'hat', lr_tensor)
        results['HAT'] = tensor_to_numpy(hat_out) if hat_out is not None else results['LR (Bicubic)']
        del hat_out
        torch.cuda.empty_cache()
        
        dat_out = forward_expert_safe(ensemble, 'dat', lr_tensor)
        results['DAT'] = tensor_to_numpy(dat_out) if dat_out is not None else results['LR (Bicubic)']
        
        naf_out = forward_expert_safe(ensemble, 'nafnet', lr_tensor)
        results['NAFNet'] = tensor_to_numpy(naf_out) if naf_out is not None else results['LR (Bicubic)']
        
        # Simple average
        expert_tensors = []
        for name in ['hat', 'dat', 'nafnet']:
            t = forward_expert_safe(ensemble, name, lr_tensor)
            if t is not None:
                expert_tensors.append(t)
        if expert_tensors:
            avg_tensor = torch.stack(expert_tensors, dim=0).mean(dim=0)
        else:
            avg_tensor = bicubic_upsample(lr_tensor, scale)
        results['Simple Avg'] = tensor_to_numpy(avg_tensor)
        del expert_tensors, avg_tensor, dat_out, naf_out
        torch.cuda.empty_cache()
        
        # Fusion model (Ours)
        try:
            fusion_out = forward_safe(model, lr_tensor, device).clamp(0, 1)
            results['Ours (MELD-SR)'] = tensor_to_numpy(fusion_out)
            del fusion_out
        except Exception:
            results['Ours (MELD-SR)'] = results['LR (Bicubic)']
        torch.cuda.empty_cache()
        
        # GT
        results['Ground Truth'] = tensor_to_numpy(hr_tensor)
    
    return results


def assemble_full_comparison(results, gap=4):
    """Assemble full image comparison as a horizontal strip."""
    images = list(results.values())
    names = list(results.keys())
    
    # Determine target display height (cap at 512 for readability)
    orig_h, orig_w = images[0].shape[:2]
    max_display_h = 512
    if orig_h > max_display_h:
        scale_factor = max_display_h / orig_h
        display_h = max_display_h
        display_w = int(orig_w * scale_factor)
    else:
        display_h = orig_h
        display_w = orig_w
    
    n = len(images)
    canvas_w = n * display_w + (n - 1) * gap
    canvas_h = display_h + 35  # space for labels
    canvas = np.ones((canvas_h, canvas_w, 3), dtype=np.uint8) * 255
    
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.6
    font_thickness = 1
    
    for i, (img, name) in enumerate(zip(images, names)):
        x = i * (display_w + gap)
        resized = cv2.resize(img, (display_w, display_h), interpolation=cv2.INTER_LANCZOS4)
        canvas[:display_h, x:x+display_w] = resized
        
        # Label
        text_size = cv2.getTextSize(name, font, font_scale, font_thickness)[0]
        text_x = x + (display_w - text_size[0]) // 2
        cv2.putText(canvas, name, (text_x, display_h + 25),
                   font, font_scale, (0, 0, 0), font_thickness, cv2.LINE_AA)
    
    return canvas


# =============================================================================
# Main
# =============================================================================
def main():
    parser = argparse.ArgumentParser(description='Generate Comparison Figures for Paper')
    parser.add_argument('--checkpoint', type=str, required=True,
                       help='Path to model checkpoint')
    parser.add_argument('--dataset', type=str, default='DIV2K',
                       choices=list(DATASETS.keys()),
                       help='Dataset to use')
    parser.add_argument('--images', nargs='*', default=None,
                       help='Specific image stems to use (e.g., 0801 0802)')
    parser.add_argument('--num-images', type=int, default=3,
                       help='Number of images for comparison')
    parser.add_argument('--num-patches', type=int, default=3,
                       help='Number of 64x64 patches per image')
    parser.add_argument('--patch-size', type=int, default=64,
                       help='LR patch size')
    parser.add_argument('--output-dir', type=str, default='outputs/paper_comparisons',
                       help='Output directory')
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--tta', action='store_true',
                       help='Use 8x TTA')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    
    device = f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu'
    print(f"\nDevice: {device}")
    
    # Load model
    model, ensemble = load_model(args.checkpoint, device)
    
    # Get dataset paths
    dataset_paths = DATASETS[args.dataset]
    lr_dir = os.path.join(PROJECT_ROOT, dataset_paths['lr'])
    hr_dir = os.path.join(PROJECT_ROOT, dataset_paths['hr'])
    
    # Discover images
    all_lr_files = sorted([f for f in os.listdir(lr_dir)
                          if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp'))])
    
    if args.images:
        # Filter to specified images
        selected = []
        for f in all_lr_files:
            stem = Path(f).stem
            if any(img_id in stem for img_id in args.images):
                selected.append(f)
        if not selected:
            print(f"Warning: no images matching {args.images}, using first {args.num_images}")
            selected = all_lr_files[:args.num_images]
    else:
        # Use first N images
        selected = all_lr_files[:args.num_images]
    
    print(f"\nSelected images: {selected}")
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Generate comparisons
    print("\n" + "=" * 70)
    print("GENERATING COMPARISON FIGURES")
    print("=" * 70)
    
    for img_idx, img_name in enumerate(selected):
        lr_path = os.path.join(lr_dir, img_name)
        hr_path = find_hr_path(hr_dir, img_name)
        
        if hr_path is None:
            print(f"  Skipping {img_name}: no HR match found")
            continue
        
        stem = Path(img_name).stem
        print(f"\n{'='*60}")
        print(f"  Processing: {img_name} ({img_idx+1}/{len(selected)})")
        print(f"{'='*60}")
        
        lr_tensor = load_image_as_tensor(lr_path, device)
        hr_tensor = load_image_as_tensor(hr_path, device)
        
        # Ensure HR matches expected scale
        _, _, h_lr, w_lr = lr_tensor.shape
        expected_h, expected_w = h_lr * 4, w_lr * 4
        if hr_tensor.shape[2] != expected_h or hr_tensor.shape[3] != expected_w:
            hr_tensor = F.interpolate(hr_tensor, size=(expected_h, expected_w),
                                     mode='bilinear', align_corners=False)
        
        # A. Patch comparison (3 patches per image)
        print("  Generating patch comparison...")
        patch_grid = create_patch_grid_with_context(
            lr_tensor, hr_tensor, ensemble, model, device,
            scale=4, patch_size=args.patch_size,
            num_patches=args.num_patches, seed=args.seed + img_idx
        )
        
        patch_path = os.path.join(args.output_dir, f'{stem}_patch_comparison.png')
        save_rgb(patch_grid, patch_path)
        print(f"  ✓ Saved: {patch_path}")
        
        # B. Full image comparison
        print("  Generating full image comparison...")
        full_results = create_full_image_comparison(
            lr_tensor, hr_tensor, ensemble, model, device, scale=4
        )
        
        full_grid = assemble_full_comparison(full_results, gap=4)
        full_path = os.path.join(args.output_dir, f'{stem}_full_comparison.png')
        save_rgb(full_grid, full_path)
        print(f"  ✓ Saved: {full_path}")
        
        # Also save individual method outputs at full resolution
        indiv_dir = os.path.join(args.output_dir, stem)
        os.makedirs(indiv_dir, exist_ok=True)
        for method_name, method_img in full_results.items():
            method_path = os.path.join(indiv_dir, f'{stem}_{method_name.replace(" ", "_").replace("(","").replace(")","")}.png')
            save_rgb(method_img, method_path)
        
        print(f"  ✓ Individual outputs saved to: {indiv_dir}/")
        
        del lr_tensor, hr_tensor
        torch.cuda.empty_cache()
    
    print("\n" + "=" * 70)
    print("COMPARISON GENERATION COMPLETE!")
    print("=" * 70)
    print(f"  Output: {args.output_dir}/")
    print(f"  Files generated per image:")
    print(f"    - {{stem}}_patch_comparison.png  (patch zoom grid)")
    print(f"    - {{stem}}_full_comparison.png   (full image strip)")
    print(f"    - {{stem}}/                      (individual method outputs)")
    print("=" * 70 + "\n")


if __name__ == '__main__':
    main()
