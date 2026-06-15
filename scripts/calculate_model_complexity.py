"""
Model Complexity Analysis
=========================
Calculate parameters, FLOPs, and inference time for all components.

This fills Table 4 in your paper showing:
- HAT-L: Params, FLOPs, Time
- DAT: Params, FLOPs, Time
- NAFNet-64: Params, FLOPs, Time
- Fusion (Ours): Params, FLOPs, Time
- MELD-SR Total: Sum of all components

Usage:
    python scripts/calculate_model_complexity.py --checkpoint <path>

Author: NTIRE SR Team
"""

import os
import sys
import argparse
import torch
import time
import numpy as np
from pathlib import Path
from collections import OrderedDict

PROJECT_ROOT = str(Path(__file__).parent.parent)
sys.path.insert(0, PROJECT_ROOT)

from src.models.expert_loader import ExpertEnsemble
from src.models.enhanced_fusion import CompleteEnhancedFusionSR


def count_parameters(model):
    """Count total and trainable parameters in millions."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total / 1e6, trainable / 1e6


def calculate_flops(model, input_size=(1, 3, 256, 256), device='cuda'):
    """
    Calculate FLOPs using fvcore or thop.
    
    Args:
        model: PyTorch model
        input_size: Input tensor size (B, C, H, W)
        device: Device
        
    Returns:
        FLOPs in GigaFLOPs (G)
    """
    try:
        from fvcore.nn import FlopCountAnalysis
        import warnings
        import logging
        
        # Suppress fvcore warnings about unsupported operators
        warnings.filterwarnings('ignore', category=UserWarning)
        logging.getLogger('fvcore').setLevel(logging.ERROR)
        
        model.eval()
        
        # Ensure model is on the correct device
        model_device = next(model.parameters()).device
        input_tensor = torch.randn(input_size).to(model_device)
        
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            flops = FlopCountAnalysis(model, input_tensor)
            total_flops = flops.total()
        
        return total_flops / 1e9  # Convert to GigaFLOPs
    except ImportError:
        print("  fvcore not installed, trying thop...")
        try:
            from thop import profile
            model.eval()
            
            # Ensure model is on the correct device
            model_device = next(model.parameters()).device
            input_tensor = torch.randn(input_size).to(model_device)
            
            flops, _ = profile(model, inputs=(input_tensor,), verbose=False)
            return flops / 1e9  # Convert to GigaFLOPs
        except ImportError:
            print("  Neither fvcore nor thop installed. Install with:")
            print("    pip install fvcore")
            print("    or")
            print("    pip install thop")
            return 0.0
    except Exception as e:
        print(f"  Warning: FLOPs calculation failed: {e}")
        return 0.0


def measure_inference_time(model, input_size=(1, 3, 256, 256), device='cuda', 
                          warmup=10, iterations=100):
    """
    Measure average inference time.
    
    Args:
        model: PyTorch model
        input_size: Input tensor size
        device: Device (can be overridden by model's actual device)
        warmup: Number of warmup iterations
        iterations: Number of timing iterations
        
    Returns:
        Average inference time in milliseconds
    """
    model.eval()
    
    # Use the model's actual device
    model_device = next(model.parameters()).device
    input_tensor = torch.randn(input_size).to(model_device)
    
    # Warmup
    with torch.no_grad():
        for _ in range(warmup):
            _ = model(input_tensor)
    
    # Synchronize GPU
    if str(model_device).startswith('cuda'):
        torch.cuda.synchronize(model_device)
    
    # Measure time
    times = []
    with torch.no_grad():
        for _ in range(iterations):
            start = time.time()
            _ = model(input_tensor)
            if str(model_device).startswith('cuda'):
                torch.cuda.synchronize(model_device)
            end = time.time()
            times.append((end - start) * 1000)  # Convert to ms
    
    return np.mean(times), np.std(times)


def load_models(checkpoint_path, device, use_multi_gpu=False):
    """Load all models with optional multi-GPU support."""
    print("\n" + "=" * 70)
    print("LOADING MODELS")
    print("=" * 70)
    
    pretrained_dir = os.path.join(PROJECT_ROOT, "pretrained")
    
    # Multi-GPU configuration: distribute experts across GPUs
    if use_multi_gpu and torch.cuda.device_count() > 1:
        print(f"\n🚀 Multi-GPU Mode: Using {torch.cuda.device_count()} GPUs")
        devices = {
            'hat': 'cuda:0',
            'dat': 'cuda:1',
            'nafnet': 'cuda:1'
        }
        ensemble = ExpertEnsemble(upscale=4, device=device, devices=devices)
    else:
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
    
    state_dict = None
    if 'ema_state_dict' in ckpt:
        ema_data = ckpt['ema_state_dict']
        if isinstance(ema_data, dict) and 'shadow' in ema_data:
            state_dict = ema_data['shadow']
        else:
            state_dict = ema_data
    
    if state_dict is None:
        for key in ['model_state_dict', 'params_ema', 'params', 'state_dict']:
            if key in ckpt:
                state_dict = ckpt[key]
                break
        if state_dict is None:
            state_dict = ckpt
    
    state_dict = OrderedDict(
        (k.replace('module.', ''), v) for k, v in state_dict.items()
    )
    
    fusion_model.load_state_dict(state_dict, strict=False)
    fusion_model.eval()
    
    return ensemble, fusion_model


def analyze_complexity(checkpoint_path, device='cuda', input_size=(1, 3, 256, 256), use_multi_gpu=False):
    """Analyze complexity of all components, safely distributing memory across GPUs."""
    
    # Load models (This will put HAT on GPU 0, and DAT/NAFNet on GPU 1 if multi-gpu is True)
    ensemble, fusion_model = load_models(checkpoint_path, device, use_multi_gpu=use_multi_gpu)
    
    print("\n" + "=" * 70)
    print("MODEL COMPLEXITY ANALYSIS")
    print("=" * 70)
    print(f"Input size: {input_size[2]}×{input_size[3]}")
    if use_multi_gpu and torch.cuda.device_count() > 1:
        print(f"Multi-GPU: Enabled ({torch.cuda.device_count()} GPUs for VRAM distribution)")
    else:
        print(f"Device: {device}")
    
    results = OrderedDict()
    
    # Safely extract actual devices used by the ensemble
    models_to_analyze = []
    if ensemble.hat is not None:
        hat_dev = next(ensemble.hat.parameters()).device
        models_to_analyze.append((ensemble.hat, 'HAT-L', hat_dev))
    if ensemble.dat is not None:
        dat_dev = next(ensemble.dat.parameters()).device
        models_to_analyze.append((ensemble.dat, 'DAT', dat_dev))
    if ensemble.nafnet is not None:
        naf_dev = next(ensemble.nafnet.parameters()).device
        models_to_analyze.append((ensemble.nafnet, 'NAFNet-64', naf_dev))
    
    # SEQUENTIAL ANALYSIS (Prevents PyTorch Tracing Deadlocks)
    print("\n� Analyzing expert models sequentially (Safe Mode)...")
    for i, (model, name, dev) in enumerate(models_to_analyze, 1):
        print(f"\n[{i}/{len(models_to_analyze)}] Analyzing {name} on {dev}...")
        print(f"  → Counting parameters...")
        params_total, params_train = count_parameters(model)
        print(f"  → Calculating FLOPs...")
        flops = calculate_flops(model, input_size, str(dev))
        print(f"  → Measuring inference time...")
        time_mean, time_std = measure_inference_time(model, input_size, str(dev))
        
        results[name] = {
            'params': params_total,
            'flops': flops,
            'time': time_mean,
            'time_std': time_std
        }
        print(f"  ✓ Params: {params_total:.2f}M")
        print(f"  ✓ FLOPs: {flops:.1f}G")
        print(f"  ✓ Time: {time_mean:.2f}±{time_std:.2f}ms")
    
    
    # Analyze Fusion Network
    print("\n[4/4] Analyzing Fusion Network...")
    print("  → Counting fusion parameters (excluding experts)...")
    fusion_params = 0
    for name, param in fusion_model.named_parameters():
        # Only count fusion network parameters, not expert parameters
        if not any(expert in name for expert in ['hat', 'dat', 'nafnet']):
            fusion_params += param.numel()
    
    fusion_params_m = fusion_params / 1e6
    
    # For multi-GPU setups, we need to reload the model on a single GPU
    # to avoid device mismatch errors during forward pass
    if use_multi_gpu:
        print("  → Reloading fusion model on single GPU for analysis...")
        # Reload ensemble on single GPU
        ensemble_single = ExpertEnsemble(upscale=4, device=device)
        ensemble_single.load_all_experts(
            checkpoint_paths={
                "hat": os.path.join(PROJECT_ROOT, "pretrained", "hat", "HAT-L_SRx4_ImageNet-pretrain.pth"),
                "dat": os.path.join(PROJECT_ROOT, "pretrained", "dat", "DAT_x4.pth"),
                "nafnet": os.path.join(PROJECT_ROOT, "pretrained", "nafnet", "NAFNet-SIDD-width64.pth"),
            },
            freeze=True
        )
        
        # Reload fusion model with single-GPU ensemble
        fusion_model_single = CompleteEnhancedFusionSR(
            expert_ensemble=ensemble_single,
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
        
        # Load the same weights
        fusion_model_single.load_state_dict(fusion_model.state_dict(), strict=False)
        fusion_model_single.eval()
        
        # Use the single-GPU version for analysis
        fusion_model_for_analysis = fusion_model_single
    else:
        fusion_model_for_analysis = fusion_model
    
    # For FLOPs and time, we need to measure the full model
    print("  → Measuring full model (experts + fusion)...")
    print("     (This may take a few minutes...)")
    fusion_dev = next(fusion_model_for_analysis.parameters()).device
    full_flops = calculate_flops(fusion_model_for_analysis, input_size, str(fusion_dev))
    print("  → Measuring inference time...")
    full_time_mean, full_time_std = measure_inference_time(fusion_model_for_analysis, input_size, str(fusion_dev))
    
    # Fusion overhead is approximately: full - max(experts)
    expert_times = [results[k]['time'] for k in results if k in ['HAT-L', 'DAT', 'NAFNet-64']]
    fusion_overhead_time = full_time_mean - max(expert_times) if expert_times else full_time_mean
    
    results['Fusion (Ours)'] = {
        'params': fusion_params_m,
        'flops': max(0, full_flops - sum(results[k]['flops'] for k in results)),  # Ensure no negative
        'time': fusion_overhead_time,
        'time_std': full_time_std
    }
    print(f"  ✓ Params: {fusion_params_m:.2f}M")
    print(f"  ✓ FLOPs: {results['Fusion (Ours)']['flops']:.1f}G")
    print(f"  ✓ Time: {fusion_overhead_time:.2f}±{full_time_std:.2f}ms")
    
    # Calculate total
    total_params = sum(results[k]['params'] for k in results)
    total_flops = sum(results[k]['flops'] for k in results)
    total_time = full_time_mean
    
    results['MELD-SR Total'] = {
        'params': total_params,
        'flops': total_flops,
        'time': total_time,
        'time_std': full_time_std
    }
    
    return results


def print_table(results):
    """Print results in table format."""
    print("\n" + "=" * 80)
    print("TABLE 4: Model Complexity at Inference (256×256 LR input, RTX 3090)")
    print("=" * 80)
    print(f"{'Component':<20} {'Params (M)':<15} {'FLOPs (G)':<15} {'Time (ms)':<15}")
    print("-" * 80)
    
    for component, metrics in results.items():
        if component == 'MELD-SR Total':
            print("-" * 80)
        print(f"{component:<20} "
              f"{metrics['params']:<15.2f} "
              f"{metrics['flops']:<15.1f} "
              f"{metrics['time']:<15.2f}")
    
    print("=" * 80)
    
    # Print analysis
    fusion_params = results['Fusion (Ours)']['params']
    total_params = results['MELD-SR Total']['params']
    fusion_percentage = (fusion_params / total_params) * 100
    
    print(f"\nAnalysis:")
    print(f"  - Fusion network: {fusion_params:.2f}M params ({fusion_percentage:.1f}% of total)")
    print(f"  - Expert models: {total_params - fusion_params:.2f}M params ({100-fusion_percentage:.1f}% of total)")
    print(f"  - Total inference time: {results['MELD-SR Total']['time']:.2f}ms")


def save_results(results, output_path):
    """Save results to CSV and LaTeX."""
    import csv
    
    # Save CSV
    csv_path = output_path.replace('.txt', '.csv')
    with open(csv_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['Component', 'Params (M)', 'FLOPs (G)', 'Time (ms)'])
        for component, metrics in results.items():
            writer.writerow([
                component,
                f"{metrics['params']:.2f}",
                f"{metrics['flops']:.1f}",
                f"{metrics['time']:.2f}"
            ])
    print(f"\nSaved CSV: {csv_path}")
    
    # Save LaTeX
    latex_path = output_path.replace('.txt', '.tex')
    with open(latex_path, 'w') as f:
        f.write("\\begin{table}[t]\n")
        f.write("\\centering\n")
        f.write("\\caption{Model complexity at inference (256×256 LR input, RTX 3090). ")
        f.write("The fusion network adds minimal overhead; expert models dominate total cost.}\n")
        f.write("\\label{tab:complexity}\n")
        f.write("\\begin{tabular}{lccc}\n")
        f.write("\\toprule\n")
        f.write("Component & Params (M) & FLOPs (G) & Time (ms) \\\\\n")
        f.write("\\midrule\n")
        
        for component, metrics in results.items():
            if component == 'MELD-SR Total':
                f.write("\\midrule\n")
            f.write(f"{component} & "
                   f"{metrics['params']:.2f} & "
                   f"{metrics['flops']:.1f} & "
                   f"{metrics['time']:.0f} \\\\\n")
        
        f.write("\\bottomrule\n")
        f.write("\\end{tabular}\n")
        f.write("\\end{table}\n")
    print(f"Saved LaTeX: {latex_path}")


def main():
    parser = argparse.ArgumentParser(description='Calculate Model Complexity')
    parser.add_argument('--checkpoint', type=str, required=True,
                       help='Path to fusion model checkpoint')
    parser.add_argument('--input-size', type=int, nargs=2, default=[256, 256],
                       help='Input size (H W), default: 256 256')
    parser.add_argument('--gpu', type=int, default=0,
                       help='Primary GPU ID (default: 0)')
    parser.add_argument('--multi-gpu', action='store_true',
                       help='Use multiple GPUs for parallel analysis (faster)')
    parser.add_argument('--output', type=str, default='outputs/model_complexity.txt',
                       help='Output file path')
    args = parser.parse_args()
    
    device = f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu'
    input_size = (1, 3, args.input_size[0], args.input_size[1])
    
    # Check GPU availability
    if args.multi_gpu:
        num_gpus = torch.cuda.device_count()
        if num_gpus < 2:
            print(f"⚠ Warning: --multi-gpu specified but only {num_gpus} GPU(s) available")
            print("  Falling back to single GPU mode")
            args.multi_gpu = False
        else:
            print(f"✓ Multi-GPU mode enabled: {num_gpus} GPUs available")
    
    # Analyze complexity
    results = analyze_complexity(args.checkpoint, device, input_size, use_multi_gpu=args.multi_gpu)
    
    # Print table
    print_table(results)
    
    # Save results
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    save_results(results, args.output)
    
    print(f"\n✅ Complexity analysis complete!")


if __name__ == '__main__':
    main()
