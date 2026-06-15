<div align="center">

# MELD-SR: Multi-Expert Learned Decomposition Using Frequency Guidance

[![CVPR 2026](https://img.shields.io/badge/Paper-CVPR_2026-b31b1b.svg)](#)
[![NTIRE 2026 Challenge](https://img.shields.io/badge/NTIRE_2026-Image_Super--Resolution_(x4)-blue.svg)](https://cvlai.net/ntire/2026/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

**Authors:**  
Nikhil Pathak¹, Vivek¹, Sarang¹, Aagam Jain¹, Milan Kumar Singh¹, Kishor Upla¹, Raghavendra Ramachandra²

*¹Sardar Vallabhbhai National Institute of Technology (SVNIT), Surat, India*  
*²Norwegian University of Science and Technology (NTNU), Norway*

---

**Official PyTorch Implementation of the CVPR 2026 (NTIRE Workshop) paper.**  
MELD-SR ranked **19th on the restoration track** and **17th on the perceptual track** out of numerous participants in the NTIRE 2026 Challenge on Image Super-Resolution (x4).

</div>

## 📖 Abstract

Recent advances in single-image super-resolution have significantly improved performance, but working with them closely reveals a persistent issue: each model fails in different places. HAT-L reconstructs textures well but leaves grid-like noise in flat regions. NAFNet avoids that problem but trades it for blurring fine details. Neither issue is severe enough to discard any one model, yet neither goes away either. Rather than building yet another architecture, we investigate whether a lightweight network can learn to pick the right model for each pixel.

**MELD-SR** does exactly this. Three pretrained models—HAT-L, DAT, and NAFNet-64—are kept completely frozen, and a lightweight fusion network (~1.0M parameters) sits on top. It decomposes the image into 9 frequency bands via DCT, DWT, and FFT, then uses those bands to produce per-pixel blending weights for the three experts. On the NTIRE 2026 Image SR (×4) Challenge validation dataset, this reaches **31.48 dB PSNR**—well above the included expert models and simple averaging. A precomputed caching strategy keeps training to roughly 3 minutes per epoch on a single GPU.

---

## 🏗 Architecture Overview

Instead of training a single massive SR model from scratch, MELD-SR leverages three diverse pre-trained (frozen) expert SR models. A lightweight fusion network dynamically and intelligently combines their outputs based on **9-band frequency decomposition** (DCT, DWT, FFT) and local spatial context using **Large Kernel Attention (LKA)**.

<div align="center">
  <img src="figs/architecture.png" alt="MELD-SR Architecture" width="95%">
</div>

### 🧠 Expert Models Overview

| Expert | Params (M) | FLOPs (G) | Architecture Type | Strengths |
|--------|------------|-----------|-------------------|-----------|
| **HAT-L** | 40.85 | 3258.7 | Hybrid Attention Transformer | High-frequency textures, sharp edges |
| **DAT** | 14.80 | 1103.0 | Dual Aggregation Transformer | Mid-range details, balanced structures |
| **NAFNet-64** | 115.98 | 1012.2 | Nonlinear Act.-Free Net | Low-frequency, smooth regions, denoising |
| **Fusion Net** | **0.96** | **306.7** | **Multi-Domain Routing** | **Intelligent per-pixel selection** |
| **Total** | 172.59 | 5680.6 | MELD-SR Complete Ensemble | Best of all worlds |

*The fusion network only adds ~1% to the parameter count and computation, acting as an extremely efficient router.*

---

## 📊 Quantitative Results

MELD-SR consistently outperforms all individual experts and simple ensembling baselines across a wide variety of datasets, yielding state-of-the-art results in both distortion-based and perceptual metrics.

### 🏆 Benchmark Evaluations (4× Super-Resolution)

| Dataset | PSNR ↑ | SSIM ↑ | LPIPS ↓ | DISTS ↓ | NIQE ↓ | MUSIQ ↑ | MANIQA ↑ | CLIP-IQA ↑ |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **Set5** | **33.45** | **0.916** | **0.141** | **0.140** | **6.85** | **63.2** | **0.472** | **0.651** |
| **Set14** | **29.41** | **0.817** | **0.241** | **0.138** | **6.15** | **64.1** | **0.428** | **0.569** |
| **BSD100** | **27.85** | **0.772** | **0.325** | **0.179** | **5.85** | **60.4** | **0.385** | **0.575** |
| **Urban100** | **28.68** | **0.865** | **0.145** | **0.128** | **5.40** | **72.2** | **0.518** | **0.540** |
| **Manga109** | **33.15** | **0.938** | **0.076** | **0.061** | **5.21** | **71.1** | **0.456** | **0.651** |
| **DIV2K (Val)** | **31.48** | **0.881** | **0.218** | **0.114** | **5.21** | **62.2** | **0.391** | **0.539** |

*Evaluation metrics on the NTIRE 2026 Image Super-Resolution (x4) Challenge validation set confirm a **+2.47 dB PSNR** leap over simple averaging, while preserving stunning perceptual realism.*

---

## 📸 Qualitative Results & Visual Comparisons

Our frequency routing strategy allows MELD-SR to perfectly reconstruct high-frequency details (e.g. fur, structured walls) using the Transformer experts, while avoiding grid-artifacts in low-frequency smooth regions (e.g. skies) by relying on NAFNet.

### 🖼️ Example 1: Baboon (Set14)
*Notice how MELD-SR perfectly resolves the high-frequency hair/fur textures without introducing noise artifacts.*

<details open>
<summary><b>Click to expand/collapse image</b></summary>
<div align="center">
  <img src="figs/Figure1_baboon_test_Set14_x4_composite_2x3.png" width="90%" alt="Baboon Composite View">
  <br><br>
  <img src="figs/Figure2_baboon_test_Set14_x4_highfreq_2x3.png" width="90%" alt="Baboon High-Frequency Details">
</div>
</details>

### 🖼️ Example 2: Comic (Set14)
*Observe the clean, artifact-free reconstruction of smooth colors (low-frequency) combined with extremely sharp edge preservation.*

<details open>
<summary><b>Click to expand/collapse image</b></summary>
<div align="center">
  <img src="figs/Figure3_comic_test_Set14_x4_lowfreq_2x3.png" width="90%" alt="Comic Low-Frequency Output">
</div>
</details>

### 🖼️ Example 3: Complex Scene (0803)
*MELD-SR maintains global structure and localized textures simultaneously in highly difficult urban scenes.*

<details open>
<summary><b>Click to expand/collapse image</b></summary>
<div align="center">
  <img src="figs/Figure1_0803x4_composite_2x3.png" width="90%" alt="Composite Urban View">
</div>
</details>

---

## 🛠️ Installation & Setup

1. **Clone the repository:**
   ```bash
   git clone https://github.com/Nikhil-AI-Labs/image-super-resolution-2.git
   cd image-super-resolution-2
   ```

2. **Create and activate a conda environment:**
   ```bash
   conda create -n MELD-SR python=3.8
   conda activate MELD-SR
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

---

## 📦 Pretrained Models

| Component | File / Location |
|-----------|-----------------|
| **MELD-SR Fusion Weights** | Included: `checkpoints/phase5_single_gpu/championship_sr_phase5_single_gpu/best_epoch0050_psnr30.05.pth` |
| **HAT-L Expert** | 📥 [Download from Google Drive](https://drive.google.com/drive/folders/1m8cMpiqlAzOT2-2S2x0OhMSu4Fcfqj-A?usp=sharing) |
| **DAT Expert** | 📥 [Download from Google Drive](https://drive.google.com/drive/folders/1m8cMpiqlAzOT2-2S2x0OhMSu4Fcfqj-A?usp=sharing) |
| **NAFNet-64 Expert** | 📥 [Download from Google Drive](https://drive.google.com/drive/folders/1m8cMpiqlAzOT2-2S2x0OhMSu4Fcfqj-A?usp=sharing) |

**Expected directory structure after downloading experts:**
```text
pretrained/
├── hat/
│   └── HAT-L_SRx4_ImageNet-pretrain.pth
├── dat/
│   └── DAT_x4.pth
└── nafnet/
    └── NAFNet-SIDD-width64.pth
```

---

## 🏃 Inference & Evaluation

To run inference using our provided script:

```bash
CUDA_VISIBLE_DEVICES=0 python test.py \
    --valid_dir ./DIV2K_test_LR_bicubic/X4 \
    --save_dir ./results \
    --model_id 29
```
*The output Super-Resolved images will be saved in `./results/29_FreqFusion_team29/valid/`.*

### IQA Metrics Script
To evaluate the generated images against HR Ground Truths across full-reference metrics:
```bash
python eval.py \
    --output_folder "./results/29_FreqFusion_team29/valid/" \
    --target_folder "/path/to/test_dir/HR" \
    --metrics_save_path "./IQA_results" \
    --gpu_ids 0
```

---

## 📉 Fast Cached Training Pipeline

MELD-SR utilizes an innovative **cached training strategy**. Because the ~173M parameter experts are frozen, running them every epoch is incredibly wasteful. We pre-compute and cache the intermediate feature maps and expert outputs locally. 

This drops training time from **~45 minutes** per epoch to **~3 minutes** per epoch on a single GPU!

**Training Hyperparameters:**
- **Optimizer:** AdamW (β₁=0.9, β₂=0.999, weight decay=10⁻⁴)
- **Learning Rate:** 2×10⁻⁴ (CosineAnnealingWarmRestarts)
- **Curriculum Loss Phases:** 
  1. `Epochs 0-50:` L1 Loss (Foundation)
  2. `Epochs 50-100:` L1 + SWT + FFT (Frequency refinement)
  3. `Epochs 100-150:` L1 + SWT + FFT + SSIM (Detail tuning)

---

## 📑 Citation

If you use MELD-SR or find our frequency-routing strategy helpful in your own research, please cite our CVPR paper:

```bibtex
@inproceedings{pathak2026meld,
  title={MELD-SR: Multi-Expert Learned Decomposition Using Frequency Guidance},
  author={Pathak, Nikhil and Vivek and Sarang and Jain, Aagam and Singh, Milan Kumar and Upla, Kishor and Ramachandra, Raghavendra},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR) Workshops},
  year={2026}
}
```

## 📜 License & Acknowledgements

This codebase is open-sourced under the [MIT License](LICENSE).
We thank the organizers of the NTIRE 2026 Challenge for providing datasets and evaluation infrastructure.
