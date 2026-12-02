# CineMo-Net: Motion-Guided Self-Supervised Learning for Cardiac Cine MRI Segmentation

[![Python 3.9+](https://img.shields.io/badge/Python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![Dataset: ACDC 2017](https://img.shields.io/badge/Dataset-ACDC%202017-0f766e.svg)](https://www.creatis.insa-lyon.fr/Challenge/acdc/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Paper PDF](https://img.shields.io/badge/Paper-PDF-b91c1c.svg)](research_paper/paper.pdf)

CineMo-Net turns unannotated intermediate cardiac cine MRI frames into boundary-consistent supervision for a compact **2.01M-parameter 2D residual U-Net**, decoupling masked temporal SSL pretraining from a standalone optical-flow network (`SimpleFlowNet`, `0.12M` params). Trained and evaluated on ACDC 2017 under strict patient isolation, it improves segmentation across every low-label budget and surpasses larger transformer baselines at **5.93 ms/slice** with zero test-time flow overhead.

[Key Highlights](#key-highlights) • [How It Works](#how-it-works) • [Results](#results) • [Quickstart](#quickstart) • [Repository Layout](#repository-layout) • [Paper & Guides](#paper-report--guides) • [Citation](#authors--citation)

---

## Key Highlights

- **Hard-Structure & Low-Label Breakthroughs:** Improves over label-matched Supervised U-Net by **+16.9%** relative Dice at 10% labels (`0.6786` vs. `0.5807`), **+10.7%** at 25% (`0.7316` vs. `0.6608`), and **+3.5%** at 50% (`0.7547` vs. `0.7293`), with the largest gains on the thin RV (**+32.2%** at 10%: `0.5661` vs. `0.4281`; **+19.9%** at 25%: `0.6364` vs. `0.5306`) alongside **90.7% / 93.6%** retention of full-supervision U-Net Dice at 25% / 50% labels.
- **Verified Motion & Pseudo-Label Gains:** Standalone `SimpleFlowNet` (`0.12M` params) reduces adjacent-frame photometric L1 error from `0.0510` to `0.0309`; offline multiplicative gating (`p_max × A_temp ≥ 0.90`) over **15,860** intermediate cine slices retains `98.50%` confident pixels and masks `1.50%` uncertain borders—lifting Mean Dice by **+0.0427**, RV Dice by **+0.0660**, and cutting HD95 by **-5.93 mm** (`9.19 → 3.26 mm`) over unfiltered pseudo-labels.
- **State-of-the-Art Accuracy & Compact Footprint:** Achieves **0.8295 Mean Dice** (`LV: 0.8898`, `MYO: 0.8215`, `RV: 0.7773`) and **3.26 mm HD95** with just **8.05 MB** FP32 weights (`24.3 MB` full checkpoint)—**49×** fewer parameters than TransUNet (`98.40M`, `1.18 GB`), **24×** fewer than Swin-Unet (`48.32M`, `580 MB`), and **+0.3398 Dice** above static prompt-based MedSAM (`93.74M`, `393.53 ms/slice`).
- **Leakage-Free Engineering Rigor:** Enforces balanced 5-pathology patient-level splits (`NOR`, `MINF`, `DCM`, `HCM`, `ARV`), strictly fraction-matched teacher pseudo-labeling, paired two-sided Wilcoxon + Holm–Bonferroni testing (`n = 20`), read-only SSL collapse diagnostics ([`ssl_collapse_diagnostic.py`](./ssl_collapse_diagnostic.py)), and unit-tested modules ([`tests/`](./tests)).

---

## How It Works

Standardized ACDC 2017 cine stacks (`25,351` preprocessed `.npz` slices at `256×256`, `1.5×1.5 mm²`) are split strictly by patient into **70 train** (`1,392` labeled ED/ES + `15,860` unlabeled intermediate slices), **10 validation** (`200` labeled slices), and **20 unseen test** subjects (`398` labeled slices). Training proceeds in four decoupled stages:

| Stage | Component & Mechanism | Code & Config |
| :--- | :--- | :--- |
| **1. Temporal SSL** | Pretrains the 4-stage `SharedEncoder` via `50%` masked `16×16` patch reconstruction (`r = 0.50`) and adjacent-frame cosine alignment (`λ_temporal = 0.1`). | [`src/ssl_pretraining.py`](./src/ssl_pretraining.py) · [`configs/ssl.yaml`](./configs/ssl.yaml) |
| **2. Motion Estimator** | Trains standalone `SimpleFlowNet` (`117,490` / `0.12M` params) + differentiable bilinear `SpatialTransformer` on consecutive cine pairs (`L1` photometric + smoothness loss). | [`src/motion.py`](./src/motion.py) · [`configs/motion.yaml`](./configs/motion.yaml) |
| **3. Offline Pseudo-Labels** | Scores intermediate cine frames using a label-matched teacher and frozen flow, keeping `p_max × A_temp ≥ 0.90` (min `30` foreground pixels; uncertain borders masked to `-1`). | [`src/pseudo_labels.py`](./src/pseudo_labels.py) · [`configs/pseudo_labels.yaml`](./configs/pseudo_labels.yaml) |
| **4. Joint Fine-Tuning** | Optimizes `SegmentationUNet` (`2.01M` params) with labeled Dice+CE, frozen-flow probability consistency (`λ_motion = 0.1`), and filtered pseudo-label CE (`λ_pseudo = 0.25`). | [`src/experiment_runner.py`](./src/experiment_runner.py) · [`configs/experiments.yaml`](./configs/experiments.yaml) |

For full equations and architectural derivations, see [`research_paper/paper.pdf`](research_paper/paper.pdf).

---

## Results

### Table 1: 100%-Label Benchmark on Unseen ACDC Test Cohort (20 Patients, 398 Slices)

| Method | Configuration | LV Dice | MYO Dice | RV Dice | Mean Dice | HD95 (mm) | Params (Ckpt) | T4 Latency (ms/slice) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **CineMo-Net (Ours)** | Motion-Guided SSL 2D ResUNet | **0.8898** | **0.8215** | **0.7773** | **0.8295** | **3.26** | **2.01M** (`24.3 MB`) | **5.93 ± 0.23** |
| **TransUNet** | Hybrid R50–ViT-B/16 | 0.8776 | 0.8152 | 0.7637 | 0.8189 | 3.70 | 98.40M (`1.18 GB`) | 22.42 ± 0.56 |
| **Supervised U-Net** | Custom PyTorch 2D ResUNet | 0.8644 | 0.7992 | 0.7554 | 0.8064 | 6.23 | 2.01M (`24.3 MB`) | 5.93 ± 0.06 |
| **SegFormer** | MiT-B0 Hierarchical Transformer | 0.8680 | 0.7878 | 0.7558 | 0.8038 | 3.77 | 3.71M (`44.8 MB`) | 9.25 ± 0.44 |
| **Swin-Unet** | Swin-Tiny Pure Transformer | 0.8789 | 0.8061 | 0.7133 | 0.7994 | 4.25 | 48.32M (`580 MB`) | 22.73 ± 1.62 |
| **MedSAM** | Frozen ViT-B + Tuned Decoder | 0.6090 | 0.4511 | 0.4090 | 0.4897 | 20.94 | 93.74M (`375 MB`) | 393.53 ± 4.19 |

![Benchmark Dice comparison across 100%-label models](./research_paper/figures/fig4_baselines.png)
*Mean Dice benchmark across all six evaluated architectures on the 20-patient unseen ACDC test cohort (100% training labels).*

![Six-model qualitative comparison across ED and ES slices](./research_paper/figures/fig_all_baselines_comparison.png)
*Qualitative test comparison across all six 100%-label models on representative mid-ventricular end-diastolic and end-systolic slices (LV red, MYO green, RV blue).*

### Table 2: Label-Efficiency Across 10%, 25%, 50%, and 100% Budgets (Mean Dice)

| Method | Params & Pretraining Regime | 10% (7 pts) | 25% (17 pts) | 50% (35 pts) | 100% (70 pts) | HD95 @ 100% |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **CineMo-Net (Ours)** | **2.01M** (2D U-Net from scratch, SSL + motion) | 0.6786 | 0.7316 | 0.7547 | **0.8295** | **3.26 mm** |
| **Supervised U-Net** | 2.01M (2D U-Net from scratch) | 0.5807 | 0.6608 | 0.7293 | 0.8064 | 6.23 mm |
| **TransUNet** | 98.40M (ImageNet R50 + ViT-B/16) | 0.6936 | **0.7925** | **0.8192** | 0.8189 | 3.70 mm |
| **SegFormer** | 3.71M (ImageNet MiT-B0) | **0.7095** | 0.7584 | 0.7966 | 0.8038 | 3.77 mm |
| **Swin-Unet** | 48.32M (ImageNet Swin-Tiny) | 0.6633 | 0.7557 | 0.7988 | 0.7994 | 4.25 mm |
| **MedSAM** | 93.74M (Frozen medical ViT-B + prior boxes) | 0.3382 | 0.3838 | 0.4398 | 0.4897 | 20.94 mm |

Paired two-sided Wilcoxon tests (`n = 20`) confirm statistically significant improvements over matching Supervised U-Net across all reduced budgets in both Mean Dice (Holm *p* = `7.63e-6` at 10%, `5.72e-6` at 25%, `0.0010` at 50%) and Mean HD95 (`50.78 → 32.52 mm` / `-18.26 mm` at 10%, *p* = `0.0043`; `35.50 → 22.24 mm` / `-13.3 mm` at 25%, *p* = `0.0146`; `22.74 → 17.62 mm` / `-5.12 mm` at 50%, *p* = `0.0296`).

![Label-efficiency curves across 10% to 100% training labels](./research_paper/figures/fig2_label_efficiency.png)
*Mean Dice vs. training label fraction across CineMo-Net, Supervised U-Net, vision transformers, and MedSAM.*

![Qualitative predictions comparing Supervised Baseline and CineMo-Net at 10% and 100% labels](./research_paper/figures/fig_baseline_vs_ssl.png)
*Qualitative comparison at 10% and 100% labels: CineMo-Net eliminates extra-cardiac false-positive islands and preserves contiguous biventricular contours.*

<details>
<summary><strong>Expand Per-Structure Label-Efficiency Breakdown (LV / MYO / RV)</strong></summary>

| Label Budget | Train Cohort | LV Dice | MYO Dice | RV Dice | Mean Dice | HD95 (mm) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **10%** | 7 pt (140 sl) | 0.7883 | 0.6814 | 0.5661 | 0.6786 | 32.52 |
| **25%** | 17 pt (340 sl) | 0.8217 | 0.7367 | 0.6364 | 0.7316 | 22.24 |
| **50%** | 35 pt (700 sl) | 0.8394 | 0.7664 | 0.6584 | 0.7547 | 17.62 |
| **100%** | 70 pt (1,392 sl) | **0.8898** | **0.8215** | **0.7773** | **0.8295** | **3.26** |

</details>

<details>
<summary><strong>Table 3: Component-Wise Ablation Study (100% Labels, 20 Test Patients)</strong></summary>

| Variant | Base | SSL | Motion | Pseudo | Conf Filter | Mean Dice | LV Dice | MYO Dice | RV Dice | HD95 (mm) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. Baseline Only** | ✓ | — | — | — | — | **0.8064** | 0.8644 | 0.7992 | 0.7554 | **6.23** |
| **2. + SSL** | ✓ | ✓ | — | — | — | **0.7898** | 0.8507 | 0.7838 | 0.7348 | **8.42** |
| **3. + Motion** | ✓ | ✓ | ✓ | — | — | **0.7723** | 0.8441 | 0.7855 | 0.6871 | **10.34** |
| **4. + Pseudo (Unfiltered)** | ✓ | ✓ | ✓ | ✓ | — | **0.7868** | 0.8530 | 0.7961 | 0.7113 | **9.19** |
| **Alt. SSL + Filtered Pseudo** | ✓ | ✓ | — | ✓ | ✓ | **0.7941** | 0.8507 | 0.7888 | 0.7428 | **7.17** |
| **5. + Conf Filter (CineMo-Net)** | ✓ | ✓ | ✓ | ✓ | ✓ | **0.8295** | **0.8898** | **0.8215** | **0.7773** | **3.26** |

</details>

<details>
<summary><strong>Diagnostic & Visual Gallery (Ablations, Cine Flow, Filtering, Convergence & Failure Analysis)</strong></summary>

| Diagnostic Visual | Verified Finding |
| :--- | :--- |
| ![6-variant component ablation Dice and HD95](./research_paper/figures/fig3_ablation.png) | **Component Ablation:** Multiplicative filtering + motion regularization reaches `0.8295` Mean Dice and `3.26 mm` HD95 across the 6 evaluated 100%-label variants. |
| ![ED to ES cardiac cine contraction sequence](./research_paper/figures/fig_cine_motion.png) | **ED → ES Contraction Sequence:** Temporal frames exhibit smooth myocardial wall thickening and cavity contraction across consecutive unannotated phases. |
| ![SimpleFlowNet displacement field and residual reduction](./research_paper/figures/fig_motion_flow.png) | **Optical Flow Warping (`SimpleFlowNet`):** Learned displacement field warps adjacent frames cleanly, reducing photometric L1 residual from `0.0510` to `0.0309`. |
| ![Multiplicative confidence and temporal pseudo-label filtering](./research_paper/figures/fig_pseudo_filtering.png) | **Confidence × Temporal Gating:** `p_max × A_temp ≥ 0.90` retains confident myocardial regions (`98.50%` pool pixels) and masks uncertain border pixels (`-1`). |
| ![Training loss and validation Mean Dice convergence curves](./research_paper/figures/fig_training_curves.png) | **Convergence Trajectories:** Fine-tuning Dice+CE loss and validation Mean Dice curves confirm stable optimization prior to early stopping. |
| ![Outlier failure cases at extreme apex and basal valve planes](./research_paper/figures/fig_failure_cases.png) | **Transparent Error Analysis:** Remaining outliers occur on basal mitral/tricuspid through-plane slices and extreme apical cavity tips. |

</details>

---

## Quickstart

### 1. Install Environment

```bash
git clone https://github.com/saketmishra7224/Self-Supervised-Learning-for-Label-Efficient-Cardiac-Cine-MRI-Analysis.git
cd Self-Supervised-Learning-for-Label-Efficient-Cardiac-Cine-MRI-Analysis

# Option A: Conda (Python 3.11)
conda env create -f environment.yml && conda activate cardiac_ssl

# Option B: venv + pip (Python 3.9+)
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Run 15-Second Offline CPU Smoke Test

```bash
python scripts/smoke_test.py
```

Verifies all configs, `src/` imports, patient-isolated splits, forward/backward passes, losses, and reporting pipelines without GPU training (`10/10 CHECKS SUCCESSFUL`).

### 3. Prepare ACDC 2017 Dataset

Obtain the public challenge dataset from the [ACDC 2017 Portal](https://www.creatis.insa-lyon.fr/Challenge/acdc/) or run the automated downloader, then preprocess and validate splits:

```bash
python -m src.download_acdc
python -m src.preprocess --config configs/preprocessing_config.yaml
python -m src.validate_preprocessing
```

> **Full Training & Evaluation Runbook:** See [`TRAINING_GUIDE.md`](TRAINING_GUIDE.md) for complete `python -m src.<module>` commands covering SSL pretraining, `SimpleFlowNet`, pseudo-label generation, reduced-label dual-GPU transformer benchmarks, MedSAM decoder fine-tuning, test evaluation, perturbation robustness, and statistical analysis.

---

## Repository Layout

```text
motion_guided_ssl_project/
├── configs/                     # YAML configs (SSL, motion, pseudo-labels, experiments, baselines)
├── data/
│   ├── raw/                     # ACDC NIfTI download location
│   ├── processed/               # 25,351 standardized 256×256 .npz slices + dataset_index.json
│   └── splits/                  # Patient-isolated train/val/test and nested 10/25/50/100% lists
├── notebooks/                   # Interactive exploration and pipeline notebooks (01–08)
├── paper_artifacts/             # Evidence audit, validation report, and reference summaries
├── research_paper/              # LaTeX manuscript, PDFs, report, and PNG/PDF figures
├── results/                     # Saved experiment JSONs, tables, robustness metrics, and figures
├── scripts/
│   └── smoke_test.py            # Offline 10-check end-to-end CPU verification script
├── src/                         # Core PyTorch pipeline, transformers, MedSAM, evaluation & figures
├── tests/                       # Unit tests covering baselines, robustness, stats, and figures
├── ssl_collapse_diagnostic.py   # Read-only pre- vs. post-projection embedding collapse diagnostic
├── requirements.txt             # Pip dependencies
├── environment.yml              # Conda environment specification
├── TRAINING_GUIDE.md            # Complete step-by-step training, evaluation, and reproduction runbook
└── README.md
```

---

## Paper, Report & Guides

- **Research Paper (PDF):** [`research_paper/paper.pdf`](research_paper/paper.pdf) ([`LaTeX Source`](research_paper/paper.tex))
- **Comprehensive Project Report (PDF):** [`research_paper/report.pdf`](research_paper/report.pdf)
- **Training & Reproduction Runbook:** [`TRAINING_GUIDE.md`](TRAINING_GUIDE.md)

---

## Authors & Citation

**Nishant Kumar**¹, **Saket Mishra**¹, **Ashok Kumar**¹  
¹ Department of Computer Science and Engineering, **SRM University-AP**, Amaravati, Andhra Pradesh, India

<details>
<summary><strong>BibTeX Citation</strong></summary>

```bibtex
@misc{kumar2026cinemonet,
  title  = {Motion-Guided Self-Supervised Learning for Label-Efficient Cardiac Cine MRI Segmentation},
  author = {Nishant Kumar and Saket Mishra and Ashok Kumar},
  year   = {2026},
  note   = {Department of Computer Science and Engineering, SRM University-AP, Amaravati, India}
}
```

</details>
