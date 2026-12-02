# CineMo-Net Training, Evaluation & Reproduction Guide

Comprehensive operational runbook for reproducing all stages of **Motion-Guided Self-Supervised Learning for Label-Efficient Cardiac Cine MRI Analysis (CineMo-Net)**: preprocessing, SSL pretraining, optical-flow motion estimation, confidence-filtered pseudo-labeling, controlled ablations, transformer & MedSAM baselines, held-out test evaluation, perturbation robustness, statistical testing, and publication figure generation.

> [!IMPORTANT]
> **Invocation Rule (`python -m src.<module>`):** Always invoke core modules as Python packages from the repository root (`python -m src.<module>`) rather than `python src/<module>.py` so `src/` never shadows Python standard library modules (e.g., `ssl`). All core `src/` modules share this convention.

---

## 1. Hardware, VRAM, Storage & Remote Setup

### Compute & Mixed Precision
- **CUDA Accelerators:** All training runs executed on NVIDIA Tesla T4 (`16 GB` VRAM) and P100 (`16 GB` VRAM) Kaggle GPUs with CUDA Automatic Mixed Precision enabled (`mixed_precision: true` across `ssl.yaml`, `motion.yaml`, `baseline*.yaml`, and `experiments.yaml`).
- **Dual-GPU Orchestration:** Reduced-label transformer baselines (`SegFormer`, `Swin-Unet`, `TransUNet` across 10%, 25%, 50% labels) support parallel dual-GPU execution on `2× Tesla T4` via `src.run_reduced_label_baselines --gpus 0,1`.
- **CPU Mode:** `--smoke-test` flags and read-only checks run on CPU without training (`device: "auto"` falls back cleanly when CUDA is absent). Note that `src.train_medsam_finetune` requires a CUDA GPU explicitly.

### Disk Storage Footprint
Plan for **~25–30 GB free disk** if storing raw ACDC data, preprocessed slices, pseudo-label pools, and all baseline/transformer/MedSAM checkpoints simultaneously:

| Component / Artifact | Parameters | Checkpoint / Disk Footprint | Notes |
| :--- | :---: | :---: | :--- |
| **Raw ACDC + Preprocessed `.npz`** | — | ~2 GB raw + ~4–5 GB `.npz` | `25,351` compressed `.npz` slices (`256×256`, `float32`/`int64`) |
| **CineMo-Net / Supervised U-Net (`SegmentationUNet`)** | `2.01M` (`2,012,580`) | `24.3 MB` (`23.16 MiB`) `.pth` | Pure FP32 weights = `8.05 MB`; `SimpleFlowNet` (`0.12M` / `117,490`) excluded at test time |
| **SegFormer (`MiT-B0`)** | `3.71M` | `44.8 MB` (`42.8 MiB`) `.pth` | Single-channel adapted `nvidia/mit-b0` backbone |
| **Swin-Unet (`Swin-Tiny`)** | `48.32M` | `580 MB` (`553 MiB`) `.pth` | `swin_tiny_patch4_window7_224.ms_in1k` encoder + patch-expanding decoder |
| **TransUNet (`R50–ViT-B/16`)** | `98.40M` | `1.18 GB` (`1.13 GiB`) `.pth` | ResNet-50 stem + `vit_base_patch16_224.augreg_in21k` blocks |
| **MedSAM (`ViT-B`)** | `93.74M` | `375 MB` `medsam_vit_b.pth` | `89.67M` image encoder + `0.01M` prompt encoder + `4.06M` decoder + tuned `.pt` decoders |
| **Offline Pseudo-Label Pools (`{10,25,50,100}pct`)** | — | Up to `15,860` `.npz` @ `100%` | Stored in `results/pseudo_labels/{frac}pct/` during training (not tracked in Git) |

### Kaggle / Remote Dataset Symlink Setup
To run without duplicating several gigabytes of preprocessed `.npz` slices in writable storage, symlink your read-only mounted dataset directly to `data/processed`:

```bash
rm -rf data/processed
ln -s /kaggle/input/<your-dataset-slug>/data/processed data/processed
python -m src.validate_preprocessing
```

`src.validate_preprocessing` resolves symlinks (`Path("data/processed").resolve()`) before scanning `.npz` files, and `src.run_reduced_label_baselines` accepts `--processed-dir` and `--checkpoint-root /tmp/reduced_label_ckpts` to keep heavy baseline checkpoints outside persistent working directories like `/kaggle/working`.

---

## 2. Environment Setup

### Option A: `venv` + `pip` (`requirements.txt`, Python 3.9+)

```bash
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

### Option B: Conda (`environment.yml`, Python 3.11)

```bash
conda env create -f environment.yml
conda activate cardiac_ssl
pip install timm>=1.0.0 "transformers>=5.0.0,<6.0.0" segmentation-models-pytorch>=0.3.0 segment-anything>=1.0
```

> [!NOTE]
> - **`medpy` & HD95 SciPy Fallback (`src/metrics.py`):** If `medpy>=0.4.0` cannot compile or is unavailable on your host (e.g., certain macOS/Python builds), `src.metrics` automatically uses `_fallback_hd95()` backed by SciPy distance transforms. For exact published benchmark HD95 parity (`VOXEL_SPACING = (1.5, 1.5)` mm), run final test evaluations on Linux/Kaggle where `medpy` is installed.
> - **Optional `monai` Note:** `monai>=1.3.0` appears in `requirements.txt` and `environment.yml` for environment compatibility only; core `src/` models and losses are implemented natively in PyTorch + NumPy + SciPy.

### Offline CPU Smoke Verification
Before running GPU workloads, verify configuration parsing, module imports, split isolation, forward/backward passes, loss computation, and reporting on CPU:

```bash
python scripts/smoke_test.py
```

Expected final line: `AUDIT & SMOKE TEST PASSED ... (10/10 CHECKS SUCCESSFUL)`.

Module-level CPU smoke checks (`--smoke-test`):

```bash
python -m src.train --config configs/baseline_config.yaml --smoke-test
python -m src.ssl_pretraining --config configs/ssl.yaml --smoke-test
python -m src.motion --config configs/motion.yaml --smoke-test
python -m src.pseudo_labels --config configs/pseudo_labels.yaml --smoke-test
python -m src.experiment_runner --config configs/experiments.yaml --mode full_pipeline --label-fraction 10 --smoke-test
```

---

## 3. Dataset Splits & Verified Slice Counts

All experiments use strict patient-level stratification (`train` / `val` / `test` with **zero patient overlap**) across 100 ACDC subjects (`951` 2D+T sequences) preprocessed at `256×256` in-plane resolution, `1.5 × 1.5 mm²` spacing, per-volume z-score intensity normalization (`configs/preprocessing_config.yaml`), and standardized label remapping (`ACDC {0: BG, 1: RV, 2: Myo, 3: LV}` → `Spec {0: BG, 1: LV Cavity, 2: Myocardium, 3: RV Cavity}`).

| Split / Budget (`data/splits/`) | Patients | Labeled ED/ES Slices (`dataset_index.json`) | Unlabeled Cine Frames (`dataset_index.json`) | Unlabeled Pseudo-Label Candidates (`UnlabeledTemporalPseudoDataset`) |
| :--- | :---: | :---: | :---: | :---: |
| **`labeled_10.txt` (10% Train)** | `7` | `128` | `1,659` | `1,595` |
| **`labeled_25.txt` (25% Train)** | `17` | `318` | `4,409` | `4,250` |
| **`labeled_50.txt` (50% Train)** | `35` | `660` | `8,399` | `8,069` |
| **`train_patients.txt` / `labeled_100.txt` (100% Train)** | `70` | `1,324` | `16,515` | `15,860` |
| **`val_patients.txt` (Validation)** | `10` | `180` | `2,431` | — |
| **`test_patients.txt` (Held-Out Test)** | `20` | `398` | `4,503` | — |
| **Total Cohort (`100` Patients)** | **`100`** | **`1,902`** | **`23,449`** | — |

- **Total Preprocessed `.npz` Files (`data/processed/`):** `25,351` (`1,902` labeled ED/ES + `23,449` unlabeled cine, `0` discarded samples).
- **Adjacent Temporal Pairs (`ACDCTemporalDataset`):** `17,177` train pairs, `2,521` validation pairs, and `4,702` held-out test pairs (**`24,400` total adjacent within-slice pairs**).
- **Disk vs. Manuscript Table 1 Reconciliation:** `research_paper/paper.tex` Table 1 reports nominal/rounded labeled slice budgets (`140 / 340 / 700 / 1,392` train and `200` val; `1,990` total), whereas exact on-disk `.npz` indexing (`data/processed/dataset_index.json`, `results/preprocessing/validation_report.json`, and `src.validate_preprocessing`) verifies **`128 / 318 / 660 / 1,324`** labeled train slices, **`180`** validation slices, and **`398`** held-out test slices (identical across both).

---

## 4. Pipeline Architecture & Execution Flow

```
  [Step 1] Acquire, Preprocess & Validate (src.download_acdc, src.preprocess, src.validate_preprocessing)
                                     │
         ┌───────────────────────────┼───────────────────────────┐
         ▼                           ▼                           ▼
  [Step 2] Baselines                  [Step 3] Temporal SSL       [Step 4] Motion Net
  - Supervised U-Net                   (src.ssl_pretraining)        (src.motion)
  - SegFormer / Swin-Unet / TransUNet  └─> ssl_encoder_best.pth     └─> motion_model_best.pth
    (src.train,                            + collapse diagnostic             │
     src.run_reduced_label_baselines)               │                        │
  - MedSAM Zero-Shot & Decoder Tuning               ▼                        │
         │                            [Step 5] Offline Pseudo-Labels ◄───────┘
         │                             (src.pseudo_labels, fraction-specific
         │                              teacher *best* + p_max * A_temp >= 0.90)
         │                                   │
         ▼                                   ▼
  [Step 6] Controlled Fine-Tuning & Ablations (src.experiment_runner)
           Modes: supervised | ssl_finetune | ssl_motion | ssl_pseudo | full_pipeline | full_pipeline_raw
                                     │
                                     ▼
  [Step 7] Held-Out Test Evaluation, Robustness, Complexity & Statistics
           (src.evaluate_test, src.evaluate_robustness, src.benchmark_latency, src.statistical_analysis)
                                     │
                                     ▼
  [Step 8] Tables & Qualitative / Required Visualizations
           (src.aggregate_results, src.visualize_required_figures, src.generate_qualitative_results)
```

---

## 5. Step-by-Step Reproducible Commands

### Step 1: Data Acquisition, Inspection, Preprocessing & Validation

```bash
# 1a. Download ACDC training archive into data/raw/ACDC/training (no CLI arguments)
python -m src.download_acdc

# 1b. Inspect raw NIfTI volumes, spacings, phases & pathology balance (no CLI arguments)
python -m src.dataset_inspector

# 1c. Resample to 256x256 (1.5x1.5 mm²), per-volume z-score, remap labels, write dataset_index.json
python -m src.preprocess --config configs/preprocessing_config.yaml

# 1d. Verify 0 patient overlap, .npz array shapes/finiteness, and temporal pair integrity (no CLI arguments)
python -m src.validate_preprocessing
```

---

### Step 2: Supervised U-Net, Transformer & MedSAM Baselines

#### 2A. Canonical Supervised 2D U-Net & Transformer Baselines (`100%` Labels)

`src.train` reads `configs/baseline_*.yaml` (AdamW, `lr=1e-4`, `weight_decay=1e-5`, cosine schedule, 5 warmup epochs, `epochs=200`, `early_stopping_patience=30`, `batch_size=8`, `AMP=true`) and saves checkpoints to `<logging.checkpoint_dir>/<experiment_name>_best.pth`:

```bash
# Canonical 100% Supervised U-Net (writes checkpoints/baseline_unet_best.pth)
python -m src.train --config configs/baseline_config.yaml --device auto

# 100% SegFormer MiT-B0 (writes checkpoints/baseline_segformer_best.pth; run ID: baseline_segformer_full_20261018)
python -m src.train --config configs/baseline_segformer.yaml --experiment-name baseline_segformer_full_20261018 --device auto

# 100% Swin-Unet Swin-Tiny (writes checkpoints/baseline_swin_unet/baseline_swin_unet_best.pth)
python -m src.train --config configs/baseline_swin_unet.yaml --device auto

# 100% TransUNet R50-ViT-B/16 (writes checkpoints/baseline_transunet_full_best.pth)
python -m src.train --config configs/baseline_transunet.yaml --experiment-name baseline_transunet_full --device auto
```

Supported `src.train` overrides: `--experiment-name`, `--device`, `--seed`, `--epochs`, `--batch-size`, `--lr`, `--resume`, `--smoke-test`.

#### 2B. Reduced-Label Transformer Baselines (`10%, 25%, 50%` Dual-GPU Orchestrator)

Trains all 9 reduced-label runs (`{segformer, swin_unet, transunet}` × `{10, 25, 50}%`, `seed=42`) using exact `data/splits/labeled_{10,25,50}.txt` patient splits with `label_fraction: 1.0` inside temporary per-run configs (guaranteeing zero double-subsampling), then automatically scores each `*_best.pth` on the 20-patient test set via `src.evaluate_test`:

```bash
# Inspect planned GPU schedule, run IDs, and patient split counts without training
python -m src.run_reduced_label_baselines --dry-run

# Launch all 9 runs across 2x Tesla T4 GPUs (checkpoints written to /tmp/reduced_label_ckpts)
python -m src.run_reduced_label_baselines \
  --gpus 0,1 \
  --processed-dir data/processed \
  --checkpoint-root /tmp/reduced_label_ckpts \
  --seed 42
```

Supported flags: `--gpus`, `--device`, `--processed-dir`, `--splits-dir`, `--checkpoint-root`, `--results-dir`, `--log-dir`, `--seed`, `--batch-size`, `--only`, `--dry-run`.

#### 2C. MedSAM Baseline (Zero-Shot & Mask-Decoder Fine-Tuning)

Requires official `medsam_vit_b.pth` (`375 MB`, downloadable from Meta/MedSAM releases into `checkpoints/medsam/medsam_vit_b.pth` or `$MEDSAM_CHECKPOINT`) and training-fitted 5th–95th percentile bounding boxes (`configs/medsam_prior_boxes.json`):

```bash
# Zero-shot frozen MedSAM evaluation on locked 20-patient test set
python -m src.run_medsam_baseline \
  --processed-dir data/processed \
  --test-split data/splits/test_patients.txt \
  --checkpoint-path checkpoints/medsam/medsam_vit_b.pth \
  --output-dir results/baselines/medsam_zero_shot \
  --device cuda

# Mask-decoder fine-tuning (requires CUDA; image_encoder & prompt_encoder stay frozen; val-only selection)
python -m src.train_medsam_finetune \
  --data data/processed \
  --checkpoint checkpoints/medsam/medsam_vit_b.pth \
  --output results/experiments/medsam_finetune \
  --epochs 15
```

`src.run_medsam_baseline` flags: `--processed-dir`, `--test-split`, `--output-dir`, `--device`, `--checkpoint-path`, `--batch-size`, `--max-slices`.  
`src.train_medsam_finetune` flags: `--data`, `--checkpoint`, `--output`, `--epochs`, `--max-train-batches`, `--max-val-batches` (writes `checkpoints/initial_decoder.pt`, `checkpoints/best_decoder.pt`, `logs/history.json`, and `run_config.json`).

---

### Step 3: Motion-Guided Self-Supervised Pretraining (`SSL`)

Pretrains the shared `SegmentationUNet` encoder via `50%` `16×16` masked image reconstruction (`L1`) + adjacent-frame temporal representation consistency ($\lambda_{\text{temporal}} = 0.1$) over `17,177` unlabeled/cine training pairs for `100` epochs (`batch_size=16`, AdamW `lr=1e-4`):

```bash
python -m src.ssl_pretraining --config configs/ssl.yaml --device auto
```

- **CLI flags:** `--config`, `--device`, `--smoke-test`, `--resume` (e.g., `checkpoints/ssl/ssl_latest.pth`), `--epochs`, `--batch-size`, `--lr`.
- **Outputs:** `checkpoints/ssl/ssl_best.pth`, `checkpoints/ssl/ssl_encoder_best.pth` (loaded downstream by Step 6), `checkpoints/ssl/ssl_latest.pth`, `checkpoints/ssl/ssl_encoder_latest.pth`, `checkpoints/ssl/ssl_final.pth`, and `results/ssl/ssl_history.json`.

#### Optional Read-Only SSL Collapse Diagnostic
Verifies pre- vs. post-projection embedding feature variance (`ssl_best.pth`, non-modifying, CPU/GPU):

```bash
python ssl_collapse_diagnostic.py
```

---

### Step 4: Cardiac Motion Estimation Training (`SimpleFlowNet`)

Trains `SimpleFlowNet` (`117,490` parameters) for `50` epochs (`batch_size=16`, AdamW `lr=1e-4`) using unsupervised photometric L1 warping loss + spatial flow smoothness regularization ($\gamma_{\text{smooth}} = 0.1$):

```bash
python -m src.motion --config configs/motion.yaml --device auto
```

- **CLI flags:** `--config`, `--device`, `--smoke-test`, `--resume` (`checkpoints/motion/motion_latest.pth` or `checkpoints/motion/motion_best_resume.pth`), `--epochs`, `--batch-size`.
- **Outputs:** `checkpoints/motion/motion_model_best.pth` (weights-only `state_dict` used in Steps 5–6), `checkpoints/motion/motion_best_resume.pth`, `checkpoints/motion/motion_latest.pth`, and `results/motion/motion_history.json`.

---

### Step 5: Confidence-Filtered Offline Pseudo-Label Generation

Generates temporally verified pseudo-labels for unlabeled intermediate cine slices (excluding ED/ES ground-truth frames) using a teacher segmentation checkpoint trained **strictly at the matching label fraction** plus the trained `SimpleFlowNet` motion estimator (`checkpoints/motion/motion_model_best.pth`).

#### Active Filtering Logic (`src/pseudo_labels.py` & `configs/pseudo_labels.yaml`)
1. **Confidence Metric:** Active config uses `confidence_metric: "max_probability"` ($p_{\max}(x) = \max_c P(y = c \mid x)$).
2. **Temporal Warping Modulation:** `use_temporal_consistency: true` warps frame $t$ probabilities to $t+1$ via frozen `SimpleFlowNet` and multiplies confidence by spatial cosine agreement $A_{\text{temp}}$:
   $$\text{Score}(x) = p_{\max}(x) \cdot A_{\text{temp}}(x) \ge 0.90$$
   *(Note: `entropy_threshold: 0.25` in `configs/pseudo_labels.yaml` only activates when `confidence_metric` is changed to `"entropy"` or `"hybrid"`.)*
3. **Foreground Area Gate & Masking:** Uncertain pixels below `0.90` and slices with `< 30` accepted foreground pixels (`min_foreground_pixels: 30`) are masked with `ignore_index: -1` during downstream Cross-Entropy training.
4. **Fraction-Isolated Output Paths:** Saved cleanly per fraction under `results/pseudo_labels/{label_fraction}pct/` (`labels/*.npz`, `pseudo_label_index.json`, `pseudo_label_metadata.json`). At `100%`, this produces **`15,860`** intermediate cine slices (**`98.50%`** accepted pixels, **`1.50%`** boundary pixels masked as `-1`).

```bash
# Example: 100% pseudo-label pool using matching 100% supervised teacher
python -m src.pseudo_labels \
  --config configs/pseudo_labels.yaml \
  --label-fraction 100 \
  --teacher-checkpoint checkpoints/experiments/supervised_100pct_seed42/supervised_100pct_seed42_best.pth \
  --device auto

# Example: 10% pseudo-label pool (must use 10%-trained teacher to avoid label leakage)
python -m src.pseudo_labels \
  --config configs/pseudo_labels.yaml \
  --label-fraction 10 \
  --teacher-checkpoint checkpoints/experiments/supervised_10pct_seed42/supervised_10pct_seed42_best.pth \
  --device auto
```

Supported CLI flags: `--config`, `--device`, `--smoke-test`, `--threshold`, `--teacher-checkpoint`, `--label-fraction` (`10`, `25`, `50`, `100`; required for non-smoke runs).

---

### Step 6: Controlled Fine-Tuning & Component Ablations (`src.experiment_runner`)

Fine-tunes `SegmentationUNet` (`lr_decoder=1e-4`, `lr_encoder=1e-5` after `5` encoder-freeze warmup epochs, `epochs=200`, `early_stopping_patience=30`, `batch_size=8`, $\lambda_{\text{motion}}=0.1$, $\lambda_{\text{pseudo}}=0.25$) with automatic `configs/experiments.yaml` dependency injection and patient-split leakage validation:

```bash
# Supervised U-Net baselines across 10%, 25%, 50%, 100% (used as Step 5 teachers & matched baselines)
for frac in 10 25 50 100; do
  python -m src.experiment_runner --config configs/experiments.yaml --mode supervised --label-fraction $frac --seed 42 --device auto
done

# Proposed CineMo-Net (full_pipeline) across 10%, 25%, 50%, 100%
for frac in 10 25 50 100; do
  python -m src.experiment_runner --config configs/experiments.yaml --mode full_pipeline --label-fraction $frac --seed 42 --device auto
done

# Component-wise ablations at 100% labels
python -m src.experiment_runner --config configs/experiments.yaml --mode ssl_finetune      --label-fraction 100 --seed 42 --device auto
python -m src.experiment_runner --config configs/experiments.yaml --mode ssl_motion        --label-fraction 100 --seed 42 --device auto
python -m src.experiment_runner --config configs/experiments.yaml --mode ssl_pseudo        --label-fraction 100 --seed 42 --device auto
python -m src.experiment_runner --config configs/experiments.yaml --mode full_pipeline_raw --label-fraction 100 --seed 42 --device auto
```

- **All `--mode` choices:** `supervised`, `ssl_finetune`, `ssl_motion`, `ssl_pseudo`, `full_pipeline` (`ssl_motion_pseudo` alias), and `full_pipeline_raw` (uses unfiltered teacher pseudo-labels).
- **Safe Resume (`--resume` & `--allow-legacy-resume`):** Passing `--resume checkpoints/experiments/<run_id>/<run_id>_latest.pth` validates matching `experiment_name`, `mode`, and `label_fraction` before restoring state, failing closed on mismatch. Only pass `--allow-legacy-resume` if resuming an older checkpoint without embedded provenance metadata.
- **Other flags:** `--ssl-checkpoint`, `--run-id`, `--epochs`, `--batch-size`, `--smoke-test`.

---

### Step 7: Held-Out Test Evaluation, Perturbation Robustness, Latency & Statistical Tests

All test scoring runs **once** on the canonical `20`-patient unseen test split (`398` slices) at physical voxel spacing `(1.5, 1.5)` mm using saved `*_best.pth` checkpoints only.

```bash
# 7a. Evaluate all 5 Full Pipeline production runs (full_pipeline_{10,25,50,100}pct_seed42 + full_pipeline_raw_100pct_seed42)
python -m src.evaluate_test --all --device auto

# 7b. Evaluate an individual experiment or ablation run
python -m src.evaluate_test --run-id ssl_pseudo_100pct_seed42 --checkpoint-path checkpoints/experiments/ssl_pseudo_100pct_seed42/ssl_pseudo_100pct_seed42_best.pth --label-fraction 100 --seed 42

# 7c. Evaluate a train.py baseline checkpoint (requires --checkpoint-path, --label-fraction, --seed)
python -m src.evaluate_test \
  --config configs/baseline_transunet.yaml \
  --run-id baseline_transunet_full \
  --checkpoint-path checkpoints/baseline_transunet_full_best.pth \
  --label-fraction 100 --seed 42 --device auto

# 7d. Test-time perturbation robustness (clean, Gaussian noise std=0.05/0.10, intensity scale 0.9x/1.1x)
python -m src.evaluate_robustness --all --write-table --device auto

# 7e. Model complexity & synchronized single-slice latency benchmark (20 warmup, 100 iters)
python -m src.benchmark_latency --device cuda --warmup 20 --iters 100

# 7f. Paired two-sided Wilcoxon signed-rank tests + Holm-Bonferroni correction (n=20 matched patients)
python -m src.statistical_analysis \
  --experiments-dir results/experiments \
  --output-dir results/tables \
  --canonical-split data/splits/test_patients.txt \
  --alpha 0.05
```

---

### Step 8: Table Aggregation, Required Diagnostics & Qualitative Figures

```bash
# 8a. Aggregate registry results into CSV/MD summary tables & overview plots
python -m src.aggregate_results \
  --registry results/experiments/experiment_registry.json \
  --output-dir results/tables \
  --figures-dir results/figures \
  --generate-plots

# 8b. Generate Section 16 diagnostic figures (results/figures/required/*.png)
python -m src.visualize_required_figures --all --device auto --seed 42

# 8c. Qualitative predictions across Full Pipeline runs + Supervised vs. SSL comparison
python -m src.generate_qualitative_results --all --compare-supervised --failure-cases --device auto

# 8d. 8-column qualitative benchmark grid (Input MRI | GT | U-Net | SegFormer | Swin-Unet | TransUNet | MedSAM | CineMo-Net)
python -m src.generate_qualitative_results \
  --compare-all-baselines \
  --compare-patients patient007 patient049 \
  --medsam-checkpoint checkpoints/medsam/medsam_vit_b.pth \
  --medsam-decoder-checkpoint results/experiments/medsam_finetune/checkpoints/best_decoder.pt \
  --device auto
```

Root helper scripts also exist for regenerating publication tables (`python update_verified_tables.py`) and PDF plots (`python generate_paper_figures.py`); finalized manuscript figures and tables live under `research_paper/`.

---

## 6. Checkpoint Flow & Dependency Matrix

| Stage | Script (`python -m`) | Primary Output Checkpoint(s) | Downstream Consumer(s) | Resume Checkpoint Flag |
| :--- | :--- | :--- | :--- | :--- |
| **SSL Pretraining** | `src.ssl_pretraining` | `checkpoints/ssl/ssl_encoder_best.pth`, `ssl_best.pth` | `src.experiment_runner`, `ssl_collapse_diagnostic.py` | `--resume checkpoints/ssl/ssl_latest.pth` |
| **Motion Net** | `src.motion` | `checkpoints/motion/motion_model_best.pth` | `src.pseudo_labels`, `src.experiment_runner`, `src.visualize_required_figures` | `--resume checkpoints/motion/motion_latest.pth` |
| **Teachers (`train.py` / Supervised)** | `src.experiment_runner` / `src.train` | `checkpoints/experiments/supervised_{frac}pct_seed42/*_best.pth` | `src.pseudo_labels` (`--teacher-checkpoint`) | `--resume .../{run_id}_latest.pth` |
| **Transformers (100%)** | `src.train` | `checkpoints/<exp>_best.pth` (`checkpoints/baseline_swin_unet/*_best.pth`) | `src.evaluate_test --checkpoint-path`, `src.generate_qualitative_results` | `--resume checkpoints/<exp>_latest.pth` |
| **Transformers (10/25/50%)** | `src.run_reduced_label_baselines` | `<checkpoint_root>/<run_id>/<run_id>_best.pth` | Auto-evaluated via `src.evaluate_test` | Re-run with `--only <run_id>` |
| **MedSAM Decoder Tuning** | `src.train_medsam_finetune` | `<output>/checkpoints/best_decoder.pt` | `src.generate_qualitative_results --medsam-decoder-checkpoint` | Fixed epoch schedule from pretrained `medsam_vit_b.pth` |
| **Fine-Tuning / Ablations** | `src.experiment_runner` | `checkpoints/experiments/<run_id>/<run_id>_best.pth` | `src.evaluate_test`, `src.evaluate_robustness`, `src.benchmark_latency`, `src.generate_qualitative_results` | `--resume checkpoints/experiments/<run_id>/<run_id>_latest.pth` |

---

## 7. Executed Ablation & Experiment Coverage Matrix

### Component-Wise Ablation Study (100% Labels, 20 Test Patients / 398 Slices, Seed 42)

| Variant | Base | SSL | Motion | Pseudo | Filter | Mean Dice | LV Dice | MYO Dice | RV Dice | HD95 (mm) | Run / Config Mode |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **1. Baseline Only** | ✓ | — | — | — | — | **0.8064** | 0.8644 | 0.7992 | 0.7554 | **6.23** | `supervised` (`baseline_unet`) |
| **2. + SSL** | ✓ | ✓ | — | — | — | **0.7898** | 0.8507 | 0.7838 | 0.7348 | **8.42** | `ssl_finetune_100pct_seed42` |
| **3. + Motion** | ✓ | ✓ | ✓ | — | — | **0.7723** | 0.8441 | 0.7855 | 0.6871 | **10.34** | `ssl_motion_100pct_seed42` |
| **4. + Pseudo-Labels (Unfiltered)** | ✓ | ✓ | ✓ | ✓ | — | **0.7868** | 0.8530 | 0.7961 | 0.7113 | **9.19** | `full_pipeline_raw_100pct_seed42` |
| **Alt. SSL + Filtered Pseudo** | ✓ | ✓ | — | ✓ | ✓ | **0.7941** | 0.8507 | 0.7888 | 0.7428 | **7.17** | `ssl_pseudo_100pct_seed42` |
| **5. + Conf Filter (Full CineMo-Net)** | ✓ | ✓ | ✓ | ✓ | ✓ | **0.8295** | 0.8898 | 0.8215 | 0.7773 | **3.26** | `full_pipeline_100pct_seed42` |

### Executed vs. Optional Matrix Across Label Budgets

| Experiment / Architecture | 10% | 25% | 50% | 100% | Seed(s) & Execution Status |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **CineMo-Net (`full_pipeline`)** | `0.6786` | `0.7316` | `0.7547` | **`0.8295`** (`3.26 mm`) | **Executed** (`seed=42`); multi-seed `123`, `456`: **Optional / Not Executed** |
| **Supervised U-Net (`supervised` / `baseline_unet`)** | `0.5807` | `0.6608` | `0.7293` | `0.8064` (`6.23 mm`) | **Executed** (`seed=42`); multi-seed `123`, `456`: **Optional / Not Executed** |
| **Ablations (`ssl_finetune`, `ssl_motion`, `ssl_pseudo`, `full_pipeline_raw`)** | — | — | — | `0.7898 / 0.7723 / 0.7941 / 0.7868` | **Executed at 100%** (`seed=42`); reduced fractions (`10/25/50%`): **Optional / Not Executed** |
| **TransUNet (`R50–ViT-B/16`)** | `0.6936` | `0.7925` | `0.8192` | `0.8189` (`3.70 mm`) | **Executed** across all 4 label fractions (`seed=42`) |
| **SegFormer (`MiT-B0`)** | `0.7095` | `0.7584` | `0.7966` | `0.8038` (`3.77 mm`) | **Executed** across all 4 label fractions (`seed=42`) |
| **Swin-Unet (`Swin-Tiny`)** | `0.6633` | `0.7557` | `0.7988` | `0.7994` (`4.25 mm`) | **Executed** across all 4 label fractions (`seed=42`) |
| **MedSAM (Fine-Tuned Decoder)** | `0.3382` | `0.3838` | `0.4398` | `0.4897` (`20.94 mm`) | **Executed** across all 4 budgets + zero-shot benchmark |
| **Test-Time Robustness (`evaluate_robustness`)** | — | — | — | Evaluated | **Executed** on `supervised_100pct_seed42` & `full_pipeline_100pct_seed42` (`seed=42`) |
| **Paired Statistical Tests (`statistical_analysis`)** | ✓ | ✓ | ✓ | ✓ | **Executed** (`n=20` matched patients, Wilcoxon + Holm–Bonferroni across all 4 families) |

---

## 8. Expected Directory & Output Structure

```text
motion_guided_ssl_project/
├── configs/
│   ├── base_config.yaml, baseline_config.yaml
│   ├── baseline_segformer.yaml, baseline_swin_unet.yaml, baseline_transunet.yaml
│   ├── preprocessing_config.yaml, ssl.yaml, motion.yaml, pseudo_labels.yaml
│   ├── experiments.yaml, hd95_audit_medpy.yaml, nntransunet_config.yaml
│   ├── medsam_prior_boxes.json
├── data/
│   ├── raw/ACDC/
│   ├── processed/                            # 25,351 .npz slices + dataset_index.json (or Kaggle symlink)
│   └── splits/                               # train_patients.txt, val_patients.txt, test_patients.txt, labeled_{10,25,50,100}.txt
├── checkpoints/                              # Runtime outputs (large binaries stored externally)
│   ├── ssl/                                  # ssl_best.pth, ssl_encoder_best.pth, ssl_latest.pth, ssl_encoder_latest.pth
│   ├── motion/                               # motion_model_best.pth, motion_best_resume.pth, motion_latest.pth
│   ├── baseline_swin_unet/                   # baseline_swin_unet_best.pth
│   ├── medsam/                               # medsam_vit_b.pth (external download)
│   └── experiments/<run_id>/                 # <run_id>_best.pth, <run_id>_latest.pth, <run_id>_history.json
├── results/
│   ├── baselines/medsam_zero_shot/           # medsam_zeroshot_metrics.json, summary.csv
│   ├── calibration/unet_calibration_100pct_seed42/
│   ├── experiments/
│   │   ├── experiment_registry.json
│   │   ├── baseline_{segformer,swin_unet,transunet}_{10,25,50}pct_seed42/test_metrics.json
│   │   ├── baseline_segformer_full_20261018/, baseline_swin_unet/, baseline_transunet_full/
│   │   ├── supervised_{10,25,50,100}pct_seed42/
│   │   ├── full_pipeline_{10,25,50,100}pct_seed42/   # metadata.json, summary.json, test_metrics.json, robustness_metrics.json
│   │   ├── full_pipeline_raw_100pct_seed42/
│   │   └── ssl_{finetune,motion,pseudo}_100pct_seed42/
│   ├── figures/
│   │   ├── required/                         # fig_cine_motion.png, fig_motion_flow.png, fig_pseudo_filtering.png, fig_training_curves.png
│   │   ├── qualitative/                      # fig_all_baselines_comparison.png, fig_baseline_vs_ssl.png, fig_failure_cases.png, *_qualitative.png
│   │   └── *.png                             # ablation_comparison.png, label_efficiency_curves.png, etc.
│   ├── preprocessing/                        # preprocessing_summary.json, validation_report.json
│   ├── pseudo_labels/                        # {10,25,50,100}pct/{labels/*.npz,pseudo_label_index.json,pseudo_label_metadata.json} (runtime)
│   ├── ssl/                                  # ssl_history.json (runtime)
│   └── tables/                               # main_segmentation_table, label_efficiency_table, ablation_table,
│                                             # pseudo_label_analysis, robustness_table, medsam_matched_comparison, statistical_tests
└── research_paper/                           # Synchronized LaTeX manuscript (paper.tex), Word report, Overleaf zip & paper figures
```

---

## 9. Troubleshooting Quick Reference

| Issue | Resolution |
| :--- | :--- |
| **`ImportError` or `ssl` module conflict when running scripts** | Run via `python -m src.<module>` from the repository root instead of `python src/<script>.py`. |
| **Kaggle `Path.glob` finds `0` `.npz` files under symlinked `data/processed`** | Ensure symlink points directly to the directory containing `.npz` + `dataset_index.json`; `src.validate_preprocessing` resolves symlinks automatically via `.resolve()`. |
| **`medpy` installation error on macOS / Python 3.11+** | Core pipeline works automatically via `_fallback_hd95` in `src/metrics.py`; run final HD95 mm test evaluation on Linux/Kaggle with `medpy` installed. |
| **CUDA Out-of-Memory (OOM) on large transformers (`Swin-Unet`, `TransUNet`)** | Reduce batch size via `--batch-size 4` (for `src.train` / `src.run_reduced_label_baselines`); keep `mixed_precision: true`. |
| **`src.evaluate_test` refuses a checkpoint** | Pass a `*_best.pth` file; for non-production runs (e.g., `src.train` baselines or ablations), pass explicit `--checkpoint-path`, `--label-fraction`, and `--seed`. |
| **`src.experiment_runner --resume` raises provenance mismatch** | Verify `--run-id`, `--mode`, and `--label-fraction` match the saved `_latest.pth` checkpoint (only use `--allow-legacy-resume` for un-tagged historical checkpoints). |
| **Kaggle `/kaggle/working` disk limit exceeded by transformer checkpoints** | Pass `--checkpoint-root /tmp/reduced_label_ckpts` to `src.run_reduced_label_baselines` so only compact `test_metrics.json` and logs stay in persistent outputs. |
