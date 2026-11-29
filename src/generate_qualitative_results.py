"""Qualitative-only test-set visualization for Full Pipeline runs.

Inference-only script: loads the existing production *_best.pth checkpoints,
runs a single forward pass on a small deterministic subset of the fixed
20-patient TEST split, and saves MRI / Ground Truth / Prediction / Overlay
figures. It performs no training, no metric computation, no checkpoint
selection, and never writes to results/experiments/, results/tables/,
checkpoints/, or data/splits/.

Usage:
    python -m src.generate_qualitative_results --all --device cuda
    python -m src.generate_qualitative_results --run-id full_pipeline_10pct_seed42 --device cuda
    python -m src.generate_qualitative_results --compare-all-baselines --device cuda
"""

import argparse
import copy
import os
import sys
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader
from tqdm import tqdm

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.dataset import ACDCSegDataset, get_val_transforms
from src.evaluate_test import (
    CANONICAL_TEST_SPLIT as _EVAL_CANONICAL_TEST_SPLIT,
    LEGACY_ALLOWLIST_RUN_IDS,
    PRODUCTION_RUN_IDS,
    VOXEL_SPACING,
    _read_cohort_ids,
    build_model_from_config,
    parse_run_id,
    resolve_checkpoint as resolve_test_checkpoint,
    resolve_fraction_seed,
    validate_safe_run_id,
)
from src.medsam_baseline import (
    DEFAULT_CHECKPOINT_ENV as MEDSAM_CHECKPOINT_ENV,
    build_medsam,
    default_checkpoint_path as default_medsam_checkpoint_path,
)
from src.metrics import compute_metrics_batch, compute_patient_level_metrics

CANONICAL_TEST_SPLIT = _EVAL_CANONICAL_TEST_SPLIT

LEGACY_QUALITATIVE_ALLOWLIST = (
    tuple(PRODUCTION_RUN_IDS)
    + tuple(LEGACY_ALLOWLIST_RUN_IDS)
    + ("supervised_100pct_seed42",)
)
# Keep backward-compatible alias for any external callers/tests.
LEGACY_SUPERVISED_QUALITATIVE_ALLOWLIST = LEGACY_QUALITATIVE_ALLOWLIST

# Discrete mask colors: 0 background (black), 1 LV red, 2 myocardium green, 3 RV blue.
MASK_CMAP = ListedColormap(["black", "#e41a1c", "#4daf4a", "#377eb8"])

# Discrete overlay palette for --compare-all-baselines matching Figure 6:
# 0 background (black), 1 LV cavity red, 2 myocardium green, 3 RV cavity blue.
COMPARE_CLASS_PALETTE = ("#000000", "#E41A1C", "#2CA02C", "#1F77B4")
COMPARE_MASK_CMAP = ListedColormap(list(COMPARE_CLASS_PALETTE))
CLASS_LEGEND_ITEMS: Tuple[Tuple[str, str], ...] = (
    ("LV Cavity (1)", "#E41A1C"),
    ("Myocardium (2)", "#2CA02C"),
    ("RV Cavity (3)", "#1F77B4"),
)

# Deterministic example selection: sorted patient IDs at these positions,
# and the median foreground-bearing labeled slice per patient.
EXAMPLE_PATIENT_POSITIONS = (0, 10)


@dataclass(frozen=True)
class BaselineComparisonSpec:
    """Specification for one trained 100%-label model in --compare-all-baselines."""

    key: str
    header: str
    config_path: Optional[str]
    expected_architecture: str
    allowed_run_ids: Tuple[str, ...]
    allowed_prefixes: Tuple[str, ...]
    candidate_relpaths: Tuple[str, ...]
    override_flag: str
    allow_legacy_canonical: bool = False


ALL_BASELINES_SPECS: Tuple[BaselineComparisonSpec, ...] = (
    BaselineComparisonSpec(
        key="supervised_unet",
        header="Supervised U-Net",
        config_path=None,
        expected_architecture="2d_unet",
        allowed_run_ids=("supervised_100pct_seed42", "baseline_unet"),
        allowed_prefixes=("supervised_100pct_", "baseline_unet"),
        candidate_relpaths=(
            "supervised_100pct_seed42/supervised_100pct_seed42_best.pth",
            "baseline_unet/baseline_unet_best.pth",
            "baseline_unet_best.pth",
        ),
        override_flag="--supervised-checkpoint",
        allow_legacy_canonical=True,
    ),
    BaselineComparisonSpec(
        key="segformer",
        header="SegFormer",
        config_path="configs/baseline_segformer.yaml",
        expected_architecture="segformer",
        allowed_run_ids=(
            "baseline_segformer_full_20261018",
            "baseline_segformer_full",
            "baseline_segformer",
        ),
        allowed_prefixes=("baseline_segformer", "segformer"),
        candidate_relpaths=(
            "baseline_segformer_full_20261018/baseline_segformer_full_20261018_best.pth",
            "baseline_segformer_full/baseline_segformer_full_best.pth",
            "baseline_segformer/baseline_segformer_best.pth",
            "baseline_segformer_best.pth",
        ),
        override_flag="--segformer-checkpoint",
    ),
    BaselineComparisonSpec(
        key="swin_unet",
        header="Swin-Unet",
        config_path="configs/baseline_swin_unet.yaml",
        expected_architecture="swin_unet",
        allowed_run_ids=("baseline_swin_unet", "baseline_swin_unet_full"),
        allowed_prefixes=("baseline_swin_unet", "swin_unet"),
        candidate_relpaths=(
            "baseline_swin_unet/baseline_swin_unet_best.pth",
            "baseline_swin_unet_full/baseline_swin_unet_full_best.pth",
            "baseline_swin_unet_best.pth",
        ),
        override_flag="--swin-unet-checkpoint",
    ),
    BaselineComparisonSpec(
        key="transunet",
        header="TransUNet",
        config_path="configs/baseline_transunet.yaml",
        expected_architecture="transunet",
        allowed_run_ids=(
            "baseline_transunet_full",
            "baseline_transunet",
            "transunet_full",
        ),
        allowed_prefixes=("baseline_transunet", "transunet"),
        candidate_relpaths=(
            "transunet_full/baseline_transunet_full_best.pth",
            "baseline_transunet_full/baseline_transunet_full_best.pth",
            "baseline_transunet/baseline_transunet_best.pth",
            "baseline_transunet_best.pth",
        ),
        override_flag="--transunet-checkpoint",
    ),
    BaselineComparisonSpec(
        key="cinemo_net",
        header="CineMo-Net",
        config_path=None,
        expected_architecture="2d_unet",
        allowed_run_ids=("full_pipeline_100pct_seed42",),
        allowed_prefixes=("full_pipeline_100pct_seed42",),
        candidate_relpaths=(
            "full_pipeline_100pct_seed42/full_pipeline_100pct_seed42_best.pth",
        ),
        override_flag="--cinemo-checkpoint",
        allow_legacy_canonical=True,
    ),
)


def resolve_checkpoint(
    run_id: str,
    checkpoint_dir: str = "checkpoints/experiments",
    checkpoint_path_override: Optional[str] = None,
) -> Path:
    """Return the checkpoint path for a run.

    Delegates to the shared evaluator resolver so both scripts accept the
    same layouts: the experiments ``<run_id>/<run_id>_best.pth`` layout by
    default, or an explicit ``*_best.pth`` file (e.g. train.py layout).
    """
    return resolve_test_checkpoint(run_id, checkpoint_dir, checkpoint_path_override)


def load_production_model(
    run_id: str, config: dict, device: torch.device,
    checkpoint_dir: str = "checkpoints/experiments",
    checkpoint_path_override: Optional[str] = None,
) -> torch.nn.Module:
    """Load a production or legacy-allowlisted checkpoint without modifying it."""
    checkpoint_path = resolve_checkpoint(run_id, checkpoint_dir, checkpoint_path_override)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    provenance = checkpoint.get("experiment_name")
    canonical_suffix = ("checkpoints", "experiments", run_id, f"{run_id}_best.pth")
    configured_canonical = (Path(checkpoint_dir) / run_id / f"{run_id}_best.pth").resolve()
    matches_canonical_layout = (
        checkpoint_path.resolve() == configured_canonical
        or checkpoint_path.resolve().parts[-4:] == canonical_suffix
    )
    if provenance is None:
        if run_id in LEGACY_QUALITATIVE_ALLOWLIST and matches_canonical_layout:
            print(
                f"Note: Allowing legacy checkpoint without 'experiment_name' "
                f"for allowlisted run '{run_id}': {checkpoint_path}"
            )
        else:
            raise ValueError(
                f"Refusing {checkpoint_path}: checkpoint provenance "
                f"'{provenance}' does not match requested run '{run_id}'. "
                "Only the run's own *_best.pth checkpoint may be visualized."
            )
    elif str(provenance) != run_id:
        raise ValueError(
            f"Refusing {checkpoint_path}: checkpoint provenance "
            f"'{provenance}' does not match requested run '{run_id}'. "
            "Only the run's own *_best.pth checkpoint may be visualized."
        )
    model = build_model_from_config(config, device)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    return model.eval()


def _verify_canonical_cohort(dataset: ACDCSegDataset) -> None:
    """Ensure qualitative/failure figures operate only on the fixed 20-patient test split."""
    expected_cohort = _read_cohort_ids(CANONICAL_TEST_SPLIT)
    evaluated_cohort = set(dataset.get_patient_ids())
    if evaluated_cohort != expected_cohort:
        raise ValueError(
            f"Evaluated test cohort ({len(evaluated_cohort)} patients) does not match "
            f"canonical split {CANONICAL_TEST_SPLIT} ({len(expected_cohort)} patients)."
        )


def _compute_slice_dice(pred: np.ndarray, gt: np.ndarray) -> float:
    """Compute unweighted foreground Mean Dice for a single slice."""
    res = compute_metrics_batch(
        np.expand_dims(pred, axis=0),
        np.expand_dims(gt, axis=0),
        patient_ids=["slice"],
        voxel_spacing=VOXEL_SPACING,
        compute_hd=False,
    )
    return float(res["per_sample"][0]["Mean_Dice"])


def _build_error_overlay(gt: np.ndarray, pred: np.ndarray) -> np.ndarray:
    """Return an RGB image highlighting TP (green), FP (red), and FN (cyan) foreground pixels."""
    gt_fg = gt > 0
    pred_fg = pred > 0
    rgb = np.zeros((*gt.shape, 3), dtype=np.float32)
    tp = gt_fg & pred_fg & (gt == pred)
    fp = pred_fg & (~gt_fg)
    fn = gt_fg & (~pred_fg)
    miscls = gt_fg & pred_fg & (gt != pred)
    rgb[tp] = [0.20, 0.78, 0.35]     # green: exact foreground match
    rgb[fp] = [0.92, 0.22, 0.22]     # red: false positive
    rgb[fn] = [0.15, 0.75, 0.95]     # cyan: missed ground-truth foreground
    rgb[miscls] = [0.95, 0.75, 0.10] # amber: class confusion within foreground
    return rgb


def _median_foreground_index(dataset: ACDCSegDataset, indices: Sequence[int]) -> int:
    """Return the median foreground-bearing slice index from ``indices``."""
    ordered = sorted(indices, key=lambda i: int(dataset[i]["slice_idx"]))
    fg = [i for i in ordered if bool((dataset[i]["mask"] > 0).any())]
    pool = fg if fg else ordered
    return pool[len(pool) // 2]


def select_examples(dataset: ACDCSegDataset) -> list:
    """Deterministically pick 2 patients x median foreground slice.

    Selection uses only patient/slice ordering and foreground presence —
    never test metrics or prediction quality.
    """
    patient_ids = sorted(dataset.get_patient_ids())
    if not patient_ids:
        return []
    if len(patient_ids) >= max(EXAMPLE_PATIENT_POSITIONS) + 1:
        chosen_pids = [patient_ids[i] for i in EXAMPLE_PATIENT_POSITIONS]
    else:
        chosen_pids = list(dict.fromkeys([patient_ids[0], patient_ids[-1]]))
    by_patient = {}
    for idx in range(len(dataset)):
        sample = dataset[idx]
        by_patient.setdefault(str(sample["patient_id"]), []).append(idx)
    return [_median_foreground_index(dataset, by_patient[pid]) for pid in chosen_pids]


def _select_patient_ed_es_pair(
    dataset: ACDCSegDataset,
    patient_indices: Sequence[int],
) -> List[int]:
    """Select one mid-ventricular ED slice and one mid-ventricular ES slice for a patient."""
    ed_indices: List[int] = []
    es_indices: List[int] = []
    by_slice_phase: Dict[Tuple[int, str], int] = {}

    for i in patient_indices:
        sample = dataset[i]
        phase = str(sample.get("phase", "")).strip().upper()
        s_idx = int(sample["slice_idx"])
        if phase == "ED":
            ed_indices.append(i)
            by_slice_phase[(s_idx, "ED")] = i
        elif phase == "ES":
            es_indices.append(i)
            by_slice_phase[(s_idx, "ES")] = i

    if not ed_indices or not es_indices:
        # Fallback if phase metadata is absent: group by lowest vs highest frame_idx.
        frames = sorted({int(dataset[i]["frame_idx"]) for i in patient_indices})
        if len(frames) >= 2:
            ed_frame, es_frame = frames[0], frames[-1]
            ed_indices = [i for i in patient_indices if int(dataset[i]["frame_idx"]) == ed_frame]
            es_indices = [i for i in patient_indices if int(dataset[i]["frame_idx"]) == es_frame]
            by_slice_phase = {}
            for i in ed_indices:
                by_slice_phase[(int(dataset[i]["slice_idx"]), "ED")] = i
            for i in es_indices:
                by_slice_phase[(int(dataset[i]["slice_idx"]), "ES")] = i

    if ed_indices and es_indices:
        common_fg_slices = sorted(
            s_idx
            for s_idx in (
                {int(dataset[i]["slice_idx"]) for i in ed_indices}
                & {int(dataset[i]["slice_idx"]) for i in es_indices}
            )
            if bool((dataset[by_slice_phase[(s_idx, "ED")]]["mask"] > 0).any())
            and bool((dataset[by_slice_phase[(s_idx, "ES")]]["mask"] > 0).any())
        )
        if common_fg_slices:
            mid_slice = common_fg_slices[len(common_fg_slices) // 2]
            return [by_slice_phase[(mid_slice, "ED")], by_slice_phase[(mid_slice, "ES")]]
        return [
            _median_foreground_index(dataset, ed_indices),
            _median_foreground_index(dataset, es_indices),
        ]

    return [_median_foreground_index(dataset, patient_indices)]


def select_compare_examples(
    dataset: ACDCSegDataset,
    patient_ids: Optional[Sequence[str]] = None,
) -> List[int]:
    """Select paired mid-ventricular ED and ES test slices for --compare-all-baselines."""
    by_patient: Dict[str, List[int]] = {}
    for idx in range(len(dataset)):
        sample = dataset[idx]
        by_patient.setdefault(str(sample["patient_id"]), []).append(idx)

    if not patient_ids:
        sorted_pids = sorted(by_patient)
        if not sorted_pids:
            return []
        if len(sorted_pids) >= max(EXAMPLE_PATIENT_POSITIONS) + 1:
            chosen_pids = [sorted_pids[i] for i in EXAMPLE_PATIENT_POSITIONS]
        else:
            chosen_pids = list(dict.fromkeys([sorted_pids[0], sorted_pids[-1]]))
    else:
        missing = [pid for pid in patient_ids if pid not in by_patient]
        if missing:
            raise ValueError(
                f"Requested patient ID(s) not found in test dataset: {missing}. "
                f"Available: {sorted(by_patient)}"
            )
        chosen_pids = list(patient_ids)

    selected: List[int] = []
    for pid in chosen_pids:
        selected.extend(_select_patient_ed_es_pair(dataset, by_patient[pid]))
    return selected


@torch.no_grad()
def predict_indices(
    model: torch.nn.Module, dataset: ACDCSegDataset, indices: list, device: torch.device
) -> dict:
    """Run inference for the selected sample indices (no gradients)."""
    loader = DataLoader(dataset, batch_size=8, shuffle=False, num_workers=0)
    wanted = set(indices)
    preds = {}
    for batch_idx, batch in enumerate(loader):
        base = batch_idx * loader.batch_size
        images = batch["image"].to(device)
        logits = model(images)
        batch_preds = torch.argmax(logits, dim=1).cpu().numpy()
        for j in range(batch_preds.shape[0]):
            if base + j in wanted:
                preds[base + j] = batch_preds[j]
    return preds


def render_panels(fig_axes, images, gts, preds, pids, title):
    """Fill a (n_examples x 4) axes grid: MRI | GT | Pred | Overlay."""
    for row, (img, gt, pred, pid) in enumerate(zip(images, gts, preds, pids)):
        fig_axes[row][0].imshow(img, cmap="gray")
        fig_axes[row][0].set_title("MRI" if row == 0 else "")
        fig_axes[row][0].set_ylabel(f"{pid}\nslice", rotation=0, labelpad=30,
                                    va="center", fontsize=9)
        fig_axes[row][1].imshow(gt, cmap=MASK_CMAP, vmin=0, vmax=3)
        fig_axes[row][1].set_title("Ground Truth" if row == 0 else "")
        fig_axes[row][2].imshow(pred, cmap=MASK_CMAP, vmin=0, vmax=3)
        fig_axes[row][2].set_title("Prediction" if row == 0 else "")
        fig_axes[row][3].imshow(img, cmap="gray")
        fig_axes[row][3].imshow(
            np.ma.masked_where(pred == 0, pred),
            cmap=MASK_CMAP, vmin=0, vmax=3, alpha=0.55,
        )
        fig_axes[row][3].set_title("Overlay" if row == 0 else "")
        for ax in fig_axes[row]:
            ax.axis("off")
    fig_axes[0][0].figure.suptitle(title, fontsize=11)


def save_run_figure(run_id, label_fraction, images, gts, preds, pids, output_dir):
    fig, axes = plt.subplots(len(images), 4, figsize=(12, 4 * len(images)))
    render_panels(
        np.atleast_2d(axes), images, gts, preds, pids,
        f"{run_id} ({label_fraction}% labels) — TEST-set qualitative examples",
    )
    fig.tight_layout()
    path = Path(output_dir) / f"{run_id}_qualitative.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {path}")


def save_comparison_figure(per_run_preds, images, gts, pids, output_dir):
    """Compact 2-row comparison across the four label fractions."""
    fractions = [10, 25, 50, 100]
    n_cols = 2 + len(fractions)
    fig, axes = plt.subplots(len(images), n_cols,
                             figsize=(3 * n_cols, 3.4 * len(images)))
    axes = np.atleast_2d(axes)
    headers = ["MRI", "Ground Truth"] + [f"Pred {f}%" for f in fractions]
    for row, (img, gt, pid) in enumerate(zip(images, gts, pids)):
        axes[row][0].imshow(img, cmap="gray")
        axes[row][1].imshow(gt, cmap=MASK_CMAP, vmin=0, vmax=3)
        for col, frac in enumerate(fractions):
            run = f"full_pipeline_{frac}pct_seed42"
            axes[row][2 + col].imshow(per_run_preds[run][row],
                                      cmap=MASK_CMAP, vmin=0, vmax=3)
        axes[row][0].set_ylabel(f"{pid}\nslice", rotation=0, labelpad=30,
                                va="center", fontsize=9)
        for ax in axes[row]:
            ax.axis("off")
    for ax, header in zip(axes[0], headers):
        ax.set_title(header, fontsize=10)
    fig.suptitle("Full Pipeline TEST predictions across label fractions "
                 "(same deterministic examples)", fontsize=11)
    fig.tight_layout()
    path = Path(output_dir) / "final_qualitative_comparison.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {path}")


def generate_baseline_vs_ssl_comparison(
    config: dict,
    dataset: ACDCSegDataset,
    device: torch.device,
    output_dir: Path,
    fractions=(10, 100),
    seed: int = 42,
    checkpoint_dir_override: Optional[str] = None,
) -> Path:
    """Compare Supervised Baseline vs Full Pipeline side-by-side on canonical test slices."""
    _verify_canonical_cohort(dataset)
    log_cfg = config.get("logging", {})
    checkpoint_dir = checkpoint_dir_override or log_cfg.get("checkpoint_dir", "checkpoints/experiments")
    example_indices = select_examples(dataset)

    images, gts, pids = [], [], []
    for idx in example_indices:
        sample = dataset[idx]
        images.append(sample["image"].squeeze(0).numpy())
        gts.append(sample["mask"].numpy())
        pids.append(str(sample["patient_id"]))

    n_rows = len(example_indices) * len(fractions)
    fig, axes = plt.subplots(n_rows, 5, figsize=(15, 3.2 * n_rows))
    axes = np.atleast_2d(axes)
    headers = [
        "MRI",
        "Ground Truth",
        "Supervised Baseline",
        "Full Pipeline (Ours)",
        "Full Pipeline Overlay",
    ]

    row_cursor = 0
    for frac in fractions:
        sup_id = f"supervised_{frac}pct_seed{seed}"
        full_id = f"full_pipeline_{frac}pct_seed{seed}"

        sup_model = load_production_model(sup_id, config, device, checkpoint_dir=checkpoint_dir)
        sup_preds = predict_indices(sup_model, dataset, example_indices, device)
        del sup_model

        full_model = load_production_model(full_id, config, device, checkpoint_dir=checkpoint_dir)
        full_preds = predict_indices(full_model, dataset, example_indices, device)
        del full_model

        if device.type == "cuda":
            torch.cuda.empty_cache()

        for ex_idx, (img, gt, pid) in zip(example_indices, zip(images, gts, pids)):
            sup_pred = sup_preds[ex_idx]
            full_pred = full_preds[ex_idx]
            sup_dice = _compute_slice_dice(sup_pred, gt)
            full_dice = _compute_slice_dice(full_pred, gt)

            row_axes = axes[row_cursor]
            row_axes[0].imshow(img, cmap="gray")
            row_axes[0].set_ylabel(
                f"{pid}\n({frac}% labels)",
                rotation=0,
                labelpad=40,
                va="center",
                fontsize=9,
            )
            row_axes[1].imshow(gt, cmap=MASK_CMAP, vmin=0, vmax=3)
            row_axes[2].imshow(sup_pred, cmap=MASK_CMAP, vmin=0, vmax=3)
            row_axes[2].set_xlabel(f"Dice: {sup_dice:.3f}", fontsize=8.5)
            row_axes[3].imshow(full_pred, cmap=MASK_CMAP, vmin=0, vmax=3)
            row_axes[3].set_xlabel(f"Dice: {full_dice:.3f}", fontsize=8.5)
            row_axes[4].imshow(img, cmap="gray")
            row_axes[4].imshow(
                np.ma.masked_where(full_pred == 0, full_pred),
                cmap=MASK_CMAP,
                vmin=0,
                vmax=3,
                alpha=0.55,
            )
            for ax in row_axes:
                ax.set_xticks([])
                ax.set_yticks([])
                for spine in ax.spines.values():
                    spine.set_visible(False)
            row_cursor += 1

    for ax, header in zip(axes[0], headers):
        ax.set_title(header, fontsize=10, fontweight="bold")

    fig.suptitle(
        "Qualitative Comparison: Supervised Baseline vs. Full Pipeline on Test Cohort",
        fontsize=11.5,
        y=1.01,
    )
    fig.tight_layout()
    out_path = Path(output_dir) / "fig_baseline_vs_ssl.png"
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out_path}")
    return out_path


@torch.no_grad()
def generate_failure_cases_figure(
    config: dict,
    dataset: ACDCSegDataset,
    device: torch.device,
    output_dir: Path,
    run_id: str = "full_pipeline_100pct_seed42",
    max_cases: int = 3,
    batch_size: int = 8,
    checkpoint_dir_override: Optional[str] = None,
) -> Path:
    """Identify lowest-Dice / highest-HD95 test slices and render failure-analysis overlays."""
    _verify_canonical_cohort(dataset)
    log_cfg = config.get("logging", {})
    checkpoint_dir = checkpoint_dir_override or log_cfg.get("checkpoint_dir", "checkpoints/experiments")
    model = load_production_model(run_id, config, device, checkpoint_dir=checkpoint_dir)

    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    all_images, all_targets, all_preds, all_pids, all_slices = [], [], [], [], []
    for batch in tqdm(loader, desc=f"Scanning failure cases ({run_id})", leave=False):
        imgs = batch["image"].to(device)
        preds = torch.argmax(model(imgs), dim=1).cpu().numpy()
        all_images.append(batch["image"].squeeze(1).cpu().numpy())
        all_targets.append(batch["mask"].cpu().numpy())
        all_preds.append(preds)
        all_pids.extend([str(p) for p in batch["patient_id"]])
        all_slices.extend([int(s) for s in batch["slice_idx"]])

    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    images_np = np.concatenate(all_images, axis=0)
    targets_np = np.concatenate(all_targets, axis=0)
    preds_np = np.concatenate(all_preds, axis=0)

    metrics = compute_metrics_batch(
        preds_np,
        targets_np,
        patient_ids=all_pids,
        voxel_spacing=VOXEL_SPACING,
        compute_hd=True,
    )
    per_sample = metrics["per_sample"]
    _ = compute_patient_level_metrics(per_sample)

    # Consider foreground-bearing ground-truth slices and select distinct-patient
    # outliers combining lowest Mean_Dice and highest Mean_HD95.
    fg_indices = [
        idx for idx in range(len(per_sample)) if bool((targets_np[idx] > 0).any())
    ]
    if not fg_indices:
        fg_indices = list(range(len(per_sample)))

    by_lowest_dice = sorted(fg_indices, key=lambda i: per_sample[i]["Mean_Dice"])
    by_highest_hd95 = sorted(fg_indices, key=lambda i: per_sample[i]["Mean_HD95"], reverse=True)

    selected = []
    seen_patients = set()
    for candidate_pool in (by_highest_hd95, by_lowest_dice):
        for idx in candidate_pool:
            pid = all_pids[idx]
            if idx not in selected and pid not in seen_patients:
                selected.append(idx)
                seen_patients.add(pid)
                break
    for idx in by_lowest_dice + by_highest_hd95:
        if len(selected) >= max_cases:
            break
        if idx not in selected:
            selected.append(idx)

    selected = selected[:max_cases]
    fig, axes = plt.subplots(len(selected), 4, figsize=(13, 3.4 * len(selected)))
    axes = np.atleast_2d(axes)
    headers = [
        "MRI",
        "Ground Truth",
        "Prediction",
        "Error Map (TP=G, FP=R, FN=C)",
    ]

    for row, idx in enumerate(selected):
        img = images_np[idx]
        gt = targets_np[idx]
        pred = preds_np[idx]
        m = per_sample[idx]
        err_rgb = _build_error_overlay(gt, pred)

        row_axes = axes[row]
        row_axes[0].imshow(img, cmap="gray")
        row_axes[0].set_ylabel(
            f"{all_pids[idx]}\nslice {all_slices[idx]:02d}",
            rotation=0,
            labelpad=38,
            va="center",
            fontsize=9,
        )
        row_axes[1].imshow(gt, cmap=MASK_CMAP, vmin=0, vmax=3)
        row_axes[2].imshow(pred, cmap=MASK_CMAP, vmin=0, vmax=3)
        row_axes[2].set_xlabel(
            f"Dice: {m['Mean_Dice']:.3f} | HD95: {m['Mean_HD95']:.1f} mm",
            fontsize=8.5,
        )
        row_axes[3].imshow(img, cmap="gray")
        err_alpha = np.where((gt > 0) | (pred > 0), 0.75, 0.0)
        row_axes[3].imshow(err_rgb, alpha=err_alpha)
        for ax in row_axes:
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)

    for ax, header in zip(axes[0], headers):
        ax.set_title(header, fontsize=9.8, fontweight="bold")

    fig.suptitle(
        f"Failure Cases & Boundary Outlier Analysis ({run_id})",
        fontsize=11.5,
        y=1.01,
    )
    fig.tight_layout()
    out_path = Path(output_dir) / "fig_failure_cases.png"
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out_path}")
    return out_path


def _resolve_baseline_checkpoint_roots(checkpoint_dir: str) -> List[Path]:
    """Return ordered search roots for trained 100%-label baseline checkpoints."""
    base = Path(checkpoint_dir)
    roots = [base]
    if base.name == "experiments" and base.parent != base:
        roots.append(base.parent)
    elif base / "experiments" != base:
        roots.append(base / "experiments")
    return roots


def _resolve_all_baseline_checkpoint(
    spec: BaselineComparisonSpec,
    checkpoint_dir: str,
    override_path: Optional[str] = None,
) -> Path:
    """Resolve a required 100%-label baseline/CineMo-Net checkpoint or fail closed."""
    label = spec.header.replace("\n", " ")
    if override_path is not None:
        path = Path(override_path)
        if not (path.exists() and path.is_file()):
            raise FileNotFoundError(
                f"Checkpoint override not found for {label} ({spec.override_flag}): {path}."
            )
        return path

    candidates: List[Path] = []
    for root in _resolve_baseline_checkpoint_roots(checkpoint_dir):
        for rel in spec.candidate_relpaths:
            candidate = root / rel
            candidates.append(candidate)
            if candidate.exists() and candidate.is_file():
                return candidate

    searched = ", ".join(str(p) for p in candidates)
    raise FileNotFoundError(
        f"Missing trained 100%-label checkpoint for {label}. Searched: [{searched}]. "
        f"Pass --checkpoint-dir or {spec.override_flag}."
    )


def _load_baseline_model_for_comparison(
    spec: BaselineComparisonSpec,
    base_config: dict,
    checkpoint_path: Path,
    device: torch.device,
    config_override: Optional[str] = None,
) -> torch.nn.Module:
    """Build baseline/CineMo-Net model via canonical builders and load verified weights."""
    label = spec.header.replace("\n", " ")
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    if not isinstance(ckpt, dict) or "model_state_dict" not in ckpt:
        raise ValueError(
            f"Invalid checkpoint for {label}: missing 'model_state_dict' in {checkpoint_path}."
        )

    provenance = ckpt.get("experiment_name")
    if provenance is None:
        canonical_names = {f"{rid}_best.pth" for rid in spec.allowed_run_ids}
        in_canonical_subdir = checkpoint_path.parent.name in set(spec.allowed_run_ids)
        if not (spec.allow_legacy_canonical and in_canonical_subdir and checkpoint_path.name in canonical_names):
            raise ValueError(
                f"Refusing {checkpoint_path}: missing 'experiment_name' metadata for {label}."
            )
    else:
        prov_str = str(provenance)
        matches_id = prov_str in spec.allowed_run_ids or any(
            prov_str.startswith(prefix) for prefix in spec.allowed_prefixes
        )
        if not matches_id:
            raise ValueError(
                f"Refusing {checkpoint_path}: checkpoint provenance '{prov_str}' "
                f"does not match {label} (expected {spec.allowed_run_ids})."
            )

    cfg_source = config_override or spec.config_path
    if cfg_source is None:
        cfg = copy.deepcopy(base_config)
    else:
        cfg_file = Path(cfg_source)
        if not cfg_file.exists():
            repo_cfg = Path(project_root) / cfg_source
            if repo_cfg.exists():
                cfg_file = repo_cfg
            else:
                raise FileNotFoundError(f"Missing model config for {label}: {cfg_source}")
        cfg = copy.deepcopy(yaml.safe_load(cfg_file.read_text(encoding="utf-8")))

    model_cfg = cfg.setdefault("model", {})
    arch = model_cfg.get("architecture", "2d_unet")
    if arch != spec.expected_architecture:
        raise ValueError(
            f"Architecture mismatch for {label}: config specifies '{arch}', "
            f"expected '{spec.expected_architecture}'."
        )
    if arch != "2d_unet":
        model_cfg["pretrained"] = False

    model = build_model_from_config(cfg, device)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    return model.eval()


def _extract_medsam_decoder_state(payload: object) -> Dict[str, torch.Tensor]:
    """Normalize a MedSAM fine-tuned decoder checkpoint payload into mask_decoder state keys."""
    if not isinstance(payload, dict):
        raise ValueError("Decoder checkpoint must deserialize to a dict.")
    if "mask_decoder" in payload and isinstance(payload["mask_decoder"], dict):
        raw_state = payload["mask_decoder"]
    elif "model_state_dict" in payload and isinstance(payload["model_state_dict"], dict):
        raw_state = payload["model_state_dict"]
    elif payload and all(isinstance(v, torch.Tensor) for v in payload.values()):
        raw_state = payload
    else:
        raise ValueError(
            "Decoder checkpoint must contain a 'mask_decoder' or 'model_state_dict' state dict."
        )

    cleaned: Dict[str, torch.Tensor] = {}
    for k, v in raw_state.items():
        if not isinstance(v, torch.Tensor):
            continue
        if k.startswith("sam.mask_decoder."):
            cleaned[k[len("sam.mask_decoder."):]] = v
        elif k.startswith("mask_decoder."):
            cleaned[k[len("mask_decoder."):]] = v
        else:
            cleaned[k] = v
    if not cleaned:
        raise ValueError("Decoder checkpoint contains no tensor parameters.")
    return cleaned


def _try_load_medsam_finetuned(
    device: torch.device,
    checkpoint_dir: str,
    medsam_checkpoint: Optional[str] = None,
    medsam_decoder_checkpoint: Optional[str] = None,
    medsam_prior_boxes: Optional[str] = None,
) -> Optional[torch.nn.Module]:
    """Optionally load MedSAM (Fine-Tuned); emit a clear warning and skip if unavailable."""
    def _skip(reason: str) -> None:
        msg = f"Skipping MedSAM (Fine-Tuned) column: {reason}"
        warnings.warn(msg, UserWarning, stacklevel=3)
        print(f"Warning: {msg}")
        return None

    roots = _resolve_baseline_checkpoint_roots(checkpoint_dir)
    base_candidates: List[Path] = []
    if medsam_checkpoint is not None:
        base_candidates.append(Path(medsam_checkpoint))
    else:
        env_ckpt = os.environ.get(MEDSAM_CHECKPOINT_ENV)
        if env_ckpt:
            base_candidates.append(Path(env_ckpt))
        base_candidates.extend(root / "medsam" / "medsam_vit_b.pth" for root in roots)
        base_candidates.append(default_medsam_checkpoint_path())
    base_path = next((p for p in base_candidates if p.exists() and p.is_file()), None)
    if base_path is None:
        return _skip(
            "base MedSAM checkpoint (medsam_vit_b.pth) not found "
            "(pass --medsam-checkpoint)."
        )

    decoder_candidates: List[Path] = []
    if medsam_decoder_checkpoint is not None:
        decoder_candidates.append(Path(medsam_decoder_checkpoint))
    else:
        for root in roots:
            decoder_candidates.extend([
                root / "medsam_finetune" / "best_decoder.pt",
                root / "medsam_finetune" / "checkpoints" / "best_decoder.pt",
                root / "medsam" / "best_decoder.pt",
            ])
    decoder_path = next((p for p in decoder_candidates if p.exists() and p.is_file()), None)
    if decoder_path is None:
        return _skip(
            "fine-tuned MedSAM decoder checkpoint not found "
            "(pass --medsam-decoder-checkpoint)."
        )

    try:
        model = build_medsam(
            checkpoint_path=str(base_path),
            prior_boxes=medsam_prior_boxes,
            device=device,
        )
        dec_payload = torch.load(decoder_path, map_location=device, weights_only=False)
        dec_state = _extract_medsam_decoder_state(dec_payload)
        model.sam.mask_decoder.load_state_dict(dec_state, strict=True)
        model.eval()
        return model
    except Exception as exc:
        return _skip(f"failed to load MedSAM (Fine-Tuned) weights ({exc}).")


def _compute_intensity_window(img: np.ndarray) -> Tuple[float, float]:
    """Return robust grayscale display bounds for an MRI slice."""
    lo, hi = np.percentile(img, [0.5, 99.5])
    if not (np.isfinite(lo) and np.isfinite(hi) and hi > lo):
        lo, hi = float(np.min(img)), float(np.max(img))
    if not (np.isfinite(lo) and np.isfinite(hi) and hi > lo):
        return 0.0, 1.0
    return float(lo), float(hi)


def _plot_overlay_panel(
    ax,
    img: np.ndarray,
    mask: Optional[np.ndarray],
    vmin: float,
    vmax: float,
    cmap: ListedColormap = COMPARE_MASK_CMAP,
    alpha: float = 0.62,
) -> None:
    """Render grayscale MRI slice with an optional transparent class-mask overlay."""
    ax.imshow(img, cmap="gray", vmin=vmin, vmax=vmax, interpolation="nearest")
    if mask is not None:
        ax.imshow(
            np.ma.masked_where(mask <= 0, mask),
            cmap=cmap,
            vmin=0,
            vmax=3,
            alpha=alpha,
            interpolation="nearest",
        )


def generate_all_baselines_comparison(
    config: dict,
    dataset: ACDCSegDataset,
    device: torch.device,
    output_dir: Path,
    checkpoint_dir_override: Optional[str] = None,
    compare_patients: Optional[Sequence[str]] = None,
    config_overrides: Optional[Dict[str, Optional[str]]] = None,
    checkpoint_overrides: Optional[Dict[str, Optional[str]]] = None,
    medsam_checkpoint: Optional[str] = None,
    medsam_decoder_checkpoint: Optional[str] = None,
    medsam_prior_boxes: Optional[str] = None,
) -> Path:
    """Compare all trained 100%-label baselines and CineMo-Net on canonical test slices."""
    _verify_canonical_cohort(dataset)
    log_cfg = config.get("logging", {})
    checkpoint_dir = checkpoint_dir_override or log_cfg.get("checkpoint_dir", "checkpoints/experiments")
    cfg_ovr = config_overrides or {}
    ckpt_ovr = checkpoint_overrides or {}

    example_indices = select_compare_examples(dataset, patient_ids=compare_patients)
    if not example_indices:
        raise ValueError("No test examples selected for --compare-all-baselines.")

    # Resolve all 5 required trained checkpoints upfront so missing files fail fast.
    resolved_ckpts = {
        spec.key: _resolve_all_baseline_checkpoint(
            spec, checkpoint_dir=checkpoint_dir, override_path=ckpt_ovr.get(spec.key)
        )
        for spec in ALL_BASELINES_SPECS
    }

    samples_meta: List[Tuple[np.ndarray, np.ndarray, str, int, Optional[str]]] = []
    for idx in example_indices:
        sample = dataset[idx]
        phase = str(sample["phase"]) if "phase" in sample else None
        samples_meta.append(
            (
                sample["image"].squeeze(0).numpy(),
                sample["mask"].numpy(),
                str(sample["patient_id"]),
                int(sample["slice_idx"]),
                phase,
            )
        )

    def _append_spec_predictions(specs: Sequence[BaselineComparisonSpec]) -> None:
        for spec in specs:
            model = _load_baseline_model_for_comparison(
                spec=spec,
                base_config=config,
                checkpoint_path=resolved_ckpts[spec.key],
                device=device,
                config_override=cfg_ovr.get(spec.key),
            )
            preds_map = predict_indices(model, dataset, example_indices, device)
            model_columns.append(
                (spec.key, spec.header, [preds_map[i] for i in example_indices])
            )
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()

    model_columns: List[Tuple[str, str, List[np.ndarray]]] = []
    baseline_specs = [s for s in ALL_BASELINES_SPECS if s.key != "cinemo_net"]
    cinemo_specs = [s for s in ALL_BASELINES_SPECS if s.key == "cinemo_net"]

    _append_spec_predictions(baseline_specs)

    medsam_model = _try_load_medsam_finetuned(
        device=device,
        checkpoint_dir=checkpoint_dir,
        medsam_checkpoint=medsam_checkpoint,
        medsam_decoder_checkpoint=medsam_decoder_checkpoint,
        medsam_prior_boxes=medsam_prior_boxes,
    )
    if medsam_model is not None:
        try:
            medsam_preds = predict_indices(medsam_model, dataset, example_indices, device)
            model_columns.append(
                (
                    "medsam_finetuned",
                    "MedSAM",
                    [medsam_preds[i] for i in example_indices],
                )
            )
        except Exception as exc:
            msg = f"Skipping MedSAM (Fine-Tuned) column: inference failed ({exc})."
            warnings.warn(msg, UserWarning, stacklevel=2)
            print(f"Warning: {msg}")
        finally:
            del medsam_model
            if device.type == "cuda":
                torch.cuda.empty_cache()

    _append_spec_predictions(cinemo_specs)

    n_rows = len(samples_meta)
    n_cols = 2 + len(model_columns)
    fig_w = 2.15 * n_cols + 1.35
    top_margin_in = 0.85
    bot_margin_in = 0.40
    fig_h = 2.35 * n_rows + top_margin_in + bot_margin_in
    top_frac = 1.0 - (top_margin_in / fig_h)
    bot_frac = bot_margin_in / fig_h

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(fig_w, fig_h))
    axes = np.atleast_2d(axes)
    fig.subplots_adjust(
        left=0.085,
        right=0.992,
        top=top_frac,
        bottom=bot_frac,
        wspace=0.06,
        hspace=0.25,
    )

    headers = ["Input MRI", "Ground Truth"] + [hdr for _, hdr, _ in model_columns]

    for row_idx, (img, gt, pid, slice_idx, phase) in enumerate(samples_meta):
        vmin, vmax = _compute_intensity_window(img)
        row_axes = axes[row_idx]

        _plot_overlay_panel(row_axes[0], img, None, vmin, vmax)
        row_label = (
            f"{pid}\nslice {slice_idx:02d}\n({phase})"
            if phase
            else f"{pid}\nslice {slice_idx:02d}"
        )
        row_axes[0].set_ylabel(
            row_label,
            rotation=0,
            labelpad=10,
            ha="right",
            va="center",
            fontsize=9.2,
            fontweight="bold",
        )

        _plot_overlay_panel(row_axes[1], img, gt, vmin, vmax, cmap=COMPARE_MASK_CMAP)

        for col_offset, (key, _hdr, pred_list) in enumerate(model_columns):
            pred = pred_list[row_idx]
            dice = _compute_slice_dice(pred, gt)
            ax = row_axes[2 + col_offset]
            _plot_overlay_panel(ax, img, pred, vmin, vmax, cmap=COMPARE_MASK_CMAP)
            ax.set_xlabel(
                f"Dice: {dice:.3f}",
                fontsize=8.8,
                fontweight="bold" if key == "cinemo_net" else "normal",
                labelpad=4,
            )

        for ax in row_axes:
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)

    for ax, header in zip(axes[0], headers):
        ax.set_title(header, fontsize=9.8, fontweight="bold", pad=8)

    legend_handles = [
        Patch(facecolor=hex_color, edgecolor="#222222", linewidth=0.6, alpha=0.85, label=name)
        for name, hex_color in CLASS_LEGEND_ITEMS
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.54, 1.0 - (0.06 / fig_h)),
        ncol=len(CLASS_LEGEND_ITEMS),
        frameon=True,
        facecolor="white",
        edgecolor="#cccccc",
        fontsize=9.2,
    )

    out_path = Path(output_dir) / "fig_all_baselines_comparison.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Wrote {out_path}")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Qualitative TEST visualizations for Full Pipeline and 100%-label baseline comparisons"
    )
    parser.add_argument("--config", default="configs/experiments.yaml")
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--processed-dir", default=None)
    parser.add_argument("--checkpoint-dir", default=None)
    parser.add_argument("--output-dir", default="results/figures/qualitative")
    parser.add_argument(
        "--checkpoint-path",
        default=None,
        help="Visualize a non-production run (e.g. a train.py baseline checkpoint). "
        "Must point at an existing '*_best.pth' file. Requires --label-fraction "
        "and --seed unless the run ID is a known production run.",
    )
    parser.add_argument(
        "--label-fraction",
        type=int,
        default=None,
        help="Label fraction recorded in figure titles (required with --checkpoint-path "
        "for non-production run IDs).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Seed (required with --checkpoint-path for non-production run IDs).",
    )
    parser.add_argument(
        "--compare-supervised",
        action="store_true",
        help="Generate side-by-side Supervised Baseline vs Full Pipeline figure.",
    )
    parser.add_argument(
        "--compare-fractions",
        type=int,
        nargs="+",
        default=[10, 100],
        help="Label fractions to include in --compare-supervised (default: 10 100).",
    )
    parser.add_argument(
        "--compare-seed",
        type=int,
        default=42,
        help="Random seed suffix for --compare-supervised runs (default: 42).",
    )
    parser.add_argument(
        "--compare-all-baselines",
        action="store_true",
        help="Generate 100%%-label qualitative grid comparing all trained baselines alongside CineMo-Net.",
    )
    parser.add_argument(
        "--compare-patients",
        nargs="+",
        default=None,
        help="Optional patient IDs (e.g. patient007 patient049) for --compare-all-baselines.",
    )
    parser.add_argument(
        "--supervised-checkpoint",
        default=None,
        help="Optional explicit checkpoint path for Supervised U-Net (supervised_100pct_seed42).",
    )
    parser.add_argument(
        "--segformer-config",
        default="configs/baseline_segformer.yaml",
        help="YAML config for SegFormer (MiT-B0) in --compare-all-baselines.",
    )
    parser.add_argument(
        "--segformer-checkpoint",
        default=None,
        help="Optional explicit checkpoint path for SegFormer (MiT-B0).",
    )
    parser.add_argument(
        "--swin-unet-config",
        default="configs/baseline_swin_unet.yaml",
        help="YAML config for Swin-Unet (Swin-Tiny) in --compare-all-baselines.",
    )
    parser.add_argument(
        "--swin-unet-checkpoint",
        default=None,
        help="Optional explicit checkpoint path for Swin-Unet (Swin-Tiny).",
    )
    parser.add_argument(
        "--transunet-config",
        default="configs/baseline_transunet.yaml",
        help="YAML config for TransUNet (R50-ViT-B/16) in --compare-all-baselines.",
    )
    parser.add_argument(
        "--transunet-checkpoint",
        default=None,
        help="Optional explicit checkpoint path for TransUNet (R50-ViT-B/16).",
    )
    parser.add_argument(
        "--cinemo-checkpoint",
        default=None,
        help="Optional explicit checkpoint path for CineMo-Net (full_pipeline_100pct_seed42).",
    )
    parser.add_argument(
        "--medsam-checkpoint",
        default=None,
        help="Optional path to official medsam_vit_b.pth for optional MedSAM (Fine-Tuned) column.",
    )
    parser.add_argument(
        "--medsam-decoder-checkpoint",
        default=None,
        help="Optional path to fine-tuned MedSAM mask decoder checkpoint (best_decoder.pt).",
    )
    parser.add_argument(
        "--medsam-prior-boxes",
        default=None,
        help="Optional path to training-fitted prior boxes JSON (default: configs/medsam_prior_boxes.json).",
    )
    parser.add_argument(
        "--failure-cases",
        action="store_true",
        help="Generate lowest-Dice / highest-HD95 failure-case analysis figure.",
    )
    parser.add_argument(
        "--failure-run-id",
        type=str,
        default="full_pipeline_100pct_seed42",
        help="Run ID analyzed by --failure-cases (default: full_pipeline_100pct_seed42).",
    )
    parser.add_argument(
        "--max-failure-cases",
        type=int,
        default=3,
        help="Number of outlier slices plotted by --failure-cases (default: 3).",
    )
    args = parser.parse_args()

    if args.all:
        if args.checkpoint_path is not None:
            parser.error("--checkpoint-path cannot be combined with --all; visualize one --run-id at a time.")
        run_ids = list(PRODUCTION_RUN_IDS)
    elif args.run_id is not None:
        run_ids = [args.run_id]
    elif args.compare_supervised or args.compare_all_baselines or args.failure_cases:
        run_ids = []
    else:
        parser.error(
            "Provide --run-id <run_id>, --all, --compare-supervised, "
            "--compare-all-baselines, or --failure-cases."
        )

    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    data_cfg = config.get("data", {})
    log_cfg = config.get("logging", {})
    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else "cpu" if args.device == "auto" else args.device
    )
    processed_dir = args.processed_dir or data_cfg.get("processed_dir", "data/processed")
    test_split = data_cfg.get("test_split", "data/splits/test_patients.txt")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    dataset = ACDCSegDataset(processed_dir, test_split, transform=get_val_transforms())
    if len(dataset) == 0:
        raise ValueError(f"Test dataset is empty: {test_split}")
    example_indices = select_examples(dataset)
    images, gts, pids = [], [], []
    for idx in example_indices:
        sample = dataset[idx]
        images.append(sample["image"].squeeze(0).numpy())
        gts.append(sample["mask"].numpy())
        pids.append(str(sample["patient_id"]))

    per_run_preds = {}
    for run_id in tqdm(run_ids, desc="Qualitative runs"):
        if args.checkpoint_path is None:
            label_fraction, _ = parse_run_id(run_id)
        else:
            validate_safe_run_id(run_id)
            label_fraction, _ = resolve_fraction_seed(
                run_id, args.label_fraction, args.seed
            )
        model = load_production_model(
            run_id, config, device,
            checkpoint_dir=args.checkpoint_dir or log_cfg.get("checkpoint_dir", "checkpoints/experiments"),
            checkpoint_path_override=args.checkpoint_path,
        )
        preds = predict_indices(model, dataset, example_indices, device)
        ordered = [preds[i] for i in example_indices]
        per_run_preds[run_id] = ordered
        save_run_figure(run_id, label_fraction, images, gts, ordered, pids,
                        output_dir)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if args.all and per_run_preds:
        save_comparison_figure(per_run_preds, images, gts, pids, output_dir)

    if args.compare_supervised:
        generate_baseline_vs_ssl_comparison(
            config=config,
            dataset=dataset,
            device=device,
            output_dir=output_dir,
            fractions=tuple(args.compare_fractions),
            seed=args.compare_seed,
            checkpoint_dir_override=args.checkpoint_dir,
        )

    if args.compare_all_baselines:
        generate_all_baselines_comparison(
            config=config,
            dataset=dataset,
            device=device,
            output_dir=output_dir,
            checkpoint_dir_override=args.checkpoint_dir,
            compare_patients=args.compare_patients,
            config_overrides={
                "segformer": args.segformer_config,
                "swin_unet": args.swin_unet_config,
                "transunet": args.transunet_config,
            },
            checkpoint_overrides={
                "supervised_unet": args.supervised_checkpoint,
                "segformer": args.segformer_checkpoint,
                "swin_unet": args.swin_unet_checkpoint,
                "transunet": args.transunet_checkpoint,
                "cinemo_net": args.cinemo_checkpoint,
            },
            medsam_checkpoint=args.medsam_checkpoint,
            medsam_decoder_checkpoint=args.medsam_decoder_checkpoint,
            medsam_prior_boxes=args.medsam_prior_boxes,
        )

    if args.failure_cases:
        generate_failure_cases_figure(
            config=config,
            dataset=dataset,
            device=device,
            output_dir=output_dir,
            run_id=args.failure_run_id,
            max_cases=args.max_failure_cases,
            checkpoint_dir_override=args.checkpoint_dir,
        )


if __name__ == "__main__":
    main()
