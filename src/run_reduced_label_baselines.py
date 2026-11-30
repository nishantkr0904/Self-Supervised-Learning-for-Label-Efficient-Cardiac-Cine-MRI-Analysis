#!/usr/bin/env python3
"""Dual-GPU Kaggle orchestrator for reduced-label transformer baselines.

Trains and evaluates the 9 reduced-label transformer runs (SegFormer, Swin-Unet,
TransUNet x 10%, 25%, 50% labels, seed=42) on 2x Tesla T4 GPUs using canonical
YAML hyperparameters, exact patient subsets from ``data/splits/labeled_*.txt``,
and provenance-gated evaluation via ``src.evaluate_test``.

Usage:
    python -m src.run_reduced_label_baselines --dry-run
    python -m src.run_reduced_label_baselines --gpus 0,1 --processed-dir /path/to/processed
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if sys.path and os.path.abspath(sys.path[0]) == os.path.dirname(os.path.abspath(__file__)):
    sys.path.pop(0)
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

ARCHITECTURES: Tuple[str, ...] = ("segformer", "swin_unet", "transunet")
REDUCED_FRACTIONS: Tuple[int, ...] = (10, 25, 50)
DEFAULT_SEED = 42

ARCH_CONFIGS: Dict[str, str] = {
    "segformer": "configs/baseline_segformer.yaml",
    "swin_unet": "configs/baseline_swin_unet.yaml",
    "transunet": "configs/baseline_transunet.yaml",
}
ARCH_DISPLAY: Dict[str, str] = {
    "segformer": "SegFormer (MiT-B0)",
    "swin_unet": "Swin-Unet (Swin-Tiny)",
    "transunet": "TransUNet (R50-ViT-B/16)",
}
ARCH_COST: Dict[str, float] = {
    "segformer": 1.0,
    "swin_unet": 2.4,
    "transunet": 2.6,
}
REFERENCE_100PCT_RUNS: Dict[str, str] = {
    "segformer": "baseline_segformer_full_20261018",
    "swin_unet": "baseline_swin_unet",
    "transunet": "baseline_transunet_full",
}
EXPECTED_SPLIT_COUNTS: Dict[int, int] = {10: 7, 25: 17, 50: 35}
CANONICAL_TEST_PATIENTS = 20
CANONICAL_TEST_SLICES = 398


@dataclass(frozen=True)
class ReducedBaselineRun:
    """Single reduced-label baseline training and evaluation specification."""

    arch: str
    label_fraction: int
    seed: int
    run_id: str
    base_config_path: Path
    estimated_cost: float


def build_run_catalog(seed: int = DEFAULT_SEED) -> List[ReducedBaselineRun]:
    """Return all 9 canonical reduced-label baseline run specs."""
    runs: List[ReducedBaselineRun] = []
    for arch in ARCHITECTURES:
        base_cfg = PROJECT_ROOT / ARCH_CONFIGS[arch]
        for frac in REDUCED_FRACTIONS:
            run_id = f"baseline_{arch}_{frac}pct_seed{seed}"
            est_cost = round((frac / 100.0 + 0.15) * ARCH_COST[arch], 4)
            runs.append(
                ReducedBaselineRun(
                    arch=arch,
                    label_fraction=frac,
                    seed=seed,
                    run_id=run_id,
                    base_config_path=base_cfg,
                    estimated_cost=est_cost,
                )
            )
    return runs


def filter_runs(
    runs: Sequence[ReducedBaselineRun],
    only: Optional[Sequence[str]],
) -> List[ReducedBaselineRun]:
    """Filter run catalog by run ID, ``arch_frac`` token, arch name, or fraction."""
    if not only:
        return list(runs)

    tokens = [tok.strip().lower() for tok in only if tok.strip()]
    if not tokens:
        return list(runs)

    matched: List[ReducedBaselineRun] = []
    for run in runs:
        aliases = {
            run.run_id.lower(),
            f"{run.arch}_{run.label_fraction}pct",
            f"{run.arch}_{run.label_fraction}",
            run.arch.lower(),
            f"{run.label_fraction}pct",
            str(run.label_fraction),
        }
        if any(tok in aliases for tok in tokens):
            matched.append(run)

    if not matched:
        available = [r.run_id for r in runs]
        raise ValueError(
            f"--only {list(only)!r} matched zero runs. Available runs: {available}"
        )
    return matched


def read_split_patient_ids(split_file: Path) -> List[str]:
    """Read patient IDs from a split text file, validating non-empty unique entries."""
    path = Path(split_file)
    if not path.is_file():
        raise FileNotFoundError(f"Split file not found: {path}")
    ids = [
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.startswith("#")
    ]
    if not ids:
        raise ValueError(f"Split file is empty: {path}")
    return ids


def verify_split_isolation(
    splits_dir: Path,
    label_fraction: int,
    enforce_canonical_counts: bool = True,
) -> Tuple[Path, Path, Path, List[str]]:
    """Resolve and verify labeled/val/test split paths with zero patient leakage."""
    train_split = splits_dir / f"labeled_{label_fraction}.txt"
    val_split = splits_dir / "val_patients.txt"
    test_split = splits_dir / "test_patients.txt"

    train_ids = read_split_patient_ids(train_split)
    val_ids = read_split_patient_ids(val_split)
    test_ids = read_split_patient_ids(test_split)

    train_set, val_set, test_set = set(train_ids), set(val_ids), set(test_ids)
    if train_set & val_set:
        raise ValueError(f"Train/val split overlap detected: {sorted(train_set & val_set)}")
    if train_set & test_set:
        raise ValueError(f"Train/test split overlap detected: {sorted(train_set & test_set)}")
    if val_set & test_set:
        raise ValueError(f"Val/test split overlap detected: {sorted(val_set & test_set)}")

    expected = EXPECTED_SPLIT_COUNTS.get(label_fraction)
    if enforce_canonical_counts and expected is not None and len(train_set) != expected:
        raise ValueError(
            f"Expected {expected} patients in {train_split}, found {len(train_set)}."
        )
    return train_split, val_split, test_split, train_ids


def build_run_config(
    run: ReducedBaselineRun,
    processed_dir: Path,
    splits_dir: Path,
    checkpoint_root: Path,
    results_dir: Path,
    log_dir: Path,
    device: str = "cuda",
    enforce_canonical_counts: bool = True,
) -> Dict:
    """Build per-run YAML config preserving canonical baseline hyperparameters.

    ``train.py`` passes ``data.train_split`` directly to ``ACDCSegDataset`` with
    default ``label_fraction=1.0``. Pointing ``data.train_split`` to
    ``data/splits/labeled_{frac}.txt`` and keeping ``data.label_fraction`` at
    ``float(1.0)`` prevents double-subsampling in both ``train.py`` and direct
    ``ACDCSegDataset(..., label_fraction=cfg['data']['label_fraction'])`` callers.
    """
    if not run.base_config_path.is_file():
        raise FileNotFoundError(f"Canonical baseline config missing: {run.base_config_path}")
    base_cfg = yaml.safe_load(run.base_config_path.read_text(encoding="utf-8"))
    if not isinstance(base_cfg, dict):
        raise ValueError(f"Invalid YAML mapping in {run.base_config_path}")

    train_split, val_split, test_split, _ = verify_split_isolation(
        splits_dir=splits_dir,
        label_fraction=run.label_fraction,
        enforce_canonical_counts=enforce_canonical_counts,
    )

    cfg = copy.deepcopy(base_cfg)
    cfg["experiment_name"] = run.run_id
    cfg["random_seed"] = int(run.seed)
    cfg["device"] = str(device)

    data_cfg = cfg.setdefault("data", {})
    data_cfg["processed_dir"] = str(processed_dir)
    data_cfg["splits_dir"] = str(splits_dir)
    data_cfg["train_split"] = str(train_split)
    data_cfg["val_split"] = str(val_split)
    data_cfg["test_split"] = str(test_split)
    data_cfg["label_fraction"] = 1.0  # float: labeled_{frac}.txt already subsampled

    log_cfg = cfg.setdefault("logging", {})
    log_cfg["checkpoint_dir"] = str(Path(checkpoint_root) / run.run_id)
    log_cfg["results_dir"] = str(Path(results_dir))
    log_cfg["output_dir"] = str(Path(results_dir) / run.run_id)
    log_cfg["log_dir"] = str(Path(log_dir) / run.run_id)
    return cfg


def write_run_config(cfg: Dict, config_out_path: Path) -> Path:
    """Serialize a per-run YAML configuration file cleanly."""
    config_out_path.parent.mkdir(parents=True, exist_ok=True)
    config_out_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return config_out_path


def is_verified_test_metrics(
    metrics_path: Path,
    expected_run_id: str,
    expected_fraction: int,
    expected_seed: int,
    expected_patients: int = CANONICAL_TEST_PATIENTS,
    expected_slices: int = CANONICAL_TEST_SLICES,
) -> bool:
    """Return True only when test_metrics.json matches canonical evaluation schema."""
    if not metrics_path.is_file():
        return False
    try:
        payload = json.loads(metrics_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    if not isinstance(payload, dict):
        return False

    if str(payload.get("run_id")) != expected_run_id:
        return False
    if payload.get("label_fraction") != expected_fraction:
        return False
    if payload.get("seed") != expected_seed:
        return False
    if payload.get("n_patients") != expected_patients:
        return False
    if payload.get("n_slices") != expected_slices:
        return False

    per_patient = payload.get("per_patient")
    mean = payload.get("mean")
    if not isinstance(per_patient, dict) or len(per_patient) != expected_patients:
        return False
    if not isinstance(mean, dict):
        return False

    for metric_key in ("LV_Dice", "Myocardium_Dice", "RV_Dice", "Mean_Dice", "Mean_HD95"):
        val = mean.get(metric_key)
        if not isinstance(val, (int, float)) or not math.isfinite(float(val)):
            return False
    return True


def parse_gpu_list(gpus_arg: str) -> List[str]:
    """Parse ``--gpus`` CSV string into deduplicated ordered device ID tokens."""
    tokens = [g.strip() for g in gpus_arg.split(",") if g.strip()]
    if not tokens:
        raise ValueError(f"--gpus must specify at least one GPU ID, got: {gpus_arg!r}")
    deduped = list(dict.fromkeys(tokens))
    return deduped


def balance_gpu_queues(
    runs: Sequence[ReducedBaselineRun],
    gpu_ids: Sequence[str],
) -> Dict[str, List[ReducedBaselineRun]]:
    """Assign runs across GPUs using greedy Longest-Processing-Time (LPT) balancing."""
    if not gpu_ids:
        raise ValueError("At least one GPU ID is required.")
    queues: Dict[str, List[ReducedBaselineRun]] = {gpu: [] for gpu in gpu_ids}
    loads: Dict[str, float] = {gpu: 0.0 for gpu in gpu_ids}

    sorted_runs = sorted(
        runs,
        key=lambda r: (-r.estimated_cost, -r.label_fraction, ARCHITECTURES.index(r.arch)),
    )
    for run in sorted_runs:
        target_gpu = min(gpu_ids, key=lambda g: (loads[g], len(queues[g]), gpu_ids.index(g)))
        queues[target_gpu].append(run)
        loads[target_gpu] += run.estimated_cost
    return queues


def cleanup_intermediate_checkpoints(checkpoint_dir: Path, run_id: str) -> List[Path]:
    """Remove ``*_latest.pth`` and ``*_final.pth`` after metrics verification, keeping best."""
    removed: List[Path] = []
    for suffix in ("latest", "final"):
        candidate = checkpoint_dir / f"{run_id}_{suffix}.pth"
        if candidate.is_file():
            candidate.unlink()
            removed.append(candidate)
    return removed


def build_train_and_eval_commands(
    run: ReducedBaselineRun,
    config_path: Path,
    checkpoint_path: Path,
    processed_dir: Path,
    device: str,
    batch_size: Optional[int] = None,
    python_executable: str = sys.executable,
) -> Tuple[List[str], List[str]]:
    """Construct exact subprocess CLI commands for ``src.train`` and ``src.evaluate_test``."""
    train_cmd = [
        python_executable,
        "-m",
        "src.train",
        "--config",
        str(config_path),
        "--experiment-name",
        run.run_id,
        "--device",
        device,
        "--seed",
        str(run.seed),
    ]
    if batch_size is not None:
        train_cmd.extend(["--batch-size", str(batch_size)])

    eval_cmd = [
        python_executable,
        "-m",
        "src.evaluate_test",
        "--config",
        str(config_path),
        "--run-id",
        run.run_id,
        "--checkpoint-path",
        str(checkpoint_path),
        "--label-fraction",
        str(run.label_fraction),
        "--seed",
        str(run.seed),
        "--processed-dir",
        str(processed_dir),
        "--device",
        device,
    ]
    return train_cmd, eval_cmd


def _run_subprocess_streaming(
    cmd: Sequence[str],
    env: Dict[str, str],
    cwd: Path,
    log_file: Path,
    prefix: str,
    print_lock: threading.Lock,
) -> None:
    """Execute subprocess and mirror output to per-run log file and tagged console."""
    log_file.parent.mkdir(parents=True, exist_ok=True)
    with log_file.open("a", encoding="utf-8") as handle:
        handle.write(f"\n$ {' '.join(cmd)}\n")
        handle.flush()
        proc = subprocess.Popen(
            list(cmd),
            cwd=str(cwd),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            handle.write(line)
            stripped = line.rstrip("\r\n")
            if stripped:
                with print_lock:
                    print(f"[{prefix}] {stripped}", flush=True)
        returncode = proc.wait()
        if returncode != 0:
            raise subprocess.CalledProcessError(returncode, list(cmd))


def _execute_worker_queue(
    gpu_id: str,
    queue: Sequence[ReducedBaselineRun],
    args: argparse.Namespace,
    processed_dir: Path,
    splits_dir: Path,
    checkpoint_root: Path,
    results_dir: Path,
    log_dir: Path,
    print_lock: threading.Lock,
    failures: List[Tuple[str, str]],
) -> None:
    """Worker thread owning one GPU queue via CUDA_VISIBLE_DEVICES."""
    worker_env = os.environ.copy()
    if args.device != "cpu":
        worker_env["CUDA_VISIBLE_DEVICES"] = gpu_id

    worker_log_dir = log_dir / "workers"
    worker_log_dir.mkdir(parents=True, exist_ok=True)

    for run in queue:
        prefix = f"GPU {gpu_id} | {run.run_id}"
        metrics_path = results_dir / run.run_id / "test_metrics.json"
        if is_verified_test_metrics(
            metrics_path,
            expected_run_id=run.run_id,
            expected_fraction=run.label_fraction,
            expected_seed=run.seed,
        ):
            with print_lock:
                print(f"[{prefix}] SKIP: verified metrics already exist at {metrics_path}", flush=True)
            continue

        cfg = build_run_config(
            run=run,
            processed_dir=processed_dir,
            splits_dir=splits_dir,
            checkpoint_root=checkpoint_root,
            results_dir=results_dir,
            log_dir=log_dir,
            device=args.device,
        )
        cfg_path = write_run_config(cfg, checkpoint_root / "configs" / f"{run.run_id}.yaml")
        run_ckpt_dir = Path(cfg["logging"]["checkpoint_dir"])
        best_ckpt = run_ckpt_dir / f"{run.run_id}_best.pth"
        train_cmd, eval_cmd = build_train_and_eval_commands(
            run=run,
            config_path=cfg_path,
            checkpoint_path=best_ckpt,
            processed_dir=processed_dir,
            device=args.device,
            batch_size=args.batch_size,
        )
        run_log = worker_log_dir / f"{run.run_id}.log"

        try:
            with print_lock:
                print(f"[{prefix}] START training ({run.label_fraction}% labels)", flush=True)
            _run_subprocess_streaming(
                train_cmd, env=worker_env, cwd=PROJECT_ROOT, log_file=run_log, prefix=prefix, print_lock=print_lock
            )
            if not best_ckpt.is_file():
                raise FileNotFoundError(f"Training completed without best checkpoint: {best_ckpt}")

            with print_lock:
                print(f"[{prefix}] START test evaluation via src.evaluate_test", flush=True)
            _run_subprocess_streaming(
                eval_cmd, env=worker_env, cwd=PROJECT_ROOT, log_file=run_log, prefix=prefix, print_lock=print_lock
            )
            if not is_verified_test_metrics(
                metrics_path,
                expected_run_id=run.run_id,
                expected_fraction=run.label_fraction,
                expected_seed=run.seed,
            ):
                raise RuntimeError(
                    f"Evaluation finished but metrics failed schema check: {metrics_path}"
                )
            removed = cleanup_intermediate_checkpoints(run_ckpt_dir, run.run_id)
            with print_lock:
                print(
                    f"[{prefix}] DONE (verified {metrics_path}; pruned {len(removed)} temp ckpt(s))",
                    flush=True,
                )
        except Exception as exc:
            with print_lock:
                print(f"[{prefix}] FAILED: {exc} (see {run_log})", file=sys.stderr, flush=True)
                failures.append((run.run_id, str(exc)))
            break


def _read_mean_dice_hd95(metrics_path: Path) -> Optional[Tuple[float, float]]:
    if not metrics_path.is_file():
        return None
    try:
        data = json.loads(metrics_path.read_text(encoding="utf-8"))
        mean = data.get("mean", {})
        dice = float(mean["Mean_Dice"])
        hd95 = float(mean["Mean_HD95"])
        if math.isfinite(dice) and math.isfinite(hd95):
            return dice, hd95
    except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError):
        return None
    return None


def format_summary_markdown_table(results_dir: Path, seed: int = DEFAULT_SEED) -> str:
    """Format a Markdown table summarizing 10%/25%/50% Mean Dice & HD95 plus 100% refs."""
    lines = [
        "| Architecture | 10% Dice (HD95) | 25% Dice (HD95) | 50% Dice (HD95) | 100% Ref Dice (HD95) |",
        "|---|---|---|---|---|",
    ]
    for arch in ARCHITECTURES:
        cells = [ARCH_DISPLAY[arch]]
        for frac in REDUCED_FRACTIONS:
            run_id = f"baseline_{arch}_{frac}pct_seed{seed}"
            metrics_path = results_dir / run_id / "test_metrics.json"
            vals = _read_mean_dice_hd95(metrics_path)
            if vals is None:
                cells.append("---")
            else:
                cells.append(f"{vals[0]:.4f} ({vals[1]:.2f} mm)")

        ref_path = results_dir / REFERENCE_100PCT_RUNS[arch] / "test_metrics.json"
        ref_vals = _read_mean_dice_hd95(ref_path)
        if ref_vals is None:
            cells.append("---")
        else:
            cells.append(f"{ref_vals[0]:.4f} ({ref_vals[1]:.2f} mm)")
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Dual-GPU runner to train and evaluate reduced-label (10%%, 25%%, 50%%) "
            "SegFormer, Swin-Unet, and TransUNet baselines."
        )
    )
    parser.add_argument(
        "--gpus",
        type=str,
        default="0,1",
        help="Comma-separated GPU IDs to schedule across (default: 0,1).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        choices=["cuda", "cpu", "auto"],
        help="Device passed to src.train and src.evaluate_test (default: cuda).",
    )
    parser.add_argument(
        "--processed-dir",
        type=str,
        default="data/processed",
        help="Preprocessed ACDC dataset directory.",
    )
    parser.add_argument(
        "--splits-dir",
        type=str,
        default="data/splits",
        help="Split directory containing labeled_{10,25,50}.txt, val_patients.txt, test_patients.txt.",
    )
    parser.add_argument(
        "--checkpoint-root",
        type=str,
        default="/tmp/reduced_label_ckpts",
        help="Directory for run checkpoints (default: /tmp/reduced_label_ckpts to spare /kaggle/working).",
    )
    parser.add_argument(
        "--results-dir",
        type=str,
        default="results/experiments",
        help="Root experiments directory where <run_id>/test_metrics.json is written.",
    )
    parser.add_argument(
        "--log-dir",
        type=str,
        default="results/logs/reduced_label_baselines",
        help="Directory for worker logs and TensorBoard logs.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=f"Random seed (default: {DEFAULT_SEED}).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Optional batch size override (default: preserve each canonical baseline YAML).",
    )
    parser.add_argument(
        "--only",
        nargs="+",
        default=None,
        help="Optional subset filter (e.g. segformer_10pct swin_unet transunet_50pct).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Generate YAML configs, verify splits, print GPU queues and commands, and exit.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    gpu_ids = parse_gpu_list(args.gpus)
    processed_dir = Path(args.processed_dir)
    splits_dir = Path(args.splits_dir)
    if not splits_dir.is_absolute():
        splits_dir = PROJECT_ROOT / splits_dir
    checkpoint_root = Path(args.checkpoint_root)
    results_dir = Path(args.results_dir)
    log_dir = Path(args.log_dir)

    catalog = build_run_catalog(seed=args.seed)
    selected_runs = filter_runs(catalog, args.only)

    pending_runs: List[ReducedBaselineRun] = []
    skipped_runs: List[ReducedBaselineRun] = []
    for run in selected_runs:
        metrics_path = results_dir / run.run_id / "test_metrics.json"
        if is_verified_test_metrics(
            metrics_path,
            expected_run_id=run.run_id,
            expected_fraction=run.label_fraction,
            expected_seed=run.seed,
        ):
            skipped_runs.append(run)
        else:
            pending_runs.append(run)

    queues = balance_gpu_queues(pending_runs, gpu_ids)

    print(
        f"Reduced-label baseline plan: {len(selected_runs)} selected | "
        f"{len(skipped_runs)} already verified (skipped) | {len(pending_runs)} pending"
    )
    for run in skipped_runs:
        print(f"  [SKIP] {run.run_id} -> {results_dir / run.run_id / 'test_metrics.json'}")

    for gpu in gpu_ids:
        q = queues[gpu]
        est_total = sum(r.estimated_cost for r in q)
        print(f"  [GPU {gpu}] {len(q)} run(s), est. weight={est_total:.2f}: {[r.run_id for r in q]}")

    if args.dry_run:
        for gpu in gpu_ids:
            for run in queues[gpu]:
                cfg = build_run_config(
                    run=run,
                    processed_dir=processed_dir,
                    splits_dir=splits_dir,
                    checkpoint_root=checkpoint_root,
                    results_dir=results_dir,
                    log_dir=log_dir,
                    device=args.device,
                )
                cfg_path = write_run_config(cfg, checkpoint_root / "configs" / f"{run.run_id}.yaml")
                best_ckpt = Path(cfg["logging"]["checkpoint_dir"]) / f"{run.run_id}_best.pth"
                train_cmd, eval_cmd = build_train_and_eval_commands(
                    run=run,
                    config_path=cfg_path,
                    checkpoint_path=best_ckpt,
                    processed_dir=processed_dir,
                    device=args.device,
                    batch_size=args.batch_size,
                )
                print(f"\n[DRY-RUN GPU {gpu}] {run.run_id}")
                print(f"  config: {cfg_path}")
                print(f"  train:  {' '.join(train_cmd)}")
                print(f"  eval:   {' '.join(eval_cmd)}")
        print("\n" + format_summary_markdown_table(results_dir=results_dir, seed=args.seed))
        return 0

    if not pending_runs:
        print("All selected runs already verified.")
        print("\n" + format_summary_markdown_table(results_dir=results_dir, seed=args.seed))
        return 0

    print_lock = threading.Lock()
    failures: List[Tuple[str, str]] = []
    threads: List[threading.Thread] = []
    for idx, gpu in enumerate(gpu_ids):
        if not queues[gpu]:
            continue
        if idx > 0:
            # Slight stagger avoids concurrent hub cache initialization on fresh nodes.
            time.sleep(2.0)
        t = threading.Thread(
            target=_execute_worker_queue,
            args=(
                gpu,
                queues[gpu],
                args,
                processed_dir,
                splits_dir,
                checkpoint_root,
                results_dir,
                log_dir,
                print_lock,
                failures,
            ),
            daemon=False,
        )
        t.start()
        threads.append(t)

    for t in threads:
        t.join()

    print("\n### Reduced-Label Baseline Results Summary\n")
    print(format_summary_markdown_table(results_dir=results_dir, seed=args.seed))

    if failures:
        print(f"\nERROR: {len(failures)} run(s) failed:", file=sys.stderr)
        for run_id, reason in failures:
            print(f"  - {run_id}: {reason}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
