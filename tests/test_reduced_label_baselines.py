"""CPU unit tests for the dual-GPU reduced-label baseline orchestrator."""

import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.dataset import ACDCSegDataset  # noqa: E402
from src.run_reduced_label_baselines import (  # noqa: E402
    ARCHITECTURES,
    EXPECTED_SPLIT_COUNTS,
    REDUCED_FRACTIONS,
    REFERENCE_100PCT_RUNS,
    balance_gpu_queues,
    build_run_catalog,
    build_run_config,
    build_train_and_eval_commands,
    cleanup_intermediate_checkpoints,
    filter_runs,
    format_summary_markdown_table,
    is_verified_test_metrics,
    main as runner_main,
    parse_gpu_list,
    read_split_patient_ids,
    verify_split_isolation,
    write_run_config,
)


def _create_synthetic_processed_dir(processed_dir: Path, patient_ids) -> None:
    """Create tiny 8x8 synthetic `.npz` slices for the requested patient IDs."""
    processed_dir.mkdir(parents=True, exist_ok=True)
    img = np.zeros((8, 8), dtype=np.float32)
    mask = np.zeros((8, 8), dtype=np.int64)
    mask[2:6, 2:6] = 1
    for pid in patient_ids:
        np.savez(
            processed_dir / f"{pid}_frame00_slice00.npz",
            image=img,
            mask=mask,
            patient_id=pid,
            slice_idx=0,
            frame_idx=0,
            phase="ED",
        )


def _write_verified_metrics(
    results_dir: Path,
    run_id: str,
    label_fraction: int,
    seed: int = 42,
    n_patients: int = 20,
    n_slices: int = 398,
    mean_dice: float = 0.75,
    mean_hd95: float = 5.2,
) -> Path:
    metrics_path = results_dir / run_id / "test_metrics.json"
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "run_id": run_id,
        "label_fraction": label_fraction,
        "seed": seed,
        "n_patients": n_patients,
        "n_slices": n_slices,
        "per_patient": {
            f"patient{i:03d}": {"Mean_Dice": mean_dice} for i in range(1, n_patients + 1)
        },
        "mean": {
            "Mean_Dice": mean_dice,
            "Mean_HD95": mean_hd95,
            "LV_Dice": mean_dice,
            "Myocardium_Dice": mean_dice,
            "RV_Dice": mean_dice,
        },
        "std": {"Mean_Dice": 0.05, "Mean_HD95": 1.1},
    }
    metrics_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return metrics_path


class TestReducedLabelBaselines(unittest.TestCase):
    def setUp(self) -> None:
        self.splits_dir = REPO_ROOT / "data" / "splits"
        self.configs_dir = REPO_ROOT / "configs"

    def test_catalog_contains_all_nine_runs(self) -> None:
        catalog = build_run_catalog(seed=42)
        self.assertEqual(len(catalog), 9)
        seen_ids = {r.run_id for r in catalog}
        expected_ids = {
            f"baseline_{arch}_{frac}pct_seed42"
            for arch in ARCHITECTURES
            for frac in REDUCED_FRACTIONS
        }
        self.assertEqual(seen_ids, expected_ids)

    def test_filter_runs_accepts_short_and_full_tokens(self) -> None:
        catalog = build_run_catalog(seed=42)
        filtered = filter_runs(catalog, ["transunet_10", "baseline_segformer_50pct_seed42"])
        self.assertEqual(
            [r.run_id for r in filtered],
            ["baseline_segformer_50pct_seed42", "baseline_transunet_10pct_seed42"],
        )
        with self.assertRaises(ValueError):
            filter_runs(catalog, ["nonexistent_99"])

    def test_generated_configs_preserve_canonical_params_and_exact_splits(self) -> None:
        catalog = build_run_catalog(seed=42)
        train_patients = set(read_split_patient_ids(self.splits_dir / "train_patients.txt"))
        val_patients = set(read_split_patient_ids(self.splits_dir / "val_patients.txt"))
        test_patients = set(read_split_patient_ids(self.splits_dir / "test_patients.txt"))

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            processed_dir = tmp_path / "processed"
            _create_synthetic_processed_dir(
                processed_dir, sorted(train_patients | val_patients | test_patients)
            )
            checkpoint_root = tmp_path / "ckpts"
            results_dir = tmp_path / "results"
            log_dir = tmp_path / "logs"

            # Verify split isolation and ACDCSegDataset patient counts once per fraction
            for frac, expected_count in EXPECTED_SPLIT_COUNTS.items():
                train_split, val_split, test_split, pids = verify_split_isolation(
                    self.splits_dir, frac, enforce_canonical_counts=True
                )
                self.assertEqual(len(pids), expected_count)
                self.assertTrue(set(pids).issubset(train_patients))
                self.assertEqual(set(pids) & val_patients, set())
                self.assertEqual(set(pids) & test_patients, set())
                self.assertEqual(val_split.name, "val_patients.txt")
                self.assertEqual(test_split.name, "test_patients.txt")

            for run in catalog:
                canonical_cfg = yaml.safe_load(
                    (self.configs_dir / f"baseline_{run.arch}.yaml").read_text(encoding="utf-8")
                )
                cfg = build_run_config(
                    run=run,
                    processed_dir=processed_dir,
                    splits_dir=self.splits_dir,
                    checkpoint_root=checkpoint_root,
                    results_dir=results_dir,
                    log_dir=log_dir,
                    device="cuda",
                    enforce_canonical_counts=True,
                )
                config_file = write_run_config(cfg, checkpoint_root / run.run_id / "config.yaml")
                loaded = yaml.safe_load(config_file.read_text(encoding="utf-8"))

                self.assertEqual(loaded["experiment_name"], run.run_id)
                self.assertEqual(loaded["random_seed"], 42)
                self.assertEqual(loaded["device"], "cuda")
                self.assertEqual(
                    Path(loaded["logging"]["checkpoint_dir"]), checkpoint_root / run.run_id
                )
                self.assertEqual(Path(loaded["logging"]["results_dir"]), results_dir)
                self.assertEqual(
                    Path(loaded["logging"]["output_dir"]), results_dir / run.run_id
                )
                self.assertEqual(Path(loaded["logging"]["log_dir"]), log_dir / run.run_id)

                # Canonical model, training, loss blocks untouched
                self.assertEqual(loaded["model"], canonical_cfg["model"])
                self.assertEqual(loaded["training"], canonical_cfg["training"])
                self.assertEqual(loaded["loss"], canonical_cfg["loss"])

                # Float label_fraction == 1.0 prevents double-subsampling of labeled_{frac}.txt
                self.assertIsInstance(loaded["data"]["label_fraction"], float)
                self.assertEqual(loaded["data"]["label_fraction"], 1.0)
                self.assertEqual(
                    Path(loaded["data"]["train_split"]).name,
                    f"labeled_{run.label_fraction}.txt",
                )

                ds = ACDCSegDataset(
                    processed_dir=loaded["data"]["processed_dir"],
                    split_file=loaded["data"]["train_split"],
                    label_fraction=loaded["data"]["label_fraction"],
                    seed=loaded["random_seed"],
                )
                ds_patients = ds.get_patient_ids()
                expected_pids = read_split_patient_ids(Path(loaded["data"]["train_split"]))
                self.assertEqual(len(ds_patients), EXPECTED_SPLIT_COUNTS[run.label_fraction])
                self.assertEqual(ds_patients, sorted(expected_pids))
                self.assertEqual(set(ds_patients) & val_patients, set())
                self.assertEqual(set(ds_patients) & test_patients, set())

    def test_verify_split_isolation_rejects_overlap_and_wrong_count(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            splits_dir = Path(tmpdir)
            (splits_dir / "val_patients.txt").write_text("patient001\npatient002\n", encoding="utf-8")
            (splits_dir / "test_patients.txt").write_text("patient003\n", encoding="utf-8")

            # Overlap with val fails immediately
            (splits_dir / "labeled_10.txt").write_text(
                "\n".join([f"patient{i:03d}" for i in range(1, 8)]) + "\n", encoding="utf-8"
            )
            with self.assertRaises(ValueError):
                verify_split_isolation(splits_dir, 10, enforce_canonical_counts=True)

            # Wrong patient count fails when enforce_canonical_counts=True
            (splits_dir / "labeled_10.txt").write_text(
                "\n".join([f"patient{i:03d}" for i in range(10, 15)]) + "\n", encoding="utf-8"
            )
            with self.assertRaises(ValueError):
                verify_split_isolation(splits_dir, 10, enforce_canonical_counts=True)

    def test_dual_gpu_queue_balancing(self) -> None:
        catalog = build_run_catalog(seed=42)
        self.assertEqual(parse_gpu_list("0, 1"), ["0", "1"])
        queues = balance_gpu_queues(catalog, ["0", "1"])

        self.assertEqual(set(queues.keys()), {"0", "1"})
        self.assertTrue(len(queues["0"]) > 0 and len(queues["1"]) > 0)

        queued_ids = [r.run_id for q in queues.values() for r in q]
        self.assertEqual(len(queued_ids), 9)
        self.assertEqual(set(queued_ids), {r.run_id for r in catalog})

        # Heaviest 50% runs (TransUNet-50 and SwinUnet-50) should land on separate GPUs
        gpu0_ids = {r.run_id for r in queues["0"]}
        gpu1_ids = {r.run_id for r in queues["1"]}
        self.assertNotEqual(
            "baseline_transunet_50pct_seed42" in gpu0_ids,
            "baseline_swin_unet_50pct_seed42" in gpu0_ids,
        )
        self.assertIn("baseline_swin_unet_50pct_seed42", gpu0_ids | gpu1_ids)

        cost0 = sum(r.estimated_cost for r in queues["0"])
        cost1 = sum(r.estimated_cost for r in queues["1"])
        max_single = max(r.estimated_cost for r in catalog)
        self.assertLessEqual(abs(cost0 - cost1), max_single)

    def test_is_verified_test_metrics_and_checkpoint_cleanup(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            results_dir = tmp_path / "results"
            run_id = "baseline_segformer_10pct_seed42"

            # Valid metrics
            metrics_path = _write_verified_metrics(
                results_dir, run_id, label_fraction=10, seed=42, n_patients=20, n_slices=398
            )
            self.assertTrue(is_verified_test_metrics(metrics_path, run_id, 10, 42))

            # Wrong patient count / slice count / fraction / seed / run_id rejected
            self.assertFalse(
                is_verified_test_metrics(metrics_path, run_id, 25, 42)
            )
            self.assertFalse(
                is_verified_test_metrics(metrics_path, "other_run", 10, 42)
            )
            self.assertFalse(
                is_verified_test_metrics(metrics_path, run_id, 10, 99)
            )

            bad_patients = _write_verified_metrics(
                results_dir, "bad_patients", label_fraction=10, n_patients=19
            )
            self.assertFalse(is_verified_test_metrics(bad_patients, "bad_patients", 10, 42))

            bad_slices = _write_verified_metrics(
                results_dir, "bad_slices", label_fraction=10, n_slices=390
            )
            self.assertFalse(is_verified_test_metrics(bad_slices, "bad_slices", 10, 42))

            corrupted = tmp_path / "corrupt.json"
            corrupted.write_text("{not valid json", encoding="utf-8")
            self.assertFalse(is_verified_test_metrics(corrupted, run_id, 10, 42))

            # Checkpoint cleanup prunes *_latest.pth and *_final.pth but keeps *_best.pth
            ckpt_dir = tmp_path / "ckpts" / run_id
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            best_ckpt = ckpt_dir / f"{run_id}_best.pth"
            latest_ckpt = ckpt_dir / f"{run_id}_latest.pth"
            final_ckpt = ckpt_dir / f"{run_id}_final.pth"
            history_json = ckpt_dir / f"{run_id}_history.json"
            for p in (best_ckpt, latest_ckpt, final_ckpt, history_json):
                p.write_text("stub", encoding="utf-8")

            removed = cleanup_intermediate_checkpoints(ckpt_dir, run_id)
            self.assertEqual({p.name for p in removed}, {latest_ckpt.name, final_ckpt.name})
            self.assertTrue(best_ckpt.exists())
            self.assertTrue(history_json.exists())
            self.assertFalse(latest_ckpt.exists())
            self.assertFalse(final_ckpt.exists())

    def test_build_train_and_eval_commands_and_summary_table(self) -> None:
        run = filter_runs(build_run_catalog(seed=42), ["transunet_25"])[0]
        train_cmd, eval_cmd = build_train_and_eval_commands(
            run=run,
            config_path=Path("/tmp/cfg.yaml"),
            checkpoint_path=Path(f"/tmp/ckpts/{run.run_id}_best.pth"),
            processed_dir=Path("/kaggle/input/acdc"),
            device="cuda",
            batch_size=8,
            python_executable="/usr/bin/python3",
        )
        self.assertIn("src.train", train_cmd)
        self.assertIn("--experiment-name", train_cmd)
        self.assertIn(run.run_id, train_cmd)
        self.assertIn("--batch-size", train_cmd)
        self.assertIn("src.evaluate_test", eval_cmd)
        self.assertIn("--checkpoint-path", eval_cmd)
        self.assertIn("--label-fraction", eval_cmd)
        self.assertIn("25", eval_cmd)
        self.assertIn("--processed-dir", eval_cmd)

        with tempfile.TemporaryDirectory() as tmpdir:
            results_dir = Path(tmpdir) / "results"
            _write_verified_metrics(
                results_dir,
                "baseline_transunet_25pct_seed42",
                label_fraction=25,
                mean_dice=0.7712,
                mean_hd95=4.81,
            )
            _write_verified_metrics(
                results_dir,
                REFERENCE_100PCT_RUNS["transunet"],
                label_fraction=100,
                mean_dice=0.8189,
                mean_hd95=3.70,
            )
            table = format_summary_markdown_table(results_dir, seed=42)
            self.assertIn("0.7712", table)
            self.assertIn("0.8189", table)
            self.assertIn("TransUNet", table)

    def test_cli_dry_run_skips_verified_and_writes_configs(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            processed_dir = tmp_path / "processed"
            train_patients = read_split_patient_ids(self.splits_dir / "train_patients.txt")
            val_patients = read_split_patient_ids(self.splits_dir / "val_patients.txt")
            test_patients = read_split_patient_ids(self.splits_dir / "test_patients.txt")
            _create_synthetic_processed_dir(
                processed_dir, train_patients + val_patients + test_patients
            )

            ckpt_root = tmp_path / "ckpts"
            results_dir = tmp_path / "results"
            log_dir = tmp_path / "logs"

            # Mark one run as already verified
            verified_id = "baseline_segformer_10pct_seed42"
            _write_verified_metrics(results_dir, verified_id, label_fraction=10, seed=42)

            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                rc = runner_main(
                    [
                        "--dry-run",
                        "--gpus",
                        "0,1",
                        "--processed-dir",
                        str(processed_dir),
                        "--splits-dir",
                        str(self.splits_dir),
                        "--checkpoint-root",
                        str(ckpt_root),
                        "--results-dir",
                        str(results_dir),
                        "--log-dir",
                        str(log_dir),
                    ]
                )
            self.assertEqual(rc, 0)
            out_text = stdout.getvalue()
            self.assertIn(f"[SKIP] {verified_id}", out_text)
            self.assertIn("DRY-RUN", out_text)

            # Remaining 8 unverified runs get their isolated config YAML written
            written_configs = sorted((ckpt_root / "configs").glob("*.yaml"))
            self.assertEqual(len(written_configs), 8)
            written_run_ids = {p.stem for p in written_configs}
            self.assertNotIn(verified_id, written_run_ids)
            self.assertIn("baseline_transunet_50pct_seed42", written_run_ids)


if __name__ == "__main__":
    unittest.main()
