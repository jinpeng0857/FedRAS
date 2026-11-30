#!/usr/bin/env python3
"""Run only the missing/outdated FedRAS trials on Google Colab to unify paper tables.

Missing trials identified in main.tex (2026-11-30):
1. Table 7 / 8 / 13 / 14 / Fig. 3:
   - components/run{1,2,3}/base
   - components/run{1,2,3}/rga_only
2. Table 12 (run1 sensitivity):
   - sensitivity/betaA_0.1, betaA_0.2, betaA_0.5  (0.3 is components/run1/fedras)
   - sensitivity/cap_0.20, cap_0.50               (0.35 is components/run1/fedras)

Usage on Colab:
    python scripts/run_missing_experiments_colab.py --dry-run
    python scripts/run_missing_experiments_colab.py
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path
from typing import Dict, List


RUN_CASE_PY = "/content/FedRAS/scripts/revision_20261018/run_case.py"
CIFAR_C_PATH = "/content/data/CIFAR-100-C"
CLEAN_DATA_ROOT = "/content/data/cifar100"
OUT_BASE = Path("/content/drive/MyDrive/FedRAS_outputs/paper_todo_experiments")

RUNS: Dict[str, Dict[str, str]] = {
    "run1": {
        "model": "/content/drive/MyDrive/FedRAS_assets/train/results/cifar100_100clients_alpha0.3_equal/fedacg_resnet18/cifar100_resnet18_run1/model_round499.pt",
        "stats": "/content/drive/MyDrive/FedRAS_assets/tests/outputs/fedacg_run1_statistics.pt",
    },
    "run2": {
        "model": "/content/drive/MyDrive/FedRAS_assets/train/results/cifar100_100clients_alpha0.3_equal/fedacg_resnet18/run2/model_round499.pt",
        "stats": "/content/drive/MyDrive/FedRAS_assets/tests/outputs/fedacg_run2_statistics.pt",
    },
    "run3": {
        "model": "/content/drive/MyDrive/FedRAS_assets/train/results/cifar100_100clients_alpha0.3_equal/fedacg_resnet18/run3/model_round499.pt",
        "stats": "/content/drive/MyDrive/FedRAS_assets/tests/outputs/fedacg_run3_statistics.pt",
    },
}


def build_common_args(
    run_id: str,
    model_path: str,
    stats_path: str,
    out_dir: Path,
    beta_a: str = "0.3",
    rho_max: str = "0.10",
    cap: str = "0.35",
    ablation_variant: str = "anchor_only",
    diag_flag: bool = False,
    review_beta_a: str | None = None,
) -> List[str]:
    """Build CLI args matching complete.json from the 2026-11-30 Colab runs."""
    args = [
        sys.executable,
        RUN_CASE_PY,
        "--dataset", "cifar100",
        "--federated_method", "fedacg",
        "--anchor_key", "lookahead_anchor",
        "--tta_method", "dlrs_fslr",
        "--revision-ranking", "drift_only",
        "--review_continual_only",
        "--device", "cuda:0",
        "--cifar_c_path", CIFAR_C_PATH,
        "--clean_data_root", CLEAN_DATA_ROOT,
        "--batch_size", "128",
        "--seed", "0",
        "--num_workers", "0",
        "--max_batches", "-1",
        "--adapt_lr", "0.001",
        "--dlrs_sample_reliability_mode", "entropy",
        "--dlrs_weight_mode", "sample_only",
        "--dlrs_hybrid_threshold", "0",
        "--dlrs_anchor_rectify_beta", beta_a,
        "--disable_dlrs_view_consistency",
        "--fslr_grad_clip_norm", "15",
        "--disable_fslr_reliability_gate",
        "--fslr_hierarchical_budget",
        "--fslr_layer_quota_cap", cap,
        "--fslr_selection_criterion", "drift_only",
        "--model_path", model_path,
        "--statistics_path", stats_path,
        "--output_path", str(out_dir / "result.json"),
        "--fslr_continuous_risk",
        "--fslr_risk_gamma_anchor", "0.5",
        "--fslr_risk_rho_min", "0",
        "--fslr_risk_rho_max", rho_max,
        "--fslr_risk_tau_drift", "0.35",
        "--recovery_interval", "10",
        "--restore_strength", "0.7",
        "--fslr_event_trigger",
        "--dlrs_ablation_variant", ablation_variant,
    ]
    if diag_flag:
        args.append("--anchor_disagreement_diagnostic")
    args.extend([
        "--review_diagnostics_path", str(out_dir / "diagnostics.jsonl"),
        "--review_run_id", run_id,
        "--review_beta_a", review_beta_a if review_beta_a is not None else beta_a,
    ])
    return args


def build_trials() -> List[Dict[str, object]]:
    """Collect the 11 missing trials needed to unify Tables 7, 8, 12, 13, 14."""
    trials: List[Dict[str, object]] = []

    # 1. Component ablations: Base & RGA-only across run1..run3 (6 trials)
    for run_name, paths in RUNS.items():
        # Base: uniform weights (no RGA) + rho_max=0 (no DSR)
        rid_base = f"components/{run_name}/base"
        out_base = OUT_BASE / rid_base
        trials.append({
            "run_id": rid_base,
            "out_dir": out_base,
            "cmd": build_common_args(
                run_id=rid_base,
                model_path=paths["model"],
                stats_path=paths["stats"],
                out_dir=out_base,
                beta_a="0.3",
                rho_max="0",
                ablation_variant="uniform_recap",
                diag_flag=True,
                review_beta_a="0",
            ),
        })

        # RGA only: anchor_only (RGA) + rho_max=0 (no DSR)
        rid_rga = f"components/{run_name}/rga_only"
        out_rga = OUT_BASE / rid_rga
        trials.append({
            "run_id": rid_rga,
            "out_dir": out_rga,
            "cmd": build_common_args(
                run_id=rid_rga,
                model_path=paths["model"],
                stats_path=paths["stats"],
                out_dir=out_rga,
                beta_a="0.3",
                rho_max="0",
                ablation_variant="anchor_only",
                diag_flag=False,
                review_beta_a="0.3",
            ),
        })

    # 2. Table 12 sensitivity on run1: beta_a & Cap (5 trials)
    r1 = RUNS["run1"]
    for beta in ("0.1", "0.2", "0.5"):
        rid = f"sensitivity/betaA_{beta}"
        out_dir = OUT_BASE / rid
        trials.append({
            "run_id": rid,
            "out_dir": out_dir,
            "cmd": build_common_args(
                run_id=rid,
                model_path=r1["model"],
                stats_path=r1["stats"],
                out_dir=out_dir,
                beta_a=beta,
                rho_max="0.10",
                cap="0.35",
            ),
        })

    for cap in ("0.20", "0.50"):
        rid = f"sensitivity/cap_{cap}"
        out_dir = OUT_BASE / rid
        trials.append({
            "run_id": rid,
            "out_dir": out_dir,
            "cmd": build_common_args(
                run_id=rid,
                model_path=r1["model"],
                stats_path=r1["stats"],
                out_dir=out_dir,
                beta_a="0.3",
                rho_max="0.10",
                cap=cap,
            ),
        })

    return trials


def main() -> None:
    parser = argparse.ArgumentParser(description="Run missing FedRAS trials on Colab.")
    parser.add_argument("--dry-run", action="store_true", help="Print commands without running.")
    parser.add_argument("--force", action="store_true", help="Rerun even if result.json exists.")
    args = parser.parse_args()

    trials = build_trials()
    print(f"Total missing trials scheduled: {len(trials)}")

    for idx, t in enumerate(trials, 1):
        run_id = str(t["run_id"])
        out_dir = Path(t["out_dir"])  # type: ignore[arg-type]
        result_file = out_dir / "result.json"
        cmd: List[str] = t["cmd"]  # type: ignore[assignment]

        if result_file.exists() and not args.force:
            print(f"[{idx}/{len(trials)}] SKIP (already exists): {run_id}")
            continue

        print(f"[{idx}/{len(trials)}] RUN: {run_id}")
        if args.dry_run:
            print("  ", " ".join(cmd))
            continue

        out_dir.mkdir(parents=True, exist_ok=True)
        log_path = out_dir / "run.log"
        env = os.environ.copy()
        env.setdefault("PYTHONUNBUFFERED", "1")
        with log_path.open("w", encoding="utf-8") as log_f:
            proc = subprocess.run(cmd, stdout=log_f, stderr=subprocess.STDOUT, env=env)
        if proc.returncode != 0:
            raise RuntimeError(f"Trial {run_id} failed (exit={proc.returncode}); see {log_path}")

    print("Done. Run organize.py after downloading outputs to refresh summary tables.")


if __name__ == "__main__":
    main()
