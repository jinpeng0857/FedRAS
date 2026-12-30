#!/usr/bin/env python3
"""Colab-ready automated pipeline for CIFAR-100 ResNet-34 FedACG training
and 3-seed CIFAR-100-C evaluation across all paper comparison methods.

Pipeline (Option B: 1 trained checkpoint + 3 evaluation seeds):
  1. train   : Train 1 CIFAR-100 ResNet-34 FedACG checkpoint (500 rounds,
               auto-resume from latest checkpoint_round*.pt, synced to Drive).
  2. stats   : Prepare ReCAP feature moments + BN Fisher statistics.pt.
  3. eval    : Run CIFAR-100-C evaluation across seeds {0, 1, 2} for all paper
               comparison methods (Source, Tent, EATA, SAR, ASR, CoTTA, RoTTA,
               PeTTA, ReCAP, FedRAS).
  4. summary : Aggregate 3-seed mean +/- std into summary.json and summary.csv.

Usage on Google Colab:
  python scripts/run_cifar100_resnet34_colab.py --dry-run
  python scripts/run_cifar100_resnet34_colab.py
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import shutil
import statistics
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence


DEFAULT_METHODS: Sequence[str] = (
    "source",
    "tent",
    "eata",
    "sar",
    "asr",
    "cotta",
    "rotta",
    "petta",
    "recap",
    "fedras",
)

METHOD_DISPLAY: Dict[str, str] = {
    "source": "Source",
    "tent": "Tent",
    "eata": "EATA",
    "sar": "SAR",
    "asr": "ASR",
    "cotta": "CoTTA",
    "rotta": "RoTTA",
    "petta": "PeTTA",
    "recap": "ReCAP",
    "fedras": "FedRAS",
}

FEDRAS_ADAPTIVE_ARGS: List[str] = [
    "--tta_method", "rga_dsr",
    "--revision-ranking", "drift_only",
    "--adapt_lr", "0.001",
    "--rga_sample_reliability_mode", "entropy",
    "--rga_weight_mode", "sample_only",
    "--rga_hybrid_threshold", "0",
    "--rga_anchor_rectify_beta", "0.3",
    "--disable_rga_view_consistency",
    "--dsr_grad_clip_norm", "15",
    "--disable_dsr_reliability_gate",
    "--dsr_hierarchical_budget",
    "--dsr_layer_quota_cap", "0.35",
    "--dsr_selection_criterion", "drift_only",
    "--dsr_continuous_risk",
    "--dsr_risk_gamma_anchor", "0.5",
    "--dsr_risk_rho_min", "0",
    "--dsr_risk_rho_max", "0.10",
    "--dsr_risk_tau_drift", "0.35",
    "--recovery_interval", "10",
    "--restore_strength", "0.7",
    "--dsr_event_trigger",
    "--rga_ablation_variant", "anchor_only",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Automated Colab pipeline: CIFAR-100 ResNet-34 FedACG train + 3-seed paper eval."
    )
    parser.add_argument(
        "--repo-dir",
        type=Path,
        default=Path("/content/FedRAS"),
        help="Repository root directory (default: /content/FedRAS).",
    )
    parser.add_argument(
        "--clean-data-root",
        type=Path,
        default=Path("/content/data/cifar100"),
        help="Clean CIFAR-100 root directory.",
    )
    parser.add_argument(
        "--cifar-c-path",
        type=Path,
        default=Path("/content/data/CIFAR-100-C"),
        help="CIFAR-100-C corruption dataset directory.",
    )
    parser.add_argument(
        "--drive-assets-dir",
        type=Path,
        default=Path("/content/drive/MyDrive/FedRAS_assets"),
        help="Google Drive directory for persistent checkpoints and statistics.",
    )
    parser.add_argument(
        "--out-root",
        type=Path,
        default=Path("/content/drive/MyDrive/FedRAS_outputs/cifar100_resnet34_3seed"),
        help="Output root directory (typically on Google Drive).",
    )
    parser.add_argument("--task-name", default="cifar100_resnet34_colab")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--train-seed", type=int, default=42)
    parser.add_argument("--dataset-seed", type=int, default=21)
    parser.add_argument("--global-rounds", type=int, default=500)
    parser.add_argument("--train-batch-size", type=int, default=64)
    parser.add_argument("--eval-batch-size", type=int, default=128)
    parser.add_argument("--train-num-workers", type=int, default=0)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--max-batches", type=int, default=-1)
    parser.add_argument(
        "--eval-seeds",
        default="0,1,2",
        help="Comma-separated evaluation seeds for 3-run testing (default: 0,1,2).",
    )
    parser.add_argument(
        "--methods",
        default=",".join(DEFAULT_METHODS),
        help="Comma-separated TTA methods to evaluate.",
    )
    parser.add_argument(
        "--stages",
        default="train,stats,eval,summary",
        help="Comma-separated stages to execute: train,stats,eval,summary.",
    )
    parser.add_argument(
        "--continual-only",
        action="store_true",
        help="Pass --review_continual_only to run_case.py (skips domain-wise table).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print commands without executing them.",
    )
    return parser.parse_args()


def run_cmd(cmd: List[str], cwd: Path, log_path: Optional[Path], dry_run: bool) -> None:
    cmd_str = " ".join(cmd)
    print(f"\n[CMD] {cmd_str}", flush=True)
    if dry_run:
        return

    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("w", encoding="utf-8") as log_f:
            proc = subprocess.Popen(
                cmd,
                cwd=str(cwd),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            assert proc.stdout is not None
            for line in proc.stdout:
                sys.stdout.write(line)
                log_f.write(line)
            ret = proc.wait()
    else:
        ret = subprocess.call(cmd, cwd=str(cwd))

    if ret != 0:
        raise RuntimeError(f"Command failed with exit code {ret}: {cmd_str}")


def find_latest_checkpoint(directory: Path) -> Optional[Path]:
    if not directory.is_dir():
        return None
    best_round = -1
    best_path: Optional[Path] = None
    pattern = re.compile(r"checkpoint_round(\d+)\.pt$")
    for p in directory.iterdir():
        m = pattern.match(p.name)
        if m:
            r = int(m.group(1))
            if r > best_round:
                best_round = r
                best_path = p
    return best_path


def stage_train(args: argparse.Namespace) -> Path:
    final_round = args.global_rounds - 1
    rel_ckpt_dir = (
        Path("train/results/cifar100_100clients_alpha0.3_equal/fedacg_resnet34")
        / args.task_name
    )
    local_ckpt_dir = args.repo_dir / rel_ckpt_dir
    drive_ckpt_dir = args.drive_assets_dir / rel_ckpt_dir
    local_final = local_ckpt_dir / f"model_round{final_round}.pt"
    drive_final = drive_ckpt_dir / f"model_round{final_round}.pt"

    if drive_final.is_file():
        print(f"[SKIP][train] Found final checkpoint on Drive: {drive_final}")
        return drive_final
    if local_final.is_file():
        print(f"[SYNC][train] Found local final checkpoint: {local_final}")
        if not args.dry_run:
            drive_ckpt_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(local_final, drive_final)
        return drive_final

    # Auto-resume from latest intermediate checkpoint (prefer Drive if newer)
    resume_ckpt = find_latest_checkpoint(drive_ckpt_dir) or find_latest_checkpoint(local_ckpt_dir)

    cmd = [
        sys.executable, "-m", "train.train_fedacg",
        "--method", "fedacg",
        "--fedacg_mode", "fedacg",
        "--dataset", "cifar100",
        "--dataset_path", str(args.clean_data_root),
        "--backbone", "resnet34",
        "--alpha", "0.3",
        "--num_client", "100",
        "--equal_size",
        "--join_ratio", "0.15",
        "--global_rounds", str(args.global_rounds),
        "--local_epochs", "3",
        "--batch_size", str(args.train_batch_size),
        "--num_workers", str(args.train_num_workers),
        "--learning_rate", "0.05",
        "--momentum", "0.9",
        "--weight_decay", "0.0005",
        "--local_lr_decay", "0.998",
        "--lr_scheduler", "cosine",
        "--label_smoothing", "0.1",
        "--use_randaugment",
        "--randaugment_n", "2",
        "--randaugment_m", "9",
        "--server_momentum", "0.9",
        "--server_lr", "1.0",
        "--ema_decay", "0.999",
        "--ce_weight", "1.0",
        "--prox_weight", "0.01",
        "--num_groups", "32",
        "--eval_clean_every", "50",
        "--eval_freq", "10",
        "--save_freq", "50",
        "--amp",
        "--seed", str(args.train_seed),
        "--dataset_seed", str(args.dataset_seed),
        "--new_dataset_seed", "30",
        "--task_name", args.task_name,
        "--device", args.device,
        "--use_bn_layer",
    ]
    if resume_ckpt is not None:
        print(f"[RESUME][train] Resuming from {resume_ckpt}")
        cmd.extend(["--resume", str(resume_ckpt)])

    run_cmd(cmd, cwd=args.repo_dir, log_path=args.out_root / "train.log", dry_run=args.dry_run)

    if not args.dry_run:
        if not local_final.is_file():
            raise FileNotFoundError(f"Expected trained checkpoint not found: {local_final}")
        drive_ckpt_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(local_final, drive_final)
        print(f"[SYNC][train] Copied checkpoint to Drive: {drive_final}")
    return drive_final


def stage_stats(args: argparse.Namespace, model_path: Path) -> Path:
    stats_path = (
        args.drive_assets_dir
        / "tests"
        / "outputs"
        / f"{args.task_name}_statistics.pt"
    )
    if stats_path.is_file():
        print(f"[SKIP][stats] Already exists: {stats_path}")
        return stats_path

    if not args.dry_run:
        stats_path.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        sys.executable,
        str(args.repo_dir / "prepare_main_statistics.py"),
        "--dataset", "cifar100",
        "--model_path", str(model_path),
        "--anchor_key", "lookahead_anchor",
        "--data_root", str(args.clean_data_root),
        "--batch_size", str(args.eval_batch_size),
        "--num_workers", str(args.num_workers),
        "--seed", "0",
        "--device", args.device,
        "--download",
        "--output_path", str(stats_path),
    ]
    run_cmd(cmd, cwd=args.repo_dir, log_path=args.out_root / "prepare_stats.log", dry_run=args.dry_run)
    return stats_path


def build_eval_cmd(
    args: argparse.Namespace,
    model_path: Path,
    stats_path: Path,
    method: str,
    seed: int,
    out_json: Path,
) -> List[str]:
    run_case = args.repo_dir / "scripts" / "revision_20261018" / "run_case.py"
    cmd = [
        sys.executable,
        str(run_case),
        "--dataset", "cifar100",
        "--federated_method", "fedacg",
        "--anchor_key", "lookahead_anchor",
        "--device", args.device,
        "--cifar_c_path", str(args.cifar_c_path),
        "--clean_data_root", str(args.clean_data_root),
        "--batch_size", str(args.eval_batch_size),
        "--seed", str(seed),
        "--num_workers", str(args.num_workers),
        "--max_batches", str(args.max_batches),
        "--model_path", str(model_path),
        "--statistics_path", str(stats_path),
        "--output_path", str(out_json),
    ]
    if args.continual_only:
        cmd.append("--review_continual_only")

    if method == "fedras":
        cmd.extend(FEDRAS_ADAPTIVE_ARGS)
    else:
        cmd.extend(["--tta_method", method])
    return cmd


def stage_eval(
    args: argparse.Namespace,
    model_path: Path,
    stats_path: Path,
    methods: Sequence[str],
    eval_seeds: Sequence[int],
) -> None:
    total = len(eval_seeds) * len(methods)
    idx = 0
    for seed in eval_seeds:
        for method in methods:
            idx += 1
            out_dir = args.out_root / f"seed{seed}" / method
            out_json = out_dir / "result.json"
            if out_json.is_file():
                print(f"[SKIP][eval {idx}/{total}] seed={seed} method={method}: {out_json}")
                continue
            print(f"\n[RUN][eval {idx}/{total}] seed={seed} method={method}", flush=True)
            cmd = build_eval_cmd(args, model_path, stats_path, method, seed, out_json)
            run_cmd(cmd, cwd=args.repo_dir, log_path=out_dir / "run.log", dry_run=args.dry_run)


def _extract_metrics(result: dict) -> Dict[str, Optional[float]]:
    dw = result.get("domain_wise", {}).get("summary", {}).get("mean_accuracy")
    cont = result.get("continual", {})
    cont_sum = cont.get("summary", {})
    cycles = cont_sum.get("cycle_summaries", [])
    c1 = cycles[0].get("mean_accuracy") if len(cycles) > 0 else None
    c2 = cycles[1].get("mean_accuracy") if len(cycles) > 1 else None
    c3 = cycles[2].get("mean_accuracy") if len(cycles) > 2 else None
    cont_mean = cont_sum.get("mean_accuracy")
    revisit = cont.get("post_stream", {}).get("mean_revisit_accuracy")
    clean = result.get("clean_retention", {}).get("final_clean", {}).get("accuracy")
    return {
        "dw": dw,
        "cycle1": c1,
        "cycle2": c2,
        "cycle3": c3,
        "continual_mean": cont_mean,
        "revisit": revisit,
        "clean": clean,
    }


def _mean_std(values: List[float]) -> Dict[str, Optional[float]]:
    if not values:
        return {"mean": None, "std": None}
    mean_v = statistics.mean(values)
    std_v = statistics.stdev(values) if len(values) > 1 else 0.0
    return {"mean": mean_v, "std": std_v}


def stage_summary(
    args: argparse.Namespace,
    methods: Sequence[str],
    eval_seeds: Sequence[int],
) -> None:
    metric_keys = ("dw", "cycle1", "cycle2", "cycle3", "continual_mean", "revisit", "clean")
    summary: Dict[str, object] = {
        "task_name": args.task_name,
        "eval_seeds": list(eval_seeds),
        "methods": {},
    }
    csv_rows: List[Dict[str, object]] = []

    for method in methods:
        per_seed: Dict[str, Dict[str, Optional[float]]] = {}
        collected: Dict[str, List[float]] = {k: [] for k in metric_keys}
        for seed in eval_seeds:
            out_json = args.out_root / f"seed{seed}" / method / "result.json"
            if not out_json.is_file():
                continue
            data = json.loads(out_json.read_text(encoding="utf-8"))
            metrics = _extract_metrics(data)
            per_seed[f"seed{seed}"] = metrics
            for k in metric_keys:
                v = metrics[k]
                if v is not None and not math.isnan(v):
                    collected[k].append(float(v) * 100.0)

        agg = {k: _mean_std(collected[k]) for k in metric_keys}
        summary["methods"][method] = {
            "display_name": METHOD_DISPLAY.get(method, method),
            "completed_seeds": len(per_seed),
            "per_seed": per_seed,
            "aggregate_pct": agg,
        }

        row: Dict[str, object] = {
            "method": METHOD_DISPLAY.get(method, method),
            "completed_seeds": len(per_seed),
        }
        for k in metric_keys:
            m = agg[k]["mean"]
            s = agg[k]["std"]
            row[f"{k}_mean"] = round(m, 2) if m is not None else ""
            row[f"{k}_std"] = round(s, 2) if s is not None else ""
        csv_rows.append(row)

    if args.dry_run:
        print(f"[DRY-RUN][summary] Would write summary.json and summary.csv to {args.out_root}")
        return

    args.out_root.mkdir(parents=True, exist_ok=True)
    summary_json = args.out_root / "summary.json"
    summary_csv = args.out_root / "summary.csv"
    summary_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    fieldnames = ["method", "completed_seeds"]
    for k in metric_keys:
        fieldnames.extend([f"{k}_mean", f"{k}_std"])
    with summary_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(csv_rows)

    print(f"\n[DONE][summary] Saved {summary_json} and {summary_csv}")
    print("\n| Method | Seeds | DW | Cycle 1 | Cycle 2 | Cycle 3 | Revisit | Clean |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|")
    for row in csv_rows:
        def fmt(k: str) -> str:
            return f"{row[f'{k}_mean']} ± {row[f'{k}_std']}" if row[f"{k}_mean"] != "" else "-"
        print(
            f"| {row['method']} | {row['completed_seeds']} | {fmt('dw')} | "
            f"{fmt('cycle1')} | {fmt('cycle2')} | {fmt('cycle3')} | "
            f"{fmt('revisit')} | {fmt('clean')} |"
        )


def main() -> None:
    args = parse_args()
    stages = [s.strip() for s in args.stages.split(",") if s.strip()]
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    eval_seeds = [int(s.strip()) for s in args.eval_seeds.split(",") if s.strip()]

    final_round = args.global_rounds - 1
    model_path = (
        args.drive_assets_dir
        / "train/results/cifar100_100clients_alpha0.3_equal/fedacg_resnet34"
        / args.task_name
        / f"model_round{final_round}.pt"
    )
    stats_path = (
        args.drive_assets_dir
        / "tests"
        / "outputs"
        / f"{args.task_name}_statistics.pt"
    )

    if "train" in stages:
        model_path = stage_train(args)
    if "stats" in stages:
        stats_path = stage_stats(args, model_path)
    if "eval" in stages:
        stage_eval(args, model_path, stats_path, methods, eval_seeds)
    if "summary" in stages:
        stage_summary(args, methods, eval_seeds)


if __name__ == "__main__":
    main()
