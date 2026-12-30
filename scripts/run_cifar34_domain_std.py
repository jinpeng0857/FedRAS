"""One FedACG checkpoint, three paired test orders, domain-wise only."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import random
import statistics
import subprocess
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
from torch.utils.data import DataLoader
import main_test as mt
from evaluator import engine as eng, corruption_runner as cr, dataset as ds
from scripts.revision_20261018.runtime import (
    install_mechanism_controls,
    finalize_mechanism_controls,
)
from sparse_restore import load_fishers

SEEDS = (0, 1, 2)
METHODS = ("tent", "eata", "sar", "asr", "recap", "fedras")


def arguments(method, model, stats, clean, corr, device, workers, seed):
    opts = [
        "--dataset",
        "cifar100",
        "--tta_method",
        "rga_dsr" if method == "fedras" else method,
        "--model_path",
        str(model),
        "--statistics_path",
        str(stats),
        "--output_path",
        "unused.json",
        "--clean_data_root",
        str(clean),
        "--cifar_c_path",
        str(corr),
        "--device",
        str(device),
        "--batch_size",
        "128",
        "--adapt_lr",
        "0.001",
        "--num_workers",
        str(workers),
        "--seed",
        str(seed),
        "--dsr_grad_clip_norm",
        "15",
        "--margin_threshold",
        "0.15",
    ]
    if method == "fedras":
        opts += [
            "--rga_sample_reliability_mode",
            "entropy",
            "--rga_weight_mode",
            "sample_only",
            "--rga_batch_mean",
            "--rga_hybrid_threshold",
            "0",
            "--rga_anchor_rectify_beta",
            "0.3",
            "--disable_rga_view_consistency",
            "--disable_dsr_reliability_gate",
            "--dsr_hierarchical_budget",
            "--dsr_layer_quota_cap",
            "0.35",
            "--dsr_selection_criterion",
            "drift_only",
            "--dsr_continuous_risk",
            "--dsr_risk_gamma_anchor",
            "0.5",
            "--dsr_risk_rho_min",
            "0",
            "--dsr_risk_rho_max",
            "0.10",
            "--dsr_risk_tau_drift",
            "0.35",
            "--recovery_interval",
            "10",
            "--restore_strength",
            "0.7",
            "--rga_ablation_variant",
            "anchor_only",
            "--fedras_bn_scope",
            "excluding_layer4",
            "--dsr_event_trigger",
        ]
    with patch.object(sys, "argv", ["main_test.py", *opts]):
        a = mt.parse_args()
    a.public_tta_method = a.tta_method
    a.tta_method = mt.resolve_tta_method(a.tta_method)
    a._adapt_lr_explicit = True
    mt.apply_official_baseline_config(a)
    mt.apply_fedras_primary_config(a, a.public_tta_method)
    a.sample_filter = {
        "eata": "eata",
        "tent": "all_samples",
        "asr": "asr_entropy",
        "fedras": "soft_reliability_all_samples",
    }.get(method, "margin")
    return a


def evaluate(a, device, seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    # Preserve the original CIFAR order as the reference run.
    indices = (
        list(range(10000)) if seed == 0 else np.random.RandomState(seed).permutation(10000).tolist()
    )

    def loader(args, name):
        data, _ = ds.make_corruption_loader(args, name)
        if len(data) != len(indices):
            raise ValueError(f"{name}: expected 10000 samples")
        return data, DataLoader(
            data,
            batch_size=args.batch_size,
            sampler=indices,
            num_workers=args.num_workers,
            pin_memory=device.type == "cuda",
            generator=torch.Generator().manual_seed(seed),
        )

    fv, meta = eng.load_feature_statistics(a.statistics_path)
    fishers = load_fishers(a.statistics_path)
    scores = {}
    with patch.object(cr, "make_corruption_loader", loader):
        for name in eng.CORRUPTIONS:
            adapter, _ = eng.build_main_adapter(a, device, fv, fishers, meta)
            if a.tta_method == "rga_dsr":
                if a.rga_normalize_by_weight:
                    raise ValueError("FedRAS requires batch mean")
                install_mechanism_controls(
                    adapter, controller="disagreement", ranking="drift_only", beta=0.3
                )
            block = cr.evaluate_corruption(a, adapter, name, device, flush_adapter=True)
            if hasattr(adapter, "mechanism_controls"):
                finalize_mechanism_controls(adapter)
            del adapter
            if block["total"] != 10000 or not 0 <= block["correct"] <= 10000:
                raise ValueError(f"Incomplete domain: {name}")
            scores[name] = 100 * block["correct"] / block["total"]
            print(f"{name}: {scores[name]:.2f}%", flush=True)
    if len(scores) != 15:
        raise ValueError("Expected 15 domains")
    scores["Avg"] = statistics.mean(scores.values())
    return scores


def summarize(method, runs):
    for name in runs[0]:
        values = [runs[s][name] for s in SEEDS]
        yield [method, name, *values, statistics.mean(values), statistics.stdev(values)]


def fingerprint(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def save_json(path, record):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(record, indent=2), encoding="utf-8")
    temp.replace(path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True, type=Path)
    p.add_argument("--cifar-c", required=True, type=Path)
    inputs = p.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--stats", type=Path, help="Statistics from this checkpoint")
    inputs.add_argument("--clean", type=Path, help="Local clean CIFAR-100 root for statistics")
    p.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    p.add_argument("--download", action="store_true", help="Download clean CIFAR-100 if missing")
    p.add_argument("--out", type=Path, default=Path("outputs/cifar34_domain_std"))
    p.add_argument("--device", default="cuda")
    p.add_argument("--workers", type=int, default=2)
    opt = p.parse_args()
    model, backbone = eng.load_deployment_model(str(opt.model), torch.device("cpu"))
    if backbone != "resnet34" or model.fc.out_features != 100:
        p.error("Expected CIFAR-100 ResNet-34 lookahead_anchor")
    del model
    device = mt.resolve_device(opt.device)
    files = [opt.cifar_c / f"{name}.npy" for name in ["labels", *eng.CORRUPTIONS]]
    for path in files:
        if not path.is_file():
            p.error(f"Missing CIFAR-100-C file: {path}")
    opt.out.mkdir(parents=True, exist_ok=True)
    manifest = opt.out / "protocol.json"
    binding = dict(
        model=fingerprint(opt.model),
        script=fingerprint(Path(__file__)),
        data={path.name: fingerprint(path) for path in files},
        stats=fingerprint(opt.stats) if opt.stats else "generated",
        methods=list(opt.methods),
        seeds=list(SEEDS),
        severity=ds.SEVERITY,
    )
    if manifest.exists():
        if json.loads(manifest.read_text()) != binding:
            p.error("Inputs or protocol changed. Choose a new --out directory.")
    elif any(opt.out.iterdir()):
        p.error("Choose an empty --out directory.")
    else:
        save_json(manifest, binding)
    stats = opt.stats or opt.out / "statistics.pt"
    if opt.clean and not stats.exists():
        pending = opt.out / "statistics.pending.pt"
        subprocess.run(
            [
                sys.executable,
                str(ROOT / "prepare_main_statistics.py"),
                "--dataset",
                "cifar100",
                "--model_path",
                str(opt.model),
                "--anchor_key",
                "lookahead_anchor",
                "--data_root",
                str(opt.clean),
                "--batch_size",
                "128",
                "--num_workers",
                str(opt.workers),
                "--device",
                str(device),
                "--seed",
                "0",
                "--output_path",
                str(pending),
                *(["--download"] if opt.download else []),
            ],
            check=True,
        )
        pending.replace(stats)
    stats_hash = fingerprint(stats)
    with (opt.out / "summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            ["method", "domain", "seed0_pct", "seed1_pct", "seed2_pct", "mean_pct", "std_pp"]
        )
        for method in opt.methods:
            runs = {}
            for seed in SEEDS:
                print(f"{method} seed={seed}", flush=True)
                destination = opt.out / f"{method}_seed{seed}.json"
                if destination.exists():
                    record = json.loads(destination.read_text())
                    scores = record["accuracy_pct"]
                    if (
                        record["statistics_sha256"] != stats_hash
                        or record["method"] != method
                        or record["seed"] != seed
                        or set(scores) != {*eng.CORRUPTIONS, "Avg"}
                    ):
                        p.error(f"Incompatible result: {destination}")
                    runs[seed] = scores
                    continue
                a = arguments(
                    method,
                    opt.model,
                    stats,
                    opt.clean or ".",
                    opt.cifar_c,
                    device,
                    opt.workers,
                    seed,
                )
                runs[seed] = evaluate(a, device, seed)
                record = dict(
                    method=method,
                    seed=seed,
                    model=str(opt.model.resolve()),
                    statistics=str(stats.resolve()),
                    statistics_sha256=stats_hash,
                    accuracy_pct=runs[seed],
                )
                save_json(destination, record)
            rows = list(summarize(method, runs))
            writer.writerows(rows)
            stream.flush()
            print(f"{method} DW: {rows[-1][-2]:.3f} +/- {rows[-1][-1]:.3f}")


if __name__ == "__main__":
    main()
