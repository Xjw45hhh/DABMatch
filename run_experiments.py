#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
run_experiments.py — run the full set of baselines / ablations and summarize results.

Each experiment overrides a few keys on top of the base config and runs ``train.train``.
Metrics are collected from the ``final.pth`` written by train.py and summarized into a table
(+ optional CSV) so you can compare mAP / F1 across methods.

Usage
-----
    # run everything, write a CSV summary
    python run_experiments.py --out_csv results_summary.csv
    python run_experiments.py --out_csv aug_results_summary.csv

    # only run a subset
    python run_experiments.py --only A_sup_mlgcn_bce,,C_ssl_mlgcn,H_weak_sup_bce --out_csv bce_results_summary.csv
    python run_experiments.py --only E_ssl_gap_bce,F_ssl_gmp_bce,G_ssl_gcn_identity
    python run_experiments.py --only B_sup_mlgcn_asl,D_ssl_mlgcn,H_weak_sup_asl,E_ssl_gap_asl,F_ssl_gmp_asl --out_csv grouped_results_summary.csv
    python run_experiments.py --only C_cap_container_pos025,C_cap_person085 --out_csv c_p_r_d_ablation.csv
    python run_experiments.py --only C_cap_baseline,C_cap_tail_control_joint
    python run_experiments.py --only C_ablation_only_neg
"""

import argparse
import gc
import os
import sys
import time

if sys.platform.startswith("win"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch

import train as train_mod


# Each experiment: name -> (description, override-dict). Keys override the base config.
def build_matrix():
    base = {}
    M = {}
    M["A_sup_mlgcn_bce"] = ("Sup-only ML-GCN + BCE                    ", {
        "labeled_ratio": 1.0, "loss": "bce",
        "lambda_u": 0.0, "lambda_e": 0.0, "use_ema_teacher": False,
        "save_name": "A_sup_mlgcn_bce",
    })

    M["B_sup_mlgcn_asl"] = ("Sup-only ML-GCN + ASL                    ", {
        "labeled_ratio": 1.0, "loss": "asl",
        "lambda_u": 0.0, "lambda_e": 0.0, "use_ema_teacher": False,
        "save_name": "B_sup_mlgcn_asl",
    })

    M["C_ssl_mlgcn"] = ("SSL FreeMatch+ML-GCN, BCE loss           ", {
        "save_name": "C_ssl_baseline_bce",
    })

    M["C_ablation_hard"] = (
        "Current method: positive threshold, positives only", {
        "hard_label": True,
        "save_name": "C_ablation_hard",
    })
    M["C_ablation_no_conf"] = (
        "Current method: positive threshold, positives only", {
        "conf_pow": 0.0,
        "save_name": "C_ablation_no_conf",
    })
    M["C_ablation_global"] = (
        "Current method: positive threshold, positives only", {
        "unsup_pos_neg_balance": False,
        "save_name": "C_ablation_global",
    })

    M["C_ablation_only_neg"] = (
        "Current method: positive threshold, positives only", {
        "pseudo_pos_fraction": 0.0,
        "save_name": "C_ablation_only_neg",
    })

    # New output names preserve the historical C_cap_* results. These are candidate
    # controls, not a validated optimum. Door keeps the reference settings: its
    # high-confidence positives were clean but scarce, and fraction=0.75 hurt test AP.
    # First isolate changes; only then evaluate per-class pairs and joint controls.
    def add_reliability(name, description, **overrides):
        settings = {
            "loss": "bce", "labeled_ratio": 0.2,
            "lambda_u": 1.0, "lambda_e": 0.02,
            "use_ema_teacher": True, "eval_with_ema": True,
            "use_class_balancing": True, "oversample": False,
            "pseudo_threshold_mode": "cap",
            "pseudo_pos_threshold": 0.95, "pseudo_neg_threshold": 0.05,
            "pseudo_pos_fraction": 0.5, "pseudo_neg_fraction": 0.5,
            "pseudo_pos_threshold_by_class": {}, "pseudo_neg_threshold_by_class": {},
            "pseudo_pos_fraction_by_class": {}, "pseudo_neg_fraction_by_class": {},
            "sup_pos_loss_multiplier_by_class": {},
            "sup_hard_neg_loss_multiplier_by_class": {},
            "sup_hard_neg_topk": 2, "sup_hard_neg_min_prob": 0.5,
        }
        settings.update(overrides)
        settings["save_name"] = name
        M[name] = (description, settings)

    add_reliability("C_cap_baseline", "CAP + BCE reference; all per-class overrides cleared")

    # Container:
    add_reliability(
        "C_cap_container_hardneg15", "container: supervised hard-negative loss x 1.5",
        sup_hard_neg_loss_multiplier_by_class=({"container": 1.5}), )

    # Door: increase positive selection budget
    add_reliability(
        "C_cap_door_hardneg15", "door: supervised hard-negative loss x 1.5",
        sup_hard_neg_loss_multiplier_by_class=({"door": 1.5}), )

    # Person: lowering the positive floor is promising, but is evaluated
    # independently from reducing false-negative exposure.
    add_reliability("C_cap_person_pos2", "person: 真实正监督倍数提高到2.0",
                    sup_pos_loss_multiplier_by_class={"person": 2.0})

    # Rescue: compensate scarce ground-truth positives without lowering its
    # positive confidence floor; independently test a smaller negative budget.
    add_reliability("C_cap_rescue_pos2", "rescue: 真实正监督倍数提高到2.0",
                    sup_pos_loss_multiplier_by_class={"rescue equipment": 2.0})

    add_reliability(
        "C_cap_tail_control_joint", "four tail control",
        sup_hard_neg_loss_multiplier_by_class={"container": 1.5, "door": 1.5},
        sup_pos_loss_multiplier_by_class={"person": 2.0, "rescue equipment": 2.0},
    )

    M["D_ssl_mlgcn"] = ("SSL FreeMatch+ML-GCN, ASL loss (full)    ", {
        "loss": "asl",
        "save_name": "D_ssl_baseline_asl",
    })

    M["H_weak_sup_bce"] = ("Weak-sup ML-GCN+ASL, only 20% labels     ", {
        "labeled_ratio": 0.2, "lambda_u": 0.0, "lambda_e": 0.0,
        "use_ema_teacher": False, "save_name": "H_weak_sup_mlgcn_bce",
    })

    M["E_ssl_gap_bce"] = ("Ablation: no graph (GAP) + BCE           ", {
        "variant": "gap", "save_name": "E_ssl_gap_bce",
    })
    M["F_ssl_gmp_bce"] = ("Ablation: no GCN head (GMP) + BCE        ", {
        "variant": "gmp", "save_name": "F_ssl_gmp_bce",
    })
    M["G_ssl_gcn_identity"] = ("Ablation: GCN identity + BCE        ", {
        "variant": "gcn_identity", "save_name": "G_ssl_gcn_identity",
    })

    # SSL label-ratio sweep (full method)
    for ratio in (0.05, 0.1, 0.2, 0.5):
        key = f"G_ratio_{int(ratio * 100):02d}"
        M[key] = (f"Full method, labeled_ratio={ratio}              ", {
            "labeled_ratio": ratio, "save_name": f"G_ratio_{int(ratio * 100):02d}",
        })
    return M


def run_one(base_config, name, desc, overrides):
    print("\n" + "=" * 90)
    print(f"  RUN  {name}: {desc.strip()}")
    print("=" * 90)
    args = train_mod.make_args(base_config, overrides)
    metrics, best = train_mod.train(args)
    return name, desc, metrics, best


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default="configs/freematch_mlgcn.yaml")
    parser.add_argument("--only", default="", help="comma-separated experiment names to run")
    parser.add_argument("--skip", default="", help="comma-separated experiment names to skip")
    parser.add_argument("--out_csv", default="", help="write a summary CSV")
    parser.add_argument("--dry", action="store_true", help="print the matrix and exit")
    a = parser.parse_args()

    matrix = build_matrix()
    if a.dry:
        for k, (d, o) in matrix.items():
            print(f"  {k:<18} {d.strip()}")
        return

    only = set(x.strip() for x in a.only.split(",") if x.strip())
    unknown = only - set(matrix)
    if unknown:
        parser.error(f"unknown or unconfigured experiments: {', '.join(sorted(unknown))}")
    skip = set(x.strip() for x in a.skip.split(",") if x.strip())
    keys = [k for k in matrix if (not only or k in only) and k not in skip]

    results = []
    for k in keys:
        d, ov = matrix[k]
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        results.append(run_one(a.base, k, d, ov))

    # Summary table
    exp_width = max(18, max((len(name) + 1 for name, *_ in results), default=0))
    hdr = (
        f"  {'Exp':<{exp_width}}{'mAP':>9}{'Tail-mAP':>10}{'Tail-R':>9}{'Tail-P':>9}"
        f"{'Macro-F1':>10}{'Micro-F1':>10}"
        f"{'Micro-Recall':>13}{'Micro-Precision':>16}"
        f"{'Hamming':>9}{'Best-ckpt':>12}"
    )
    separator = "=" * len(hdr)
    print("\n" + separator)
    print("  RESULTS SUMMARY")
    print(separator)
    print(hdr)
    rows = []
    for name, desc, metrics, best in results:
        mAP = metrics.get("eval/mAP", 0.0)
        tail_map = metrics.get("eval/tail-mAP", 0.0)
        tail_recall = metrics.get("eval/tail-recall", 0.0)
        tail_precision = metrics.get("eval/tail-precision", 0.0)
        mf1 = metrics.get("eval/macro-F1", 0.0)
        mif1 = metrics.get("eval/micro-F1", 0.0)
        micro_recall = metrics.get("eval/micro-recall", 0.0)
        micro_precision = metrics.get("eval/micro-precision", 0.0)
        ham = metrics.get("eval/hamming_loss", 0.0)
        rows.append((
            name, mAP, tail_map, tail_recall, tail_precision,
            mf1, mif1, micro_recall, micro_precision, ham, f"{best:.4f}",
        ))
        print(
            f"  {name:<{exp_width}}{mAP:>9.4f}{tail_map:>10.4f}{tail_recall:>9.4f}"
            f"{tail_precision:>9.4f}{mf1:>10.4f}{mif1:>10.4f}"
            f"{micro_recall:>13.4f}{micro_precision:>16.4f}"
            f"{ham:>9.4f}{best:>12.4f}"
        )
    print(separator)

    if a.out_csv:
        import csv
        with open(a.out_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow([
                "exp", "mAP", "tail_mAP", "tail_recall", "tail_precision",
                "macro_F1", "micro_F1", "micro_recall", "micro_precision", "hamming", "best_metric",
            ])
            for row in rows:
                w.writerow(row)
        print(f"[run_experiments] summary CSV saved to {a.out_csv}")


if __name__ == "__main__":
    main()
