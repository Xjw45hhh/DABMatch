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
    python run_experiments.py --only A_sup_mlgcn_bce,C_ssl_mlgcn,H_weak_sup_bce --out_csv bce_results_summary.csv
    python run_experiments.py --only B_sup_mlgcn_asl,D_ssl_mlgcn,H_weak_sup_asl,E_ssl_gap_asl,F_ssl_gmp_asl --out_csv grouped_results_summary.csv
    python run_experiments.py --only D_ssl_mlgcn,D_ssl_expend --out_csv expend_results.csv
    python run_experiments.py --only D_ssl_mlgcn,D_ssl_fixed,H_weak_sup_asl --out_csv grouped_cap_results.csv
    python run_experiments.py --only C_cap_baseline,C_cap_container0,C_cap_person085,C_cap_rescue_pos2,C_cap_container0_person085_rescue_pos2 --out_csv c_p_r_d_ablation.csv
    python run_experiments.py --only C_cap_container_neg025,C_cap_container_pos025_neg025
    python run_experiments.py --only C_cap_person085,C_cap_person_neg025,C_cap_person085_neg025
    python run_experiments.py --only C_cap_person085_rescue_pos2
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
        "save_name": "A_sup_mlgcn_grouped_bce",
    })

    M["B_sup_mlgcn_asl"] = ("Sup-only ML-GCN + ASL                    ", {
        "labeled_ratio": 1.0, "loss": "asl",
        "lambda_u": 0.0, "lambda_e": 0.0, "use_ema_teacher": False,
        "save_name": "B_sup_grouped_asl",
    })

    M["C_ssl_mlgcn"] = ("SSL FreeMatch+ML-GCN, BCE loss           ", {
        "save_name": "C_baseline_grouped_bce",
    })
    M["C_ssl_tailed"] = ("SSL FreeMatch+ML-GCN, BCE loss           ", {
        "oversample": True,
        "save_name": "C_baseline_grouped_bce_oversample",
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
        }
        settings.update(overrides)
        settings["save_name"] = name
        M[name] = (description, settings)

    add_reliability("C_cap_baseline", "CAP + BCE reference; all per-class overrides cleared")
    # Container: high-confidence errors warrant testing positive abstention;
    # keep negative protection separate so its contribution is measurable.
    add_reliability("C_cap_container_pos025", "container: 25disable positive pseudo-labels",
                    pseudo_pos_fraction_by_class={"container": 0.25})
    add_reliability("C_cap_container_neg025", "container: negative fraction 0.25 only",
                    pseudo_neg_fraction_by_class={"container": 0.25})
    add_reliability("C_cap_container_pos025_neg025", "container: positive off + negative fraction 0.25",
                    pseudo_pos_fraction_by_class={"container": 0.25},
                    pseudo_neg_fraction_by_class={"container": 0.25})

    # Person: lowering the positive floor is promising, but is evaluated
    # independently from reducing false-negative exposure.
    add_reliability("C_cap_person085", "person: positive floor 0.85 only",
                    pseudo_pos_threshold_by_class={"person": 0.85})
    add_reliability("C_cap_person_neg025", "person: negative fraction 0.25 only",
                    pseudo_neg_fraction_by_class={"person": 0.25})
    add_reliability("C_cap_person085_neg025", "person: positive floor 0.85 + negative fraction 0.25",
                    pseudo_pos_threshold_by_class={"person": 0.85},
                    pseudo_neg_fraction_by_class={"person": 0.25})

    # Rescue: compensate scarce ground-truth positives without lowering its
    # positive confidence floor; independently test a smaller negative budget.
    add_reliability("C_cap_rescue_pos2", "rescue equipment: true-positive supervised loss x2 only",
                    sup_pos_loss_multiplier_by_class={"rescue equipment": 2.0})
    add_reliability("C_cap_rescue_neg025", "rescue equipment: negative fraction 0.25 only",
                    pseudo_neg_fraction_by_class={"rescue equipment": 0.25})
    add_reliability("C_cap_rescue_pos2_neg025", "rescue equipment: true-positive loss x2 + negative fraction 0.25",
                    sup_pos_loss_multiplier_by_class={"rescue equipment": 2.0},
                    pseudo_neg_fraction_by_class={"rescue equipment": 0.25})

    add_reliability("C_cap_person085_rescue_pos2",
                    "person: positive floor 0.85 + rescue equipment: true-positive loss x2",
                    pseudo_pos_threshold_by_class={"person": 0.85},
                    sup_pos_loss_multiplier_by_class={"rescue equipment": 2.0}, )
    add_reliability("C_cap_tail_joint", "exploratory joint controls; door unchanged",
                    pseudo_pos_fraction_by_class={"container": 0.25},
                    pseudo_pos_threshold_by_class={"person": 0.85},
                    sup_pos_loss_multiplier_by_class={"rescue equipment": 2.0},
                    pseudo_neg_fraction_by_class={"rescue equipment": 0.25})

    M["D_ssl_mlgcn"] = ("SSL FreeMatch+ML-GCN, ASL loss (full)    ", {
        "loss": "asl",
        "save_name": "D_baseline_grouped",
    })

    M["I_tail_sampler"] = ("Tail baseline: rare-class sampler             ", {
        "oversample": True,
        "save_name": "I_tail_sampler_asl",
    })

    M["H_weak_sup_asl"] = ("Weak-sup ML-GCN+ASL, only 20% labels     ", {
        "labeled_ratio": 0.2, "lambda_u": 0.0, "lambda_e": 0.0,
        "use_ema_teacher": False, "save_name": "H_weak_sup_mlgcn_grouped",
    })
    M["H_weak_sup_bce"] = ("Weak-sup ML-GCN+ASL, only 20% labels     ", {
        "loss": "bce", "labeled_ratio": 0.2, "lambda_u": 0.0, "lambda_e": 0.0,
        "use_ema_teacher": False, "save_name": "H_weak_sup_grouped_bce",
    })

    M["E_ssl_gap_asl"] = ("Ablation: no graph (GAP) + ASL           ", {
        "variant": "gap", "save_name": "E_ssl_gap_grouped",
    })
    M["F_ssl_gmp_asl"] = ("Ablation: no GCN head (GMP) + ASL        ", {
        "variant": "gmp", "save_name": "F_ssl_gmp_grouped",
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
