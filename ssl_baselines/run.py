"""Run controlled multi-label SSL experiments in separate processes.

Usage (DABMatch project root): python -m ssl_baselines.run --all
Configuration, new code and default experiment outputs stay in ssl_baselines/.
"""
import argparse
import csv
import gc
import hashlib
import inspect
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys

import yaml


ROOT = Path(__file__).resolve().parents[1]
METHODS = ("fixmatch", "cap", "dicap", "d2l_mat", "bbam", "pclp", "mean_teacher", "freematch")
STRATEGIES = {
    "fixmatch": ("basic", "FixMatchStrategy"), "cap": ("cap", "CAPStrategy"),
    "dicap": ("dicap", "DiCaPStrategy"), "d2l_mat": ("d2l", "D2LMATStrategy"),
    "bbam": ("bbam", "BBAMStrategy"), "pclp": ("pclp", "PCLPStrategy"),
    "mean_teacher": ("mean_teacher", "MeanTeacherStrategy"),
    "freematch": ("freematch", "FreeMatchStrategy"),
}
METHOD_OVERRIDES = {
    "fixmatch": {"use_ema_teacher": False, "lambda_e": 0.0},
    "cap": {"use_ema_teacher": True, "lambda_e": 0.0},
    "dicap": {"use_ema_teacher": True, "lambda_e": 0.1},
    "d2l_mat": {"use_ema_teacher": True, "lambda_e": 1.0},
    "bbam": {"use_ema_teacher": True, "lambda_e": 0.0},
    "pclp": {"use_ema_teacher": False, "lambda_e": 1.0},
    "mean_teacher": {"use_ema_teacher": True, "lambda_e": 0.0},
    "freematch": {"use_ema_teacher": False, "lambda_e": 0.01},
}


def strategy_class(method):
    module, name = STRATEGIES[method]
    return getattr(importlib.import_module(f"ssl_baselines.{module}"), name)


def resolve(path):
    path = Path(path).expanduser()
    return (path if path.is_absolute() else ROOT / path).resolve()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def strategy_factory(method):
    def create(**context):
        options = dict(context.get("options") or {})
        cls = strategy_class(method)
        accepted = inspect.signature(cls).parameters
        parameters = {key: value for key, value in options.items() if key in accepted}
        for key in ("num_classes", "positive_prior", "label_counts", "total_steps", "steps_per_epoch", "phase", "feature_dim", "seed"):
            if key in accepted:
                parameters[key] = context[key]
        if "refresh_interval" in accepted and "refresh_interval" not in parameters:
            parameters["refresh_interval"] = context["steps_per_epoch"]
        return cls(**parameters)
    return create


def validate_options(method, options):
    if not isinstance(options, dict):
        raise ValueError(f"{method} options must be a mapping")
    allowed = set(inspect.signature(strategy_class(method)).parameters)
    module, _ = STRATEGIES[method]
    allowed |= set(getattr(importlib.import_module(f"ssl_baselines.{module}"), "MODEL_OPTIONS", ()))
    if method in {"cap", "bbam", "d2l_mat"}:
        allowed |= {"warmup_ratio"}
    if method == "dicap":
        allowed |= {"phase_ratios", "calibration_fraction"}
    allowed -= {"num_classes", "positive_prior", "label_counts", "total_steps", "steps_per_epoch", "phase", "feature_dim", "seed"}
    unknown = set(options) - allowed
    if unknown:
        raise ValueError(f"Unknown {method} options: {sorted(unknown)}")


def load_plan(cli):
    config_path = resolve(cli.config)
    config = yaml.safe_load(config_path.read_text(encoding="utf-8-sig")) or {}
    unknown = set(config) - {"base_config", "output_root", "shared_overrides", "methods"}
    if unknown:
        raise ValueError(f"Unknown comparison config keys: {sorted(unknown)}")
    base = resolve(cli.base or config.get("base_config", "configs/dabmatch.yaml"))
    if not base.is_file():
        raise FileNotFoundError(base)
    base_values = yaml.safe_load(base.read_text(encoding="utf-8-sig")) or {}
    overrides = dict(config.get("shared_overrides") or {})
    for item in cli.set_values:
        if "=" not in item:
            raise ValueError(f"Expected --set key=value, got {item!r}")
        key, value = item.split("=", 1)
        overrides[key] = yaml.safe_load(value)
    if cli.smoke:
        overrides.update(backbone="resnet18", gcn_hidden=32, pretrained=False,
                         img_size=32, batch_size=2, uratio=1, eval_batch_size=64,
                         num_workers=0, num_train_iter=3, num_eval_iter=1,
                         num_log_iter=1, amp=False, patience=0, epochs=3)
    # Importing the existing parser does not run training or edit its source.
    import train as original
    defaults = vars(original.make_args())
    invalid = set(overrides) - set(defaults)
    if invalid:
        raise ValueError(f"Unknown shared training options: {sorted(invalid)}")
    names = [name for item in (cli.methods or METHODS) for name in item.split(",") if name]
    if not names or len(set(names)) != len(names) or set(names) - set(METHODS):
        raise ValueError(f"Choose distinct methods from {METHODS}")
    options_by_method = config.get("methods") or {}
    if set(options_by_method) - set(METHODS):
        raise ValueError("Unknown method in config")
    output = resolve(cli.output_root or config.get("output_root", "ssl_baselines/outputs"))
    jobs = []
    for method in names:
        values = dict(base_values, **overrides)
        values.update(METHOD_OVERRIDES[method])
        for key in ("data_dir", "inp_file", "adj_file"):
            if values.get(key):
                values[key] = str(resolve(values[key]))
        values.update(save_dir=str(output), save_name=method, resume=False, load_path="")
        args = original.make_args(str(base), values)
        data = resolve(args.data_dir)
        if not (data / "data" / "train_anno.json").is_file():
            raise FileNotFoundError(f"Multi-label training annotations missing: {data}")
        # A single-label dataset cannot be a substitute for this comparison.
        if "single" in data.name.lower():
            raise ValueError("Use the multi-label MUSeg dataset for these comparisons")
        options = options_by_method.get(method) or {}
        validate_options(method, options)
        job = {"method": method, "base_config": str(base), "overrides": vars(args),
               "options": options, "smoke": cli.smoke}
        job["signature"] = hashlib.sha256(json.dumps(job, sort_keys=True).encode()).hexdigest()
        jobs.append(job)
    return output, jobs


def worker(job_path):
    # Relative paths throughout the inherited training loop resolve identically.
    os.chdir(ROOT)
    job = json.loads(Path(job_path).read_text(encoding="utf-8"))
    if job.get("method") not in METHODS:
        raise ValueError(f"Unknown comparison method: {job.get('method')}")
    expected_fields = {"method", "base_config", "overrides", "options", "smoke", "signature"}
    if set(job) != expected_fields:
        raise ValueError("Comparison task format has changed; regenerate the task with the current runner")
    import torch
    import train as original
    from .adapter import run_comparison
    if job.get("smoke"):
        torch.set_num_threads(2)
    args = original.make_args(job["base_config"], job["overrides"])
    destination = Path(args.save_dir) / args.save_name
    if destination.exists() and any(destination.iterdir()):
        raise FileExistsError(f"Refusing to overwrite {destination}; choose --output_root or --skip_completed")
    result = run_comparison(args, strategy_factory(job["method"]), job["method"], options=job["options"])
    checkpoint = torch.load(destination / "final.pth", map_location="cpu", weights_only=False)
    report = {"method": job["method"], "signature": job["signature"],
              "best_metric": checkpoint["best_metric"],
              "val_metrics": checkpoint["val_metrics"], "test_metrics": checkpoint.get("test_metrics"),
              "output_dir": str(destination)}
    write_json(destination / "comparison_result.json", report)
    del checkpoint, result
    gc.collect()
    return report


def save_summary(output, reports):
    write_json(output / "comparison_summary.json", reports)
    rows = []
    for report in reports:
        row = {"method": report["method"], "best_metric": report["best_metric"]}
        for phase in ("val", "test"):
            row.update({f"{phase}/{key.split('/', 1)[-1]}": value
                        for key, value in (report.get(phase + "_metrics") or {}).items()})
        rows.append(row)
    fields = ["method", "best_metric"] + sorted(set().union(*(set(row) - {"method", "best_metric"} for row in rows)))
    with (output / "comparison_summary.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print("\nMethod             val/mAP  val/tail-mAP   test/mAP test/tail-mAP", flush=True)
    for report in reports:
        val, test = report["val_metrics"], report.get("test_metrics") or {}
        print(f"{report['method']:<18} {val.get('eval/mAP', 0):.4f}       "
              f"{val.get('eval/tail-mAP', 0):.4f}     {test.get('test/mAP', 0):.4f}        "
              f"{test.get('test/tail-mAP', 0):.4f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="ssl_baselines/config.yaml")
    parser.add_argument("--base", default=None)
    parser.add_argument("--output_root", default=None)
    parser.add_argument("--methods", nargs="+", choices=None)
    parser.add_argument("--all", action="store_true", help="run all eight methods (the default)")
    parser.add_argument("--set", dest="set_values", action="append", default=[], metavar="KEY=VALUE")
    parser.add_argument("--dry_run", action="store_true")
    parser.add_argument("--smoke", action="store_true", help="offline three-step workflow check; no research performance claims")
    parser.add_argument("--skip_completed", action="store_true", help="skip matching completed runs; never overwrite partial runs")
    parser.add_argument("--job", default=None, help=argparse.SUPPRESS)
    cli = parser.parse_args()
    if cli.job:
        worker(cli.job)
        return
    if cli.all and cli.methods:
        parser.error("Use --all or --methods")
    output, jobs = load_plan(cli)
    for job in jobs:
        args = job["overrides"]
        print(f"{job['method']:<10} data={args['data_dir']} backbone={args['backbone']}/{args['variant']} "
              f"size={args['img_size']} labels={args['labeled_ratio']} seed={args['seed']} "
              f"output={output / job['method']}", flush=True)
    if cli.dry_run:
        print("Dry run: no models, weight downloads or training outputs created.", flush=True)
        return
    # Check all selected destinations before starting any expensive training.
    completed = {}
    for job in jobs:
        destination = output / job["method"]
        if destination.exists() and any(destination.iterdir()):
            record = destination / "comparison_result.json"
            if not cli.skip_completed or not record.is_file():
                raise FileExistsError(f"Run directory already contains files: {destination}; choose a new --output_root")
            report = json.loads(record.read_text(encoding="utf-8"))
            if report["signature"] != job["signature"]:
                raise ValueError(f"Completed {job['method']} uses a different configuration")
            completed[job["method"]] = report
    output.mkdir(parents=True, exist_ok=True)
    reports = []
    for job in jobs:
        method = job["method"]
        if method in completed:
            reports.append(completed[method])
            print(f"[batch] skipped completed {method}", flush=True)
        else:
            job_path = output / "jobs" / f"{method}.json"
            write_json(job_path, job)
            print(f"\n[batch] starting {method}", flush=True)
            subprocess.run([sys.executable, "-m", "ssl_baselines.run", "--job", str(job_path)], cwd=ROOT, check=True)
            reports.append(json.loads((output / method / "comparison_result.json").read_text(encoding="utf-8")))
        save_summary(output, reports)
    print(f"\nAll selected experiments completed. Summary: {output / 'comparison_summary.csv'}", flush=True)


if __name__ == "__main__":
    main()
