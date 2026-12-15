"""Training, checkpointing and evaluation for the independent single-label task."""
import copy
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import random
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader
import torchvision
import yaml

from .algorithm import FreeMatchObjective
from .data import SingleLabelDataset, load_records, make_transforms, split_training_records
from .metrics import compute_metrics, format_report, predict
from .model import build_model


ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT_KIND = "single_label_freematch_v1"
DEFAULTS = {
    "data_dir": "dataset/custom_single_grouped", "output_dir": "outputs",
    "save_name": "single_freematch_lowmem", "backbone": "resnet18",
    "pretrained": True, "img_size": 224, "labeled_ratio": 0.2,
    "split_mode": "stratified", "batch_size": 4, "uratio": 3,
    "eval_batch_size": 16, "num_workers": 0, "max_steps": 6480,
    "eval_interval": 500, "log_interval": 100, "patience": 15,
    "lr": 0.005, "momentum": 0.9, "weight_decay": 5e-4,
    "lambda_u": 1.0, "lambda_f": 0.01, "ema_p": 0.999,
    "ema_m": 0.999, "use_quantile": False, "clip_thresh": False,
    "clip_grad": 10.0, "amp": True, "seed": 42, "deterministic": True,
    "device": "auto", "selection_metric": "accuracy",
}


def resolve_path(value):
    path = Path(value).expanduser()
    return (path if path.is_absolute() else ROOT / path).resolve()


def load_config(path, overrides=None):
    values = yaml.safe_load(resolve_path(path).read_text(encoding="utf-8-sig")) or {}
    if not isinstance(values, dict):
        raise ValueError("The YAML configuration must be a mapping")
    values.update({k: v for k, v in (overrides or {}).items() if v is not None})
    unknown = set(values) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"Unknown single-label config keys: {sorted(unknown)}")
    config = dict(DEFAULTS, **values)
    validate_config(config)
    return config


def validate_config(config):
    for key in ("img_size", "batch_size", "uratio", "eval_batch_size", "max_steps",
                "eval_interval", "log_interval"):
        if type(config[key]) is not int or config[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    for key in ("num_workers", "patience", "seed"):
        if type(config[key]) is not int or config[key] < 0:
            raise ValueError(f"{key} must be a non-negative integer")
    for key in ("pretrained", "amp", "deterministic", "use_quantile", "clip_thresh"):
        if type(config[key]) is not bool:
            raise ValueError(f"{key} must be a YAML/CLI boolean")
    for key in ("lr", "momentum", "weight_decay", "lambda_u", "lambda_f", "clip_grad"):
        if not math.isfinite(config[key]) or config[key] < 0:
            raise ValueError(f"{key} must be finite and non-negative")
    if config["lr"] == 0 or not 0 < config["momentum"] < 1:
        raise ValueError("SGD requires lr > 0 and 0 < momentum < 1")
    for key in ("ema_p", "ema_m"):
        if not math.isfinite(config[key]) or not 0 <= config[key] < 1:
            raise ValueError(f"{key} must be in [0, 1)")
    if not math.isfinite(config["labeled_ratio"]) or not 0 < config["labeled_ratio"] <= 1:
        raise ValueError("labeled_ratio must be in (0, 1]")
    if config["selection_metric"] not in ("accuracy", "macro_f1", "mAP"):
        raise ValueError("selection_metric must be accuracy, macro_f1 or mAP")
    if config["split_mode"] not in ("stratified", "by_prefix", "random"):
        raise ValueError("Unknown single-label split_mode")
    if config["backbone"] not in ("resnet18", "resnet34", "resnet50", "resnet101"):
        raise ValueError("Unsupported backbone")
    name = config["save_name"]
    if not isinstance(name, str) or not name or name in (".", "..") or any(c in name for c in "/\\:"):
        raise ValueError("save_name must be a single directory name")


def set_seed(seed, deterministic):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = not deterministic
    torch.backends.cudnn.deterministic = deterministic
    torch.use_deterministic_algorithms(deterministic)


def seed_worker(_worker_id):
    seed = torch.initial_seed() % (2 ** 32)
    random.seed(seed)
    np.random.seed(seed)


def device_for(value):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if value == "auto" else torch.device(value)
    if device.type not in ("cuda", "cpu"):
        raise ValueError("device must be auto, cpu or cuda[:index]")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable; use --device cpu")
    return device


def dataset_plan(config):
    root = resolve_path(config["data_dir"])
    category, records = load_records(root)
    names = [name for name, _ in sorted(category.items(), key=lambda item: item[1])]
    labeled, unlabeled = split_training_records(
        records["train"], config["labeled_ratio"], config["seed"], config["split_mode"]
    )
    if not labeled:
        raise ValueError("The labeled subset is empty")
    counts = np.bincount([r["label"] for r in labeled], minlength=len(names)).tolist()
    identity = {"category": category, "splits": records,
                "labeled_files": [r["file_name"] for r in labeled],
                "unlabeled_files": [r["file_name"] for r in unlabeled]}
    fingerprint = hashlib.sha256(json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    report = {"data_dir": str(root), "fingerprint": fingerprint, "class_names": names,
              "split_counts": {p: len(rows) for p, rows in records.items()},
              "labeled": len(labeled), "unlabeled": len(unlabeled),
              "labeled_class_counts": dict(zip(names, counts)),
              "classes_without_labeled_samples": [name for name, count in zip(names, counts) if count == 0],
              "labeled_files": identity["labeled_files"], "unlabeled_files": identity["unlabeled_files"]}
    return root, names, records, labeled, unlabeled, report


def make_loader(dataset, batch_size, workers, device, generator, shuffle=False):
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle,
                      drop_last=shuffle and len(dataset) >= batch_size,
                      num_workers=workers, pin_memory=device.type == "cuda",
                      worker_init_fn=seed_worker, generator=generator)


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def load_checkpoint(path):
    checkpoint = torch.load(resolve_path(path), map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, dict) or checkpoint.get("kind") != CHECKPOINT_KIND:
        raise ValueError("Expected an independent single-label FreeMatch checkpoint")
    return checkpoint


@torch.no_grad()
def update_ema(model, ema_model, momentum):
    for parameter, average in zip(model.parameters(), ema_model.parameters()):
        average.lerp_(parameter.detach(), 1.0 - momentum)
    for buffer, average in zip(model.buffers(), ema_model.buffers()):
        average.copy_(buffer)


def evaluate_model(model, loader, device, class_names):
    was_training = model.training
    logits, targets = [], []
    total_ce = 0.0
    model.eval()
    try:
        with torch.inference_mode():
            for images, labels in loader:
                output = model(images.to(device)).float()
                if not torch.isfinite(output).all():
                    raise RuntimeError("Non-finite evaluation logits")
                total_ce += F.cross_entropy(output, labels.to(device), reduction="sum").item()
                logits.append(output.cpu().numpy())
                targets.append(labels.numpy())
    finally:
        model.train(was_training)
    if not logits:
        raise ValueError("Evaluation split is empty")
    logits, targets = np.concatenate(logits), np.concatenate(targets)
    metrics = compute_metrics(targets, logits, class_names)
    metrics["loss_ce"] = total_ce / len(targets)
    return metrics, logits, targets


def write_evaluation(directory, phase, metrics, logits, targets, records, class_names):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    write_json(directory / f"metrics_{phase}.json", metrics)
    predictions, probabilities = predict(logits)
    with (directory / f"predictions_{phase}.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow(("file_name", "target_id", "target_class", "prediction_id",
                         "prediction_class", "confidence", "correct"))
        for index, record in enumerate(records):
            target, prediction = int(targets[index]), int(predictions[index])
            writer.writerow((record["file_name"], target, class_names[target], prediction,
                             class_names[prediction], float(probabilities[index, prediction]), int(target == prediction)))
    np.savez_compressed(directory / f"scores_{phase}.npz", logits=logits, targets=targets,
                        file_names=np.asarray([r["file_name"] for r in records]))


def short_metrics(metrics):
    return " ".join(f"{name}={metrics[name]:.4f}" for name in ("accuracy", "macro_f1", "mAP", "tail-mAP", "loss_ce"))


def print_evaluation(metrics, class_names, description):
    print(f"{description} {short_metrics(metrics)}\n{format_report(metrics, class_names)}", flush=True)


def train(config, resume=None, dry_run=False):
    validate_config(config)
    root, names, records, labeled, unlabeled, plan = dataset_plan(config)
    print(json.dumps({k: v for k, v in plan.items() if not k.endswith("_files")}, ensure_ascii=False, indent=2), flush=True)
    if dry_run:
        print("Dry run completed: data/split validated; no model, weight download or training started.")
        return plan
    device = device_for(config["device"])
    set_seed(config["seed"], config["deterministic"])
    run_dir = resolve_path(config["output_dir"]) / config["save_name"]
    previous = load_checkpoint(resume) if resume else None
    if previous:
        if resolve_path(resume).parent != run_dir.resolve():
            raise ValueError("Resume must use the same output_dir/save_name as its checkpoint")
        if previous["data_fingerprint"] != plan["fingerprint"] or previous["class_names"] != names:
            raise ValueError("Resume data, labels, class order or split has changed")
        ignored = {"device", "num_workers", "output_dir", "save_name", "pretrained"}
        for key in set(DEFAULTS) - ignored:
            if previous["config"][key] != config[key]:
                raise ValueError(f"Resume config differs at {key}; use the original configuration")
    elif run_dir.exists() and any(run_dir.iterdir()):
        raise FileExistsError(f"Run directory is not empty: {run_dir}; choose another save_name or --resume")
    run_dir.mkdir(parents=True, exist_ok=True)
    write_json(run_dir / "config.json", config)
    write_json(run_dir / "split_manifest.json", plan)
    write_json(run_dir / "environment.json", {
        "python": platform.python_version(), "platform": platform.platform(),
        "torch": str(torch.__version__), "torchvision": str(torchvision.__version__),
        "cuda": torch.version.cuda, "device": str(device),
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "seed": config["seed"], "deterministic": config["deterministic"],
    })
    weak, strong, evaluation = make_transforms(config["img_size"])
    generators = {p: torch.Generator().manual_seed(config["seed"] + i)
                  for i, p in enumerate(("labeled", "unlabeled", "val", "test"))}
    lb_loader = make_loader(SingleLabelDataset(root, "train", labeled, weak_transform=weak),
                            config["batch_size"], config["num_workers"], device, generators["labeled"], True)
    ulb_loader = None
    if unlabeled:
        ulb_loader = make_loader(SingleLabelDataset(root, "train", unlabeled, weak, strong, unlabeled=True),
                                 config["batch_size"] * config["uratio"], config["num_workers"], device,
                                 generators["unlabeled"], True)
    eval_loaders = {
        phase: make_loader(SingleLabelDataset(root, phase, records[phase], weak_transform=evaluation),
                           config["eval_batch_size"], config["num_workers"], device, generators[phase])
        for phase in ("val", "test")
    }
    model = build_model(len(names), config["backbone"], pretrained=config["pretrained"] and previous is None).to(device)
    ema_model = copy.deepcopy(model).eval()
    for parameter in ema_model.parameters():
        parameter.requires_grad_(False)
    objective = FreeMatchObjective(len(names), config["lambda_u"], config["lambda_f"],
                                  config["ema_p"], config["use_quantile"], config["clip_thresh"]).to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=config["lr"], momentum=config["momentum"],
                                weight_decay=config["weight_decay"], nesterov=True)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config["max_steps"])
    amp_enabled = config["amp"] and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
    step, optimizer_steps, best_score, no_improvement = 0, 0, -1.0, 0
    if previous:
        model.load_state_dict(previous["model"], strict=True)
        ema_model.load_state_dict(previous["ema_model"], strict=True)
        objective.load_state_dict(previous["objective"], strict=True)
        optimizer.load_state_dict(previous["optimizer"])
        scheduler.load_state_dict(previous["scheduler"])
        # A CPU run has an empty scaler state. A later CUDA resume starts a
        # fresh scaler while restoring the model, optimizer and SAT statistics.
        if scaler.is_enabled() and previous["scaler"]:
            scaler.load_state_dict(previous["scaler"])
        step, optimizer_steps = previous["step"], previous["optimizer_steps"]
        best_score, no_improvement = previous["best_score"], previous["no_improvement"]
        rng = previous["rng"]
        random.setstate(rng["python"])
        np.random.set_state(rng["numpy"])
        torch.set_rng_state(rng["torch"])
        if device.type == "cuda" and rng["cuda"] is not None:
            torch.cuda.set_rng_state_all(rng["cuda"])
        for name, state in previous["loader_generators"].items():
            generators[name].set_state(state)

    def save_checkpoint(name):
        payload = {"kind": CHECKPOINT_KIND, "config": config, "class_names": names,
                   "data_fingerprint": plan["fingerprint"], "step": step,
                   "optimizer_steps": optimizer_steps, "best_score": best_score,
                   "no_improvement": no_improvement, "model": model.state_dict(),
                   "ema_model": ema_model.state_dict(), "objective": objective.state_dict(),
                   "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                   "scaler": scaler.state_dict(),
                   "loader_generators": {k: g.get_state() for k, g in generators.items()},
                   "rng": {"python": random.getstate(), "numpy": np.random.get_state(),
                           "torch": torch.get_rng_state(),
                           "cuda": torch.cuda.get_rng_state_all() if device.type == "cuda" else None}}
        temporary = run_dir / (name + ".tmp")
        torch.save(payload, temporary)
        temporary.replace(run_dir / name)

    def next_batch(iterator, loader):
        try:
            return next(iterator), iterator
        except StopIteration:
            iterator = iter(loader)
            return next(iterator), iterator

    lb_iterator = iter(lb_loader)
    ulb_iterator = iter(ulb_loader) if ulb_loader is not None else None
    started = time.monotonic()
    try:
        with (run_dir / "train_metrics.jsonl").open("a", encoding="utf-8") as history:
            while step < config["max_steps"]:
                model.train()
                (images_l, labels_l), lb_iterator = next_batch(lb_iterator, lb_loader)
                images_l, labels_l = images_l.to(device), labels_l.to(device)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, enabled=amp_enabled):
                    logits_l = model(images_l)
                    if ulb_loader is not None:
                        (images_w, images_s), ulb_iterator = next_batch(ulb_iterator, ulb_loader)
                        logits_s = model(images_s.to(device))
                        with torch.no_grad():
                            logits_w = model(images_w.to(device))
                    else:
                        logits_w = logits_s = logits_l.new_empty((0, len(names)))
                    loss, stats = objective(logits_l, labels_l, logits_w, logits_s)
                if not torch.isfinite(loss):
                    raise RuntimeError("Non-finite training objective")
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                if config["clip_grad"]:
                    nn.utils.clip_grad_norm_(model.parameters(), config["clip_grad"], error_if_nonfinite=not amp_enabled)
                scale_before = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                if not amp_enabled or scaler.get_scale() >= scale_before:
                    optimizer_steps += 1
                    scheduler.step()
                    update_ema(model, ema_model, config["ema_m"])
                step += 1
                if step == 1 or step % config["log_interval"] == 0:
                    event = {"phase": "train", "step": step, "optimizer_steps": optimizer_steps,
                             "lr": optimizer.param_groups[0]["lr"], **stats}
                    history.write(json.dumps(event, allow_nan=False) + "\n")
                    history.flush()
                    print(f"[train] step={step}/{config['max_steps']} loss={stats['total_loss']:.4f} "
                          f"sup={stats['sup_loss']:.4f} unsup={stats['unsup_loss']:.4f} "
                          f"saf={stats['fairness_loss']:.4f} util={stats['util_ratio']:.3f} "
                          f"threshold={stats['threshold']:.4f}", flush=True)
                if step % config["eval_interval"] == 0 or step == config["max_steps"]:
                    metrics, _, _ = evaluate_model(ema_model, eval_loaders["val"], device, names)
                    score = metrics[config["selection_metric"]]
                    print_evaluation(metrics, names, f"[val] step={step}")
                    history.write(json.dumps({"phase": "val", "step": step, **metrics}, allow_nan=False) + "\n")
                    history.flush()
                    if score > best_score:
                        best_score, no_improvement = score, 0
                        save_checkpoint("best.pth")
                    else:
                        no_improvement += 1
                    save_checkpoint("last.pth")
                    if config["patience"] and no_improvement >= config["patience"]:
                        print("[train] early stopping", flush=True)
                        break
    except KeyboardInterrupt:
        save_checkpoint("last.pth")
        print(f"Interrupted; resume state saved in {run_dir / 'last.pth'}", flush=True)
        raise
    if not (run_dir / "best.pth").is_file():
        # An interrupt during the final validation may leave only last.pth,
        # with step == max_steps. Finish that validation on resume as well.
        metrics, _, _ = evaluate_model(ema_model, eval_loaders["val"], device, names)
        print_evaluation(metrics, names, f"[val] step={step} recovered_validation")
        best_score, no_improvement = metrics[config["selection_metric"]], 0
        save_checkpoint("best.pth")
        save_checkpoint("last.pth")
    best = load_checkpoint(run_dir / "best.pth")
    ema_model.load_state_dict(best["ema_model"], strict=True)
    results = {}
    for phase in ("val", "test"):
        metrics, logits, targets = evaluate_model(ema_model, eval_loaders[phase], device, names)
        write_evaluation(run_dir, phase, metrics, logits, targets, records[phase], names)
        results[phase] = metrics
        print_evaluation(metrics, names, f"[{phase}] best_step={best['step']}")
    write_json(run_dir / "result.json", {"best_step": best["step"], "selection_metric": config["selection_metric"],
                                        "best_score": best["best_score"], "steps": step,
                                        "seconds": time.monotonic() - started, "metrics": results})
    print(f"Results saved to {run_dir}", flush=True)
    return results


def evaluate_checkpoint(path, phase="test", data_dir=None, device="auto", batch_size=16,
                        num_workers=0, output_dir=None, use_ema=True):
    if phase not in ("val", "test") or batch_size < 1 or num_workers < 0:
        raise ValueError("Invalid evaluation phase, batch size or worker count")
    checkpoint = load_checkpoint(path)
    config = dict(checkpoint["config"])
    if data_dir is not None:
        config["data_dir"] = str(data_dir)
    root, names, records, _, _, plan = dataset_plan(config)
    if names != checkpoint["class_names"] or plan["fingerprint"] != checkpoint["data_fingerprint"]:
        raise ValueError("Evaluation data/classes differ from this checkpoint")
    resolved_device = device_for(device)
    _, _, transform = make_transforms(config["img_size"])
    loader = make_loader(SingleLabelDataset(root, phase, records[phase], weak_transform=transform),
                         batch_size, num_workers, resolved_device, torch.Generator().manual_seed(config["seed"]))
    model = build_model(len(names), config["backbone"], pretrained=False).to(resolved_device)
    model.load_state_dict(checkpoint["ema_model" if use_ema else "model"], strict=True)
    metrics, logits, targets = evaluate_model(model, loader, resolved_device, names)
    destination = resolve_path(output_dir) if output_dir else resolve_path(path).parent
    write_evaluation(destination, phase, metrics, logits, targets, records[phase], names)
    print_evaluation(metrics, names, f"[{phase}] weights={'ema' if use_ema else 'student'}")
    print(f"Predictions saved to {destination}", flush=True)
    return metrics
