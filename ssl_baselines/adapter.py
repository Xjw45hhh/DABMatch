"""Run SSL comparisons through the project's original, unmodified train.py.

Patches are scoped to one call in one process. Method-specific models, stages,
training partitions and objectives use the original runner/checkpoint format.
"""
import builtins
import copy
from contextlib import contextmanager
import json
import importlib
import math
from pathlib import Path
import pickle
import random
import shutil
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset

import train as reference
from .trainer import ComparisonAlgorithm, IndexedImages, PairedImages


class _TrainingViews(Dataset):
    def __init__(self, dataset, *, indexed=False, paired=False):
        self.base = dataset
        self.indexed = indexed
        self.paired = paired

    def __getattr__(self, name):
        if name == "base":
            raise AttributeError(name)
        return getattr(self.base, name)

    def __len__(self):
        return len(self.base)

    def __getitem__(self, index):
        if not self.paired:
            first, second = self.base[index]
            return (first, second, index) if self.indexed else (first, second)
        record = self.base.img_list[index]
        path = Path(self.base.data_dir) / "data" / self.base.phase / record["file_name"]
        with Image.open(path) as source:
            image = source.convert("RGB")
        weak = self.base.weak_transform(image)
        strong = self.base.strong_transform(image)
        target = np.zeros(self.base.num_classes, dtype=np.float32)
        target[record["labels"]] = 1.0
        return weak, strong, target


def _indexed_collate(batch):
    weak, strong = reference.collate_fn([(item[0], item[1]) for item in batch])
    return IndexedImages(weak, torch.tensor([item[2] for item in batch], dtype=torch.long)), strong


def _paired_collate(batch):
    weak = torch.stack([item[0] for item in batch])
    strong = torch.stack([item[1] for item in batch])
    targets = torch.from_numpy(np.stack([item[2] for item in batch])).float()
    return PairedImages(weak, strong), targets


class _PredictionPool(Dataset):
    """Snapshot file names; unlabeled pools never retain annotation labels."""

    def __init__(self, dataset, transform, *, labeled=False):
        self.folder = Path(dataset.data_dir) / "data" / dataset.phase
        self.names = [row["file_name"] for row in dataset.img_list]
        self.transform = transform
        self.targets = None
        if labeled:
            self.targets = np.zeros((len(self.names), dataset.num_classes), dtype=np.float32)
            for index, row in enumerate(dataset.img_list):
                self.targets[index, row["labels"]] = 1.0

    def __len__(self):
        return len(self.names)

    def __getitem__(self, index):
        with Image.open(self.folder / self.names[index]) as source:
            return self.transform(source.convert("RGB"))


@contextmanager
def _preserve_rng():
    python_state, numpy_state = random.getstate(), np.random.get_state()
    cpu_state = torch.get_rng_state()
    cuda_state = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    try:
        yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)
        torch.set_rng_state(cpu_state)
        if cuda_state is not None:
            torch.cuda.set_rng_state_all(cuda_state)


def _predict_pool(algorithm, pool, args, *, return_features=False):
    if len(pool) == 0:
        raise ValueError("Cannot refresh from an empty training pool")
    loader = DataLoader(pool, batch_size=args.eval_batch_size, shuffle=False,
                        num_workers=args.num_workers, pin_memory=True,
                        worker_init_fn=reference._seed_worker,
                        generator=torch.Generator().manual_seed(args.seed + 9001))
    teacher = algorithm.ema_model if algorithm.use_ema_teacher else algorithm.model
    modes = {module: module.training for module in teacher.modules()}
    scores = []
    embeddings = []
    try:
        with _preserve_rng(), torch.inference_mode():
            teacher.eval()
            for images in loader:
                images = images.to(algorithm.device)
                if return_features:
                    logits, features = algorithm._forward(teacher, images, True)
                    if isinstance(features, dict):
                        features = features["embedding"]
                    embeddings.append(features.detach().float().cpu())
                else:
                    logits = teacher(images)
                logits = logits.float()
                if not torch.isfinite(logits).all():
                    raise RuntimeError("Non-finite predictions during training-pool refresh")
                scores.append(logits.sigmoid().cpu())
    finally:
        # Restore individual modes, including a frozen fine-tuning backbone.
        for module, mode in modes.items():
            module.training = mode
    result = (torch.cat(scores), None if pool.targets is None else torch.from_numpy(pool.targets.copy()))
    return (*result, torch.cat(embeddings)) if return_features else result


def _clone_records(dataset, records):
    result = copy.copy(dataset)
    result.img_list = list(records)
    return result


def _new_loader(dataset, source, args, *, unlabeled=False, paired=False):
    wrapped = _TrainingViews(dataset, indexed=unlabeled, paired=paired)
    sampler = None
    if not unlabeled and getattr(args, "oversample", False):
        weights = reference._oversampling_sampler(dataset, dataset.num_classes, args.cb_beta)
        sampler = torch.utils.data.WeightedRandomSampler(
            weights, len(dataset), replacement=True, generator=reference._data_generator(args.seed, 4))
    return DataLoader(wrapped, batch_size=source.batch_size, shuffle=sampler is None and len(dataset) > 0,
                      sampler=sampler, drop_last=source.drop_last,
                      num_workers=source.num_workers, pin_memory=source.pin_memory,
                      collate_fn=_indexed_collate if unlabeled else (_paired_collate if paired else reference.collate_fn),
                      worker_init_fn=source.worker_init_fn, generator=source.generator)


def _index_original_loader(source):
    # Reuse the exact sampler, batch sampler and RNG of the original loader.
    return DataLoader(_TrainingViews(source.dataset, indexed=True), batch_sampler=source.batch_sampler,
                      num_workers=source.num_workers, pin_memory=source.pin_memory,
                      collate_fn=_indexed_collate, worker_init_fn=source.worker_init_fn,
                      generator=source.generator)


def _split_dicap(dataset, seed, fraction=0.2):
    if not 0 < fraction < 1 or len(dataset) < 2:
        raise ValueError("DiCaP requires at least two labeled images and a holdout fraction in (0,1)")
    indices = list(range(len(dataset)))
    random.Random(seed + 27183).shuffle(indices)
    n_est = min(len(indices) - 1, max(1, int(len(indices) * fraction)))
    held_out = set(indices[:n_est])
    sup = [row for index, row in enumerate(dataset.img_list) if index not in held_out]
    est = [row for index, row in enumerate(dataset.img_list) if index in held_out]
    return _clone_records(dataset, sup), _clone_records(dataset, est)


def _write_json(path, content):
    Path(path).write_text(json.dumps(content, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _save_graph(args, dataset, destination, original_resolver):
    graph = original_resolver(args, dataset, save_files=False)
    if graph is None:
        return None
    destination.mkdir(parents=True, exist_ok=True)
    records = sorted([{"file_name": row["file_name"], "labels": sorted({int(c) for c in row["labels"]})}
                      for row in dataset.img_list], key=lambda row: row["file_name"])
    metadata = {"source": "labeled_dataset.img_list", "labeled_images": len(records),
                "positive_counts": np.bincount([c for row in records for c in row["labels"]],
                                               minlength=args.num_classes).tolist(),
                "fingerprint": args.labeled_graph_fingerprint,
                "graph_fingerprint": args.graph_fingerprint,
                "num_classes": args.num_classes,
                "class_names": [dataset.idx2cat[c] for c in range(args.num_classes)],
                "smoothing": getattr(args, "adj_smoothing", 0.0), "gcn_t": args.gcn_t,
                "labeled_ratio": dataset.labeled_ratio, "split_mode": dataset.split_mode, "seed": dataset.seed}
    graph_path = destination / "custom_adj.pkl"
    with graph_path.open("wb") as handle:
        pickle.dump({"P": graph}, handle, protocol=4)
    _write_json(destination / "labeled_adj_manifest.json", metadata)
    _write_json(destination / "labeled_anno.json", records)
    args.adj_file = str(graph_path.resolve())
    print(f"[comparison] labeled graph saved inside experiment: {destination}")
    return graph


def _allocate_steps(total, weights):
    if not weights or any(isinstance(weight, bool) or not math.isfinite(float(weight))
                          or float(weight) <= 0 for weight in weights):
        raise ValueError("Phase weights must be finite positive numbers")
    weights = [float(weight) for weight in weights]
    if total < len(weights):
        raise ValueError(f"This comparison needs at least {len(weights)} total training steps")
    raw = [total * weight / sum(weights) for weight in weights]
    result = [max(1, int(value)) for value in raw]
    while sum(result) > total:
        index = max((i for i in range(len(weights)) if result[i] > 1), key=lambda i: result[i] - raw[i])
        result[index] -= 1
    while sum(result) < total:
        index = max(range(len(weights)), key=lambda i: raw[i] - result[i])
        result[index] += 1
    return result


def run_comparison(args, strategy_factory, comparison_name, options=None):
    """Run one method in its own process; retain original logs and checkpoints.

    ``strategy_factory(**context)`` receives phase, total_steps (phase budget),
    steps_per_epoch, class counts/prior, device and options. It returns an
    ``nn.Module`` implementing the strategy protocol documented in trainer.py.
    """
    method = str(comparison_name).lower()
    if method not in {"fixmatch", "cap", "dicap", "d2l_mat", "bbam", "pclp", "mean_teacher", "freematch"}:
        raise ValueError(f"Unknown comparison method: {comparison_name}")
    options = dict(options or {})
    base_args = copy.deepcopy(args)
    destination = Path(base_args.save_dir) / base_args.save_name
    destination.mkdir(parents=True, exist_ok=True)
    staged = method in {"cap", "dicap", "bbam", "d2l_mat"}
    if staged and args.resume:
        raise ValueError("Stage orchestration requires a fresh output; resume individual stages is not supported")
    original_loaders = reference.build_loaders
    original_graph = reference._resolve_adj_source
    original_model_builder = reference.build_model_from_args
    original_optimizer = reference.build_optimizer
    context = {}

    def build_comparison_model(stage_args, inp, num_classes, adj_source=None):
        model = original_model_builder(stage_args, inp, num_classes, adj_source=adj_source)
        if method in {"bbam", "d2l_mat", "pclp"}:
            module = importlib.import_module(f"ssl_baselines.{'d2l' if method == 'd2l_mat' else method}")
            builder = getattr(module, "build_comparison_model", None)
            if builder is not None:
                model = builder(model, options)
        return model

    def build_comparison_optimizer(stage_args, model):
        # Auxiliary variational/decoupling networks must be optimized, not merely
        # checkpointed. Add their parameters before constructing the scheduler.
        strategy = context["algorithm"].strategy
        existing = {id(parameter) for parameter in model.parameters()}
        auxiliary = strategy.shared_parameters() if callable(getattr(strategy, "shared_parameters", None)) else strategy.parameters()
        extra = [parameter for parameter in auxiliary
                 if parameter.requires_grad and id(parameter) not in existing]
        if not extra:
            return original_optimizer(stage_args, model)
        groups = model.get_config_optim

        def with_auxiliary(lr, lrp):
            return list(groups(lr, lrp)) + [{"params": extra, "lr": lr}]

        with patch.object(model, "get_config_optim", with_auxiliary):
            return original_optimizer(stage_args, model)

    def capture_loaders(stage_args):
        lb, ulb, val, test, names, inp, counts = original_loaders(stage_args)
        graph_dataset = lb.dataset
        calibration = None
        if method == "dicap":
            sup, calibration = _split_dicap(lb.dataset, stage_args.seed,
                                             float(options.get("calibration_fraction", 0.2)))
            graph_dataset = sup
            phase = stage_args.comparison_phase
            supervised = calibration if phase == "finetune" else sup
            supervised.strong_transform = reference.build_transform(stage_args, "strong")
            lb = _new_loader(supervised, lb, stage_args, paired=phase == "warmup")
            combined = _clone_records(ulb.dataset, ulb.dataset.img_list + calibration.img_list)
            ulb = _new_loader(combined, ulb, stage_args, unlabeled=True)
            counts = np.zeros(stage_args.num_classes, dtype=np.float32)
            for row in supervised.img_list:
                counts[row["labels"]] += 1
            _write_json(destination / "dicap_split.json", {
                "seed": stage_args.seed, "calibration_fraction": float(options.get("calibration_fraction", 0.2)),
                "Dsup": [row["file_name"] for row in sup.img_list],
                "Dest": [row["file_name"] for row in calibration.img_list],
                "unlabeled_includes_Dest": True,
            })
        elif len(ulb.dataset):
            ulb = _index_original_loader(ulb)
        if method == "bbam":
            lb = _index_original_loader(lb)
        if len(lb) == 0:
            raise ValueError("The labeled training loader is empty; lower batch_size")
        active_ulb = len(ulb.dataset) > 0 and stage_args.lambda_u > 0
        if active_ulb and len(ulb) == 0:
            raise ValueError("The unlabeled loader is empty; lower batch_size or uratio")
        steps = min(len(lb), len(ulb)) if active_ulb else len(lb)
        stage_args.epochs = max(stage_args.epochs, math.ceil(stage_args.num_train_iter / steps))
        context.update(lb=lb, ulb=ulb, graph_dataset=graph_dataset, calibration=calibration,
                       steps_per_epoch=steps, names=names, counts=counts)
        return lb, ulb, val, test, names, inp, counts

    def redirect_graph(stage_args, _labeled_dataset, **_kwargs):
        # DiCaP reserves Dest for calibration; its fixed graph uses Dsup in all
        # three phases, including fine-tuning on Dest.
        return _save_graph(stage_args, context["graph_dataset"], destination, original_graph)

    def refresh(algorithm, step, total_steps):
        strategy = algorithm.strategy
        transform = reference.build_transform(context["args"], "val")
        if callable(getattr(strategy, "needs_calibration_refresh", None)) and strategy.needs_calibration_refresh(step, total_steps):
            dataset = context.get("calibration")
            if dataset is None:
                raise ValueError("Calibration is available only for the held-out labeled training subset")
            probabilities, targets = _predict_pool(algorithm, _PredictionPool(dataset, transform, labeled=True), context["args"])
            strategy.refresh_calibration(probabilities, targets, step=step, total_steps=total_steps)
        if callable(getattr(strategy, "needs_threshold_refresh", None)) and strategy.needs_threshold_refresh(step, total_steps):
            probabilities, targets = _predict_pool(algorithm, _PredictionPool(context["graph_dataset"], transform, labeled=True), context["args"])
            strategy.refresh_thresholds(probabilities, targets, step=step, total_steps=total_steps)
        if callable(getattr(strategy, "needs_pool_refresh", None)) and strategy.needs_pool_refresh(step, total_steps):
            if getattr(strategy, "requires_pool_features", False):
                _, targets, labeled_features = _predict_pool(
                    algorithm, _PredictionPool(context["graph_dataset"], transform, labeled=True),
                    context["args"], return_features=True)
                probabilities, _, features = _predict_pool(
                    algorithm, _PredictionPool(context["ulb"].dataset, transform),
                    context["args"], return_features=True)
                strategy.refresh_pool(probabilities, features=features, labeled_features=labeled_features,
                                      labeled_targets=targets, step=step, total_steps=total_steps)
            else:
                probabilities, _ = _predict_pool(algorithm, _PredictionPool(context["ulb"].dataset, transform), context["args"])
                strategy.refresh_pool(probabilities, targets=None, step=step, total_steps=total_steps)

    def factory(*constructor_args, **constructor_kwargs):
        stage_args = context["args"]
        if "initial_checkpoint" in context:
            reference._validate_checkpoint_graph(context["initial_checkpoint"], stage_args,
                                                 model=constructor_args[0])
        counts = torch.as_tensor(context["counts"], dtype=torch.float32)
        positive_prior = counts / len(context["lb"].dataset)
        total_steps = stage_args.num_train_iter or stage_args.epochs * len(context["lb"])
        strategy = strategy_factory(num_classes=stage_args.num_classes, positive_prior=positive_prior,
                                    label_counts=counts, total_steps=total_steps,
                                    steps_per_epoch=context["steps_per_epoch"],
                                    device=constructor_kwargs.get("device", "cpu"),
                                    feature_dim=512 if stage_args.backbone in {"resnet18", "resnet34"} else 2048,
                                    seed=stage_args.seed,
                                    phase=stage_args.comparison_phase, options=options)
        if "initial_checkpoint" in context and callable(getattr(strategy, "warm_start_state", None)):
            strategy.warm_start_state(context["initial_checkpoint"]["algorithm"]["comparison"]["strategy"])
        algorithm = ComparisonAlgorithm(*constructor_args, strategy=strategy, comparison_name=method,
                                   phase=stage_args.comparison_phase, refresh_callback=refresh,
                                   initial_weights=context.get("initial_weights"), **constructor_kwargs)
        context["algorithm"] = algorithm
        return algorithm

    if base_args.num_train_iter is None:
        with _preserve_rng():
            loaders = original_loaders(base_args)
            budget = base_args.epochs * len(loaders[0])
    else:
        budget = int(base_args.num_train_iter)
    if budget < 1:
        raise ValueError("The total training budget must be positive")
    if method in {"cap", "bbam", "d2l_mat"}:
        ratio = options.get("warmup_ratio", 0.3)
        if isinstance(ratio, bool) or not math.isfinite(float(ratio)) or not 0 < float(ratio) < 1:
            raise ValueError("warmup_ratio must lie strictly between zero and one")
        phases, budgets = ("warmup", "main"), _allocate_steps(budget, (float(ratio), 1 - float(ratio)))
    elif method == "dicap":
        ratios = options.get("phase_ratios", (12, 28, 20))
        if not isinstance(ratios, (list, tuple)) or len(ratios) != 3:
            raise ValueError("DiCaP phase_ratios must contain three positive numbers")
        phases, budgets = ("warmup", "main", "finetune"), _allocate_steps(budget, ratios)
    else:
        phases, budgets = ("train",), [budget]
    _write_json(destination / "phase_plan.json", {
        "method": method, "total_steps": budget, "phase_steps": dict(zip(phases, budgets)),
        "options": options, "stage_early_stopping": False if staged else bool(base_args.patience),
        "graph_location": str(destination.resolve()),
        "feature_adaptation": {
            "dicap": "L2-normalized pooled visual feature times class classifier weight",
            "d2l_mat": "four independent graph/linear heads; whole image plus resized 2x2 augmented tensor patches",
            "bbam": "normalized visual features and graph/linear class vectors; full-pool angular prototype statistics",
            "pclp": "feature-space bidirectional generative model with nonlinear SCM; not pixel-space PCLP",
        }.get(method),
    })
    result = None
    for index, (phase, phase_budget) in enumerate(zip(phases, budgets)):
        stage_args = copy.deepcopy(base_args)
        stage_args.comparison_method, stage_args.comparison_phase = method, phase
        stage_args.comparison_options = options
        stage_args.num_train_iter = phase_budget
        # Even a deliberately short run must validate and save best.pth.
        stage_args.num_eval_iter = min(stage_args.num_eval_iter, phase_budget)
        if staged:
            stage_args.save_dir, stage_args.save_name = str(destination / "stages"), phase
            stage_args.patience = 0
            if index < len(phases) - 1:
                stage_args.test_phase = ""
            if phase == "finetune" or method in {"cap", "bbam", "d2l_mat"} and phase == "warmup":
                stage_args.lambda_u = 0.0
        context["args"] = stage_args
        if index:
            previous = destination / "stages" / phases[index - 1] / "best.pth"
            checkpoint = torch.load(previous, map_location="cpu", weights_only=False)
            context["initial_checkpoint"] = checkpoint
            context["initial_weights"] = checkpoint["algorithm"]["model"]
        original_print = builtins.print

        def method_print(*items, **print_kwargs):
            if (method == "bbam" and items and isinstance(items[0], str)
                    and items[0].startswith("[train] loss=")):
                items = ("[train] method=bbam supervised=balanced binary angular margin "
                         "(the shared BCE/ASL criterion is not used for BBAM supervision)",) + items[1:]
            elif items and isinstance(items[0], str) and items[0].startswith("[pseudo] mode="):
                items = (f"[comparison] pseudo_strategy={method} phase={phase} "
                         f"options={json.dumps(options, sort_keys=True)} (legacy selector configuration unused)",) + items[1:]
            elif items and isinstance(items[0], str) and items[0].startswith("[loss] unsupervised:"):
                if phase == "finetune" or method in {"cap", "bbam", "d2l_mat"} and phase == "warmup":
                    loss_description = "disabled; supervised-only training"
                elif method == "cap":
                    loss_description = (f"epoch-frozen hard CAP pseudo-labels, {options.get('unsup_loss', 'bce')} "
                                        f"(reduction={options.get('reduction', 'mean')})")
                elif method == "dicap":
                    loss_description = ("all-training class-wise InfoNCE; no pseudo-label loss" if phase == "warmup"
                                        else "posterior-weighted hard BCE and ambiguous class-wise InfoNCE")
                elif method == "mean_teacher":
                    loss_description = "sigmoid MSE on labeled and unlabeled teacher/student views, sigmoid ramp-up"
                elif method == "freematch":
                    loss_description = "independent Bernoulli SAT masked BCE and per-label SAF"
                elif method in {"bbam", "d2l_mat", "pclp"}:
                    loss_description = f"{method} multi-label transfer; see strategy source and ssl_baselines/README.md"
                else:
                    loss_description = "hard Bernoulli pseudo-label BCEWithLogits (float32, masked full-batch mean)"
                items = (f"[loss] unsupervised: {loss_description}",) + items[1:]
            return original_print(*items, **print_kwargs)

        with patch.object(reference, "build_loaders", capture_loaders), \
                patch.object(reference, "_resolve_adj_source", redirect_graph), \
                patch.object(reference, "build_model_from_args", build_comparison_model), \
                patch.object(reference, "build_optimizer", build_comparison_optimizer), \
                patch.object(reference, "FreeMatchMultiLabel", factory), \
                patch.object(builtins, "print", method_print):
            result = reference.train(stage_args)
        if not staged:
            continue
        stage_dir = destination / "stages" / phase
        with (destination / "train.log").open("w" if index == 0 else "a", encoding="utf-8") as combined:
            combined.write(f"\n[comparison stage] {phase}, budget={phase_budget}\n")
            combined.write((stage_dir / "train.log").read_text(encoding="utf-8"))
        if index == len(phases) - 1:
            for name in ("best.pth", "final.pth", "reproducibility.json"):
                shutil.copy2(stage_dir / name, destination / name)
    return result
