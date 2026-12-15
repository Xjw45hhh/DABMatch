"""Independent single-label MUSeg loading and reproducible SSL data splits.

The existing multi-label loader is deliberately not imported. Supervised samples
return scalar ``torch.long`` class indices. Unlabeled dataset instances discard
annotation labels and return only independently augmented weak/strong views.
"""
from collections import defaultdict
from collections.abc import Mapping
import json
import math
from numbers import Integral
from pathlib import Path, PureWindowsPath
import random

from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision import transforms


PHASES = ("train", "val", "test")
MEAN = (0.2318, 0.2274, 0.2761)
STD = (0.2077, 0.2220, 0.2262)


def _file_name(value):
    if (not isinstance(value, str) or not value or value.strip() != value
            or value in (".", "..") or "/" in value or "\\" in value
            or "\x00" in value or PureWindowsPath(value).drive):
        raise ValueError(f"Image file_name must be a safe basename: {value!r}")
    return value


def _scene_key(file_name):
    parts = Path(file_name).stem.split("-")
    if len(parts) < 4 or not all(parts[:4]):
        raise ValueError(f"Image has no four-component MUSeg scene key: {file_name!r}")
    return "-".join(parts[:4])


def _record(value, num_classes=None):
    if not isinstance(value, Mapping):
        raise ValueError("Each annotation must be an object")
    name = _file_name(value.get("file_name"))
    label, labels = value.get("label"), value.get("labels")
    if (isinstance(label, bool) or not isinstance(label, Integral)
            or label < 0 or (num_classes is not None and label >= num_classes)):
        raise ValueError(f"Invalid single-label class index in {name}: {label!r}")
    if (not isinstance(labels, list) or len(labels) != 1
            or isinstance(labels[0], bool) or not isinstance(labels[0], Integral)
            or int(labels[0]) != int(label)):
        raise ValueError(f"Expected matching label:int and labels:[label] in {name}")
    return {"file_name": name, "label": int(label), "labels": [int(label)]}


def _category(data_dir):
    path = Path(data_dir) / "data" / "category.json"
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict) or not value:
        raise ValueError("category.json must be a non-empty class-name-to-ID object")
    if (any(not isinstance(name, str) or not name.strip() for name in value)
            or any(type(class_id) is not int for class_id in value.values())
            or sorted(value.values()) != list(range(len(value)))):
        raise ValueError("Category IDs must be distinct contiguous integers from 0")
    return value


def load_records(data_dir):
    """Load and validate all splits; return ``(category, records_by_phase)``.

    The first four hyphen-separated filename components define a location group.
    Entire groups must be disjoint between train, validation and test. This check
    is separate from the labeled/unlabeled split performed within training data.
    """
    root = Path(data_dir).resolve()
    category = _category(root)
    records_by_phase, seen_names, groups = {}, set(), {}
    for phase in PHASES:
        annotation_path = root / "data" / f"{phase}_anno.json"
        raw = json.loads(annotation_path.read_text(encoding="utf-8-sig"))
        if not isinstance(raw, list) or not raw:
            raise ValueError(f"{annotation_path} must contain a non-empty annotation list")
        records, phase_groups = [], set()
        image_dir = (root / "data" / phase).resolve()
        for item in raw:
            record = _record(item, len(category))
            name = record["file_name"]
            portable_name = name.casefold()
            if portable_name in seen_names:
                raise ValueError(f"Repeated image within or between dataset splits: {name}")
            image_path = (image_dir / name).resolve()
            if image_path.parent != image_dir or not image_path.is_file():
                raise ValueError(f"Missing image or image path outside its split: {image_dir / name}")
            seen_names.add(portable_name)
            phase_groups.add(_scene_key(name))
            records.append(record)
        records_by_phase[phase], groups[phase] = records, phase_groups
    for i, phase in enumerate(PHASES):
        for other in PHASES[i + 1:]:
            overlap = groups[phase] & groups[other]
            if overlap:
                raise ValueError(f"Scene groups overlap between {phase} and {other}: {sorted(overlap)[:5]}")
    return category, records_by_phase


def split_training_records(records, labeled_ratio=0.2, seed=42, split_mode="by_prefix"):
    """Select labeled/unlabeled records with an isolated deterministic RNG.

    ``by_prefix`` preserves the existing project's first-component grouped
    shuffle and per-source rounding. ``random`` preserves its whole-list shuffle.
    ``stratified`` uses exactly floor(N * ratio) labels, with at least one labeled
    image per present class. Stratification is an offline simulation using the
    training annotations; unlabeled labels are subsequently removed by Dataset.
    """
    if (isinstance(labeled_ratio, bool) or not math.isfinite(labeled_ratio)
            or not 0.0 < labeled_ratio <= 1.0):
        raise ValueError("labeled_ratio must be finite and in (0, 1]")
    if split_mode not in ("by_prefix", "random", "stratified"):
        raise ValueError("split_mode must be by_prefix, random or stratified")
    normalized = [_record(item) for item in records]
    if not normalized:
        raise ValueError("Cannot split an empty training dataset")
    if len({item["file_name"].casefold() for item in normalized}) != len(normalized):
        raise ValueError("Training records contain duplicate image names")
    rng = random.Random(seed)
    if split_mode == "by_prefix":
        groups = defaultdict(list)
        for item in normalized:
            groups[item["file_name"].split("-")[0]].append(item)
        labeled, unlabeled = [], []
        for prefix in sorted(groups):
            group = groups[prefix]
            rng.shuffle(group)
            cut = max(1, int(len(group) * labeled_ratio))
            labeled.extend(group[:cut])
            unlabeled.extend(group[cut:])
        return labeled, unlabeled
    if split_mode == "random":
        rng.shuffle(normalized)
        cut = int(len(normalized) * labeled_ratio)
        if cut == 0:
            raise ValueError("The requested ratio produces zero labeled images")
        return normalized[:cut], normalized[cut:]

    groups = defaultdict(list)
    for index, item in enumerate(normalized):
        groups[item["label"]].append(index)
    classes = sorted(groups)
    budget = int(math.floor(len(normalized) * labeled_ratio))
    if budget < len(classes):
        raise ValueError(
            f"Stratified labeled budget {budget} is smaller than the {len(classes)} present classes"
        )
    quotas = {c: len(groups[c]) * labeled_ratio for c in classes}
    allocation = {c: max(1, int(math.floor(quotas[c]))) for c in classes}
    while sum(allocation.values()) < budget:
        eligible = [c for c in classes if allocation[c] < len(groups[c])]
        c = min(eligible, key=lambda k: (-(quotas[k] - allocation[k]), k))
        allocation[c] += 1
    while sum(allocation.values()) > budget:
        eligible = [c for c in classes if allocation[c] > 1]
        c = min(eligible, key=lambda k: (-(allocation[k] - quotas[k]), k))
        allocation[c] -= 1
    chosen = set()
    for c in classes:
        rng.shuffle(groups[c])
        chosen.update(groups[c][:allocation[c]])
    # Preserve original annotation order after selecting the stratified members.
    return ([item for i, item in enumerate(normalized) if i in chosen],
            [item for i, item in enumerate(normalized) if i not in chosen])


def make_transforms(img_size):
    """Return weak, strong and deterministic evaluation transforms.

    Resize keeps the full RGB field of view: random cropping could remove the
    foreground object used to define this dataset's dominant-class annotation.
    """
    if isinstance(img_size, bool) or not isinstance(img_size, Integral) or img_size < 1:
        raise ValueError("img_size must be a positive integer")
    size = (int(img_size), int(img_size))
    weak = transforms.Compose([
        transforms.Resize(size), transforms.RandomHorizontalFlip(0.5),
        transforms.ToTensor(), transforms.Normalize(MEAN, STD),
    ])
    strong = transforms.Compose([
        transforms.Resize(size), transforms.RandomHorizontalFlip(0.5),
        transforms.RandAugment(num_ops=2, magnitude=9),
        transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.1),
        transforms.RandomGrayscale(p=0.2), transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    evaluation = transforms.Compose([
        transforms.Resize(size), transforms.ToTensor(), transforms.Normalize(MEAN, STD),
    ])
    return weak, strong, evaluation


class SingleLabelDataset(Dataset):
    """RGB dataset with integer targets, or label-free weak/strong views."""

    def __init__(self, data_dir, phase, records, weak_transform=None,
                 strong_transform=None, unlabeled=False):
        if phase not in PHASES:
            raise ValueError(f"Unsupported dataset phase: {phase!r}")
        if unlabeled and phase != "train":
            raise ValueError("Only training data may be used as unlabeled data")
        self.data_dir = str(Path(data_dir).resolve())
        self.phase = phase
        self.category = _category(self.data_dir)
        self.num_classes = len(self.category)
        self.class_names = [name for name, _ in sorted(self.category.items(), key=lambda p: p[1])]
        normalized = [_record(item, self.num_classes) for item in records]
        if len({r["file_name"].casefold() for r in normalized}) != len(normalized):
            raise ValueError("Dataset records contain duplicate image names")
        self.unlabeled = bool(unlabeled)
        self.records = ([{"file_name": r["file_name"]} for r in normalized]
                        if self.unlabeled else normalized)
        self.weak_transform = weak_transform
        self.strong_transform = strong_transform

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        item = self.records[index]
        image_dir = (Path(self.data_dir) / "data" / self.phase).resolve()
        image_path = (image_dir / item["file_name"]).resolve()
        if image_path.parent != image_dir or not image_path.is_file():
            raise ValueError(f"Missing image or image path outside its split: {image_path}")
        with Image.open(image_path) as source:
            image = source.convert("RGB")
        if self.unlabeled:
            weak_image, strong_image = image.copy(), image.copy()
            weak = self.weak_transform(weak_image) if self.weak_transform else weak_image
            strong = self.strong_transform(strong_image) if self.strong_transform else strong_image
            return weak, strong
        image = self.weak_transform(image) if self.weak_transform else image
        return image, torch.tensor(item["label"], dtype=torch.long)
