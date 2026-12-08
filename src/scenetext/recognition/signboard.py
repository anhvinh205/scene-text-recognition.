"""Fine-tune and evaluate the bilingual attention reader on scene-disjoint crops."""

import json
import random
from collections import defaultdict
from pathlib import Path

import torch
from PIL import Image
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset

from scenetext.data.crops import read_labels
from scenetext.models.signboard import (
    CHARS,
    EOS,
    PAD,
    SOS,
    SignboardReader,
    crop_tensor,
    input_width,
)
from scenetext.recognition.metrics import character_error_rate, sequence_accuracy
from scenetext.utils import get_logger, resolve_device, seed_everything


class SignCrops(Dataset):
    def __init__(self, rows):
        self.rows = rows
        self.codes = {c: i + 4 for i, c in enumerate(CHARS)}

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        path, text, _ = self.rows[idx]
        with Image.open(path) as image:
            tensor = crop_tensor(image)
        ids = torch.tensor([SOS, *(self.codes[c] for c in text), EOS])
        return tensor, ids, text


class WidthBatches:
    """Shuffle crops within width buckets. Train and inference see identical image shapes."""

    def __init__(self, rows, size, shuffle, seed):
        self.groups = defaultdict(list)
        self.size, self.shuffle, self.rng = size, shuffle, random.Random(seed)
        for idx, (path, _, _) in enumerate(rows):
            with Image.open(path) as image:
                self.groups[input_width(image.size)].append(idx)

    def __iter__(self):
        batches = []
        for group in self.groups.values():
            if self.shuffle:
                self.rng.shuffle(group)
            batches.extend(group[i : i + self.size] for i in range(0, len(group), self.size))
        if self.shuffle:
            self.rng.shuffle(batches)
        return iter(batches)


def _collate(items):
    images, ids, texts = zip(*items, strict=True)
    return torch.stack(images), pad_sequence(ids, batch_first=True, padding_value=PAD), texts


def make_loader(cfg, split, *, limit=None):
    root = Path(cfg["data_dir"])
    groups = json.loads((root / "scene_splits.json").read_text(encoding="utf-8"))
    scenes = set(groups[split])
    rows = [r for r in read_labels(root) if r[2] in scenes]
    if not rows:
        raise ValueError(f"empty recognition split: {split}")
    if limit is not None:
        if limit < 1:
            raise ValueError("limit must be positive")
        rows = random.Random(cfg["seed"]).sample(rows, min(limit, len(rows)))
    unknown = {c for _, text, _ in rows for c in text} - set(CHARS)
    if unknown:
        raise ValueError(f"unsupported characters in {split}: {sorted(unknown)}")
    tc = cfg["train"]
    batches = WidthBatches(rows, tc["batch_size"], split == "train", cfg["seed"])
    return DataLoader(
        SignCrops(rows), batch_sampler=batches, num_workers=tc["num_workers"], collate_fn=_collate
    )


@torch.inference_mode()
def evaluate_reader(model, loader, device):
    model.eval()
    predictions, labels = [], []
    for images, _, texts in loader:
        predictions.extend(text for text, _ in model.decode(images.to(device)))
        labels.extend(texts)
    return {
        "n_regions": len(labels),
        "correct_regions": sum(p == t for p, t in zip(predictions, labels, strict=True)),
        "accuracy": sequence_accuracy(predictions, labels),
        "cer": character_error_rate(predictions, labels),
    }


def fine_tune(cfg, device):
    seed_everything(cfg["seed"])
    device = resolve_device(device)
    model = SignboardReader.load(cfg["weights"], device)
    train, val = make_loader(cfg, "train"), make_loader(cfg, "val")
    tc = cfg["train"]
    optimizer = torch.optim.AdamW(model.parameters(), lr=tc["lr"])
    out = Path(tc["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    best_score, stale = None, 0
    for epoch in range(1, tc["epochs"] + 1):
        model.train()
        for images, ids, _ in train:
            ids = ids.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images.to(device), ids[:, :-1])
            loss = F.cross_entropy(logits.flatten(0, 1), ids[:, 1:].reshape(-1), ignore_index=PAD)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
        metrics = evaluate_reader(model, val, device)
        get_logger().info("epoch %d | validation %s", epoch, metrics)
        score = (metrics["accuracy"], -metrics["cer"])
        if best_score is None or score > best_score:
            best_score, stale = score, 0
            tmp = out / "best.pt.tmp"
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "chars": CHARS,
                    "epoch": epoch,
                    "metrics": metrics,
                },
                tmp,
            )
            tmp.replace(out / "best.pt")
        else:
            stale += 1
            if stale >= tc["early_stopping_patience"]:
                break
