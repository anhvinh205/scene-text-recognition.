"""End-to-end evaluation: a prediction is correct if IoU >= thr AND the text matches."""

from __future__ import annotations

import json
import random
import unicodedata
from pathlib import Path


def iou(a: list[float], b: list[float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def match_boxes(
    preds: list[dict],
    gts: list[dict],
    iou_thr: float = 0.5,
    require_text: bool = True,
    case_sensitive: bool = False,
) -> int:
    """Greedy one-to-one matching by descending IoU. Returns number of true positives.

    ``preds``/``gts`` are dicts with ``xyxy`` and ``text`` keys.
    """
    pairs = []
    for i, p in enumerate(preds):
        for j, g in enumerate(gts):
            v = iou(p["xyxy"], g["xyxy"])
            if v < iou_thr:
                continue
            if not require_text:
                pairs.append((v, i, j))
                continue
            prediction, target = (unicodedata.normalize("NFC", box["text"]) for box in (p, g))
            if prediction == target if case_sensitive else prediction.lower() == target.lower():
                pairs.append((v, i, j))
    pairs.sort(reverse=True)
    used_p, used_g, tp = set(), set(), 0
    for _, i, j in pairs:
        if i not in used_p and j not in used_g:
            used_p.add(i)
            used_g.add(j)
            tp += 1
    return tp


def prf(tp: int, n_pred: int, n_gt: int) -> dict[str, float]:
    p = tp / n_pred if n_pred else 0.0
    r = tp / n_gt if n_gt else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return {"precision": p, "recall": r, "f1": f1}


def evaluate_e2e(
    pipeline,
    yolo_dir: str | Path,
    split: str = "test",
    iou_thr: float = 0.5,
    case_sensitive: bool = False,
    limit: int | None = None,
) -> dict:
    """Run the full pipeline over a split written by ``prepare-data``."""
    yolo_dir = Path(yolo_dir)
    gt = json.loads((yolo_dir / "annotations.json").read_text())[split]
    if limit is not None:
        if limit < 1:
            raise ValueError("limit must be positive")
        gt = random.Random(0).sample(gt, min(limit, len(gt)))
    tp_e2e = tp_det = n_text = n_det = n_gt = n_readable = 0
    for item in gt:
        regions = pipeline.predict_regions(yolo_dir / item["image"])
        preds = [{"xyxy": r.bbox, "text": r.text} for r in regions]
        readable = [g for g in item["boxes"] if g["text"]]
        illegible = [g for g in item["boxes"] if not g["text"]]
        texts = [
            p
            for p in preds
            if p["text"]
            and (
                not any(iou(p["xyxy"], g["xyxy"]) >= iou_thr for g in illegible)
                or any(iou(p["xyxy"], g["xyxy"]) >= iou_thr for g in readable)
            )
        ]
        n_readable += len(readable)
        n_text += len(texts)
        n_det += len(preds)
        n_gt += len(item["boxes"])
        tp_e2e += match_boxes(
            texts, readable, iou_thr, require_text=True, case_sensitive=case_sensitive
        )
        tp_det += match_boxes(preds, item["boxes"], iou_thr, require_text=False)
    return {
        "split": split,
        "images": len(gt),
        "iou_threshold": iou_thr,
        "detection": prf(tp_det, n_det, n_gt),
        "end_to_end": prf(tp_e2e, n_text, n_readable),
    }
