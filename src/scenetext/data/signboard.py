"""Import the SignboardText Drive export and prepare word and line datasets."""

import hashlib
import json
import math
import shutil
import unicodedata
from collections import defaultdict
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZipFile

from scenetext.data.annotations import ImageAnnotation, WordBox
from scenetext.data.crops import build_recognition_dataset
from scenetext.data.splits import split_items
from scenetext.data.yolo_format import build_yolo_dataset


def _copy_member(archive, member, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=dest.parent, delete=False) as tmp:
        temporary = Path(tmp.name)
    try:
        with archive.open(member) as src, temporary.open("wb") as out:
            shutil.copyfileobj(src, out)
        temporary.replace(dest)
    finally:
        temporary.unlink(missing_ok=True)


def import_archives(paths, raw_dir):
    raw_dir = Path(raw_dir)
    wanted = {
        f"signboardtext/images_and_annots/{name}": name
        for name in ("annotations.json", "annotations_line.json", "SignboardText.zip")
    }
    wanted["signboardtext/weights/recogntion/vgg_seq2seq.pth"] = "vgg_seq2seq.pth"
    found = set()
    for path in paths:
        with ZipFile(path) as archive:
            for name in wanted.keys() & set(archive.namelist()):
                _copy_member(archive, name, raw_dir / wanted[name])
                found.add(name)
    if found != wanted.keys():
        raise ValueError(
            f"incomplete SignboardText export, missing {sorted(wanted.keys() - found)}"
        )
    image_root = (raw_dir / "images").resolve()
    with ZipFile(raw_dir / "SignboardText.zip") as archive:
        for member in archive.infolist():
            if member.is_dir() or not member.filename.startswith("images/"):
                continue
            dest = (raw_dir / member.filename).resolve()
            if not dest.is_relative_to(image_root):
                raise ValueError(f"invalid image path {member.filename!r}")
            _copy_member(archive, member, dest)


def load_annotations(raw_dir, name):
    raw_dir = Path(raw_dir)
    data = json.loads((raw_dir / name).read_text(encoding="utf-8-sig"))
    scenes = {}
    root = (raw_dir / "images").resolve()
    for item in data["images"]:
        path = (root / item["id"]).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            raise ValueError(f"invalid or missing SignboardText image {item['id']!r}")
        scenes[item["id"]] = ImageAnnotation(path, item["width"], item["height"])
    labels = defaultdict(set)
    for row in data["annotations"]:
        scene = scenes[row["image_id"]]
        x, y, w, h = row["bbox"]
        x1, y1 = max(0, math.floor(x)), max(0, math.floor(y))
        x2, y2 = min(scene.width, math.ceil(x + w)), min(scene.height, math.ceil(y + h))
        if x2 <= x1 or y2 <= y1:
            continue
        raw_text = row.get("transcription")
        if raw_text is None and isinstance(row.get("attributes"), dict):
            raw_text = row["attributes"].get("transcription")
        if raw_text is None:
            raw_text = row.get("text") or row.get("label") or ""
        text = " ".join(unicodedata.normalize("NFC", str(raw_text)).split())
        if not text.strip("#"):
            text = ""  # illegible text still supplies a detector target
        labels[(row["image_id"], x1, y1, x2, y2)].add(text)
    for (image_id, x1, y1, x2, y2), alternatives in labels.items():
        # Conflicting transcripts at identical coordinates cannot supervise recognition.
        text = next(iter(alternatives)) if len(alternatives) == 1 else ""
        scenes[image_id].boxes.append(WordBox(x1, y1, x2 - x1, y2 - y1, text))
    return scenes


def prepare_signboard(cfg, archives=()):
    root = Path(cfg["raw_dir"])
    if archives:
        import_archives(archives, root)
    words = load_annotations(root, "annotations.json")
    lines = load_annotations(root, "annotations_line.json")
    all_scenes = {**words, **lines}
    duplicates = defaultdict(list)
    for key, scene in all_scenes.items():
        digest = hashlib.sha256(scene.path.read_bytes()).digest()
        duplicates[digest].append(key)
    # Prefer copies annotated at both levels and then the most readable word labels.
    keys = sorted(
        min(
            group,
            key=lambda k: (
                -(int(k in lines) + int(k in words)),
                -sum(bool(b.text) for b in words[k].boxes) if k in words else 0,
                k,
            ),
        )
        for group in duplicates.values()
    )
    splits = dict(
        zip(
            ("train", "val", "test"),
            split_items(keys, cfg["split"]["val"], cfg["split"]["test"], cfg["seed"]),
            strict=True,
        )
    )
    out = Path(cfg["out_dir"])
    report = {"unique_images": len(keys), "duplicate_images": len(all_scenes) - len(keys)}
    for level, source in (("word", words), ("line", lines)):
        scenes = [source[k] for k in keys if k in source]
        ids = {k: [source[i].uid for i in group if i in source] for k, group in splits.items()}
        if len({s.uid for s in scenes}) != len(scenes):
            raise ValueError("colliding scene output names")
        sizes = build_yolo_dataset(scenes, out / level / "yolo", scene_splits=ids)
        n = build_recognition_dataset(scenes, out / level / "ocr", 2, (0, 255), ids)
        report[level] = {
            "scenes": sizes,
            "ocr_crops": n,
            "unreadable_regions": sum(not b.text for s in scenes for b in s.boxes),
        }
    (out / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
