import json

from PIL import Image

from scenetext.data.annotations import ImageAnnotation, WordBox
from scenetext.data.crops import build_recognition_dataset, read_labels
from scenetext.data.splits import split_items
from scenetext.data.yolo_format import build_yolo_dataset, to_yolo_line


def _sample_annotations(tmp_path) -> list[ImageAnnotation]:
    anns = []
    for folder, name, boxes in [
        (
            "folderA",
            "img1.jpg",
            [WordBox(10, 20, 80, 30, "CÀ"), WordBox(100, 60, 60, 30, "PHÊ")],
        ),
        ("folderB", "img1.jpg", [WordBox(0, 0, 50, 30, "Mộc")]),
    ]:
        p = tmp_path / "raw" / folder / name
        p.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (200, 100), (120, 140, 160)).save(p)
        anns.append(ImageAnnotation(path=p, width=200, height=100, boxes=boxes))
    return anns


def test_uid_is_unique_across_folders(tmp_path):
    uids = [a.uid for a in _sample_annotations(tmp_path)]
    assert len(set(uids)) == len(uids) == 2


def test_yolo_line_is_center_normalised():
    line = to_yolo_line(WordBox(10, 20, 80, 30, "x"), 200, 100)
    cls, cx, cy, w, h = line.split()
    assert cls == "0"
    assert (float(cx), float(cy), float(w), float(h)) == (0.25, 0.35, 0.4, 0.3)


def test_split_is_deterministic_and_disjoint():
    items = list(range(100))
    a = split_items(items, 0.2, 0.1, seed=1)
    b = split_items(items, 0.2, 0.1, seed=1)
    assert a == b
    train, val, test = a
    assert (len(train), len(val), len(test)) == (70, 20, 10)
    assert not (set(train) & set(val) or set(train) & set(test) or set(val) & set(test))


def test_build_yolo_dataset_structure(tmp_path):
    anns = _sample_annotations(tmp_path)
    out = tmp_path / "yolo"
    sizes = build_yolo_dataset(anns, out, val=0.0, test=0.5, seed=0)
    assert sum(sizes.values()) == 2
    assert (out / "data.yaml").exists()
    gt = json.loads((out / "annotations.json").read_text())
    for split in ("train", "val", "test"):
        for item in gt[split]:
            assert (out / item["image"]).exists()
            label_file = (
                out / split / "labels" / (item["image"].split("/")[-1].rsplit(".", 1)[0] + ".txt")
            )
            assert len(label_file.read_text().strip().splitlines()) == len(item["boxes"])


def test_build_recognition_dataset(tmp_path):
    anns = _sample_annotations(tmp_path)
    out = tmp_path / "ocr"
    n = build_recognition_dataset(anns, out, min_size=10, brightness_range=(35, 220))
    assert n == 3
    rows = read_labels(out)
    assert sorted(r[1] for r in rows) == ["CÀ", "Mộc", "PHÊ"]
    assert all(r[2] for r in rows)
