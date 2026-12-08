import io
import json
import unicodedata
from zipfile import ZipFile

from PIL import Image

from scenetext.data.crops import read_labels
from scenetext.data.signboard import prepare_signboard
from scenetext.evaluation.e2e import match_boxes


def test_split_drive_archive_and_bilingual_training_data(tmp_path):
    image = io.BytesIO()
    Image.new("RGB", (80, 30), "white").save(image, format="JPEG")
    ids = ["vin/a.jpg", "english/b.jpg"]
    images = [{"id": i, "width": 80, "height": 30} for i in ids]
    text = "CỬA HÀNG A&B"
    rows = [
        {"image_id": i, "bbox": [0, 0, 60, 20], "transcription": unicodedata.normalize("NFD", text)}
        for i in ids
    ]
    rows.append({"image_id": ids[0], "bbox": [60, 0, 20, 20], "transcription": "###"})
    rows.append(
        {"image_id": ids[0], "bbox": [60, 20, 15, 10]}
    )  # missing transcription -> detector only
    nested = io.BytesIO()
    with ZipFile(nested, "w") as inner:
        for i in ids:
            inner.writestr("images/" + i, image.getvalue())
    first, second = tmp_path / "001.zip", tmp_path / "002.zip"
    prefix = "signboardtext/images_and_annots/"
    with ZipFile(first, "w") as archive:
        archive.writestr(prefix + "SignboardText.zip", nested.getvalue())
        archive.writestr(
            prefix + "annotations.json", json.dumps({"images": images, "annotations": rows})
        )
        archive.writestr("signboardtext/weights/recogntion/vgg_seq2seq.pth", b"fixture")
    with ZipFile(second, "w") as archive:
        archive.writestr(
            prefix + "annotations_line.json",
            json.dumps({"images": images[:1], "annotations": rows[:1]}),
        )
    out = tmp_path / "prepared"
    report = prepare_signboard(
        {"raw_dir": tmp_path / "raw", "out_dir": out, "seed": 0, "split": {"val": 0, "test": 0}},
        [first, second],
    )
    assert report["unique_images"] == 1 and report["duplicate_images"] == 1
    assert report["word"]["unreadable_regions"] == 2
    for level in ("word", "line"):
        assert [v[1:] for v in read_labels(out / level / "ocr")] == [(text, "vin__a")]
        assert (out / level / "yolo/train.txt").read_text().strip() == "./train/images/vin__a.jpg"


def test_sign_text_uses_case_accents_and_line_breaks():
    from scenetext.pipeline import TextRegion, full_text

    regions = [
        TextRegion([i * 22, 0, i * 22 + 20, 10], 0.8, t, 0.9) for i, t in enumerate(["CÀ", "PHÊ"])
    ]
    regions.append(TextRegion([0, 15, 20, 25], 0.8, "Mộc", 0.9))
    assert full_text(regions[::-1]) == "CÀ PHÊ\nMộc"
    gt = [{"xyxy": [0, 0, 10, 10], "text": "Mộc"}]
    for value, expected in [("mộc", 0), ("Moc", 0), (unicodedata.normalize("NFD", "Mộc"), 1)]:
        assert match_boxes([dict(gt[0], text=value)], gt, case_sensitive=True) == expected
