"""Scene OCR using YOLO26 detection and the bilingual VietOCR SignboardReader."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from scenetext.models.signboard import SignboardReader
from scenetext.utils import resolve_device

ImageLike = str | Path | Image.Image | np.ndarray


@dataclass
class TextRegion:
    bbox: list[float]  # x1, y1, x2, y2 in pixels
    det_conf: float
    text: str
    rec_conf: float

    def to_dict(self) -> dict:
        return asdict(self)


def to_pil(image: ImageLike) -> Image.Image:
    if isinstance(image, Image.Image):
        return image.convert("RGB")
    if isinstance(image, np.ndarray):
        return Image.fromarray(image).convert("RGB")
    return Image.open(image).convert("RGB")


def reading_lines(regions: list[TextRegion], line_tol: float = 0.5) -> list[list[TextRegion]]:
    """Sort regions top-to-bottom, left-to-right.

    Two boxes share a line when their vertical centres differ by less than
    ``line_tol`` x the height of the taller one.
    """
    remaining = sorted(regions, key=lambda r: (r.bbox[1] + r.bbox[3]) / 2)
    lines: list[list[TextRegion]] = []
    for r in remaining:
        cy, h = (r.bbox[1] + r.bbox[3]) / 2, r.bbox[3] - r.bbox[1]
        for line in lines:
            ref = line[0]
            ref_cy, ref_h = (ref.bbox[1] + ref.bbox[3]) / 2, ref.bbox[3] - ref.bbox[1]
            if abs(cy - ref_cy) < line_tol * max(h, ref_h):
                line.append(r)
                break
        else:
            lines.append([r])
    return [sorted(line, key=lambda r: r.bbox[0]) for line in lines]


def reading_order(regions: list[TextRegion], line_tol: float = 0.5) -> list[TextRegion]:
    return [r for line in reading_lines(regions, line_tol) for r in line]


def full_text(regions: list[TextRegion]) -> str:
    return "\n".join(" ".join(r.text for r in line) for line in reading_lines(regions))


class OCRPipeline:
    def __init__(
        self,
        detector_weights: str,
        recognizer_weights: str,
        device: str = "auto",
        det_conf: float = 0.25,
        det_imgsz: int = 960,
        crop_padding: float = 0.05,
    ):
        from ultralytics import YOLO

        self.device = resolve_device(device)
        self.detector = YOLO(detector_weights)
        self.recognizer = SignboardReader.load(recognizer_weights, self.device)
        self.det_conf, self.det_imgsz = det_conf, det_imgsz
        self.crop_padding = crop_padding

    @classmethod
    def from_config(cls, cfg: dict) -> OCRPipeline:
        return cls(
            cfg["detector_weights"],
            cfg["recognizer_weights"],
            device=cfg.get("device", "auto"),
            det_conf=cfg.get("det_conf", 0.25),
            det_imgsz=cfg.get("det_imgsz", 960),
            crop_padding=cfg.get("crop_padding", 0.05),
        )

    def detect(self, img: Image.Image) -> list[tuple[list[float], float]]:
        res = self.detector.predict(
            img,
            conf=self.det_conf,
            imgsz=self.det_imgsz,
            verbose=False,
            device=self.device,
        )[0]
        return list(zip(res.boxes.xyxy.tolist(), res.boxes.conf.tolist(), strict=True))

    def _crop(self, img: Image.Image, box: list[float]) -> Image.Image:
        x1, y1, x2, y2 = box
        pw, ph = (x2 - x1) * self.crop_padding, (y2 - y1) * self.crop_padding
        return img.crop(
            (max(0, x1 - pw), max(0, y1 - ph), min(img.width, x2 + pw), min(img.height, y2 + ph))
        )

    def recognize(self, crops: list[Image.Image], batch_size: int = 32) -> list[tuple[str, float]]:
        """Recognise word crops with width-bucketed forward passes."""
        return self.recognizer.recognize(crops, batch_size)

    def predict_regions(self, image: ImageLike) -> list[TextRegion]:
        """Return one unrounded region per detection, including empty transcriptions."""
        img = to_pil(image)
        dets = self.detect(img)
        if not dets:
            return []
        texts = self.recognize([self._crop(img, b) for b, _ in dets])
        return [
            TextRegion(bbox=b, det_conf=c, text=t, rec_conf=rc)
            for (b, c), (t, rc) in zip(dets, texts, strict=True)
        ]

    def predict(
        self, image: ImageLike, sort: bool = True, min_rec_conf: float = 0.0
    ) -> list[TextRegion]:
        regions = [
            TextRegion(
                bbox=[round(v, 1) for v in r.bbox],
                det_conf=round(r.det_conf, 4),
                text=r.text,
                rec_conf=round(r.rec_conf, 4),
            )
            for r in self.predict_regions(image)
            if r.text and r.rec_conf >= min_rec_conf
        ]
        return reading_order(regions) if sort else regions


def draw_regions(image: ImageLike, regions: list[TextRegion]) -> Image.Image:
    from matplotlib import get_data_path

    img = to_pil(image).copy()
    d = ImageDraw.Draw(img)
    font = ImageFont.truetype(str(Path(get_data_path()) / "fonts/ttf/DejaVuSans.ttf"), size=12)
    for r in regions:
        x1, y1, x2, y2 = r.bbox
        d.rectangle((x1, y1, x2, y2), outline=(255, 0, 0), width=3)
        label = f"{r.text} (det {r.det_conf:.2f}, OCR {r.rec_conf:.2f})"
        x, y = x1 + 2, max(0, y1 - 17)
        d.rectangle(d.textbbox((x, y), label, font=font), fill=(255, 0, 0))
        d.text((x, y), label, font=font, fill=(255, 255, 255))
    return img
