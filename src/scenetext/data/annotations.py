"""Shared annotation dataclasses for detection and OCR dataset builders."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class WordBox:
    x: float  # top-left
    y: float
    w: float
    h: float
    text: str


@dataclass
class ImageAnnotation:
    path: Path
    width: int
    height: int
    boxes: list[WordBox] = field(default_factory=list)

    @property
    def uid(self) -> str:
        """Unique, filesystem-safe name (folder + file stem)."""
        return f"{self.path.parent.name}__{self.path.stem}"
