# Architecture

```text
image ──► YOLO26 (1 class: "text", imgsz=960) ──► boxes ──► crop (+5% padding) ──► SignboardReader ──► text
                                                                                           │
                                          VGG19-BN (stride/pool relaxed to W/4) ──────────┤
                                          1x1 Conv (512 -> 256) + BiGRU Encoder            │
                                          Bahdanau Attention + GRU Decoder (VietOCR) ──────► Unicode VN/EN
```

## Key design choices

* **Dataset**: `SignboardText` (`data/signboardtext/`) deduplicated by image SHA-256 and split 70 / 15 / 15 **by source scene** (`scene_splits.json`) so crops from the same signboard never leak across train, validation, and test sets.
* **Detection**: `YOLO26` (`yolo26m.pt`) fine-tuned on word-level regions at `imgsz=960`, including illegible (`###`) regions as positive detection boxes without supervising recognition.
* **Recognition**: `SignboardReader` (`VGG19-BN` + `BiGRU` + attention `GRU` matching `vietocr` `vgg-seq2seq` weights) supporting full accented Vietnamese, mixed-case English, digits, and punctuation.
* **Width-bucketed batching**: `WidthBatches` and `SignboardReader.recognize` group crops of equal resized width (`H=32`, rounded width in `[32, 512]`) so right padding never distorts bidirectional encoder states.
* **Evaluation**:
  * **Detector**: Ultralytics `val` on held-out test scenes (`precision`, `recall`, `mAP50`, `mAP50-95`).
  * **Recogniser**: exact-match word accuracy and character error rate (CER) on held-out crops.
  * **End-to-end**: case-sensitive Unicode-normalised (`NFC`) matching at `IoU >= 0.5`, reported as precision / recall / F1 alongside detection-only P/R/F1.
