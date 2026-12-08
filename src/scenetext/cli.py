from __future__ import annotations

import argparse
import json
from pathlib import Path

from scenetext.utils import get_logger, load_yaml

log = get_logger()

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_CONFIGS = _PROJECT_ROOT / "configs"

_DEFAULT_DATA_CFG = str(_CONFIGS / "data.yaml")
_DEFAULT_DET_CFG = str(_CONFIGS / "detection.yaml")
_DEFAULT_REC_CFG = str(_CONFIGS / "recognition.yaml")
_DEFAULT_PIPE_CFG = str(_CONFIGS / "pipeline.yaml")
_DEFAULT_DET_WEIGHTS = str(
    _PROJECT_ROOT / "runs" / "signboard" / "detect" / "train" / "weights" / "best.pt"
)
_DEFAULT_REC_WEIGHTS = str(_PROJECT_ROOT / "runs" / "signboard" / "recognition" / "best.pt")
_DEFAULT_YOLO_DIR = str(_PROJECT_ROOT / "data" / "signboard" / "word" / "yolo")
_DEFAULT_DATA_YAML = str(Path(_DEFAULT_YOLO_DIR) / "data.yaml")


def _prepare(args: argparse.Namespace) -> None:
    from scenetext.data.signboard import prepare_signboard

    cfg = load_yaml(args.config)
    print(json.dumps(prepare_signboard(cfg, args.archives), indent=2))


def _train_det(args: argparse.Namespace) -> None:
    from scenetext.detection.train import train_detector

    train_detector(load_yaml(args.config), args.device)


def _eval_det(args: argparse.Namespace) -> None:
    from scenetext.detection.train import evaluate_detector

    print(json.dumps(evaluate_detector(args.weights, args.data, args.split, args.imgsz), indent=2))


def _train_rec(args: argparse.Namespace) -> None:
    from scenetext.recognition.signboard import fine_tune

    fine_tune(load_yaml(args.config), args.device)


def _eval_rec(args: argparse.Namespace) -> None:
    from scenetext.models.signboard import SignboardReader
    from scenetext.recognition.signboard import evaluate_reader, make_loader
    from scenetext.utils import resolve_device

    cfg = load_yaml(args.config)
    device = resolve_device(args.device)
    weights = args.weights or cfg["weights"]
    reader = SignboardReader.load(weights, device)
    res = evaluate_reader(reader, make_loader(cfg, args.split, limit=args.limit), device)
    print(json.dumps(res, indent=2))


def _eval_e2e(args: argparse.Namespace) -> None:
    from scenetext.evaluation.e2e import evaluate_e2e
    from scenetext.pipeline import OCRPipeline

    cfg = load_yaml(args.config)
    pipe = OCRPipeline.from_config(cfg)
    print(
        json.dumps(
            evaluate_e2e(
                pipe,
                args.yolo_dir,
                args.split,
                args.iou,
                case_sensitive=cfg.get("case_sensitive_eval", True),
                limit=args.limit,
            ),
            indent=2,
        )
    )


def _predict(args: argparse.Namespace) -> None:
    import sys

    from scenetext.pipeline import OCRPipeline, draw_regions, full_text

    pipe = OCRPipeline.from_config(load_yaml(args.config))
    regions = pipe.predict(args.image)
    if args.text and not sys.stdout.isatty() and hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    print(full_text(regions) if args.text else json.dumps([r.to_dict() for r in regions], indent=2))
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        draw_regions(args.image, regions).save(args.output)
        log.info("saved visualisation to %s", args.output)


def _serve(args: argparse.Namespace) -> None:
    import os

    import uvicorn

    os.environ.setdefault("PIPELINE_CONFIG", args.config)
    uvicorn.run("scenetext.serving.app:app", host=args.host, port=args.port, reload=False)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="scenetext", description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)

    def add(name, fn, help_):
        sp = sub.add_parser(name, help=help_)
        sp.set_defaults(func=fn)
        return sp

    sp = add("prepare-data", _prepare, "Prepare SignboardText annotations, YOLO data and OCR crops")
    sp.add_argument("--archives", nargs="+", default=[], help="SignboardText Drive ZIP parts")
    sp.add_argument(
        "--config",
        default=_DEFAULT_DATA_CFG,
        help="path to data preparation config YAML (default: configs/data.yaml)",
    )

    sp = add("train-det", _train_det, "Train the YOLO26 text detector")
    sp.add_argument(
        "--config",
        default=_DEFAULT_DET_CFG,
        help="detector training config (default: configs/detection.yaml)",
    )
    sp.add_argument(
        "--device",
        default="auto",
        help="compute device: 'auto', 'cpu', 'cuda', or 'cuda:0' (default: auto)",
    )

    sp = add("eval-det", _eval_det, "Evaluate the detector (precision/recall/mAP)")
    sp.add_argument(
        "--weights",
        default=_DEFAULT_DET_WEIGHTS,
        help="path to detector .pt weights file",
    )
    sp.add_argument(
        "--data",
        default=_DEFAULT_DATA_YAML,
        help="path to YOLO data.yaml",
    )
    sp.add_argument(
        "--split",
        default="test",
        choices=["val", "test"],
        help="dataset split to evaluate on (default: test)",
    )
    sp.add_argument(
        "--imgsz",
        type=int,
        default=960,
        help="evaluation image size (default: 960)",
    )

    sp = add("train-rec", _train_rec, "Fine-tune the SignboardReader recognizer")
    sp.add_argument(
        "--config",
        default=_DEFAULT_REC_CFG,
        help="training config (default: configs/recognition.yaml)",
    )
    sp.add_argument(
        "--device",
        default="auto",
        help="compute device: 'auto', 'cpu', 'cuda', or 'cuda:0' (default: auto)",
    )

    sp = add("eval-rec", _eval_rec, "Evaluate the SignboardReader recognizer (accuracy/CER)")
    sp.add_argument("--limit", type=int, help="evaluate a seeded sample of SignboardText crops")
    sp.add_argument(
        "--config",
        default=_DEFAULT_REC_CFG,
        help="path to recognition config YAML (default: configs/recognition.yaml)",
    )
    sp.add_argument(
        "--weights",
        default=None,
        help="override the recognizer weights for this config",
    )
    sp.add_argument(
        "--split",
        default="test",
        choices=["val", "test"],
        help="dataset split to evaluate on (default: test)",
    )
    sp.add_argument(
        "--device",
        default="auto",
        help="compute device: 'auto', 'cpu', 'cuda', or 'cuda:0' (default: auto)",
    )

    sp = add("eval-e2e", _eval_e2e, "End-to-end P/R/F1 of detector + recogniser")
    sp.add_argument("--limit", type=int, help="evaluate a seeded sample of whole scenes")
    sp.add_argument(
        "--config",
        default=_DEFAULT_PIPE_CFG,
        help="path to pipeline config YAML (default: configs/pipeline.yaml)",
    )
    sp.add_argument(
        "--yolo-dir",
        default=_DEFAULT_YOLO_DIR,
        help="root directory of the YOLO dataset (default: data/signboard/word/yolo)",
    )
    sp.add_argument(
        "--split",
        default="test",
        choices=["val", "test"],
        help="dataset split to evaluate on (default: test)",
    )
    sp.add_argument(
        "--iou",
        type=float,
        default=0.5,
        help="IoU threshold for matching predicted and ground-truth boxes (default: 0.5)",
    )

    sp = add("predict", _predict, "Run OCR on one image")
    sp.add_argument(
        "--text", action="store_true", help="print sign text in approximate reading order"
    )
    sp.add_argument("image", help="path to the input image file")
    sp.add_argument(
        "--config",
        default=_DEFAULT_PIPE_CFG,
        help="path to pipeline config YAML (default: configs/pipeline.yaml)",
    )
    sp.add_argument(
        "--output",
        help="optional path to save the annotated output image",
    )

    sp = add("serve", _serve, "Start the FastAPI inference server")
    sp.add_argument(
        "--config",
        default=_DEFAULT_PIPE_CFG,
        help="path to pipeline config YAML (default: configs/pipeline.yaml)",
    )
    sp.add_argument(
        "--host",
        default="0.0.0.0",
        help="host address to bind (default: 0.0.0.0)",
    )
    sp.add_argument(
        "--port",
        type=int,
        default=8000,
        help="port to listen on (default: 8000)",
    )
    return p


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
