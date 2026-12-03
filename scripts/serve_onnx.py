#!/usr/bin/env python3
"""
Lightweight local HTTP inference server for Luma-OCR ONNX/PyTorch detector models.

Implements the Stage-1 `custom-http` contract expected by Kuro:
  GET  /health
    -> { "ok": true, "model": "<filename>", "classes": ["title_card", "burned_subtitle"] }

  POST /detect
    Body:     { "imageBase64": "<jpeg/png base64>", "confidence": 0.35 }
    Response: {
      "regions": [
        {
          "label": "title_card" | "burned_subtitle",
          "confidence": 0.87,
          "ymin": 0..1000,
          "xmin": 0..1000,
          "ymax": 0..1000,
          "xmax": 0..1000
        }
      ],
      "inferenceMs": 38.4
    }

Usage:
  .venv/bin/python scripts/serve_onnx.py --port 8787
  .venv/bin/python scripts/serve_onnx.py --model experiments/exp02_yolo11n_640_v2/weights/best.onnx --port 8787
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from PIL import Image
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
CLASS_NAMES = ["title_card", "burned_subtitle"]
DEFAULT_MODEL_CANDIDATES = [
    ROOT / "experiments" / "exp02_yolo11n_640_v2" / "weights" / "best.onnx",
    ROOT / "exports" / "models" / "yolo11n_cards_v2_best.onnx",
    ROOT / "experiments" / "exp01_yolo11n_640_v1" / "weights" / "best.onnx",
]


def resolve_model_path(explicit: str | None) -> Path:
    if explicit:
        p = Path(explicit).expanduser().resolve()
        if not p.is_file():
            raise FileNotFoundError(f"Model file not found: {p}")
        return p
    for cand in DEFAULT_MODEL_CANDIDATES:
        if cand.is_file():
            return cand
    raise FileNotFoundError(
        "No default model weights found. Pass --model /path/to/best.onnx explicitly."
    )


class LumaDetectorEngine:
    def __init__(self, model_path: Path, imgsz: int = 640, iou: float = 0.45) -> None:
        self.model_path = model_path
        self.imgsz = imgsz
        self.iou = iou
        self._lock = threading.Lock()
        self._model = YOLO(str(model_path), task="detect")

    def detect_pil(self, image: Image.Image, confidence: float = 0.35) -> tuple[list[dict[str, Any]], float]:
        rgb = image.convert("RGB")
        w, h = rgb.size
        conf = max(0.05, min(0.95, float(confidence)))

        t0 = time.perf_counter()
        with self._lock:
            results = self._model.predict(
                source=rgb,
                imgsz=self.imgsz,
                conf=conf,
                iou=self.iou,
                agnostic_nms=True,
                verbose=False,
            )
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)

        regions: list[dict[str, Any]] = []
        if results and results[0].boxes is not None and len(results[0].boxes) > 0:
            boxes = results[0].boxes
            for xyxy, cls_raw, score in zip(
                boxes.xyxy.cpu().tolist(),
                boxes.cls.cpu().tolist(),
                boxes.conf.cpu().tolist(),
            ):
                cid = int(cls_raw)
                if not (0 <= cid < len(CLASS_NAMES)):
                    continue
                x1, y1, x2, y2 = xyxy
                xmin = round(max(0.0, min(1000.0, (x1 / w) * 1000.0)), 1)
                ymin = round(max(0.0, min(1000.0, (y1 / h) * 1000.0)), 1)
                xmax = round(max(0.0, min(1000.0, (x2 / w) * 1000.0)), 1)
                ymax = round(max(0.0, min(1000.0, (y2 / h) * 1000.0)), 1)
                if xmax - xmin < 10.0 or ymax - ymin < 10.0:
                    continue
                regions.append(
                    {
                        "label": CLASS_NAMES[cid],
                        "confidence": round(float(score), 4),
                        "ymin": ymin,
                        "xmin": xmin,
                        "ymax": ymax,
                        "xmax": xmax,
                    }
                )
        return regions, elapsed_ms


def make_handler(engine: LumaDetectorEngine, default_conf: float) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def _send_json(self, status: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.end_headers()
            self.wfile.write(body)

        def do_OPTIONS(self) -> None:  # noqa: N802
            self._send_json(200, {"ok": True})

        def do_GET(self) -> None:  # noqa: N802
            if self.path in ("/", "/health"):
                self._send_json(
                    200,
                    {
                        "ok": True,
                        "service": "Luma-OCR",
                        "model": engine.model_path.name,
                        "imgsz": engine.imgsz,
                        "classes": CLASS_NAMES,
                    },
                )
                return
            self._send_json(404, {"error": "Not found. Use GET /health or POST /detect."})

        def do_POST(self) -> None:  # noqa: N802
            if self.path != "/detect":
                self._send_json(404, {"error": "Not found. Use POST /detect."})
                return

            try:
                content_len = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self._send_json(400, {"error": "Invalid Content-Length header"})
                return
            if content_len <= 0 or content_len > 25 * 1024 * 1024:
                self._send_json(400, {"error": "Request body empty or exceeds 25 MB limit"})
                return

            try:
                raw = self.rfile.read(content_len)
                data = json.loads(raw.decode("utf-8"))
                image_b64 = data.get("imageBase64")
                if not isinstance(image_b64, str) or not image_b64.strip():
                    self._send_json(400, {"error": "Missing required string field: imageBase64"})
                    return
                if "," in image_b64 and image_b64.startswith("data:"):
                    image_b64 = image_b64.split(",", 1)[1]
                img_bytes = base64.b64decode(image_b64)
                image = Image.open(io.BytesIO(img_bytes))
                confidence = float(data.get("confidence", default_conf))
            except Exception as exc:
                self._send_json(400, {"error": f"Failed to decode request payload: {exc}"})
                return

            try:
                regions, inference_ms = engine.detect_pil(image, confidence=confidence)
                self._send_json(
                    200,
                    {
                        "model": engine.model_path.name,
                        "inferenceMs": inference_ms,
                        "regions": regions,
                    },
                )
            except Exception as exc:
                self._send_json(500, {"error": f"Inference failed: {exc}"})

        def log_message(self, fmt: str, *args: Any) -> None:
            sys.stdout.write(f"[Luma-OCR] {self.address_string()} - {fmt % args}\n")
            sys.stdout.flush()

    return Handler


def main() -> int:
    parser = argparse.ArgumentParser(description="Luma-OCR local ONNX/YOLO HTTP detector server")
    parser.add_argument("--model", type=str, default=None, help="Path to .onnx or .pt weights")
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8787, help="Bind port (default: 8787)")
    parser.add_argument("--imgsz", type=int, default=640, help="Inference input size (default: 640)")
    parser.add_argument("--iou", type=float, default=0.45, help="NMS IoU threshold (default: 0.45)")
    parser.add_argument("--conf", type=float, default=0.35, help="Default confidence threshold (default: 0.35)")
    args = parser.parse_args()

    model_path = resolve_model_path(args.model)
    print(f"Loading Luma-OCR model: {model_path} (imgsz={args.imgsz}, iou={args.iou})")
    engine = LumaDetectorEngine(model_path=model_path, imgsz=args.imgsz, iou=args.iou)

    server = ThreadingHTTPServer((args.host, args.port), make_handler(engine, args.conf))
    print(f"Luma-OCR server listening on http://{args.host}:{args.port}")
    print(f"  Health: GET  http://{args.host}:{args.port}/health")
    print(f"  Detect: POST http://{args.host}:{args.port}/detect")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down Luma-OCR server.")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
