"""Lazy-loading CPU YOLO26n detector with OpenCV image decoding."""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .config import (
    BASE_CONFIDENCE,
    FRAME_IMG_SIZE,
    FRAME_MAX_DIM,
    INFERENCE_DEVICE,
    MODEL_PATH,
    WEIGHTS_DIR,
)


class InvalidImageError(ValueError):
    """Raised when uploaded bytes cannot be decoded into a valid image."""


class ObjectDetector:
    """Thread-safe lazy singleton wrapper around Ultralytics YOLO26n on CPU."""

    def __init__(
        self,
        model_path: Path = MODEL_PATH,
        device: str = INFERENCE_DEVICE,
    ) -> None:
        self.model_path = Path(model_path)
        self.device = device
        self._model: Any = None
        self._lock = threading.Lock()

    @property
    def is_loaded(self) -> bool:
        """Return True once the YOLO26n weights have been loaded into memory."""
        return self._model is not None

    def _get_model(self) -> Any:
        """Load YOLO26n lazily on first inference request and reuse thereafter."""
        if self._model is not None:
            return self._model

        with self._lock:
            if self._model is None:
                from ultralytics import YOLO

                WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
                self._model = YOLO(str(self.model_path))
        return self._model

    @staticmethod
    def decode_image(image_bytes: bytes) -> np.ndarray:
        """Decode raw uploaded bytes into an OpenCV BGR image matrix."""
        if not image_bytes:
            raise InvalidImageError("Uploaded image file is empty.")

        buffer = np.frombuffer(image_bytes, dtype=np.uint8)
        frame = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
        if frame is None or frame.ndim < 2 or frame.shape[0] <= 0 or frame.shape[1] <= 0:
            raise InvalidImageError(
                "Unable to decode image. File may be corrupted or unsupported."
            )
        return frame

    @staticmethod
    def _resize_if_needed(frame: np.ndarray, max_dim: int) -> np.ndarray:
        """Downscale frame proportionally if longest side exceeds max_dim."""
        img_h, img_w = frame.shape[:2]
        longest = max(img_h, img_w)
        if longest <= max_dim:
            return frame
        scale = max_dim / float(longest)
        new_w = max(1, int(round(img_w * scale)))
        new_h = max(1, int(round(img_h * scale)))
        return cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)

    def _run_inference(
        self,
        frame: np.ndarray,
        conf: float = BASE_CONFIDENCE,
        imgsz: int | None = None,
        include_px: bool = True,
    ) -> dict[str, Any]:
        """Run CPU YOLO26n inference on a decoded BGR frame and format results."""
        img_h, img_w = frame.shape[:2]
        model = self._get_model()

        predict_kwargs: dict[str, Any] = {
            "source": frame,
            "device": self.device,
            "conf": conf,
            "verbose": False,
        }
        if imgsz is not None:
            predict_kwargs["imgsz"] = imgsz

        start_time = time.perf_counter()
        results = model.predict(**predict_kwargs)
        inference_ms = round((time.perf_counter() - start_time) * 1000.0, 2)

        detections: list[dict[str, Any]] = []
        class_counts: dict[str, int] = {}

        if results:
            result = results[0]
            names = result.names or {}
            boxes = result.boxes

            if boxes is not None and len(boxes) > 0:
                xyxy_list = boxes.xyxy.cpu().tolist()
                conf_list = boxes.conf.cpu().tolist()
                cls_list = boxes.cls.cpu().tolist()

                for idx, (coords, score, cls_idx) in enumerate(
                    zip(xyxy_list, conf_list, cls_list), start=1
                ):
                    x1, y1, x2, y2 = coords
                    x1 = max(0.0, min(float(img_w), float(x1)))
                    y1 = max(0.0, min(float(img_h), float(y1)))
                    x2 = max(x1, min(float(img_w), float(x2)))
                    y2 = max(y1, min(float(img_h), float(y2)))

                    x_pct = round((x1 / img_w) * 100.0, 2)
                    y_pct = round((y1 / img_h) * 100.0, 2)
                    w_pct = round(((x2 - x1) / img_w) * 100.0, 2)
                    h_pct = round(((y2 - y1) / img_h) * 100.0, 2)

                    label = str(names.get(int(cls_idx), f"class_{int(cls_idx)}"))
                    confidence = round(float(score), 4)

                    class_counts[label] = class_counts.get(label, 0) + 1
                    item: dict[str, Any] = {
                        "id": f"det-{idx}",
                        "label": label,
                        "confidence": confidence,
                        "bbox": [x_pct, y_pct, w_pct, h_pct],
                    }
                    if include_px:
                        item["bbox_px"] = [
                            round(x1, 1),
                            round(y1, 1),
                            round(x2, 1),
                            round(y2, 1),
                        ]
                    detections.append(item)

        detections.sort(key=lambda item: item["confidence"], reverse=True)
        count = len(detections)
        avg_confidence = (
            round(sum(d["confidence"] for d in detections) / count, 4) if count else 0.0
        )

        return {
            "status": "ok",
            "model": "yolo26n",
            "device": self.device,
            "model_loaded": True,
            "inference_ms": inference_ms,
            "base_threshold": conf,
            "width": int(img_w),
            "height": int(img_h),
            "count": count,
            "avg_confidence": avg_confidence,
            "class_counts": class_counts,
            "detections": detections,
        }

    def detect_image(
        self,
        image_bytes: bytes,
        conf: float = BASE_CONFIDENCE,
    ) -> dict[str, Any]:
        """Decode uploaded image with OpenCV and run CPU YOLO26n detection."""
        frame = self.decode_image(image_bytes)
        output = self._run_inference(frame=frame, conf=conf, include_px=True)
        width = output.pop("width")
        height = output.pop("height")
        output["image"] = {"width": width, "height": height}
        return output

    def detect_frame(
        self,
        frame_bytes: bytes,
        conf: float = BASE_CONFIDENCE,
        max_dim: int = FRAME_MAX_DIM,
    ) -> dict[str, Any]:
        """Decode live webcam frame, enforce max dimension, and run CPU YOLO26n."""
        frame = self.decode_image(frame_bytes)
        frame = self._resize_if_needed(frame, max_dim=max_dim)
        output = self._run_inference(
            frame=frame,
            conf=conf,
            imgsz=FRAME_IMG_SIZE,
            include_px=False,
        )
        width = output.pop("width")
        height = output.pop("height")
        output["frame"] = {"width": width, "height": height}
        return output


detector = ObjectDetector()
