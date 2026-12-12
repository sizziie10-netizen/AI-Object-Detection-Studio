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
    IMAGE_MAX_DIM,
    INFERENCE_DEVICE,
    MODEL_PATH,
    TORCH_NUM_THREADS,
    TRACKER_CONFIG,
    TRACKING_BASE_CONFIDENCE,
    WEIGHTS_DIR,
    YOLO_CONFIG_DIR,
)


class InvalidImageError(ValueError):
    """Raised when uploaded bytes cannot be decoded into a valid image."""


class ModelLoadError(RuntimeError):
    """Raised when YOLO26n weights fail to download or load into memory."""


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
        self._model_lock = threading.Lock()
        self._inference_lock = threading.Lock()
        self._seen_track_ids: set[int] = set()

    @property
    def is_loaded(self) -> bool:
        """Return True once the YOLO26n weights have been loaded into memory."""
        return self._model is not None

    def _get_model(self) -> Any:
        """Load YOLO26n lazily on first inference request and reuse thereafter."""
        if self._model is not None:
            return self._model

        with self._model_lock:
            if self._model is None:
                try:
                    import torch
                    import ultralytics.utils.torch_utils as ul_torch_utils
                    from ultralytics import YOLO

                    self.model_path.parent.mkdir(parents=True, exist_ok=True)
                    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
                    YOLO_CONFIG_DIR.mkdir(parents=True, exist_ok=True)

                    ul_torch_utils.NUM_THREADS = TORCH_NUM_THREADS
                    self._model = YOLO(str(self.model_path))

                    try:
                        torch.set_num_threads(TORCH_NUM_THREADS)
                    except Exception:
                        pass
                except Exception as exc:
                    raise ModelLoadError(
                        "YOLO26n model weights could not be loaded on the server. "
                        "Please verify weights/yolo26n.pt or retry shortly."
                    ) from exc
        return self._model

    def reset_tracking(self) -> dict[str, Any]:
        """Reset active ByteTrack tracker state and session unique IDs without resetting BaseTrack._count."""
        with self._inference_lock:
            self._seen_track_ids.clear()
            if self._model is not None:
                predictor = getattr(self._model, "predictor", None)
                if predictor is not None:
                    trackers = getattr(predictor, "trackers", None)
                    if trackers:
                        for tracker in trackers:
                            if hasattr(tracker, "reset"):
                                tracker.reset()
                        predictor.trackers = []
                    if hasattr(predictor, "vid_path"):
                        predictor.vid_path = [None]
            return {
                "status": "ok",
                "tracking_reset": True,
                "visible_tracks": 0,
                "total_unique_tracks": 0,
            }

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
        track: bool = False,
    ) -> dict[str, Any]:
        """Run CPU YOLO26n detection (or ByteTrack tracking) on a decoded BGR frame."""
        img_h, img_w = frame.shape[:2]
        model = self._get_model()

        with self._inference_lock:
            try:
                import torch

                if torch.get_num_threads() != TORCH_NUM_THREADS:
                    torch.set_num_threads(TORCH_NUM_THREADS)
            except Exception:
                pass

            start_time = time.perf_counter()
            if track:
                results = model.track(
                    source=frame,
                    device=self.device,
                    conf=conf,
                    imgsz=imgsz or FRAME_IMG_SIZE,
                    persist=True,
                    tracker=TRACKER_CONFIG,
                    verbose=False,
                )
            else:
                predict_kwargs: dict[str, Any] = {
                    "source": frame,
                    "device": self.device,
                    "conf": conf,
                    "mode": "predict",
                    "verbose": False,
                }
                if imgsz is not None:
                    predict_kwargs["imgsz"] = imgsz
                results = model.predict(**predict_kwargs)
            inference_ms = round((time.perf_counter() - start_time) * 1000.0, 2)

            detections: list[dict[str, Any]] = []
            class_counts: dict[str, int] = {}
            visible_tracks = 0

            if results:
                result = results[0]
                names = result.names or {}
                boxes = result.boxes

                if boxes is not None and len(boxes) > 0:
                    xyxy_list = boxes.xyxy.cpu().tolist()
                    conf_list = boxes.conf.cpu().tolist()
                    cls_list = boxes.cls.cpu().tolist()
                    id_list = (
                        boxes.id.int().cpu().tolist()
                        if track and boxes.id is not None
                        else [None] * len(xyxy_list)
                    )

                    for idx, (coords, score, cls_idx, raw_track_id) in enumerate(
                        zip(xyxy_list, conf_list, cls_list, id_list), start=1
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
                        track_id = int(raw_track_id) if raw_track_id is not None else None

                        if track and track_id is not None:
                            visible_tracks += 1
                            self._seen_track_ids.add(track_id)

                        class_counts[label] = class_counts.get(label, 0) + 1
                        item: dict[str, Any] = {
                            "id": f"trk-{track_id}" if track_id is not None else f"det-{idx}",
                            "track_id": track_id,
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

            total_unique_tracks = len(self._seen_track_ids) if track else 0

        detections.sort(key=lambda item: item["confidence"], reverse=True)
        count = len(detections)
        avg_confidence = (
            round(sum(d["confidence"] for d in detections) / count, 4) if count else 0.0
        )

        payload: dict[str, Any] = {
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
        if track:
            payload["tracking"] = {
                "enabled": True,
                "tracker": "bytetrack",
                "visible_tracks": visible_tracks,
                "total_unique_tracks": total_unique_tracks,
            }
        else:
            payload["tracking"] = {
                "enabled": False,
                "tracker": None,
                "visible_tracks": 0,
                "total_unique_tracks": 0,
            }
        return payload

    def detect_image(
        self,
        image_bytes: bytes,
        conf: float = BASE_CONFIDENCE,
        max_dim: int = IMAGE_MAX_DIM,
    ) -> dict[str, Any]:
        """Decode image with OpenCV, safely cap resolution for RAM, and run CPU YOLO26n."""
        raw_frame = self.decode_image(image_bytes)
        orig_h, orig_w = raw_frame.shape[:2]
        proc_frame = self._resize_if_needed(raw_frame, max_dim=max_dim)
        proc_h, proc_w = proc_frame.shape[:2]

        output = self._run_inference(frame=proc_frame, conf=conf, include_px=True, track=False)
        output.pop("width", None)
        output.pop("height", None)

        if proc_w != orig_w or proc_h != orig_h:
            scale_x = orig_w / float(proc_w)
            scale_y = orig_h / float(proc_h)
            for det in output.get("detections", []):
                if "bbox_px" in det:
                    x1, y1, x2, y2 = det["bbox_px"]
                    det["bbox_px"] = [
                        round(x1 * scale_x, 1),
                        round(y1 * scale_y, 1),
                        round(x2 * scale_x, 1),
                        round(y2 * scale_y, 1),
                    ]

        output["image"] = {"width": int(orig_w), "height": int(orig_h)}
        output["processed_size"] = {"width": int(proc_w), "height": int(proc_h)}
        output.pop("tracking", None)
        return output

    def detect_frame(
        self,
        frame_bytes: bytes,
        conf: float | None = None,
        max_dim: int = FRAME_MAX_DIM,
        track: bool = False,
    ) -> dict[str, Any]:
        """Decode live webcam frame, enforce max dimension, and run detection or ByteTrack."""
        frame = self.decode_image(frame_bytes)
        frame = self._resize_if_needed(frame, max_dim=max_dim)
        effective_conf = (
            TRACKING_BASE_CONFIDENCE
            if track and conf is None
            else (conf if conf is not None else BASE_CONFIDENCE)
        )
        output = self._run_inference(
            frame=frame,
            conf=effective_conf,
            imgsz=FRAME_IMG_SIZE,
            include_px=False,
            track=track,
        )
        width = output.pop("width")
        height = output.pop("height")
        output["frame"] = {"width": width, "height": height}
        return output


detector = ObjectDetector()
