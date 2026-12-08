"""RF-DETR Nano person-detector adapter used by the shared pipeline."""

from __future__ import annotations

import logging
import os
from typing import Optional, Protocol, Sequence

import cv2
import numpy as np
from PIL import Image

if __package__:
    from .contracts import Detection
else:
    from contracts import Detection


LOGGER = logging.getLogger(__name__)


class PersonDetector(Protocol):
    def detect(self, frame_bgr: np.ndarray) -> Sequence[Detection]: ...


class RFDetrNanoDetector:
    """One shared RF-DETR Nano instance returning only full-crop person boxes.

    The model is loaded lazily by :class:`VisionEngine`. Only one instance
    should serve all zones to avoid multiplying GPU memory. Boxes returned by
    RF-DETR are converted from normalized/pixel xyxy output, clipped by the
    caller, and expressed relative to the supplied BGR crop.
    """

    def __init__(
        self,
        *,
        model_path: Optional[str] = None,
        confidence_threshold: float = 0.5,
        person_class_id: int = 1,
        person_class_name: str = "person",
        device: str = "cuda",
        model: Optional[object] = None,
    ) -> None:
        self.model_path = model_path or os.environ.get("RFDETR_NANO_MODEL")
        self.confidence_threshold = float(confidence_threshold)
        self.person_class_id = int(person_class_id)
        self.person_class_name = person_class_name.lower()
        self.device = device
        self._model = model

    def _load_model(self) -> object:
        if self._model is not None:
            return self._model
        try:
            from rfdetr import RFDETRNano
        except ImportError as exc:  # pragma: no cover - environment dependent
            raise RuntimeError(
                "RF-DETR Nano requires the 'rfdetr' package. Install "
                "vision/requirements.txt or inject another PersonDetector."
            ) from exc

        kwargs: dict[str, object] = {"device": self.device}
        if self.model_path:
            kwargs["pretrain_weights"] = self.model_path
        self._model = RFDETRNano(**kwargs)
        return self._model

    def detect(self, frame_bgr: np.ndarray) -> Sequence[Detection]:
        if frame_bgr.size == 0:
            return []
        model = self._load_model()
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(frame_rgb)
        predict = getattr(model, "predict")
        output = predict(image, threshold=self.confidence_threshold)
        return self._convert_output(output)

    def _convert_output(self, output: object) -> list[Detection]:
        if output is None:
            return []
        boxes_value = getattr(output, "xyxy", None)
        if boxes_value is None:
            return []
        boxes = np.asarray(boxes_value, dtype=float).reshape(-1, 4)
        if boxes.size == 0:
            return []

        confidence_value = getattr(output, "confidence", None)
        if confidence_value is None:
            confidences = np.ones(len(boxes), dtype=float)
        else:
            confidences = np.asarray(confidence_value, dtype=float).reshape(-1)

        class_id_value = getattr(output, "class_id", None)
        class_ids = (
            None
            if class_id_value is None
            else np.asarray(class_id_value, dtype=int).reshape(-1)
        )

        extra_data = getattr(output, "data", None) or {}
        class_names_value = None
        if isinstance(extra_data, dict):
            class_names_value = extra_data.get("class_name")

        results: list[Detection] = []
        for index, box in enumerate(boxes):
            confidence = (
                float(confidences[index]) if index < len(confidences) else 0.0
            )
            if confidence < self.confidence_threshold or not np.isfinite(box).all():
                continue

            # Prefer a supplied human-readable class name. Fall back to RF-DETR
            # class IDs. Some person-only exported models omit class metadata.
            if class_names_value is not None:
                try:
                    class_name = str(class_names_value[index]).lower()
                except (IndexError, TypeError):
                    class_name = ""
                if class_name and class_name != self.person_class_name:
                    continue
            elif (
                class_ids is not None
                and index < len(class_ids)
                and class_ids[index] != self.person_class_id
            ):
                continue

            bbox = (float(box[0]), float(box[1]), float(box[2]), float(box[3]))
            if bbox[2] <= bbox[0] or bbox[3] <= bbox[1]:
                continue
            results.append(Detection(bbox=bbox, confidence=confidence))
        return results
