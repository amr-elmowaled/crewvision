"""OSNet employee-gallery search and embedding extraction.

The production identifier is intentionally stateless with respect to tracks:
the engine scheduler selects due crops, this module turns those crops into
embeddings and matches them against a versioned gallery, and
:mod:`vision.identity` commits identities over time.

The gallery is keyed by one permanent ``staff_id`` per employee. Templates may
optionally be tagged with the zone/camera where they were enrolled, allowing
zone-local matching to be preferred without requiring every employee to have
templates in every zone.
"""

from __future__ import annotations

import json
import math
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Hashable, Iterable, Mapping, Optional, Protocol, Sequence

import cv2
import numpy as np

if __package__:
    from .contracts import StaffIdentificationRequest, StaffObservation
else:
    from contracts import StaffIdentificationRequest, StaffObservation


DEFAULT_PREPROCESSING_VERSION = "osnet-bgr-rgb-256x128-imagenet-v1"


def _normalize_rows(values: np.ndarray) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 2:
        raise ValueError("embeddings must be a two-dimensional array")
    if not np.isfinite(array).all():
        raise ValueError("embeddings must contain only finite values")
    norms = np.linalg.norm(array, axis=1, keepdims=True)
    if array.shape[0] and np.any(norms <= 0.0):
        raise ValueError("embedding vectors must be non-zero")
    normalized = (array / norms).astype(np.float32, copy=False) if array.size else array.astype(np.float32)
    normalized.flags.writeable = False
    return normalized


def _same_context(left: object, right: object) -> bool:
    if left is None or right is None:
        return False
    return left == right or str(left) == str(right)


@dataclass(frozen=True)
class GalleryTemplateRecord:
    staff_id: str
    embedding: Sequence[float]
    zone_id: Optional[Hashable] = None
    camera_id: Optional[Hashable] = None


@dataclass(frozen=True)
class GallerySearchResult:
    staff_id: str
    similarity: float
    runner_up_similarity: float
    is_local: bool
    matched_zone_id: Optional[Hashable] = None
    matched_camera_id: Optional[Hashable] = None


class StaffGallery:
    """Immutable employee-template snapshot.

    ``embeddings`` contains one row per template. Zone and camera arrays are
    parallel to those rows and may contain ``None`` for global templates.
    """

    def __init__(
        self,
        *,
        staff_ids: Sequence[str],
        embeddings: np.ndarray,
        template_staff_ids: Sequence[str],
        template_zone_ids: Sequence[Optional[Hashable]],
        template_camera_ids: Sequence[Optional[Hashable]],
        revision: str = "empty",
        model_id: Optional[str] = None,
        preprocessing_version: str = DEFAULT_PREPROCESSING_VERSION,
    ) -> None:
        self.staff_ids = tuple(str(staff_id).strip() for staff_id in staff_ids)
        if any(not staff_id for staff_id in self.staff_ids):
            raise ValueError("gallery staff_id values must be non-empty")
        if len(set(self.staff_ids)) != len(self.staff_ids):
            raise ValueError("gallery staff_id values must be unique")

        normalized = _normalize_rows(np.asarray(embeddings, dtype=np.float64))
        self.embeddings = normalized
        self.template_staff_ids = tuple(str(value).strip() for value in template_staff_ids)
        self.template_zone_ids = tuple(template_zone_ids)
        self.template_camera_ids = tuple(template_camera_ids)
        row_count = int(normalized.shape[0])
        if not (
            len(self.template_staff_ids)
            == len(self.template_zone_ids)
            == len(self.template_camera_ids)
            == row_count
        ):
            raise ValueError("gallery template metadata must align with embedding rows")
        unknown = set(self.template_staff_ids) - set(self.staff_ids)
        if unknown:
            raise ValueError(f"gallery templates reference unknown staff_id values: {sorted(unknown)}")

        self.revision = str(revision or "empty")
        self.model_id = model_id
        self.preprocessing_version = str(preprocessing_version)
        self.embedding_dim = int(normalized.shape[1]) if normalized.ndim == 2 and normalized.shape[0] else None

        self._indices_by_staff: dict[str, tuple[int, ...]] = {
            staff_id: tuple(
                index
                for index, template_staff_id in enumerate(self.template_staff_ids)
                if template_staff_id == staff_id
            )
            for staff_id in self.staff_ids
        }
        for staff_id, indices in self._indices_by_staff.items():
            if not indices:
                raise ValueError(f"gallery staff_id {staff_id!r} has no templates")

    @classmethod
    def empty(
        cls,
        *,
        revision: str = "empty",
        model_id: Optional[str] = None,
        preprocessing_version: str = DEFAULT_PREPROCESSING_VERSION,
    ) -> "StaffGallery":
        return cls(
            staff_ids=(),
            embeddings=np.empty((0, 0), dtype=np.float32),
            template_staff_ids=(),
            template_zone_ids=(),
            template_camera_ids=(),
            revision=revision,
            model_id=model_id,
            preprocessing_version=preprocessing_version,
        )

    @classmethod
    def from_records(
        cls,
        records: Iterable[GalleryTemplateRecord],
        *,
        revision: str,
        model_id: Optional[str] = None,
        preprocessing_version: str = DEFAULT_PREPROCESSING_VERSION,
    ) -> "StaffGallery":
        materialized = list(records)
        if not materialized:
            return cls.empty(
                revision=revision,
                model_id=model_id,
                preprocessing_version=preprocessing_version,
            )
        staff_ids: list[str] = []
        rows: list[Sequence[float]] = []
        template_staff_ids: list[str] = []
        zone_ids: list[Optional[Hashable]] = []
        camera_ids: list[Optional[Hashable]] = []
        for record in materialized:
            staff_id = str(record.staff_id).strip()
            if not staff_id:
                raise ValueError("gallery staff_id values must be non-empty")
            if staff_id not in staff_ids:
                staff_ids.append(staff_id)
            rows.append(record.embedding)
            template_staff_ids.append(staff_id)
            zone_ids.append(record.zone_id)
            camera_ids.append(record.camera_id)
        return cls(
            staff_ids=staff_ids,
            embeddings=np.asarray(rows, dtype=np.float64),
            template_staff_ids=template_staff_ids,
            template_zone_ids=zone_ids,
            template_camera_ids=camera_ids,
            revision=revision,
            model_id=model_id,
            preprocessing_version=preprocessing_version,
        )

    @classmethod
    def from_json(cls, path: str | Path) -> "StaffGallery":
        """Load the application-maintained gallery JSON format.

        Supported shapes are an ``employees`` list with nested ``templates``,
        or a flat ``templates`` list. Embedding vectors are JSON number lists;
        template zone/camera fields are optional.
        """

        gallery_path = Path(path)
        with gallery_path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        if not isinstance(payload, Mapping):
            raise ValueError("staff gallery root must be a JSON object")

        records: list[GalleryTemplateRecord] = []

        def add_record(staff_id: object, template: Mapping[str, object]) -> None:
            if not isinstance(staff_id, str) or not staff_id.strip():
                raise ValueError("gallery staff_id must be a non-empty string")
            embedding = template.get("embedding", template.get("vector"))
            if embedding is None:
                raise ValueError("gallery template is missing embedding/vector")
            records.append(
                GalleryTemplateRecord(
                    staff_id=staff_id,
                    embedding=embedding,  # type: ignore[arg-type]
                    zone_id=template.get("zone_id"),  # type: ignore[arg-type]
                    camera_id=template.get("camera_id"),  # type: ignore[arg-type]
                )
            )

        employees = payload.get("employees", payload.get("staff", []))
        templates = payload.get("templates", [])
        if employees:
            if not isinstance(employees, Sequence) or isinstance(employees, (str, bytes)):
                raise ValueError("gallery employees must be a list")
            for employee in employees:
                if not isinstance(employee, Mapping):
                    raise ValueError("each gallery employee must be an object")
                staff_id = employee.get("staff_id", employee.get("id"))
                nested = employee.get("templates", [])
                if not isinstance(nested, Sequence) or isinstance(nested, (str, bytes)):
                    raise ValueError("gallery employee templates must be a list")
                for template in nested:
                    if not isinstance(template, Mapping):
                        raise ValueError("each gallery template must be an object")
                    add_record(staff_id, template)
        elif templates:
            if not isinstance(templates, Sequence) or isinstance(templates, (str, bytes)):
                raise ValueError("gallery templates must be a list")
            for template in templates:
                if not isinstance(template, Mapping):
                    raise ValueError("each gallery template must be an object")
                add_record(template.get("staff_id", template.get("id")), template)

        return cls.from_records(
            records,
            revision=str(payload.get("revision", "unspecified")),
            model_id=payload.get("model_id", payload.get("model_name")),  # type: ignore[arg-type]
            preprocessing_version=str(
                payload.get("preprocessing_version", DEFAULT_PREPROCESSING_VERSION)
            ),
        )

    def search(
        self,
        embedding: Sequence[float],
        *,
        zone_id: Optional[Hashable] = None,
        camera_id: Optional[Hashable] = None,
        global_fallback_penalty: float = 0.0,
    ) -> Optional[GallerySearchResult]:
        if not self.staff_ids:
            return None
        query = np.asarray(embedding, dtype=np.float64).reshape(-1)
        if query.size != self.embedding_dim:
            raise ValueError(
                f"embedding dimension {query.size} does not match gallery dimension {self.embedding_dim}"
            )
        if not np.isfinite(query).all():
            raise ValueError("query embedding must contain only finite values")
        norm = float(np.linalg.norm(query))
        if norm <= 0.0:
            raise ValueError("query embedding must be non-zero")
        query = (query / norm).astype(np.float32)
        similarities = self.embeddings @ query

        scored: list[GallerySearchResult] = []
        for staff_id in self.staff_ids:
            indices = self._indices_by_staff[staff_id]
            chosen, is_local = self._choose_templates(
                indices, zone_id=zone_id, camera_id=camera_id
            )
            best_index = max(chosen, key=lambda index: float(similarities[index]))
            score = float(similarities[best_index])
            if not is_local and (zone_id is not None or camera_id is not None):
                score -= float(global_fallback_penalty)
            scored.append(
                GallerySearchResult(
                    staff_id=staff_id,
                    similarity=score,
                    runner_up_similarity=-1.0,
                    is_local=is_local,
                    matched_zone_id=self.template_zone_ids[best_index],
                    matched_camera_id=self.template_camera_ids[best_index],
                )
            )

        scored.sort(key=lambda item: item.similarity, reverse=True)
        if len(scored) > 1:
            runner_up = scored[1].similarity
            scored = [
                GallerySearchResult(
                    staff_id=item.staff_id,
                    similarity=item.similarity,
                    runner_up_similarity=runner_up,
                    is_local=item.is_local,
                    matched_zone_id=item.matched_zone_id,
                    matched_camera_id=item.matched_camera_id,
                )
                if index == 0
                else item
                for index, item in enumerate(scored)
            ]
        return scored[0]

    def _choose_templates(
        self,
        indices: tuple[int, ...],
        *,
        zone_id: Optional[Hashable],
        camera_id: Optional[Hashable],
    ) -> tuple[tuple[int, ...], bool]:
        if camera_id is not None:
            exact = tuple(
                index
                for index in indices
                if _same_context(self.template_camera_ids[index], camera_id)
            )
            if exact:
                return exact, True
        if zone_id is not None:
            local = tuple(
                index
                for index in indices
                if _same_context(self.template_zone_ids[index], zone_id)
                or _same_context(self.template_camera_ids[index], zone_id)
            )
            if local:
                return local, True
        return indices, zone_id is None and camera_id is None


class PersonEmbedder(Protocol):
    def embed_crops(self, crops: Sequence[np.ndarray]) -> np.ndarray:
        """Return one row-normalized embedding per non-empty crop."""


def is_usable_person_crop(
    crop: Optional[np.ndarray],
    *,
    confidence: Optional[float] = None,
    min_height: int = 64,
    min_width: int = 28,
    min_confidence: float = 0.35,
    min_aspect: float = 0.15,
    max_aspect: float = 1.25,
) -> bool:
    if crop is None or not isinstance(crop, np.ndarray) or crop.size == 0:
        return False
    if crop.ndim != 3 or crop.shape[2] < 3:
        return False
    height, width = int(crop.shape[0]), int(crop.shape[1])
    if height < int(min_height) or width < int(min_width):
        return False
    aspect = width / max(1, height)
    if not (math.isfinite(aspect) and min_aspect <= aspect <= max_aspect):
        return False
    if confidence is not None and (
        not math.isfinite(float(confidence)) or float(confidence) < float(min_confidence)
    ):
        return False
    return True


class OSNetEmbedder:
    """Shared TorchReID OSNet embedder (one instance for all zones)."""

    def __init__(
        self,
        *,
        model_name: str = "osnet_x1_0",
        model_path: Optional[str] = None,
        device: str = "cuda",
        batch_size: int = 16,
        image_height: int = 256,
        image_width: int = 128,
        preprocessing_version: str = DEFAULT_PREPROCESSING_VERSION,
        model: Optional[object] = None,
    ) -> None:
        if batch_size < 1:
            raise ValueError("batch_size must be at least one")
        self.model_name = str(model_name)
        self.model_path = model_path
        self.device = str(device)
        self.batch_size = int(batch_size)
        self.image_height = int(image_height)
        self.image_width = int(image_width)
        self.preprocessing_version = str(preprocessing_version)
        self._model = model
        self._torch = None
        self.embedding_dim: Optional[int] = None

    def warmup(self) -> None:
        model, torch_module = self._load_model()
        dummy = torch_module.zeros(
            (1, 3, self.image_height, self.image_width), dtype=torch_module.float32
        ).to(self._device_string())
        with torch_module.inference_mode():
            output = self._forward(model, dummy, torch_module)
        self.embedding_dim = int(output.shape[1])

    def embed_crops(self, crops: Sequence[np.ndarray]) -> np.ndarray:
        materialized = list(crops)
        if not materialized:
            return np.empty((0, 0), dtype=np.float32)
        model, torch_module = self._load_model()
        embeddings: list[np.ndarray] = []
        for start in range(0, len(materialized), self.batch_size):
            batch = materialized[start : start + self.batch_size]
            tensor = torch_module.from_numpy(
                np.stack([self._preprocess(crop) for crop in batch]).astype(np.float32)
            ).to(self._device_string())
            with torch_module.inference_mode():
                output = self._forward(model, tensor, torch_module)
            array = (
                output.detach().cpu().numpy()
                if hasattr(output, "detach")
                else np.asarray(output)
            )
            embeddings.append(np.asarray(array, dtype=np.float64))
        result = _normalize_rows(np.vstack(embeddings))
        self.embedding_dim = int(result.shape[1])
        return result

    def _preprocess(self, crop: np.ndarray) -> np.ndarray:
        if crop is None or crop.size == 0:
            raise ValueError("cannot embed an empty person crop")
        resized = cv2.resize(
            crop,
            (self.image_width, self.image_height),
            interpolation=cv2.INTER_LINEAR,
        )
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        array = rgb.transpose(2, 0, 1).astype(np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None]
        return ((array - mean) / std).astype(np.float32, copy=False)

    def _load_model(self):
        if self._model is not None and self._torch is not None:
            return self._model, self._torch
        if not self.model_path:
            raise ValueError(
                "reid.model_path is required: set it to a ReID-trained OSNet "
                "checkpoint (ImageNet weights cannot tell people apart)"
            )
        try:
            import torch

            try:
                # torchreid >= 0.2.6 / current source layout.
                from torchreid.models import build_model
            except ImportError:
                # torchreid 0.2.5 layout.
                from torchreid.reid.models import build_model
        except ImportError as exc:  # pragma: no cover - deployment dependent
            raise RuntimeError(
                "OSNet requires torch and torchreid. Install vision/requirements.txt "
                "or inject another PersonEmbedder."
            ) from exc

        self._torch = torch
        device = self._device_string()
        use_gpu = device.startswith("cuda")
        model = build_model(
            self.model_name,
            num_classes=1000,
            loss="softmax",
            pretrained=False,
            use_gpu=use_gpu,
        )
        try:
            state_dict = torch.load(
                self.model_path, map_location=device, weights_only=True
            )
        except TypeError:  # older torch versions
            state_dict = torch.load(self.model_path, map_location=device)
        if isinstance(state_dict, Mapping) and "state_dict" in state_dict:
            state_dict = state_dict["state_dict"]
        cleaned = {
            str(key).removeprefix("module."): value
            for key, value in dict(state_dict).items()
        }
        # ReID checkpoints often use a different training-classifier size
        # than the placeholder num_classes=1000 model. Eval-time feature
        # extraction does not need the classifier, so load only
        # shape-compatible weights (strict=False alone still rejects
        # size mismatches in current PyTorch).
        model_state = model.state_dict()
        compatible = {
            key: value
            for key, value in cleaned.items()
            if key in model_state and getattr(value, "shape", None) == model_state[key].shape
        }
        # Every feature-extraction weight must come from the checkpoint,
        # otherwise part or all of the network stays randomly initialized.
        missing = sorted(
            key
            for key in model_state
            if key not in compatible
            and not key.startswith("classifier.")
            and not key.endswith("num_batches_tracked")
        )
        if missing:
            raise ValueError(
                f"checkpoint {self.model_path!r} does not fit {self.model_name}: "
                f"{len(missing)} weights missing or mis-shaped, e.g. {missing[:3]}"
            )
        model.load_state_dict(compatible, strict=False)
        model = model.to(device)
        model.eval()
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        self._model = model
        self._torch = torch
        return model, torch

    def _device_string(self) -> str:
        if self.device.startswith("cuda") and self._torch is not None:
            return self.device if self._torch.cuda.is_available() else "cpu"
        return self.device

    @staticmethod
    def _forward(model: object, tensor: object, torch_module: object) -> np.ndarray:
        output = model(tensor)  # type: ignore[operator]
        candidates: list[object] = []
        if isinstance(output, (tuple, list)):
            candidates.extend(output)
        else:
            candidates.append(output)
        for candidate in candidates:
            array = candidate.detach().cpu().numpy() if hasattr(candidate, "detach") else np.asarray(candidate)
            array = np.asarray(array)
            if array.ndim == 2:
                return array
        raise RuntimeError("OSNet model did not return a two-dimensional embedding tensor")


class OSNetStaffIdentifier:
    """Stateless per-request OSNet matcher used by ``VisionEngine``.

    The engine's temporal resolver owns identity commitment. This class owns
    the model/gallery snapshot and returns match evidence for due crops.
    """

    def __init__(
        self,
        embedder: PersonEmbedder,
        gallery: Optional[StaffGallery] = None,
        *,
        gallery_path: Optional[str | Path] = None,
        model_id: Optional[str] = None,
        preprocessing_version: Optional[str] = None,
        match_threshold: float = 0.50,
        margin_threshold: float = 0.05,
        global_fallback_penalty: float = 0.03,
        min_crop_height: int = 64,
        min_crop_width: int = 28,
        min_detection_confidence: float = 0.35,
    ) -> None:
        if gallery is not None and gallery_path is not None:
            raise ValueError("provide either gallery or gallery_path, not both")
        if not -1.0 <= float(match_threshold) <= 1.0:
            raise ValueError("match_threshold must be between -1 and 1")
        if float(margin_threshold) < 0.0 or float(global_fallback_penalty) < 0.0:
            raise ValueError("margin and fallback penalty must be non-negative")

        self.embedder = embedder
        self.model_id = model_id or getattr(embedder, "model_name", None)
        self.preprocessing_version = (
            preprocessing_version
            or getattr(embedder, "preprocessing_version", None)
            or DEFAULT_PREPROCESSING_VERSION
        )
        self.match_threshold = float(match_threshold)
        self.margin_threshold = float(margin_threshold)
        self.global_fallback_penalty = float(global_fallback_penalty)
        self.min_crop_height = int(min_crop_height)
        self.min_crop_width = int(min_crop_width)
        self.min_detection_confidence = float(min_detection_confidence)
        self._lock = threading.Lock()
        if gallery_path is not None:
            initial_gallery = StaffGallery.from_json(gallery_path)
        elif gallery is not None:
            initial_gallery = gallery
        else:
            initial_gallery = StaffGallery.empty(model_id=self.model_id)
        self._validate_gallery(initial_gallery)
        self._gallery = initial_gallery

    @property
    def gallery(self) -> StaffGallery:
        with self._lock:
            return self._gallery

    def update_gallery(self, gallery: StaffGallery) -> None:
        """Atomically publish a validated immutable gallery snapshot."""

        self._validate_gallery(gallery)
        with self._lock:
            self._gallery = gallery

    def reload_gallery(self, gallery_path: str | Path) -> StaffGallery:
        gallery = StaffGallery.from_json(gallery_path)
        self.update_gallery(gallery)
        return gallery

    def __call__(
        self, request: StaffIdentificationRequest
    ) -> Sequence[StaffObservation]:
        gallery = self.gallery
        usable_people = []
        usable_embeddings_input = []
        for person in request.people:
            if is_usable_person_crop(
                person.crop,
                confidence=person.confidence,
                min_height=self.min_crop_height,
                min_width=self.min_crop_width,
                min_confidence=self.min_detection_confidence,
            ):
                usable_people.append(person)
                usable_embeddings_input.append(person.crop)  # type: ignore[arg-type]

        embeddings_by_track: dict[int, np.ndarray] = {}
        if usable_embeddings_input:
            embeddings = np.asarray(
                self.embedder.embed_crops(usable_embeddings_input), dtype=np.float64
            )
            if embeddings.ndim != 2 or embeddings.shape[0] != len(usable_embeddings_input):
                raise ValueError("embedder returned an invalid embedding matrix")
            _normalize_rows(embeddings)
            if gallery.embedding_dim is not None and embeddings.shape[1] != gallery.embedding_dim:
                raise ValueError(
                    f"embedder dimension {embeddings.shape[1]} does not match gallery dimension {gallery.embedding_dim}"
                )
            for person, embedding in zip(usable_people, embeddings):
                embeddings_by_track[int(person.track_id)] = embedding

        observations: list[StaffObservation] = []
        for person in request.people:
            track_id = int(person.track_id)
            embedding = embeddings_by_track.get(track_id)
            if embedding is None:
                observations.append(
                    StaffObservation(
                        track_id=track_id,
                        decision="indeterminate",
                        gallery_revision=gallery.revision,
                    )
                )
                continue

            result = gallery.search(
                embedding,
                zone_id=request.zone_id,
                camera_id=getattr(person, "camera_id", None),
                global_fallback_penalty=self.global_fallback_penalty,
            )
            if result is None:
                observations.append(
                    StaffObservation(
                        track_id=track_id,
                        decision="no_match",
                        gallery_revision=gallery.revision,
                    )
                )
                continue

            margin = result.similarity - result.runner_up_similarity
            is_match = (
                result.similarity >= self.match_threshold
                and margin >= self.margin_threshold
            )
            observations.append(
                StaffObservation(
                    track_id=track_id,
                    decision="match" if is_match else "no_match",
                    staff_id=result.staff_id if is_match else None,
                    similarity=result.similarity,
                    runner_up_similarity=result.runner_up_similarity,
                    gallery_revision=gallery.revision,
                )
            )
        return observations

    def _validate_gallery(self, gallery: StaffGallery) -> None:
        if self.model_id and gallery.model_id and str(self.model_id) != str(gallery.model_id):
            raise ValueError(
                f"gallery model_id {gallery.model_id!r} does not match embedder model_id {self.model_id!r}"
            )
        if gallery.preprocessing_version != self.preprocessing_version:
            raise ValueError(
                "gallery preprocessing_version does not match the embedder preprocessing_version"
            )
        if gallery.staff_ids:
            _normalize_rows(gallery.embeddings)


__all__ = [
    "DEFAULT_PREPROCESSING_VERSION",
    "GallerySearchResult",
    "GalleryTemplateRecord",
    "OSNetEmbedder",
    "OSNetStaffIdentifier",
    "PersonEmbedder",
    "StaffGallery",
    "is_usable_person_crop",
]
