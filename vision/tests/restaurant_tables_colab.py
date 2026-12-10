"""Offline end-to-end validation on Restaurant Tables.v1i.yolov8.

Run this in the supplied Colab notebook runtime after its dataset installation
snippet. It evaluates RF-DETR alone, temporary table-crop YOLO alone, and the
fused VisionEngine scene against ``people`` + ``waiter`` labels. Table labels
supply each image's static table/detection zones. A test-only geometric
occupancy callback assigns current tracks to those zones so VTable occupants
are populated; this is a derived association proxy, not ground-truth seated
occupancy. OSNet remains a fake/no-op in this harness.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import yaml
from scipy.optimize import linear_sum_assignment

VISION_DIR = Path(__file__).resolve().parents[1]
if str(VISION_DIR) not in sys.path:
    sys.path.insert(0, str(VISION_DIR))

from contracts import Detection, TableRegion  # noqa: E402
from detector import RFDetrNanoDetector  # noqa: E402
import engine as engine_module  # noqa: E402
from engine import VisionEngine, _PendingFrame  # noqa: E402


PERSON_LABEL_NAMES = {"people", "person", "waiter"}
TABLE_LABEL_NAMES = {"table"}
HIGH_CONFIDENCE = 0.5
MATCH_IOU = 0.5


class RecordingDetector:
    def __init__(self, detector):
        self.detector = detector
        self.last_detections: list[Detection] = []

    def detect(self, frame_bgr):
        self.last_detections = list(self.detector.detect(frame_bgr))
        return self.last_detections


class TemporaryTableYolo:
    """Test-only batched YOLO callback for the table-crop handoff.

    This intentionally lives in the validation harness, not production
    callbacks. It returns crop-local boxes exactly as required by
    ``TablePeopleDetectionRequest`` and records full-frame boxes only so the
    harness can score crop-YOLO independently.
    """

    def __init__(self, *, model_path: str, device: str, imgsz: int, conf: float):
        self.model_path = model_path
        device_str = str(device)
        if device_str.startswith("cuda"):
            self.device = int(device_str.split(":", 1)[1]) if ":" in device_str else 0
        else:
            self.device = device_str
        self.imgsz = int(imgsz)
        self.conf = float(conf)
        self._model = None
        self.calls = 0
        self.crops_seen = 0
        self.raw_detections = 0
        self.predict_seconds = 0.0
        self.last_detections: list[Detection] = []

    def _load_model(self):
        if self._model is None:
            from ultralytics import YOLO

            self._model = YOLO(self.model_path)
        return self._model

    def warmup(self, frame_bgr: np.ndarray) -> None:
        model = self._load_model()
        image = cv2.cvtColor(np.asarray(frame_bgr), cv2.COLOR_BGR2RGB)
        model.predict(
            source=[image],
            conf=self.conf,
            imgsz=self.imgsz,
            classes=[0],
            device=self.device,
            verbose=False,
        )

    def __call__(self, request):
        self.calls += 1
        self.crops_seen += len(request.crops)
        self.last_detections = []
        if not request.crops:
            return {}

        model = self._load_model()
        sources = [
            cv2.cvtColor(np.asarray(crop.image), cv2.COLOR_BGR2RGB)
            for crop in request.crops
        ]
        started = time.perf_counter()
        results = model.predict(
            source=sources,
            conf=self.conf,
            imgsz=self.imgsz,
            classes=[0],
            device=self.device,
            verbose=False,
        )
        self.predict_seconds += time.perf_counter() - started
        if hasattr(results, "boxes") and not isinstance(results, (list, tuple)):
            results = [results]

        output = {}
        for crop, result in zip(request.crops, results):
            boxes = getattr(result, "boxes", None)
            detections: list[Detection] = []
            if boxes is not None and len(boxes) > 0:
                xyxy = boxes.xyxy
                conf = boxes.conf
                xyxy = xyxy.cpu().numpy() if hasattr(xyxy, "cpu") else np.asarray(xyxy)
                conf = conf.cpu().numpy() if hasattr(conf, "cpu") else np.asarray(conf)
                for box, score in zip(xyxy, conf):
                    local_box = tuple(float(value) for value in box[:4])
                    detections.append(Detection(local_box, float(score)))
                    full_box = (
                        local_box[0] + crop.coordinates[0],
                        local_box[1] + crop.coordinates[1],
                        local_box[2] + crop.coordinates[0],
                        local_box[3] + crop.coordinates[1],
                    )
                    self.last_detections.append(Detection(full_box, float(score)))
            if detections:
                output[crop.table_id] = detections
        self.raw_detections += len(self.last_detections)
        return output


def _expanded_table_region(
    box,
    *,
    table_id: str,
    frame_width: int,
    frame_height: int,
    margin: float,
) -> TableRegion:
    x1, y1, x2, y2 = box
    width = max(1.0, x2 - x1)
    height = max(1.0, y2 - y1)
    expanded_x1 = max(0.0, x1 - margin * width)
    expanded_y1 = max(0.0, y1 - margin * height)
    expanded_x2 = min(float(frame_width), x2 + margin * width)
    expanded_y2 = min(float(frame_height), y2 + margin * height)
    return TableRegion(
        table_id=table_id,
        coordinates=(expanded_x1, expanded_y1),
        dimensions=(
            max(1.0, expanded_x2 - expanded_x1),
            max(1.0, expanded_y2 - expanded_y1),
        ),
    )


def _intersection_area(a, b) -> float:
    return max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(
        0.0, min(a[3], b[3]) - max(a[1], b[1])
    )


def best_table_for_box(box, regions: dict[str, tuple[float, float, float, float]]):
    """Assign a box to the table zone with greatest box-overlap fraction."""

    area = max(1.0, (box[2] - box[0]) * (box[3] - box[1]))
    center_x = (box[0] + box[2]) / 2.0
    center_y = (box[1] + box[3]) / 2.0
    best_id = None
    best_key = None
    for table_id, region in regions.items():
        fraction = _intersection_area(box, region) / area
        if fraction < 0.05:
            continue
        region_cx = (region[0] + region[2]) / 2.0
        region_cy = (region[1] + region[3]) / 2.0
        distance = abs(center_x - region_cx) + abs(center_y - region_cy)
        key = (fraction, -distance)
        if best_key is None or key > best_key:
            best_key = key
            best_id = table_id
    return best_id


def scene_person_detections(scene) -> list[Detection]:
    detections = []
    for person in scene.get_persons():
        x, y = person.get_coordinates()
        width, height = person.get_dimensions()
        detections.append(
            Detection(
                (float(x), float(y), float(x + width), float(y + height)),
                1.0,
            )
        )
    return detections


def yolo_boxes(label_path: Path, width: int, height: int, names: list[str]):
    people = []
    tables = []
    if not label_path.exists():
        return people, tables
    for line in label_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        fields = line.split()
        if len(fields) < 5:
            raise ValueError(f"Invalid YOLO annotation in {label_path}: {line}")
        class_id = int(fields[0])
        cx, cy, box_width, box_height = map(float, fields[1:5])
        x1 = max(0.0, min(width, (cx - box_width / 2.0) * width))
        y1 = max(0.0, min(height, (cy - box_height / 2.0) * height))
        x2 = max(0.0, min(width, (cx + box_width / 2.0) * width))
        y2 = max(0.0, min(height, (cy + box_height / 2.0) * height))
        if x2 <= x1 or y2 <= y1:
            continue
        class_name = names[class_id]
        if class_name in PERSON_LABEL_NAMES:
            people.append({"class_name": class_name, "bbox": (x1, y1, x2, y2)})
        if class_name in TABLE_LABEL_NAMES:
            tables.append((x1, y1, x2, y2))
    return people, tables


def iou_matrix(predictions: list[Detection], ground_truth: list[dict]):
    matrix = np.zeros((len(predictions), len(ground_truth)), dtype=float)
    for row, prediction in enumerate(predictions):
        px1, py1, px2, py2 = prediction.bbox
        prediction_area = max(0.0, px2 - px1) * max(0.0, py2 - py1)
        for column, target in enumerate(ground_truth):
            gx1, gy1, gx2, gy2 = target["bbox"]
            ix1, iy1 = max(px1, gx1), max(py1, gy1)
            ix2, iy2 = min(px2, gx2), min(py2, gy2)
            intersection = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
            target_area = max(0.0, gx2 - gx1) * max(0.0, gy2 - gy1)
            union = prediction_area + target_area - intersection
            matrix[row, column] = intersection / union if union > 0 else 0.0
    return matrix


def evaluate_image(predictions: list[Detection], ground_truth: list[dict], totals, by_class):
    totals["ground_truth"] += len(ground_truth)
    totals["predictions"] += len(predictions)
    for target in ground_truth:
        by_class[target["class_name"]]["ground_truth"] += 1
    if not predictions or not ground_truth:
        totals["false_positives"] += len(predictions)
        totals["false_negatives"] += len(ground_truth)
        for target in ground_truth:
            by_class[target["class_name"]]["false_negatives"] += 1
        return set()

    overlaps = iou_matrix(predictions, ground_truth)
    rows, columns = linear_sum_assignment(1.0 - overlaps)
    matched_predictions = set()
    matched_targets = set()
    for row, column in zip(rows, columns):
        if overlaps[row, column] < MATCH_IOU:
            continue
        matched_predictions.add(int(row))
        matched_targets.add(int(column))
        class_name = ground_truth[int(column)]["class_name"]
        totals["true_positives"] += 1
        by_class[class_name]["true_positives"] += 1

    false_positives = len(predictions) - len(matched_predictions)
    totals["false_positives"] += false_positives
    for column, target in enumerate(ground_truth):
        if column not in matched_targets:
            totals["false_negatives"] += 1
            by_class[target["class_name"]]["false_negatives"] += 1
    return matched_targets


def divide(numerator, denominator):
    return numerator / denominator if denominator else None


def metric_summary(totals):
    true_positives = totals["true_positives"]
    precision = divide(true_positives, true_positives + totals["false_positives"])
    recall = divide(true_positives, true_positives + totals["false_negatives"])
    return {
        key: totals[key]
        for key in (
            "ground_truth",
            "predictions",
            "true_positives",
            "false_positives",
            "false_negatives",
        )
    } | {
        "precision": precision,
        "recall": recall,
        "f1": divide(2 * precision * recall, precision + recall)
        if precision is not None and recall is not None
        else None,
    }


def run(args):
    dataset = Path(args.dataset)
    metadata = yaml.safe_load((dataset / "data.yaml").read_text(encoding="utf-8"))
    names = metadata["names"]
    if isinstance(names, dict):
        names = [names[key] for key in sorted(names)]
    images = sorted(
        path
        for path in (dataset / args.split / "images").iterdir()
        if path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    )
    if args.limit:
        images = images[: args.limit]
    if not images:
        raise RuntimeError(f"No images found for split {args.split!r}")

    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    config_path = work_dir / "pipeline_config.json"
    config_path.write_text(
        json.dumps(
            {
                "zones": [
                    {
                        "zone_id": "restaurant-tables-validation",
                        "stream": 0,
                        "frame_region": [0, 0, 1, 1],
                    }
                ],
                "target_fps": 5.0,
                "tracking_low_threshold": 0.1,
                "tracking_high_threshold": HIGH_CONFIDENCE,
                "table_crop_min_confidence": HIGH_CONFIDENCE,
                # Independent still images must produce a scene immediately.
                # Temporal confirmation is covered separately by unit tests.
                "min_hits": 1,
                "fusion_iou_threshold": 0.2,
                "fusion_containment_threshold": 0.65,
                "fusion_center_threshold": 0.75,
                "transition_matching_threshold": 0.75,
                "transition_max_seconds": 1.5,
                "transition_region_margin": 0.5,
                "reid_interval_seconds": 1.0,
            }
        ),
        encoding="utf-8",
    )

    base_detector = RFDetrNanoDetector(
        device=args.device,
        confidence_threshold=0.1,
        person_class_id=1,
    )
    recording_detector = RecordingDetector(base_detector)
    temporary_yolo = TemporaryTableYolo(
        model_path=args.yolo_model,
        device=args.device,
        imgsz=args.yolo_imgsz,
        conf=args.yolo_conf,
    )
    callback_counts = defaultdict(int)
    payload_errors = []
    current_detection_regions: dict[str, tuple[float, float, float, float]] = {}

    def identify_staff(request):
        callback_counts["staff_requests"] += 1
        callback_counts["staff_people"] += len(request.people)
        return {}

    def detect_table_occupancy(request):
        callback_counts["table_requests"] += 1
        callback_counts["table_regions"] += len(request.tables)
        try:
            assert request.frame_color == "BGR"
            assert not request.frame.flags.writeable
            assert len(request.tables) == len(zone.tables)
            for person in request.people:
                assert person.crop is not None and person.crop.size > 0
                assert person.crop_color == "BGR"
                assert person.bbox_format == "xyxy"
        except AssertionError as exc:
            payload_errors.append(str(exc))
        # Test-only geometric assignment into the expanded GT table zones.
        assignments = {table.table_id: [] for table in request.tables}
        for person in request.people:
            table_id = best_table_for_box(person.bbox, current_detection_regions)
            if table_id in assignments:
                assignments[table_id].append(person.track_id)
        return assignments

    engine = VisionEngine(
        config_path,
        detector=recording_detector,
        detect_table_people=temporary_yolo,
        identify_staff=identify_staff,
        detect_table_occupancy=detect_table_occupancy,
    )
    zone = engine._zones[0]
    totals = defaultdict(int)
    by_class = defaultdict(lambda: defaultdict(int))
    yolo_totals = defaultdict(int)
    yolo_by_class = defaultdict(lambda: defaultdict(int))
    fused_totals = defaultdict(int)
    fused_by_class = defaultdict(lambda: defaultdict(int))
    derived_table_totals = defaultdict(int)
    seated_totals = defaultdict(int)
    fusion_demotion_totals = defaultdict(int)
    last_fusion_general: list[Detection] = []
    last_fusion_result: list[Detection] = []
    _original_reconcile = engine_module.reconcile_detections

    def recording_reconcile(general_detections, table_detections, **kwargs):
        nonlocal last_fusion_general, last_fusion_result
        result = _original_reconcile(general_detections, table_detections, **kwargs)
        last_fusion_general = list(general_detections)
        last_fusion_result = list(result)
        return result

    engine_module.reconcile_detections = recording_reconcile
    durations = []
    samples = []
    errors = []

    # Warm up model loading separately so the validation timing excludes the
    # one-time checkpoint download/load cost.
    warmup_image = cv2.imread(str(images[0]))
    warmup_start = time.perf_counter()
    base_detector.detect(warmup_image)
    warmup_seconds = time.perf_counter() - warmup_start
    yolo_warmup_start = time.perf_counter()
    temporary_yolo.warmup(warmup_image)
    yolo_warmup_seconds = time.perf_counter() - yolo_warmup_start

    try:
        for index, image_path in enumerate(images):
            frame = cv2.imread(str(image_path))
            if frame is None:
                errors.append({"image": image_path.name, "error": "cv2.imread returned None"})
                continue
            height, width = frame.shape[:2]
            label_path = image_path.parent.parent / "labels" / f"{image_path.stem}.txt"
            people_gt, table_boxes = yolo_boxes(label_path, width, height, names)
            zone.frame_region = (0.0, 0.0, float(width), float(height))
            zone.tables = tuple(
                TableRegion(
                    table_id=f"table-{table_index + 1}",
                    coordinates=(box[0], box[1]),
                    dimensions=(box[2] - box[0], box[3] - box[1]),
                )
                for table_index, box in enumerate(table_boxes)
            )
            detection_regions = tuple(
                _expanded_table_region(
                    box,
                    table_id=f"table-{table_index + 1}",
                    frame_width=width,
                    frame_height=height,
                    margin=args.crop_margin,
                )
                for table_index, box in enumerate(table_boxes)
            )
            zone.table_detection_regions = detection_regions
            current_detection_regions = {
                region.table_id: region.bbox_xyxy for region in detection_regions
            }
            temporary_yolo.last_detections = []
            # Images in this detection dataset are independent examples, not a
            # temporal sequence. Do not associate unrelated images as tracks.
            zone.tracker.reset()
            zone.tracker.transition_regions = {
                region.table_id: region.bbox_xyxy for region in detection_regions
            }
            zone.identities.clear()
            last_fusion_general = []
            last_fusion_result = []
            start = time.perf_counter()
            try:
                scene = engine._process_zone(
                    zone,
                    _PendingFrame(frame=frame, timestamp=index * 0.2, sequence=index),
                )
            except Exception as exc:
                errors.append(
                    {"image": image_path.name, "error": f"{type(exc).__name__}: {exc}"}
                )
                continue
            durations.append(time.perf_counter() - start)
            rf_predictions = [
                detection
                for detection in recording_detector.last_detections
                if detection.confidence >= HIGH_CONFIDENCE
            ]
            yolo_predictions = [
                detection
                for detection in temporary_yolo.last_detections
                if detection.confidence >= HIGH_CONFIDENCE
            ]
            fused_predictions = scene_person_detections(scene)
            for general_detection in last_fusion_general:
                if general_detection.confidence < HIGH_CONFIDENCE:
                    continue
                fusion_demotion_totals["high_rf_detections"] += 1
                preserved = any(
                    detection.bbox == general_detection.bbox
                    and detection.confidence >= HIGH_CONFIDENCE
                    for detection in last_fusion_result
                )
                if preserved:
                    fusion_demotion_totals["preserved_high_rf_detections"] += 1
                else:
                    fusion_demotion_totals["demoted_high_rf_detections"] += 1
            rf_matched = evaluate_image(rf_predictions, people_gt, totals, by_class)
            yolo_matched = evaluate_image(yolo_predictions, people_gt, yolo_totals, yolo_by_class)
            fused_matched = evaluate_image(fused_predictions, people_gt, fused_totals, fused_by_class)

            # Seated-like proxy: a GT person whose box is assigned to an expanded
            # GT table zone by the same overlap rule used for derived occupancy.
            seated_indices = {
                index
                for index, person_gt in enumerate(people_gt)
                if best_table_for_box(person_gt["bbox"], current_detection_regions) is not None
            }
            seated_totals["seated_ground_truth"] += len(seated_indices)
            seated_totals["non_seated_ground_truth"] += len(people_gt) - len(seated_indices)
            seated_totals["seated_matched_rfdetr_only"] += len(seated_indices & rf_matched)
            seated_totals["seated_matched_table_yolo_only"] += len(seated_indices & yolo_matched)
            seated_totals["seated_matched_fused"] += len(seated_indices & fused_matched)
            all_indices = set(range(len(people_gt)))
            seated_totals["non_seated_matched_rfdetr_only"] += len((all_indices - seated_indices) & rf_matched)
            seated_totals["non_seated_matched_table_yolo_only"] += len((all_indices - seated_indices) & yolo_matched)
            seated_totals["non_seated_matched_fused"] += len((all_indices - seated_indices) & fused_matched)
            totals["images"] += 1
            totals["scene_people"] += len(scene.get_persons())
            totals["scene_tables"] += len(scene.get_tables())

            ground_truth_counts = {table_id: 0 for table_id in current_detection_regions}
            for person_gt in people_gt:
                assigned = best_table_for_box(person_gt["bbox"], current_detection_regions)
                if assigned in ground_truth_counts:
                    ground_truth_counts[assigned] += 1
            predicted_counts = {
                table.get_id(): len(table.get_occupants()) for table in scene.get_tables()
            }
            for table_id, gt_count in ground_truth_counts.items():
                pred_count = predicted_counts.get(table_id, 0)
                derived_table_totals["tables"] += 1
                derived_table_totals["ground_truth_occupied"] += int(gt_count > 0)
                derived_table_totals["predicted_occupied"] += int(pred_count > 0)
                derived_table_totals["true_positive"] += int(gt_count > 0 and pred_count > 0)
                derived_table_totals["false_positive"] += int(gt_count == 0 and pred_count > 0)
                derived_table_totals["false_negative"] += int(gt_count > 0 and pred_count == 0)
                derived_table_totals["absolute_count_error"] += abs(pred_count - gt_count)

            if len(scene.get_tables()) != len(table_boxes):
                payload_errors.append(f"Table count mismatch: {image_path.name}")
            if len(samples) < 5:
                samples.append(
                    {
                        "image": image_path.name,
                        "people_ground_truth": len(people_gt),
                        "rf_predictions": len(rf_predictions),
                        "yolo_crop_predictions": len(yolo_predictions),
                        "fused_scene_people": len(fused_predictions),
                        "scene_people": len(scene.get_persons()),
                        "tables": len(scene.get_tables()),
                        "ground_truth_table_occupants": ground_truth_counts,
                        "predicted_table_occupants": predicted_counts,
                        "track_ids": [p.get_track_id() for p in scene.get_persons()],
                    }
                )
            if (index + 1) % args.progress_every == 0:
                print(f"processed {index + 1}/{len(images)}", flush=True)
    finally:
        engine.close()

    report = {
        "dataset": str(dataset),
        "split": args.split,
        "device": args.device,
        "models": {
            "general": "RFDETRNano",
            "table_crop_test_only": args.yolo_model,
        },
        "model": "RFDETRNano + temporary table-crop YOLO (fused end-to-end)",
        "crop_margin": args.crop_margin,
        "yolo_imgsz": args.yolo_imgsz,
        "yolo_conf": args.yolo_conf,
        "confidence_evaluation": HIGH_CONFIDENCE,
        "matching_iou": MATCH_IOU,
        "images_requested": len(images),
        "images_processed": totals["images"],
        "person_detection_rfdetr_only": metric_summary(totals),
        "person_detection_table_yolo_crops_only": metric_summary(yolo_totals),
        "person_detection_fused_end_to_end": metric_summary(fused_totals),
        "person_detection": metric_summary(fused_totals),
        "fusion_rf_demotion_check": {
            "high_rf_detections": fusion_demotion_totals["high_rf_detections"],
            "preserved_high_rf_detections": fusion_demotion_totals[
                "preserved_high_rf_detections"
            ],
            "demoted_high_rf_detections": fusion_demotion_totals[
                "demoted_high_rf_detections"
            ],
        },
        "per_ground_truth_class": {
            name: {
                "ground_truth": values["ground_truth"],
                "true_positives": values["true_positives"],
                "false_negatives": values["false_negatives"],
                "recall": divide(
                    values["true_positives"],
                    values["true_positives"] + values["false_negatives"],
                ),
            }
            for name, values in sorted(by_class.items())
        },
        "fused_per_ground_truth_class": {
            name: {
                "ground_truth": values["ground_truth"],
                "true_positives": values["true_positives"],
                "false_negatives": values["false_negatives"],
                "recall": divide(
                    values["true_positives"],
                    values["true_positives"] + values["false_negatives"],
                ),
            }
            for name, values in sorted(fused_by_class.items())
        },
        "yolo_per_ground_truth_class": {
            name: {
                "ground_truth": values["ground_truth"],
                "true_positives": values["true_positives"],
                "false_negatives": values["false_negatives"],
                "recall": divide(
                    values["true_positives"],
                    values["true_positives"] + values["false_negatives"],
                ),
            }
            for name, values in sorted(yolo_by_class.items())
        },
        "seated_like_person_recall": {
            "definition": (
                "Proxy only: GT person assigned to an expanded GT table zone when "
                "at least 5% of the person box overlaps that zone (best overlap). "
                "The datasets used here do not provide explicit sitting labels."
            ),
            "seated_ground_truth": seated_totals["seated_ground_truth"],
            "non_seated_ground_truth": seated_totals["non_seated_ground_truth"],
            "seated_recall_rfdetr_only": divide(
                seated_totals["seated_matched_rfdetr_only"],
                seated_totals["seated_ground_truth"],
            ),
            "seated_recall_table_yolo_only": divide(
                seated_totals["seated_matched_table_yolo_only"],
                seated_totals["seated_ground_truth"],
            ),
            "seated_recall_fused_end_to_end": divide(
                seated_totals["seated_matched_fused"],
                seated_totals["seated_ground_truth"],
            ),
            "non_seated_recall_rfdetr_only": divide(
                seated_totals["non_seated_matched_rfdetr_only"],
                seated_totals["non_seated_ground_truth"],
            ),
            "non_seated_recall_table_yolo_only": divide(
                seated_totals["non_seated_matched_table_yolo_only"],
                seated_totals["non_seated_ground_truth"],
            ),
            "non_seated_recall_fused_end_to_end": divide(
                seated_totals["non_seated_matched_fused"],
                seated_totals["non_seated_ground_truth"],
            ),
        },
        "derived_table_association": {
            "note": (
                "Proxy only: GT and predicted people are assigned to the expanded "
                "GT table zone with greatest box-overlap fraction; the dataset has "
                "no seated/occupied labels."
            ),
            "tables": derived_table_totals["tables"],
            "ground_truth_occupied": derived_table_totals["ground_truth_occupied"],
            "predicted_occupied": derived_table_totals["predicted_occupied"],
            "true_positive": derived_table_totals["true_positive"],
            "false_positive": derived_table_totals["false_positive"],
            "false_negative": derived_table_totals["false_negative"],
            "precision": divide(
                derived_table_totals["true_positive"],
                derived_table_totals["true_positive"] + derived_table_totals["false_positive"],
            ),
            "recall": divide(
                derived_table_totals["true_positive"],
                derived_table_totals["true_positive"] + derived_table_totals["false_negative"],
            ),
            "f1": divide(
                2 * derived_table_totals["true_positive"],
                2 * derived_table_totals["true_positive"]
                + derived_table_totals["false_positive"]
                + derived_table_totals["false_negative"],
            ),
            "mean_absolute_occupant_count_error": divide(
                derived_table_totals["absolute_count_error"],
                derived_table_totals["tables"],
            ),
        },
        "scene_people": totals["scene_people"],
        "scene_tables": totals["scene_tables"],
        "table_yolo_callback": {
            "calls": temporary_yolo.calls,
            "crops_seen": temporary_yolo.crops_seen,
            "raw_detections": temporary_yolo.raw_detections,
            "predict_seconds": temporary_yolo.predict_seconds,
        },
        "callbacks": dict(callback_counts),
        "payload_errors": payload_errors,
        "errors": errors,
        "warmup_seconds_including_model_load": warmup_seconds,
        "yolo_warmup_seconds_including_model_load": yolo_warmup_seconds,
        "validation_seconds": sum(durations),
        "mean_frame_seconds": statistics.mean(durations) if durations else None,
        "median_frame_seconds": statistics.median(durations) if durations else None,
        "p95_frame_seconds": (
            sorted(durations)[min(len(durations) - 1, int(len(durations) * 0.95))]
            if durations
            else None
        ),
        "sample_results": samples,
        "scope_note": (
            "End-to-end still-image validation of RF-DETR + temporary table-crop "
            "YOLO + fusion + tracking/current-person scene output. No OSNet identity "
            "accuracy is claimed. Table occupancy is a derived box-overlap proxy "
            "because neither seated labels nor occupied/empty labels exist. "
            "Independent images are reset, not presented as a temporal tracking "
            "benchmark. Offline timings are not deployment-GPU throughput."
        ),
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print("REPORT_PATH", output)
    return 1 if errors or payload_errors else 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset", default="/content/Datasets/Restaurant Tables.v1i.yolov8"
    )
    parser.add_argument("--split", default="valid", choices=["train", "valid", "test"])
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--work-dir", default="/content/crewvision-restaurant-test")
    parser.add_argument(
        "--output", default="/content/crewvision-restaurant-test/validation_report.json"
    )
    parser.add_argument("--progress-every", type=int, default=25)
    parser.add_argument("--yolo-model", default="yolo26n.pt")
    parser.add_argument("--yolo-imgsz", type=int, default=640)
    parser.add_argument("--yolo-conf", type=float, default=0.1)
    parser.add_argument("--crop-margin", type=float, default=0.75)
    raise SystemExit(run(parser.parse_args()))
