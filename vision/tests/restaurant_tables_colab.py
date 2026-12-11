"""Offline RF-DETR/pipeline validation on Restaurant Tables.v1i.yolov8.

Run this in the supplied Colab notebook runtime after its dataset installation
snippet. It evaluates person detection against ``people`` + ``waiter`` labels,
uses table labels as static configured regions, and exercises real engine scene
construction and callback payloads. It does not claim OSNet or occupancy
accuracy: neither identity labels nor occupied/empty labels exist in this set.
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
        return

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
                # Independent still images must produce a scene immediately.
                # Temporal confirmation is covered separately by unit tests.
                "min_hits": 1,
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
    callback_counts = defaultdict(int)
    payload_errors = []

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
        # Occupancy is delegated and this dataset has no occupied/empty label.
        return {}

    engine = VisionEngine(
        config_path,
        detector=recording_detector,
        identify_staff=identify_staff,
        detect_table_occupancy=detect_table_occupancy,
    )
    zone = engine._zones[0]
    totals = defaultdict(int)
    by_class = defaultdict(lambda: defaultdict(int))
    durations = []
    samples = []
    errors = []

    # Warm up model loading separately so the validation timing excludes the
    # one-time checkpoint download/load cost.
    warmup_image = cv2.imread(str(images[0]))
    warmup_start = time.perf_counter()
    base_detector.detect(warmup_image)
    warmup_seconds = time.perf_counter() - warmup_start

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
            # Images in this detection dataset are independent examples, not a
            # temporal sequence. Do not associate unrelated images as tracks.
            zone.tracker.reset()
            zone.identities.clear()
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
            predictions = [
                detection
                for detection in recording_detector.last_detections
                if detection.confidence >= HIGH_CONFIDENCE
            ]
            evaluate_image(predictions, people_gt, totals, by_class)
            totals["images"] += 1
            totals["scene_people"] += len(scene.get_persons())
            totals["scene_tables"] += len(scene.get_tables())
            if len(scene.get_tables()) != len(table_boxes):
                payload_errors.append(f"Table count mismatch: {image_path.name}")
            if len(samples) < 5:
                samples.append(
                    {
                        "image": image_path.name,
                        "people_ground_truth": len(people_gt),
                        "people_predictions": len(predictions),
                        "scene_people": len(scene.get_persons()),
                        "tables": len(scene.get_tables()),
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
        "model": "RFDETRNano",
        "confidence_evaluation": HIGH_CONFIDENCE,
        "matching_iou": MATCH_IOU,
        "images_requested": len(images),
        "images_processed": totals["images"],
        "person_detection": metric_summary(totals),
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
        "scene_people": totals["scene_people"],
        "scene_tables": totals["scene_tables"],
        "callbacks": dict(callback_counts),
        "payload_errors": payload_errors,
        "errors": errors,
        "warmup_seconds_including_model_load": warmup_seconds,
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
            "Person detection and scene/callback integration only. No OSNet identity "
            "accuracy or occupied/empty accuracy is claimed. Table annotations supply "
            "static regions; occupancy is delegated. Independent images are reset, not "
            "presented as a temporal tracking benchmark. Offline timings are not "
            "deployment-GPU throughput."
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
    raise SystemExit(run(parser.parse_args()))
