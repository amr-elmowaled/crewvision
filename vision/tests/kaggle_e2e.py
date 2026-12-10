"""End-to-end Kaggle/Colab validation: RF-DETR only vs fused table-crop pipeline.

Two evaluations on the AI Smart Restaurant Surveillance YOLO dataset
(``hamzabilici/restaurant-surveillance`` on Kaggle):

1. Still-image phase (valid split): per-image VisionEngine scenes scored for
   person detection, a seated-like overlap proxy, and derived table occupancy.
2. Sequence phase (train split): consecutive surveillance frame extractions
   (``image_00000``, ``image_00001``, ...) that share a static table layout are
   reconstructed into runs and fed through one tracker without resets. GT
   person boxes are linked frame-to-frame by IoU to form reference tracks, so
   we can measure track fragmentation/purity, duplicate predictions, and
   whether a seated person's track identity survives while seated.

Run once per mode (``--mode rf`` / ``--mode fused``), ideally in parallel
notebooks so each mode gets its own GPU. The fused mode uses the test-only
``TemporaryTableYolo`` crop callback from ``restaurant_tables_colab.py``.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import yaml
from PIL import Image
from scipy.optimize import linear_sum_assignment

VISION_DIR = Path(__file__).resolve().parents[1]
TESTS_DIR = Path(__file__).resolve().parent
for _p in (str(VISION_DIR), str(TESTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from contracts import Detection, TableRegion  # noqa: E402
from detector import RFDetrNanoDetector  # noqa: E402
import engine as engine_module  # noqa: E402
from engine import VisionEngine, _PendingFrame  # noqa: E402
from restaurant_tables_colab import TemporaryTableYolo  # noqa: E402

PERSON_CLASSES = {"customer", "person", "people", "staff", "waiter"}
TABLE_CLASSES = {"table"}
HIGH_CONFIDENCE = 0.5
MATCH_IOU = 0.5
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def find_dataset_root(path: Path) -> Path:
    if (path / "data.yaml").exists():
        return path
    matches = sorted(path.glob("**/data.yaml"))
    if matches:
        return matches[0].parent
    raise RuntimeError(f"no data.yaml found under {path}")


def load_names(root: Path) -> list[str]:
    metadata = yaml.safe_load((root / "data.yaml").read_text(encoding="utf-8"))
    names = metadata["names"]
    if isinstance(names, dict):
        return [names[k] for k in sorted(names, key=lambda v: int(v))]
    return list(names)


def parse_labels(label_path: Path, width: int, height: int, names: list[str]):
    people, tables = [], []
    if not label_path.exists():
        return people, tables
    for line in label_path.read_text(encoding="utf-8").splitlines():
        fields = line.split()
        if len(fields) < 5:
            continue
        class_id = int(fields[0])
        cx, cy, bw, bh = map(float, fields[1:5])
        x1 = max(0.0, min(width, (cx - bw / 2) * width))
        y1 = max(0.0, min(height, (cy - bh / 2) * height))
        x2 = max(0.0, min(width, (cx + bw / 2) * width))
        y2 = max(0.0, min(height, (cy + bh / 2) * height))
        if x2 <= x1 or y2 <= y1 or class_id >= len(names):
            continue
        name = names[class_id]
        box = (x1, y1, x2, y2)
        if name.lower() in PERSON_CLASSES:
            people.append({"class_name": name, "bbox": box})
        elif name.lower() in TABLE_CLASSES:
            tables.append(box)
    return people, tables


def expanded_region(box, table_id, width, height, margin) -> TableRegion:
    x1, y1, x2, y2 = box
    w, h = max(1.0, x2 - x1), max(1.0, y2 - y1)
    ex1 = max(0.0, x1 - margin * w)
    ey1 = max(0.0, y1 - margin * h)
    ex2 = min(float(width), x2 + margin * w)
    ey2 = min(float(height), y2 + margin * h)
    return TableRegion(
        table_id=table_id,
        coordinates=(ex1, ey1),
        dimensions=(max(1.0, ex2 - ex1), max(1.0, ey2 - ey1)),
    )


def intersection_area(a, b) -> float:
    return max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(
        0.0, min(a[3], b[3]) - max(a[1], b[1])
    )


def best_table_for_box(box, regions):
    area = max(1.0, (box[2] - box[0]) * (box[3] - box[1]))
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    best_id, best_key = None, None
    for table_id, region in regions.items():
        fraction = intersection_area(box, region) / area
        if fraction < 0.05:
            continue
        rcx, rcy = (region[0] + region[2]) / 2, (region[1] + region[3]) / 2
        key = (fraction, -(abs(cx - rcx) + abs(cy - rcy)))
        if best_key is None or key > best_key:
            best_id, best_key = table_id, key
    return best_id


def iou(a, b) -> float:
    inter = intersection_area(a, b)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def divide(num, den):
    return num / den if den else None


def metric_summary(t):
    p = divide(t["true_positives"], t["true_positives"] + t["false_positives"])
    r = divide(t["true_positives"], t["true_positives"] + t["false_negatives"])
    return {
        "ground_truth": t["ground_truth"],
        "predictions": t["predictions"],
        "true_positives": t["true_positives"],
        "false_positives": t["false_positives"],
        "false_negatives": t["false_negatives"],
        "precision": p,
        "recall": r,
        "f1": divide(2 * p * r, p + r) if p is not None and r is not None else None,
    }


def match_predictions(pred_boxes, gt_boxes):
    """Hungarian IoU>=0.5 matching. Returns (totals_delta, matched_gt_idx, matched_pairs)."""
    matched_gt: set[int] = set()
    pairs: list[tuple[int, int]] = []  # (pred_idx, gt_idx)
    if pred_boxes and gt_boxes:
        mat = np.zeros((len(pred_boxes), len(gt_boxes)))
        for i, pb in enumerate(pred_boxes):
            for j, gb in enumerate(gt_boxes):
                mat[i, j] = iou(pb, gb)
        rows, cols = linear_sum_assignment(1.0 - mat)
        for r, c in zip(rows, cols):
            if mat[r, c] >= MATCH_IOU:
                pairs.append((int(r), int(c)))
                matched_gt.add(int(c))
    tp = len(pairs)
    delta = {
        "ground_truth": len(gt_boxes),
        "predictions": len(pred_boxes),
        "true_positives": tp,
        "false_positives": len(pred_boxes) - tp,
        "false_negatives": len(gt_boxes) - tp,
    }
    return delta, matched_gt, pairs


def scene_people(scene):
    out = []
    for person in scene.get_persons():
        x, y = person.get_coordinates()
        w, h = person.get_dimensions()
        out.append((person.get_track_id(), (float(x), float(y), float(x + w), float(y + h))))
    return out


def occupants_map(scene):
    mapping = {}
    for table in scene.get_tables():
        for tid in table.get_occupants():
            mapping.setdefault(tid, table.get_id())
    return mapping


class RecordingDetector:
    def __init__(self, detector):
        self.detector = detector
        self.last_detections: list[Detection] = []

    def detect(self, frame_bgr):
        self.last_detections = list(self.detector.detect(frame_bgr))
        return self.last_detections


def build_engine(work_dir: Path, *, min_hits: int, detector, table_callback, occupancy_callback):
    work_dir.mkdir(parents=True, exist_ok=True)
    config_path = work_dir / f"pipeline_config_{min_hits}.json"
    config_path.write_text(
        json.dumps(
            {
                "zones": [
                    {
                        "zone_id": "kaggle-e2e",
                        "stream": 0,
                        "frame_region": [0, 0, 1, 1],
                    }
                ],
                "target_fps": 5.0,
                "tracking_low_threshold": 0.1,
                "tracking_high_threshold": HIGH_CONFIDENCE,
                "table_crop_min_confidence": HIGH_CONFIDENCE,
                "min_hits": min_hits,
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
    return VisionEngine(
        config_path,
        detector=detector,
        detect_table_people=table_callback,
        identify_staff=lambda request: {},
        detect_table_occupancy=occupancy_callback,
    )


def set_zone(zone, width, height, table_boxes, margin):
    tables = tuple(
        TableRegion(
            table_id=f"table-{i + 1}",
            coordinates=(b[0], b[1]),
            dimensions=(b[2] - b[0], b[3] - b[1]),
        )
        for i, b in enumerate(table_boxes)
    )
    regions = tuple(
        expanded_region(b, f"table-{i + 1}", width, height, margin)
        for i, b in enumerate(table_boxes)
    )
    zone.frame_region = (0.0, 0.0, float(width), float(height))
    zone.tables = tables
    zone.table_detection_regions = regions
    zone.tracker.reset()
    zone.tracker.transition_regions = {r.table_id: r.bbox_xyxy for r in regions}
    zone.identities.clear()
    return {r.table_id: r.bbox_xyxy for r in regions}


def base_number(path: Path):
    m = re.match(r"image_(\d+)", path.name)
    return int(m.group(1)) if m else None


def representative_frames(split_dir: Path):
    reps: dict[int, Path] = {}
    for p in sorted(split_dir.iterdir()):
        if p.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        n = base_number(p)
        if n is None:
            continue
        reps.setdefault(n, p)
    return [reps[k] for k in sorted(reps)]


def tables_match(a_boxes, b_boxes) -> bool:
    if len(a_boxes) != len(b_boxes):
        return False
    if not a_boxes:
        return True
    used = set()
    for a in a_boxes:
        best, best_iou = None, 0.0
        for j, b in enumerate(b_boxes):
            if j in used:
                continue
            v = iou(a, b)
            if v > best_iou:
                best, best_iou = j, v
        if best is None or best_iou < 0.8:
            return False
        used.add(best)
    return True


def thumb(path: Path):
    img = cv2.imread(str(path), cv2.IMREAD_REDUCED_GRAYSCALE_8)
    if img is None:
        return None
    return cv2.resize(img, (96, 54)).astype(np.int16)


def select_sequences(root: Path, names, split: str, min_frames: int, max_runs: int, max_frames: int):
    split_dir = root / split / "images"
    label_dir = root / split / "labels"
    frames = representative_frames(split_dir)
    # Pre-parse labels for table-signature segmentation (cheap text reads).
    parsed = []
    for p in frames:
        # Header-only size read: avoids decoding every training image.
        try:
            with Image.open(p) as im:
                w, h = im.size
        except Exception:
            continue
        people, tables = parse_labels(label_dir / f"{p.stem}.txt", w, h, names)
        parsed.append({"path": p, "base": base_number(p), "size": (w, h), "people": people, "tables": tables})
    segments: list[list[dict]] = []
    current: list[dict] = []
    for item in parsed:
        if not current:
            current = [item]
            continue
        prev = current[-1]
        same_scene = (
            item["base"] is not None
            and prev["base"] is not None
            and item["base"] - prev["base"] <= 2
            and item["size"] == prev["size"]
            and tables_match(prev["tables"], item["tables"])
            and len(item["people"]) > 0
        )
        if same_scene:
            current.append(item)
        else:
            if len(current) >= 2:
                segments.append(current)
            current = [item]
    if len(current) >= 2:
        segments.append(current)

    # Split segments on abrupt pixel changes (scene cuts / augmentation jumps).
    runs: list[list[dict]] = []
    for seg in segments:
        sub = [seg[0]]
        prev_thumb = thumb(seg[0]["path"])
        for item in seg[1:]:
            t = thumb(item["path"])
            if t is None or prev_thumb is None or float(np.abs(t - prev_thumb).mean()) > 22.0:
                if len(sub) >= min_frames:
                    runs.append(sub)
                sub = [item]
            else:
                sub.append(item)
            prev_thumb = t
        if len(sub) >= min_frames:
            runs.append(sub)
    runs.sort(key=len, reverse=True)
    return [r[:max_frames] for r in runs[:max_runs]]


def run(args) -> int:
    root = find_dataset_root(Path(args.dataset))
    names = load_names(root)
    work_dir = Path(args.work_dir)
    errors: list[dict] = []

    base_detector = RFDetrNanoDetector(
        device=args.device,
        confidence_threshold=0.1,
        person_class_id=1,
    )
    recording_detector = RecordingDetector(base_detector)

    current_regions: dict = {}

    def detect_table_occupancy(request):
        assignments = {t.table_id: [] for t in request.tables}
        for person in request.people:
            tid = best_table_for_box(person.bbox, current_regions)
            if tid in assignments:
                assignments[tid].append(person.track_id)
        return assignments

    if args.mode == "fused":
        table_callback = TemporaryTableYolo(
            model_path=args.yolo_model,
            device=args.yolo_device or args.device,
            imgsz=args.yolo_imgsz,
            conf=args.yolo_conf,
        )
    else:
        table_callback = lambda request: {}  # noqa: E731 - RF-only ablation

    demotion = defaultdict(int)
    seen_general: list[Detection] = []
    _orig_reconcile = engine_module.reconcile_detections

    def recording_reconcile(general, table, **kwargs):
        result = _orig_reconcile(general, table, **kwargs)
        for g in general:
            if g.confidence >= HIGH_CONFIDENCE:
                demotion["high_rf_detections"] += 1
                if any(d.bbox == g.bbox and d.confidence >= HIGH_CONFIDENCE for d in result):
                    demotion["preserved"] += 1
                else:
                    demotion["demoted"] += 1
        seen_general.clear()
        seen_general.extend(general)
        return result

    engine_module.reconcile_detections = recording_reconcile

    report: dict = {
        "mode": args.mode,
        "dataset_root": str(root),
        "classes": names,
        "crop_margin": args.crop_margin,
    }

    # ---------- Phase 1: still images ----------
    print(f"[{args.mode}] still phase split={args.still_split}", flush=True)
    still_engine = build_engine(
        work_dir, min_hits=1, detector=recording_detector,
        table_callback=table_callback, occupancy_callback=detect_table_occupancy,
    )
    zone = still_engine._zones[0]
    totals = defaultdict(int)
    seated_totals = defaultdict(int)
    derived = defaultdict(int)
    durations: list[float] = []
    try:
        valid_dir = root / args.still_split / "images"
        label_dir = root / args.still_split / "labels"
        images = sorted(p for p in valid_dir.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
        if args.still_limit:
            images = images[: args.still_limit]
        for idx, image_path in enumerate(images):
            frame = cv2.imread(str(image_path))
            if frame is None:
                errors.append({"image": image_path.name, "error": "unreadable"})
                continue
            h, w = frame.shape[:2]
            people_gt, table_boxes = parse_labels(label_dir / f"{image_path.stem}.txt", w, h, names)
            current_regions = set_zone(zone, w, h, table_boxes, args.crop_margin)
            start = time.perf_counter()
            try:
                scene = still_engine._process_zone(
                    zone, _PendingFrame(frame=frame, timestamp=idx * 0.2, sequence=idx)
                )
            except Exception as exc:  # noqa: BLE001
                errors.append({"image": image_path.name, "error": f"{type(exc).__name__}: {exc}"})
                continue
            durations.append(time.perf_counter() - start)
            if (idx + 1) % 200 == 0:
                print(f"[{args.mode}] still {idx + 1}/{len(images)}", flush=True)
            preds = scene_people(scene)
            delta, matched_gt, _pairs = match_predictions(
                [b for _t, b in preds], [g["bbox"] for g in people_gt]
            )
            for k, v in delta.items():
                totals[k] += v
            seated_idx = {
                i for i, g in enumerate(people_gt)
                if best_table_for_box(g["bbox"], current_regions) is not None
            }
            seated_totals["seated_gt"] += len(seated_idx)
            seated_totals["seated_matched"] += len(seated_idx & matched_gt)
            gt_counts = {tid: 0 for tid in current_regions}
            for g in people_gt:
                assigned = best_table_for_box(g["bbox"], current_regions)
                if assigned in gt_counts:
                    gt_counts[assigned] += 1
            pred_counts = {t.get_id(): len(t.get_occupants()) for t in scene.get_tables()}
            for tid, gc in gt_counts.items():
                pc = pred_counts.get(tid, 0)
                derived["tables"] += 1
                derived["gt_occupied"] += int(gc > 0)
                derived["pred_occupied"] += int(pc > 0)
                derived["tp"] += int(gc > 0 and pc > 0)
                derived["fp"] += int(gc == 0 and pc > 0)
                derived["fn"] += int(gc > 0 and pc == 0)
                derived["count_abs_error"] += abs(pc - gc)
        report["still_valid"] = {
            **metric_summary(totals),
            "split": args.still_split,
            "images": len(images),
            "seated_recall": divide(seated_totals["seated_matched"], seated_totals["seated_gt"]),
            "seated_gt": seated_totals["seated_gt"],
            "derived_table_occupancy": {
                "tables": derived["tables"],
                "precision": divide(derived["tp"], derived["tp"] + derived["fp"]),
                "recall": divide(derived["tp"], derived["tp"] + derived["fn"]),
                "mean_abs_count_error": divide(derived["count_abs_error"], derived["tables"]),
            },
            "mean_frame_seconds": statistics.mean(durations) if durations else None,
        }
    finally:
        still_engine.close()

    # ---------- Phase 2: temporal sequences (train frames) ----------
    seq_engine = build_engine(
        work_dir, min_hits=2, detector=recording_detector,
        table_callback=table_callback, occupancy_callback=detect_table_occupancy,
    )
    szone = seq_engine._zones[0]
    seq_totals = defaultdict(int)
    gt_to_pred: dict[int, Counter] = defaultdict(Counter)
    pred_to_gt: dict[int, Counter] = defaultdict(Counter)
    seated_conf = Counter()
    seated_gt_instances = 0
    seated_matched_seated = 0
    gt_seated_pred_ids: dict[int, set] = defaultdict(set)
    gt_seated_frames: Counter = Counter()
    duplicate_like = 0
    run_infos = []
    seq_durations: list[float] = []
    try:
        print(f"[{args.mode}] selecting sequences from {args.sequence_split}", flush=True)
        runs = select_sequences(
            root, names, args.sequence_split, args.min_run_frames,
            args.sequence_runs, args.max_frames_per_run,
        )
        print(f"[{args.mode}] selected {len(runs)} runs lengths={[len(r) for r in runs]}", flush=True)
        for run_idx, run in enumerate(runs):
            first = run[0]
            frame0 = cv2.imread(str(first["path"]))
            if frame0 is None:
                continue
            h0, w0 = frame0.shape[:2]
            current_regions = set_zone(szone, w0, h0, first["tables"], args.crop_margin)
            run_infos.append({
                "run": run_idx,
                "frames": len(run),
                "base_start": first["base"],
                "base_end": run[-1]["base"],
                "tables": len(first["tables"]),
            })
            prev_gt: list[tuple[int, tuple]] = []  # (gt_id, bbox)
            next_gt = 1
            for fi, item in enumerate(run):
                frame = cv2.imread(str(item["path"]))
                if frame is None:
                    continue
                h, w = frame.shape[:2]
                people_gt = item["people"]
                # Link GT boxes to previous frame by IoU (reference tracks).
                gt_ids: list[int] = []
                candidates = []
                for gi, g in enumerate(people_gt):
                    for pg_id, pg_box in prev_gt:
                        candidates.append((iou(g["bbox"], pg_box), gi, pg_id))
                used_gt_new: set[int] = set()
                assigned: dict[int, int] = {}
                for score, gi, pg_id in sorted(candidates, reverse=True):
                    if score < 0.3 or gi in assigned or pg_id in used_gt_new:
                        continue
                    assigned[gi] = pg_id
                    used_gt_new.add(pg_id)
                for gi in range(len(people_gt)):
                    if gi not in assigned:
                        assigned[gi] = next_gt
                        next_gt += 1
                    gt_ids.append(assigned[gi])

                start = time.perf_counter()
                try:
                    scene = seq_engine._process_zone(
                        szone, _PendingFrame(frame=frame, timestamp=fi * 0.2, sequence=fi)
                    )
                except Exception as exc:  # noqa: BLE001
                    errors.append({"run": run_idx, "frame": fi, "error": f"{type(exc).__name__}: {exc}"})
                    prev_gt = []
                    continue
                seq_durations.append(time.perf_counter() - start)

                preds = scene_people(scene)
                pred_boxes = [b for _t, b in preds]
                gt_boxes = [g["bbox"] for g in people_gt]
                delta, _matched_gt, pairs = match_predictions(pred_boxes, gt_boxes)
                for k, v in delta.items():
                    seq_totals[k] += v
                occ = occupants_map(scene)
                matched_pred_idx = set()
                for pi, gi in pairs:
                    matched_pred_idx.add(pi)
                    ptid = preds[pi][0]
                    gid = gt_ids[gi]
                    gt_to_pred[gid][ptid] += 1
                    pred_to_gt[ptid][gid] += 1
                    gt_seated = best_table_for_box(gt_boxes[gi], current_regions) is not None
                    pred_seated = ptid in occ
                    if gt_seated:
                        seated_gt_instances += 1
                        gt_seated_frames[gid] += 1
                        gt_seated_pred_ids[gid].add(ptid)
                        if pred_seated:
                            seated_matched_seated += 1
                    if gt_seated and pred_seated:
                        seated_conf["tp"] += 1
                    elif pred_seated and not gt_seated:
                        seated_conf["fp"] += 1
                    elif gt_seated and not pred_seated:
                        seated_conf["fn"] += 1
                for pi, pb in enumerate(pred_boxes):
                    if pi in matched_pred_idx:
                        continue
                    if any(iou(pb, gb) >= 0.3 for gb in gt_boxes):
                        duplicate_like += 1
                prev_gt = [(gt_ids[gi], gt_boxes[gi]) for gi in range(len(gt_boxes))]
            # next run: fresh tracker via set_zone at loop top
    finally:
        seq_engine.close()
        engine_module.reconcile_detections = _orig_reconcile

    frag_values = [len(c) for c in gt_to_pred.values() if sum(c.values()) >= 3]
    purity_values = [len(c) for c in pred_to_gt.values() if sum(c.values()) >= 3]
    seated_preserved = sum(
        1 for gid, n in gt_seated_frames.items() if n >= 3 and len(gt_seated_pred_ids.get(gid, set())) == 1
    )
    seated_tracks_total = sum(1 for n in gt_seated_frames.values() if n >= 3)
    report["sequences"] = {
        "split": args.sequence_split,
        "runs": run_infos,
        "detection": metric_summary(seq_totals),
        "gt_tracks_ge3_frames": len(frag_values),
        "gt_track_distinct_pred_ids_mean": statistics.mean(frag_values) if frag_values else None,
        "gt_track_single_id_rate": divide(sum(1 for v in frag_values if v == 1), len(frag_values)),
        "gt_track_id_switches_total": sum(v - 1 for v in frag_values),
        "pred_tracks_ge3_frames": len(purity_values),
        "pred_track_purity_single_gt_rate": divide(sum(1 for v in purity_values if v == 1), len(purity_values)),
        "duplicate_like_predictions": duplicate_like,
        "seated_matched_confusion": dict(seated_conf),
        "seated_precision_matched": divide(seated_conf["tp"], seated_conf["tp"] + seated_conf["fp"]),
        "seated_recall_matched": divide(seated_conf["tp"], seated_conf["tp"] + seated_conf["fn"]),
        "seated_recall_all_gt": divide(seated_matched_seated, seated_gt_instances),
        "seated_gt_instances": seated_gt_instances,
        "seated_track_identity_preserved": {
            "preserved": seated_preserved,
            "total_ge3_seated_frames": seated_tracks_total,
            "rate": divide(seated_preserved, seated_tracks_total),
        },
        "mean_frame_seconds": statistics.mean(seq_durations) if seq_durations else None,
    }
    report["fusion_rf_demotion_check"] = {
        "high_rf_detections": demotion["high_rf_detections"],
        "preserved_high_rf_detections": demotion["preserved"],
        "demoted_high_rf_detections": demotion["demoted"],
    } if args.mode == "fused" else None
    report["errors"] = errors
    report["error_count"] = len(errors)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print("REPORT_PATH", output)
    return 1 if errors else 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["rf", "fused"], required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--yolo-device", default=None)
    parser.add_argument("--work-dir", default="/kaggle/working/e2e")
    parser.add_argument("--output", required=True)
    parser.add_argument("--still-split", default="test")
    parser.add_argument("--yolo-model", default="yolo26n.pt")
    parser.add_argument("--yolo-imgsz", type=int, default=640)
    parser.add_argument("--yolo-conf", type=float, default=0.1)
    parser.add_argument("--crop-margin", type=float, default=0.75)
    parser.add_argument("--still-limit", type=int, default=0)
    parser.add_argument("--sequence-split", default="train")
    parser.add_argument("--sequence-runs", type=int, default=3)
    parser.add_argument("--min-run-frames", type=int, default=8)
    parser.add_argument("--max-frames-per-run", type=int, default=90)
    raise SystemExit(run(parser.parse_args()))
