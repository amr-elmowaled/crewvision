# CrewVision vision engine

`engine.VisionEngine` is a multithreaded, per-zone **person-only scene
producer**. It assumes one camera per zone and no overlap between zones. Each
processed scene is emitted at no more than **5 FPS per zone**; `target_fps`
can lower but not raise this limit. The bounded scene queue discards the
oldest scene when an application consumer falls behind.

Scene delivery is a bounded `asyncio.Queue`. Engine worker threads never touch
it directly; they hand enqueue work to its owning event loop with
`call_soon_threadsafe`, and the application consumer uses ordinary
`await queue.get()`. No consumer-side polling loop is used.

Table geometry and occupied/vacant decisions are **application-layer**
responsibilities. `VisionEngine` does not run table occupancy, does not emit
`VTable` objects, and ignores any legacy `zones[].tables` entries in the JSON
config. See `docs/osnet_application_integration.md` for the application-side
contract.

## Pipeline

1. One capture thread per configured zone opens the RTSP/stream source,
   continuously reads frames, and retains only the newest frame. Failed reads
   reconnect with backoff.
2. One coordinated inference producer schedules due zones fairly. Each zone
   has at most one pending frame; stale pending input is overwritten, not
   accumulated. No zone has a private GPU model.
3. One shared **RF-DETR Nano** person detector processes the configured
   `frame_region`. Boxes are translated back to full-frame pixels.
4. Each zone has independent CPU ByteTrack-style tracking:
   - Kalman constant-velocity prediction.
   - High-confidence association followed by lower-confidence association.
   - IoU and center-distance matching.
   - Confirmed-track output and short lost-track retention for reacquisition.
   - Globally unique numeric track IDs within an engine run; IDs are not reused.
   - No OSNet appearance matching inside the tracker.
5. A ReID scheduler selects due confirmed tracks, creates crops only for
   those tracks, and submits them in one batched request per zone/frame. The
   shared OSNet embedder extracts normalized embeddings; gallery search is
   cosine-based, zone-aware, and uses calibrated global fallback.
6. A temporal identity resolver commits permanent identities over time. It
   requires repeated matches to acquire/switch staff, retains committed staff
   through poor observations, and requires sustained valid no-match evidence
   to clear a committed identity or classify a track as non-staff.

Short-term `track_id` continuity and permanent employee `staff_id` are
separate. A permanent ID means the same registry employee across tracks,
zones, pauses, and engine restarts when gallery matching succeeds. It is not
a guarantee under arbitrary occlusion, viewpoint, or clothing changes.

Every person snapshot exposes an identity state:

- `staff`: `VStaff` with a committed permanent `staff_id`.
- `non_staff`: operationally rejected after sustained valid no-match evidence.
- `unknown`: unresolved, pending confirmation, poor evidence, or ReID failure.

`unknown` must not be treated by downstream code as a guaranteed customer.

## Staff ReID configuration

The supplied `vision/config.json` keeps ReID disabled by default. Production
enablement uses a nested `reid` object; the legacy top-level
`reid_interval_seconds` still supplies the unknown-track interval when the
nested value is absent.

```json
{
  "reid": {
    "enabled": true,
    "model_name": "osnet_x1_0",
    "model_path": "/path/to/validated-osnet-checkpoint.pth",
    "device": "cuda",
    "gallery_path": "/path/to/staff-gallery.json",
    "batch_size": 16,
    "max_crops_per_frame": 8,
    "match_threshold": 0.5,
    "margin_threshold": 0.05,
    "global_fallback_penalty": 0.03,
    "min_crop_height": 64,
    "min_crop_width": 28,
    "min_detection_confidence": 0.35,
    "acquisition_interval_seconds": 0.25,
    "unknown_interval_seconds": 1.0,
    "known_refresh_interval_seconds": 3.0,
    "nonstaff_interval_seconds": 15.0,
    "indeterminate_retry_seconds": 0.5,
    "failure_backoff_seconds": 2.0,
    "max_backoff_seconds": 10.0,
    "confirm_matches": 2,
    "confirm_window_seconds": 2.0,
    "switch_matches": 3,
    "clear_no_matches": 3,
    "nonstaff_no_matches": 3,
    "assignment_grace_seconds": 2.0
  }
}
```

Important configuration rules:

- Detector `model_path` and ReID `model_path` are different artifacts.
- `reid.model_path` is required when ReID is enabled. Use a ReID-trained
  checkpoint (for example the MSMT17 weights in the Torchreid model zoo); there
  is no ImageNet fallback and nothing is downloaded at runtime. Embeddings
  enrolled with different weights must be re-enrolled.
- `matching_threshold` remains the tracker motion threshold, not an OSNet
  cosine threshold. Use `reid.match_threshold` and `reid.margin_threshold`
  for appearance matching; calibrate both on held-out target footage.
- Gallery JSON must use the same OSNet model ID and preprocessing version as
  the runtime embedder. Validation failures keep the previous gallery when a
  reload is attempted through `OSNetStaffIdentifier.update_gallery()`.
- Do not commit camera credentials, enrolled embeddings, or model artifacts.
- OSNet thresholds and confirm counts are starting points, not universal
  accuracy guarantees.

## Gallery model

The application/enrollment side owns the staff registry and approved crops.
The vision side loads an immutable, versioned gallery snapshot. Each employee
has one global permanent `staff_id`; templates may optionally be tagged by
zone and camera:

```json
{
  "revision": "gallery-2026-12-14-1",
  "model_id": "osnet_x1_0",
  "preprocessing_version": "osnet-bgr-rgb-256x128-imagenet-v1",
  "employees": [
    {
      "staff_id": "ST-001",
      "templates": [
        {"embedding": [0.1, "..."], "zone_id": "dining", "camera_id": "cam-1"},
        {"embedding": [0.2, "..."], "zone_id": "terrace", "camera_id": "cam-3"}
      ]
    },
    {
      "staff_id": "ST-002",
      "templates": [
        {"embedding": [0.3, "..."]}
      ]
    }
  ]
}
```

Coverage need not be complete: an employee may have dining templates, terrace
templates, both, or only global templates. Search prefers exact-camera, then
zone-local templates; employees without local templates use all of their
templates with `global_fallback_penalty`. The full application contract is in
`docs/osnet_application_integration.md`.

## Staff identification handoff

`VisionEngine(..., identify_staff=...)` remains injectable for tests and
custom deployments. If no identifier is injected and `reid.enabled` is true,
the engine constructs one shared `OSNetStaffIdentifier` and warms it up during
construction. If ReID is disabled and no identifier is injected, the neutral
no-op in `callbacks.py` is used and no crops are submitted.

Calls are synchronous on the single inference coordinator, serializing shared
GPU use across zones. `StaffIdentificationRequest` contains only `zone_id`,
capture `timestamp`, and due `people`; there is no full-frame copy. Each due
`TrackedPerson` has a read-only BGR `crop`, full-frame xyxy `bbox`,
confidence, track history, `previous_staff_id`, committed `staff_id`,
`identity_state`, and `identification_due`.

Production identifiers return `StaffObservation` values:

- `match`: one crop supports `staff_id` under threshold/margin policy.
- `no_match`: crop was usable but produced no acceptable match.
- `indeterminate`: insufficient evidence; do not clear a committed identity.

For simple tests, a mapping remains accepted by the engine: string means
match, `None` means no-match, and omission means indeterminate. Invalid
results are logged and treated as indeterminate rather than fabricating an
identity.

A runtime ReID exception is fail-soft: the engine logs it, backs off the
selected tracks, retains committed identities, and still emits the tracked
person scene. Detector/tracker failures still drop that frame because no
reliable person observation exists.

## Scene output and lifecycle

`Scene` timestamps are capture timestamps, not inference completion time.
`VisionEngine` scenes contain people only. Person boxes use top-left
`coordinates=[x, y]` and `dimensions=[width, height]`.

For each person:

- `get_track_id()` returns the short-term runtime track ID.
- `get_identity_state()` returns `staff`, `non_staff`, or `unknown`.
- `get_identity_updated_at()` returns the capture timestamp of the last
  committed identity decision, if any.
- `get_confidence()` returns detector/tracker confidence.
- `VStaff.get_staff_id()` returns the permanent employee ID for committed
  staff only.

`Scene.get_persons()` includes staff and non-staff/unknown people.
`Scene.get_tables()` remains on the `Scene` class for simulator/legacy objects
but returns `[]` for `VisionEngine` scenes because occupancy now lives in the
application.

```python
from vision.engine import VisionEngine

async def run():
    engine = VisionEngine("vision/config.json", buffer_limit=500)
    try:
        async for scene in engine.create_stream():
            people = scene.get_persons()
            # Application layer: join by (zone_id, timestamp), associate
            # people with application-owned table regions, derive occupancy.
    finally:
        engine.close()
```

`pause_streaming()` stops new scene production and releases camera capture.
`resume_streaming()` discards stale frames and clears short-term tracks and
resolver state; the loaded OSNet model/gallery remains available and new
tracks are re-identified against permanent staff IDs. `close()` is idempotent,
wakes consumers, stops and joins producer/capture threads, and releases
cameras.

## Throughput requirements

RF-DETR and OSNet share the coordinator/GPU budget. Detector-only figures do
not describe end-to-end capacity. Measure on the deployment GPU with the
maximum configured zones, representative customer/staff mix, and intended
ReID intervals. Tune `max_crops_per_frame`, batch size, model variant, and
refresh intervals before increasing zone count.

## Installation and verification

Install `vision/requirements.txt`. RF-DETR and OSNet use CUDA when configured
on the deployment GPU. Real model/gallery quality, camera access, and
throughput must be verified with recorded target footage and disjoint
enrollment/evaluation data.

Run the collected vision tests with:

```bash
python -m pytest -q vision
```
