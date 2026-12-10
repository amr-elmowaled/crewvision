# CrewVision vision engine

`engine.VisionEngine` is a multithreaded, per-zone scene producer. It assumes
one camera per zone and no overlap between zones. Each processed scene is
emitted at no more than **5 FPS per zone**; `target_fps` can lower but not
raise this limit. The bounded scene queue discards the oldest scene when an
application consumer falls behind.

Scene delivery is a bounded `asyncio.Queue`. Engine worker threads never touch
it directly; they hand enqueue work to its owning event loop with
`call_soon_threadsafe`, and the app consumer uses ordinary `await queue.get()`.
No consumer-side polling loop is used.

## Pipeline

1. One capture thread per configured zone opens the RTSP/stream source,
   continuously reads frames, and retains only the newest frame. Failed reads
   reconnect with backoff.
2. One coordinated inference producer schedules due zones fairly. Each zone
   has at most one pending frame; stale pending input is overwritten, not
   accumulated. No zone has a private GPU model.
3. One shared **RF-DETR Nano** person detector processes the configured
   `frame_region`. In parallel, the external table-crop callback receives all
   configured table detection crops from the same frame. Its YOLO implementation
   is owned by the table-crop developer; the engine converts the returned
   crop-local boxes to full-frame pixels.
4. Core-engine reconciliation assigns general and crop observations one-to-one
   before tracking, so the same person detected by both sources becomes one
   candidate observation. Overlapping crop outputs are reconciled the same way.
5. Each zone has independent CPU ByteTrack-style tracking:
   - Kalman constant-velocity prediction.
   - High-confidence association, lower-confidence association, then a
     restricted general/crop source-transition recovery pass.
   - IoU, containment, and center-distance matching.
   - Confirmed-track output and short lost-track retention for reacquisition.
   - Globally unique numeric track IDs within an engine run; IDs are not reused.
   - No per-frame OSNet appearance matching.

Short-term `track_id` continuity and permanent employee `staff_id` are
separate. Staff IDs should identify one employee across tracks and zones, not
venues. Unresolved people remain `VPerson`; resolved employees are `VStaff`.
Customer identity beyond local `track_id`, idle time, distance, or any other
analytics are intentionally not implemented here. Downstream analytics can use
stable `track_id`, permanent `staff_id`, full-frame positions, and capture
timestamps. Sample a person's lower-center box point when building floor
movement metrics if desired.

## Configuration

The existing `vision/config.json` contains a valid example. Relevant fields:

```json
{
  "zones": [
    {
      "zone_id": "dining-1",
      "camera_ip": "192.168.1.100",
      "camera_port": 554,
      "stream": "stream1",
      "frame_region": [200, 300, 700, 900],
      "tables": [
        {
          "table_id": "dining-1-table-1",
          "region": [250, 350, 120, 120],
          "detection_region": [220, 320, 180, 180]
        }
      ]
    }
  ],
  "username": "admin",
  "password": "replace-me",
  "model_path": null,
  "device": "cuda",
  "person_class_id": 1,
  "person_class_name": "person",
  "target_fps": 5.0,
  "tracking_low_threshold": 0.1,
  "tracking_high_threshold": 0.5,
  "table_crop_min_confidence": 0.5,
  "matching_threshold": 0.65,
  "lost_seconds": 1.5,
  "min_hits": 2,
  "fusion_iou_threshold": 0.2,
  "fusion_containment_threshold": 0.65,
  "fusion_center_threshold": 0.75,
  "transition_matching_threshold": 0.75,
  "transition_max_seconds": 1.5,
  "transition_region_margin": 0.5,
  "reid_interval_seconds": 1.0
}
```

`frame_region` is `[x, y, width, height]`. Every table `region` and optional
`detection_region` uses the same format in full-frame pixels. Table coordinates
are static configuration; there is no table-surface inference. `region` is the
occupancy/display geometry, while `detection_region` is the expanded crop sent
to the external table-person detector (tables, chairs, seated bodies, and
approach context). When omitted, `detection_region` defaults to `region`.
Fusion thresholds reconcile same-frame general/crop duplicates. Matched pairs
keep the general detector's bbox and confidence while retaining crop provenance;
unmatched crop-only detections must meet `table_crop_min_confidence` independently
of `tracking_high_threshold`. Transition thresholds control the restricted
source-switch recovery pass. `model_path` can point to an RF-DETR Nano
checkpoint. If omitted/null, RF-DETR's normal pretrained Nano checkpoint is
used. `RFDETR_NANO_MODEL` can also supply `model_path`. Do not commit private
camera credentials, enrolled face/staff embeddings, or model artifacts.

A stream beginning with `rtsp://`, `rtsps://`, `http://`, `https://`, `rtmp://`,
`udp://`, `file://`, or a numeric local-camera ID is used directly. Otherwise,
`camera_ip`, `camera_port`, `stream`, and optional username/password are used
to construct an RTSP URL. URL-encoding is applied to credentials.

### Throughput

The supplied deployment measurement for RF-DETR Nano is 31–35 FPS. At 5 FPS
per zone, **31 FPS lower-bound aggregate throughput supports at most six
zones in theory**, with no budget left for OSNet or occupancy; practical
capacity is lower and must be measured on the deployment GPU. More zones do
not get extra private detectors, and excess work is dropped rather than
queued without bound. Capture/decoding, other applications, callback cost,
and the external table-crop YOLO batch must also fit within the deployment
budget; measure total crops per processed frame, not one isolated crop.

## Separate callback handoffs

Inject callbacks when constructing `VisionEngine`, or replace the neutral
functions in `callbacks.py`. All three are **synchronous** calls on the single
inference coordinator. This serializes shared GPU use and avoids one OSNet or
table-YOLO instance per camera. A callback must not start uncontrolled
per-camera GPU inference. The callbacks receive independently usable copies;
read-only full frames and crops cannot be modified.
`reid_interval_seconds=0` requests identification on every processed frame.
Defaults return no crop detections, no staff updates, and no occupied tables.

### `detect_table_people(request)` — table-crop developer

Called **before tracking** on every processed frame with configured table
crops. `request` contains `zone_id`, capture `timestamp`, read-only full-frame
BGR `frame`, `frame_color="BGR"`, and `crops`. Each `TableCrop` contains:

- `table_id`, actual clipped full-frame `coordinates`/`dimensions`, and
  `bbox_xyxy` / `bbox_xywh` properties.
- An independently clipped, read-only BGR `image` in that actual crop.
- `crop_color="BGR"` and `bbox_format="xyxy"`.

**That developer owns** batched YOLO preprocessing, letterbox/resize inversion,
inference, confidence filtering, and crop-internal NMS. Return
`table_id -> Detection` sequences where every bbox is xyxy pixels **local to
that crop image**, not full-frame or letterboxed coordinates. Omit empty crops.
Do not assign IDs, identify staff, classify occupancy, or count people. The
engine translates boxes, reconciles duplicates against RF-DETR and overlapping
crops, and supplies one candidate stream to the shared tracker.

### `identify_staff(request)` — OSNet developer

Called in batches for newly confirmed tracks and periodic re-identification
refresh. `request` contains `zone_id`, `timestamp`, read-only full-frame BGR
`frame`, `frame_color="BGR"`, and `people`. Only due tracks are in `people`.
Each `TrackedPerson` contains:

- `track_id`, `bbox`, `confidence`, `crop`, `crop_color="BGR"`, and
  `bbox_format="xyxy"`.
- `bbox`: `(x1, y1, x2, y2)` pixels in full-frame coordinates.
- `crop`: independently clipped BGR image pixels for this person.
- `coordinates` / `dimensions`: top-left `[x, y]`, `[width, height]` form.
- `first_seen`, `last_seen`, `track_age`, `hit_count`, `track_length`.
- `previous_staff_id`, currently cached `staff_id`, `identification_due`,
  `last_identified_at`.

Return `track_id -> permanent_staff_id` for confidently identified employees.
Return `track_id -> None` to confidently clear non-employee status. **Omit a
track to retain its currently cached ID when OSNet has no confident update.**
Result keys for unknown track IDs are ignored; invalid returned IDs cause that
frame to be dropped rather than emitted with fabricated identity.
The intended implementation uses OSNet embeddings and an enrolled per-venue,
permanent individual employee gallery, matching thresholds, and temporal
hysteresis. Track IDs must not be substituted for permanent employee IDs.
Unknown/customer people do not require permanent identity.

### `detect_table_occupancy(request)` — occupancy developer

Called on every processed scene after staff resolution. `request` contains
`zone_id`, `timestamp`, read-only full-frame BGR `frame`, `tables`, and `people`
(all currently confirmed people, both customers and employees). `people` uses
the fields above, with `staff_id` resolved. No due filtering is applied.

`tables` contains every `TableRegion`, including empty tables. Each table has:

- `table_id`, `coordinates=(x, y)`, `dimensions=(width, height)`.
- `bbox_xyxy`, `bbox_xywh`, and full-frame `[x, y, width, height]` conversion
  helpers (`bbox_xywh`).
- Regions are pixels in full-frame coordinates, not detector-crop coordinates.

Return `table_id -> occupant_track_ids`. Occupant IDs must refer to currently
visible people in the same scene; duplicate IDs are removed and unknown or
stale IDs are ignored. Empty/omitted tables are emitted empty. The intended
implementation can exclude employees, associate customers to seats/tables,
and maintain per-table temporal smoothing keyed by zone/table. Tables always
exist in output when classification succeeds; `VTable.is_occupied()` is true
exactly when its returned occupant tuple is nonempty. A callback exception
causes that frame to be dropped rather than reporting a false empty table.

## Scene output and lifecycle

`Scene` timestamps are capture timestamps, not inference completion time.
Objects are output snapshots. Person `VPerson` / `VStaff` boxes use top-left
`coordinates=[x, y]` and `dimensions=[width, height]`. `VStaff.get_staff_id()`
returns permanent employee ID; `get_track_id()` returns short-term track ID.
`Scene.get_persons()` returns customers plus staff; `Scene.get_tables()`
returns `VTable`. `Scene.get_objects()` returns all objects.
`VTable.get_id()`, `get_occupants()`, and `is_occupied()` expose table state.

```python
from vision.engine import VisionEngine

async def run():
    engine = VisionEngine(
        "vision/config.json",
        buffer_limit=500,
        identify_staff=my_osnet_identifier,
        detect_table_people=my_table_crop_yolo,
        detect_table_occupancy=my_table_occupancy,
    )
    try:
        async for scene in engine.create_stream():
            people = scene.get_persons()
            tables = scene.get_tables()
            # Consume scenes; avoid slow work blocking this consumer.
    finally:
        engine.close()
```

`pause_streaming()` stops new scene production, releases camera capture, and
drops pending inference. `resume_streaming()` discards stale frames, resets
short-term tracking timing/identity caches, and restarts scheduling; permanent
staff matching should reconnect known employees through OSNet. `close()` is
idempotent, wakes consumers, stops and joins producer/capture threads, and
releases cameras. `get_buffer_capacity()` returns remaining queue capacity.
A callback error or failed frame drops that scene; it never emits an empty
table occupancy result that would falsely suggest vacancy.

## Installation and verification

Install `vision/requirements.txt`. RF-DETR uses CUDA when `device="cuda"` on
the deployment GPU. The development machine need not run inference locally.
Camera access, RF-DETR sample inference, throughput, and real callback quality
must be verified with suitable recorded footage, table coordinates, and staff
enrollment data on the target GPU.

Run ordinary CPU/unit tests locally with `pytest -q vision` from the repository
root after installing `vision/requirements.txt`. Use Google Colab MCP only
for GPU inference or tests/benchmarks that download large artifacts (100+ MB).
Tests for the external handoffs use injected fakes; real YOLO, OSNet, and
occupancy quality tests are supplied by their owning developers and require
recorded footage/enrollment data as applicable.
