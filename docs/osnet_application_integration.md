# Application integration for OSNet permanent employee ReID

This note is for the CrewVision application/UI/database team. The vision-side
implementation is on branch `feature/osnet-staff-reid`. It intentionally does
not implement application occupancy; it supplies the person and permanent
employee identity observations that occupancy should consume.

## Boundary

```text
VisionEngine
  cameras → RF-DETR → ByteTrack → due crops → shared OSNet
  → zone-aware gallery search → temporal identity resolver
  → person-only Scene

Application layer
  Scene persons + application-owned table regions
  → table assignment / occupied-vacant state
  → staff presence, service visits, UI, database, alerts
```

The vision engine owns detection, short-term tracking, OSNet inference,
gallery matching, and temporal identity commitment. The application owns:

- Employee registry data and permanent `staff_id` allocation.
- Enrollment-image approval and lifecycle.
- Gallery publication/reload triggering.
- Table configuration and occupancy decisions.
- Attendance/service-visit business rules and persistence.

## Breaking API changes to adopt

1. Remove `detect_table_occupancy=...` from every `VisionEngine(...)` call.
   The constructor parameter no longer exists.
2. Stop expecting `Scene.get_tables()` occupancy from a live `VisionEngine`.
   It returns `[]` because engine scenes are person-only. Simulator scenes may
   still contain legacy `VTable` objects, but live occupancy must be derived
   in the application.
3. Remove any code that reads table geometry exclusively from a live engine
   scene. Keep table regions in application configuration/database/UI state.
   The existing `zones[].tables` entries in `vision/config.json` are ignored
   by `VisionEngine` and may remain there temporarily for the application to
   read, but the long-term source of truth should be application-owned.
4. `StaffIdentificationRequest` no longer carries a full frame. It contains
   `zone_id`, `timestamp`, and due `people` with crops.
5. Treat `VPerson` as “not committed staff”, not automatically as customer.
   Use `get_identity_state()`.

## Consuming person observations

`Scene.get_persons()` returns both `VStaff` and `VPerson`. For each person the
application can read:

| Accessor | Meaning |
|---|---|
| `get_track_id()` | Short-term ID for this engine run/zone track. Never persist as employee identity. |
| `get_coordinates()`, `get_dimensions()` | Full-frame top-left box geometry. |
| `get_confidence()` | Detector/tracker confidence for the current observation. |
| `get_identity_state()` | `staff`, `non_staff`, or `unknown`. |
| `get_identity_updated_at()` | Capture timestamp of the last committed identity decision. |
| `get_staff_id()` on `VStaff` | Permanent registry employee ID. |

`Scene.get_zone_id()` and `Scene.get_timestamp()` are the join keys. Preserve
the capture timestamp; do not replace it with UI ingestion time for occupancy
or movement calculations.

Example consumer shape:

```python
async for scene in engine.create_stream():
    zone_id = scene.get_zone_id()
    timestamp = scene.get_timestamp()

    for person in scene.get_persons():
        observation = {
            "zone_id": zone_id,
            "timestamp": timestamp,
            "track_id": person.get_track_id(),
            "bbox_xyxy": box_xyxy(person),
            "confidence": person.get_confidence(),
            "identity_state": person.get_identity_state(),
            "staff_id": (
                person.get_staff_id()
                if person.get_identity_state() == "staff"
                else None
            ),
            "identity_updated_at": person.get_identity_updated_at(),
        }
        await occupancy_service.apply_person_observation(observation)
```

The application should key temporal occupancy state by at least
`(zone_id, table_id, track_id)` and expire tracks using capture timestamps.
A staff service visit should be keyed by permanent `staff_id`, with
`track_id` retained only as evidence for that visit.

## Occupancy policy

Recommended default policy:

- `staff`: exclude from table occupancy; use as staff-presence/service evidence.
- `non_staff`: eligible to occupy a table if geometry/seat association says so.
- `unknown`: apply an explicit product policy. A conservative default is to
  treat unknown people as possible occupants, because an unrecognized employee
  has not been proven to be a customer. Apply temporal smoothing so short-lived
  unknown intervals do not flap table state.

Do not infer customer identity from `not isinstance(person, VStaff)`. That
collapses non-staff, unresolved staff, poor crops, and ReID outages into one
incorrect category.

Table assignment, seat geometry, occupied-duration rules, needs-attention
rules, and database writes remain application responsibilities. The engine
does not emit occupied/vacant status.

## Employee registry and enrollment

### Permanent IDs

Allocate stable, opaque `staff_id` values in the application registry (for
example existing `ST-001` values). Never derive them from `track_id`, camera,
embedding index, display name, or inference order. Renaming an employee or
moving zones must not change the ID.

### Enrollment crops

For each employee, store approved enrollment crops and metadata in the
application/admin system. Coverage is optional and incremental:

- An employee may have templates for one zone, several zones, or only global
  templates.
- Tag templates with `zone_id` and, when available, `camera_id`.
- Prefer multiple decent-quality views per camera over many near-duplicates.
- Capture representative distance, orientation, lighting, and occlusion.
- Record the OSNet model ID and preprocessing version used to create every
  embedding.

Do not auto-enroll unknown runtime observations. Corrections from false
accepts/rejects should be reviewed and curated before gallery publication.

### Embedding generation

Enrollment embeddings must be produced with the same OSNet artifact and
preprocessing as runtime. The admin/offline process can import the vision
embedder:

```python
from vision.reid import OSNetEmbedder

embedder = OSNetEmbedder(
    model_name="osnet_x1_0",
    model_path="/path/to/validated-osnet-checkpoint.pth",
    device="cuda",
)
embedder.warmup()
vectors = embedder.embed_crops(approved_bgr_crops)
```

`embed_crops` expects BGR crops and returns L2-normalized rows. Store the
model ID/preprocessing version with the vectors. If the model changes, rebuild
the whole gallery; do not mix old and new embedding spaces.

## Gallery file format

Publish a versioned JSON snapshot. The loader accepts either nested employees
or a flat templates list. Recommended format:

```json
{
  "revision": "gallery-2026-12-14-1",
  "model_id": "osnet_x1_0",
  "preprocessing_version": "osnet-bgr-rgb-256x128-imagenet-v1",
  "employees": [
    {
      "staff_id": "ST-001",
      "templates": [
        {
          "embedding": [0.0123, -0.0456],
          "zone_id": "dining-1",
          "camera_id": "camera-01"
        },
        {
          "embedding": [0.0789, 0.0111],
          "zone_id": "terrace",
          "camera_id": "camera-03"
        }
      ]
    },
    {
      "staff_id": "ST-002",
      "templates": [
        {"embedding": [-0.0200, 0.0666]}
      ]
    }
  ]
}
```

The example vectors are abbreviated; production files contain the full model
dimension. Template `zone_id`/`camera_id` are optional. Use the same zone IDs
as `VisionEngine` configuration where possible. Camera IDs are optional when
there is exactly one camera per zone.

## Enabling ReID

Preferred composition-root approach: construct one shared identifier and pass
the same object to the engine. This also gives the application a reload handle.

```python
from vision.engine import VisionEngine
from vision.reid import OSNetEmbedder, OSNetStaffIdentifier, StaffGallery

embedder = OSNetEmbedder(
    model_name="osnet_x1_0",
    model_path="/path/to/validated-osnet-checkpoint.pth",
    device="cuda",
)
embedder.warmup()

identifier = OSNetStaffIdentifier(
    embedder,
    StaffGallery.from_json("/path/to/staff-gallery.json"),
    model_id="osnet_x1_0",
)

engine = VisionEngine(
    "vision/config.json",
    identify_staff=identifier,
)
```

Alternatively set `reid.enabled=true`, `reid.model_path`, and
`reid.gallery_path` in `vision/config.json`; the engine then constructs and
warms up the shared identifier itself. Do not commit model artifacts or real
gallery embeddings to git. Store them outside the repository with access
controls appropriate for biometric-adjacent data.

## Publishing gallery updates

Use `VisionEngine.reload_staff_gallery(path)` from the composition root when
possible:

```python
engine.reload_staff_gallery("/path/to/staff-gallery.json")
```

This validates and atomically swaps the identifier snapshot, clears committed
tracks for removed employees, and requeues settled non-staff tracks so new
templates can be considered. If the application instead calls
`identifier.reload_gallery(...)` directly, the engine resolver will still pick
up the new evidence on subsequent scheduled attempts, but removed-employee
clearing and non-staff requeueing are handled by the engine method above.

If the engine runs in a separate process, publish the new file atomically on
the shared filesystem/database export path and either call the engine control
API (if you add one) or restart the engine process. The engine does not watch
the gallery file by itself.

## Configuration tuning owned jointly

Vision defaults are in `vision/config.json` under `reid`. Tune them jointly
with labeled target footage:

- Start in shadow mode if the business cannot tolerate false staff accepts.
- Measure false accepts on non-staff separately from employee recall.
- Measure results per zone/camera; local templates may justify different
  `global_fallback_penalty` or match behavior over time.
- Keep `confirm_matches` at 2 or more for production unless latency testing
  proves a single match is safe on your footage.
- Watch `max_crops_per_frame`, refresh intervals, and end-to-end FPS at the
  maximum zone count.

## UI and simulator follow-ups

- Settings/live overlay code that draws tables from `scene.get_tables()`
  should draw application-configured regions instead for live engine scenes.
- The simple stream generator remains a simulator and may still emit legacy
  `VTable` objects for UI testing; do not use it as evidence of the production
  engine contract.
- Staff markers should key live identity by `VStaff.get_staff_id()` and fall
  back to `track_id` only for unresolved/non-staff people.
- Any persisted staff activity should store `staff_id`, zone, capture
  timestamps, and evidence track IDs; do not persist a temporary `track_id`
  as the employee key.

## Failure behavior to expect

- If OSNet fails at runtime, scenes continue with cached or `unknown`
  identities. Occupancy should not treat missing scenes or unknown people as
  proof of vacancy/customer status.
- If the configured model/gallery is incompatible at startup, engine
  construction fails fast so the misconfiguration is visible.
- If ReID is disabled, every person remains `unknown` unless an injected
  identifier is supplied.
- A newly enrolled employee may remain unknown/non-staff until a valid crop
  is scheduled and temporally confirmed; use `identity_updated_at` for support
  diagnostics.

## Acceptance checklist for the application team

- [ ] Remove `detect_table_occupancy` from engine construction.
- [ ] Derive all table state in the application from person observations.
- [ ] Replace table-from-scene UI wiring with application-owned regions.
- [ ] Implement the `staff` / `non_staff` / `unknown` occupancy policy.
- [ ] Persist permanent `staff_id` separately from temporary `track_id`.
- [ ] Build the enrollment admin flow with optional zone/camera tags.
- [ ] Publish versioned gallery JSON using the runtime OSNet artifact.
- [ ] Wire atomic reload through the composition root or restart policy.
- [ ] Run shadow-mode accuracy and load validation before enabling staff
      exclusion in occupancy.
