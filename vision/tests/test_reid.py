import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

VISION_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(VISION_DIR))

from contracts import StaffIdentificationRequest, TrackedPerson  # noqa: E402
from reid import (  # noqa: E402
    GalleryTemplateRecord,
    OSNetEmbedder,
    OSNetStaffIdentifier,
    StaffGallery,
)


class FakeEmbedder:
    model_name = "fake-osnet"
    preprocessing_version = "fake-v1"

    def embed_crops(self, crops):
        vectors = []
        for crop in crops:
            value = float(np.asarray(crop).reshape(-1)[0])
            if value >= 200:
                vectors.append([1.0, 0.0])
            elif value >= 100:
                vectors.append([math.sqrt(0.5), math.sqrt(0.5)])
            else:
                vectors.append([0.0, 1.0])
        return np.asarray(vectors, dtype=np.float32)


def crop(value, height=80, width=40):
    return np.full((height, width, 3), value, dtype=np.uint8)


def person(track_id, image):
    return TrackedPerson(
        track_id=track_id,
        bbox=(0.0, 0.0, 40.0, 80.0),
        confidence=0.95,
        crop=image,
    )


def basic_gallery():
    return StaffGallery.from_records(
        [
            GalleryTemplateRecord("ST-001", [1.0, 0.0], "dining", "cam-1"),
            GalleryTemplateRecord("ST-001", [0.8, 0.2], "terrace", "cam-3"),
            GalleryTemplateRecord("ST-002", [0.0, 1.0]),
        ],
        revision="rev-1",
        model_id="fake-osnet",
        preprocessing_version="fake-v1",
    )


def test_gallery_prefers_zone_templates_and_applies_global_fallback_penalty():
    gallery = basic_gallery()

    local = gallery.search([0.8, 0.2], zone_id="terrace", camera_id="cam-3")
    assert local is not None
    assert local.staff_id == "ST-001"
    assert local.is_local
    assert local.matched_zone_id == "terrace"

    # ST-002 has no dining-local template, so its global template remains
    # available, subject to the configured cross-camera penalty.
    result = gallery.search(
        [0.0, 1.0],
        zone_id="dining",
        camera_id="cam-1",
        global_fallback_penalty=0.03,
    )
    assert result is not None
    assert result.staff_id == "ST-002"
    assert not result.is_local
    assert result.similarity == pytest.approx(0.97)


def test_gallery_loads_multi_zone_json(tmp_path):
    path = tmp_path / "gallery.json"
    path.write_text(
        json.dumps(
            {
                "revision": "rev-json",
                "model_id": "fake-osnet",
                "preprocessing_version": "fake-v1",
                "employees": [
                    {
                        "staff_id": "ST-001",
                        "templates": [
                            {
                                "embedding": [1, 0],
                                "zone_id": "dining",
                                "camera_id": "cam-1",
                            },
                            {
                                "embedding": [0.8, 0.2],
                                "zone_id": "terrace",
                                "camera_id": "cam-3",
                            },
                        ],
                    },
                    {
                        "staff_id": "ST-002",
                        "templates": [{"embedding": [0, 1]}],
                    },
                ],
            }
        ),
        encoding="utf-8",
    )

    gallery = StaffGallery.from_json(path)
    assert gallery.revision == "rev-json"
    assert gallery.staff_ids == ("ST-001", "ST-002")
    assert gallery.template_zone_ids == ("dining", "terrace", None)


def test_identifier_matches_unavailable_and_ambiguous_crops():
    identifier = OSNetStaffIdentifier(
        FakeEmbedder(),
        basic_gallery(),
        model_id="fake-osnet",
        preprocessing_version="fake-v1",
        match_threshold=0.5,
        margin_threshold=0.05,
    )
    request = StaffIdentificationRequest(
        zone_id="dining",
        timestamp=10.0,
        people=[
            person(1, crop(255)),
            person(2, crop(128)),
            person(3, crop(255, height=20, width=20)),
        ],
    )

    observations = identifier(request)
    by_track = {item.track_id: item for item in observations}
    assert by_track[1].decision == "match"
    assert by_track[1].staff_id == "ST-001"
    assert by_track[2].decision == "no_match"
    assert by_track[2].staff_id is None
    assert by_track[3].decision == "indeterminate"


def test_gallery_reload_is_atomic_and_rejects_incompatible_model():
    identifier = OSNetStaffIdentifier(
        FakeEmbedder(),
        basic_gallery(),
        model_id="fake-osnet",
        preprocessing_version="fake-v1",
    )
    assert identifier.gallery.revision == "rev-1"

    incompatible = StaffGallery.from_records(
        [GalleryTemplateRecord("ST-001", [1.0, 0.0])],
        revision="bad",
        model_id="other-model",
        preprocessing_version="fake-v1",
    )
    with pytest.raises(ValueError):
        identifier.update_gallery(incompatible)
    assert identifier.gallery.revision == "rev-1"

    replacement = StaffGallery.from_records(
        [GalleryTemplateRecord("ST-003", [0.0, 1.0], "dining", "cam-1")],
        revision="rev-2",
        model_id="fake-osnet",
        preprocessing_version="fake-v1",
    )
    identifier.update_gallery(replacement)
    assert identifier.gallery.revision == "rev-2"
    assert identifier.gallery.staff_ids == ("ST-003",)


def test_osnet_preprocess_shape_and_finiteness():
    embedder = OSNetEmbedder(model_name="osnet_x1_0")
    processed = embedder._preprocess(np.zeros((10, 20, 3), dtype=np.uint8))
    assert processed.shape == (3, 256, 128)
    assert np.isfinite(processed).all()


def fake_torch(monkeypatch, checkpoint, model_keys=("conv.weight", "classifier.weight")):
    """Install minimal torch/torchreid stand-ins and record what gets built."""

    built = {}

    class Model:
        def state_dict(self):
            return {key: np.zeros(2) for key in model_keys}

        def load_state_dict(self, state, strict):
            built["loaded"] = sorted(state)

        def to(self, device):
            return self

        def eval(self):
            return self

        def parameters(self):
            return []

    def build_model(name, **kwargs):
        built.update(kwargs)
        return Model()

    torch = SimpleNamespace(
        load=lambda path, **kwargs: checkpoint,
        cuda=SimpleNamespace(is_available=lambda: False),
    )
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "torchreid", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "torchreid.models", SimpleNamespace(build_model=build_model))
    return built


def test_osnet_refuses_to_load_without_a_reid_checkpoint(monkeypatch):
    built = fake_torch(monkeypatch, {})
    with pytest.raises(ValueError, match="model_path is required"):
        OSNetEmbedder(device="cpu")._load_model()
    assert not built


def test_osnet_never_requests_pretrained_downloads(monkeypatch):
    checkpoint = {"conv.weight": np.ones(2), "classifier.weight": np.ones(2)}
    built = fake_torch(monkeypatch, checkpoint)
    OSNetEmbedder(model_path="reid.pth", device="cpu")._load_model()
    assert built["pretrained"] is False


@pytest.mark.parametrize(
    "checkpoint",
    [
        {},
        {"wrong.weight": np.ones(2)},
        {"conv.weight": np.ones(3)},
        {"classifier.weight": np.ones(2)},
    ],
)
def test_osnet_rejects_checkpoint_that_leaves_backbone_unloaded(monkeypatch, checkpoint):
    built = fake_torch(monkeypatch, checkpoint)
    with pytest.raises(ValueError, match="does not fit"):
        OSNetEmbedder(model_path="bad.pth", device="cpu")._load_model()
    assert "loaded" not in built


def test_osnet_accepts_wrapped_checkpoint_with_other_classifier_size(monkeypatch):
    checkpoint = {
        "state_dict": {"module.conv.weight": np.ones(2), "module.classifier.weight": np.ones(9)}
    }
    built = fake_torch(
        monkeypatch,
        checkpoint,
        model_keys=("conv.weight", "bn.num_batches_tracked", "classifier.weight"),
    )
    OSNetEmbedder(model_path="ok.pth", device="cpu")._load_model()
    assert built["loaded"] == ["conv.weight"]
