import json
from pathlib import Path

import pytest

from boxdraft.backends import BackendError, FatalBackendError, ReplayBackend
from boxdraft.classes import parse_class_spec
from boxdraft.detections import Detection
from boxdraft.exporters import export
from boxdraft.live import LiveError, LiveSession, model_size
from boxdraft.review import write_review
from boxdraft.runner import load_labels

cv2 = pytest.importorskip("cv2")
np = pytest.importorskip("numpy")


class FakeBackend:
    """Answers with fixed boxes in the pixels of the image it is given."""

    def __init__(self, dets=None, error=None):
        self.dets = dets if dets is not None else [Detection("person", (10.0, 20.0, 110.0, 220.0))]
        self.error = error
        self.calls = []

    def identity(self):
        return "fake"

    def detect(self, image, prompt):
        img = cv2.imread(str(image))
        assert img is not None, "the frame should reach the backend as a readable JPEG"
        self.calls.append({"prompt": prompt, "size": img.shape[1::-1]})
        if self.error:
            raise self.error
        return list(self.dets)

    def close(self):
        pass


def frame(width=640, height=480, value=90):
    return np.full((height, width, 3), value, dtype=np.uint8)


def test_model_size_keeps_aspect_ratio():
    assert model_size(640, 480, 512) == (512, 384, 0.8)
    assert model_size(480, 640, 512) == (384, 512, 0.8)
    assert model_size(320, 240, 512) == (320, 240, 1.0)
    assert model_size(1920, 1080, 0) == (1920, 1080, 1.0)


def test_process_sends_a_smaller_copy_and_scales_boxes_back(tmp_path):
    backend = FakeBackend()
    session = LiveSession(backend, parse_class_spec("person"), tmp_path / "run", max_side=320)
    result = session.process(frame(640, 480))
    assert backend.calls[0]["size"] == (320, 240)
    assert result.error is None
    assert result.boxes == [{"class": 0, "box": [20.0, 40.0, 220.0, 440.0]}]
    assert result.summary(session.names).endswith("1 boxes: person")


def test_process_maps_labels_and_reports_unmatched(tmp_path):
    dets = [
        Detection("cars", (0, 0, 50, 50)),
        Detection("truck", (100, 100, 200, 200)),
        Detection("dog", (10, 10, 30, 30)),
    ]
    session = LiveSession(
        FakeBackend(dets), parse_class_spec("car=car|truck"), tmp_path / "run", max_side=0
    )
    result = session.process(frame())
    assert [b["class"] for b in result.boxes] == [0, 0]
    assert result.unmatched == ["dog"]
    assert result.summary(session.names).endswith("2 boxes: car x2")


def test_per_class_mode_runs_one_prompt_per_class(tmp_path):
    backend = FakeBackend()
    session = LiveSession(
        backend, parse_class_spec("person, bottle"), tmp_path / "run", prompt_mode="per-class"
    )
    result = session.process(frame())
    assert len(backend.calls) == 2
    assert [b["class"] for b in result.boxes] == [0, 1]


def test_backend_error_is_reported_not_raised(tmp_path):
    session = LiveSession(
        FakeBackend(error=BackendError("boom")), parse_class_spec("person"), tmp_path / "run"
    )
    result = session.process(frame())
    assert result.error == "boom"
    assert result.boxes == []
    assert result.summary(session.names) == "error: boom"
    with pytest.raises(LiveError):
        session.save(result)


def test_fatal_backend_error_stops(tmp_path):
    session = LiveSession(
        FakeBackend(error=FatalBackendError("no model")), parse_class_spec("person"), tmp_path
    )
    with pytest.raises(FatalBackendError):
        session.process(frame())


def test_saved_frames_form_a_run_folder(tmp_path):
    out = tmp_path / "run"
    session = LiveSession(FakeBackend(), parse_class_spec("person"), out, max_side=0)
    first = session.save(session.process(frame()))
    second = session.save(session.process(frame(value=200)))
    assert first != second and first.is_file() and second.is_file()
    assert cv2.imread(str(first)).shape == (480, 640, 3)

    labels = load_labels(out)
    assert labels["live"] is True
    assert Path(labels["source"]) == (out / "images").resolve()
    assert [img["file"] for img in labels["images"]] == [first.name, second.name]
    assert labels["images"][0]["boxes"] == [{"class": 0, "box": [10.0, 20.0, 110.0, 220.0]}]

    result = export(labels, tmp_path / "yolo", "yolo")
    assert result.images == 2 and result.boxes == 2
    label_file = tmp_path / "yolo" / "labels" / "train" / first.with_suffix(".txt").name
    assert label_file.read_text().split()[0] == "0"
    assert write_review(labels, out / "review.html").is_file()


def test_a_later_session_adds_to_the_same_folder(tmp_path):
    out = tmp_path / "run"
    classes = parse_class_spec("person")
    LiveSession(FakeBackend(), classes, out).save(
        LiveSession(FakeBackend(), classes, out).process(frame())
    )
    again = LiveSession(FakeBackend(), classes, out)
    again.save(again.process(frame()))
    assert len(load_labels(out)["images"]) == 2


def test_refuses_a_folder_with_other_classes_or_labels(tmp_path):
    out = tmp_path / "run"
    session = LiveSession(FakeBackend(), parse_class_spec("person"), out)
    session.save(session.process(frame()))
    with pytest.raises(LiveError, match="other classes"):
        LiveSession(FakeBackend(), parse_class_spec("cat"), out)

    other = tmp_path / "label-run"
    other.mkdir()
    (other / "labels.json").write_text(
        json.dumps({"format": "boxdraft-labels/1", "source": "/x", "images": []})
    )
    with pytest.raises(LiveError, match="other labels"):
        LiveSession(FakeBackend(), parse_class_spec("person"), other)


def test_replay_backend_works_with_live_frames(tmp_path, recorded):
    """Frames reach the backend as frame.jpg, so a replay folder with frame.json works."""
    replay = tmp_path / "replay"
    replay.mkdir()
    (replay / "frame.json").write_text((recorded / "coco_skater.json").read_text())
    session = LiveSession(
        ReplayBackend(replay), parse_class_spec("person, skateboard"), tmp_path / "run", max_side=0
    )
    result = session.process(frame(644, 504))
    assert result.error is None
    assert {session.names[b["class"]] for b in result.boxes} >= {"person"}
