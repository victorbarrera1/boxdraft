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


def test_draw_puts_boxes_and_status_on_a_copy(tmp_path):
    from boxdraft.live import PALETTE, draw

    session = LiveSession(FakeBackend(), parse_class_spec("person"), tmp_path / "run", max_side=0)
    image = frame(value=90)
    result = session.process(image)
    canvas = draw(cv2, image, result, session.names, ["status line"])
    assert (image == 90).all(), "the camera frame itself stays untouched"
    assert tuple(canvas[100, 10]) == PALETTE[0]  # left edge of the box
    assert (canvas[478, 300:600] == 0).all()  # black status bar
    assert canvas[455:480, 0:200].max() == 255  # with white text
    assert (canvas[300, 300] == 90).all()  # outside the box


def test_draw_rescales_boxes_to_a_different_display_size(tmp_path):
    from boxdraft.live import PALETTE, draw

    session = LiveSession(FakeBackend(), parse_class_spec("person"), tmp_path / "run", max_side=0)
    result = session.process(frame(640, 480))
    canvas = draw(cv2, frame(320, 240), result, session.names, [])
    assert tuple(canvas[50, 5]) == PALETTE[0]


def test_draw_skips_failed_results(tmp_path):
    from boxdraft.live import draw

    session = LiveSession(
        FakeBackend(error=BackendError("x")), parse_class_spec("person"), tmp_path / "run"
    )
    canvas = draw(cv2, frame(), session.process(frame()), session.names, [])
    assert (canvas == 90).all()


class SlowBackend(FakeBackend):
    """Blocks in detect() until released, to check which frame the worker picks."""

    def __init__(self):
        super().__init__()
        import threading

        self.release = threading.Event()
        self.started = threading.Event()
        self.seen = []

    def detect(self, image, prompt):
        self.seen.append(int(cv2.imread(str(image))[0, 0, 0]))
        self.started.set()
        self.release.wait(5)
        self.release.clear()
        return super().detect(image, prompt)


def wait_for(cond, timeout=5.0):
    import time

    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(0.01)
    return False


def test_async_detector_skips_to_the_newest_frame(tmp_path):
    from boxdraft.live import AsyncDetector

    backend = SlowBackend()
    session = LiveSession(backend, parse_class_spec("person"), tmp_path / "run", max_side=0)
    det = AsyncDetector(session)
    try:
        det.submit(frame(value=10))
        assert backend.started.wait(5)
        assert det.busy and det.latest() is None
        det.submit(frame(value=100))  # replaced before the worker gets to it
        det.submit(frame(value=200))
        backend.release.set()
        assert wait_for(lambda: det.latest() is not None)
        backend.release.set()
        assert wait_for(lambda: len(backend.seen) == 2 and not det.busy)
        assert backend.seen == [10, 200]
        assert int(det.latest().frame[0, 0, 0]) == 200
    finally:
        backend.release.set()
        det.close()


def test_async_detector_raises_fatal_errors_on_the_ui_thread(tmp_path):
    from boxdraft.live import AsyncDetector

    session = LiveSession(
        FakeBackend(error=FatalBackendError("no model")), parse_class_spec("person"), tmp_path
    )
    det = AsyncDetector(session)
    det.submit(frame())
    assert wait_for(lambda: det.fatal is not None)
    with pytest.raises(FatalBackendError):
        det.latest()
    det.close()


def write_video(path, values, size=(320, 240)):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, size)
    assert writer.isOpened()
    for v in values:
        writer.write(frame(*size, value=v))
    writer.release()
    return path


class GuiStub:
    """Real OpenCV with the window functions replaced: records frames, plays back keys."""

    def __init__(self, keys=(), frames=None):
        self._keys = list(keys)
        self._frames = frames
        self.shown = []
        self.closed = False

    def __getattr__(self, name):
        return getattr(cv2, name)

    def namedWindow(self, *a):  # noqa: N802 - OpenCV's names
        pass

    def resizeWindow(self, name, width, height):  # noqa: N802
        self.size = (width, height)

    def imshow(self, name, image):
        self.shown.append(image)

    def waitKey(self, delay):  # noqa: N802
        key = self._keys.pop(0) if self._keys else None
        return ord(key) if key else -1

    def getWindowProperty(self, *a):  # noqa: N802
        return 1.0

    def destroyAllWindows(self):  # noqa: N802
        self.closed = True

    def VideoCapture(self, source):  # noqa: N802
        if self._frames is None:
            return cv2.VideoCapture(source)
        return FakeCamera(self._frames)


class FakeCamera:
    def __init__(self, frames):
        self.frames = frames
        self.released = False

    def isOpened(self):  # noqa: N802
        return True

    def read(self):
        import time

        time.sleep(0.005)
        return True, frame(320, 240, value=self.frames)

    def release(self):
        self.released = True


def test_video_file_headless_with_stride_and_auto_save(tmp_path):
    from boxdraft.live import run_live

    video = write_video(tmp_path / "clip.avi", [10, 40, 70, 100, 130, 160, 190])
    backend = FakeBackend()
    session = LiveSession(backend, parse_class_spec("person"), tmp_path / "run")
    lines = []
    summary = run_live(
        session, str(video), window=False, auto_save=True, stride=3, say=lines.append
    )
    assert summary.results == 3  # frames 1, 4 and 7
    assert len(summary.saved) == 3 and all(p.is_file() for p in summary.saved)
    assert len(load_labels(tmp_path / "run")["images"]) == 3
    assert lines[0].startswith("[1] ") and "1 boxes: person" in lines[0]


def test_video_max_results_stops_early(tmp_path):
    from boxdraft.live import run_live

    video = write_video(tmp_path / "clip.avi", [10] * 6)
    session = LiveSession(FakeBackend(), parse_class_spec("person"), tmp_path / "run")
    assert run_live(session, str(video), window=False, max_results=2).results == 2


def test_missing_video_or_camera_is_a_clear_error(tmp_path):
    from boxdraft.live import run_live

    session = LiveSession(FakeBackend(), parse_class_spec("person"), tmp_path / "run")
    with pytest.raises(LiveError, match="could not open video"):
        run_live(session, str(tmp_path / "nope.avi"), window=False)


def test_window_keys_save_pause_and_quit(tmp_path):
    from boxdraft.live import run_live

    video = write_video(tmp_path / "clip.avi", [10, 40, 70, 100])
    session = LiveSession(FakeBackend(), parse_class_spec("person"), tmp_path / "run")
    session.cv2 = gui = GuiStub(keys=["s", " ", "q"])
    lines = []
    summary = run_live(session, str(video), say=lines.append)
    assert summary.results == 3  # quit after the third frame
    assert len(summary.saved) == 1 and any(line.startswith("saved ") for line in lines)
    assert len(gui.shown) == 3 and gui.closed
    assert gui.shown[0].shape == (240, 320, 3)
    assert gui.size == (320, 240)  # the window opens at the frame's size


def test_camera_runs_in_the_background_and_quits(tmp_path):
    from boxdraft.live import run_live

    session = LiveSession(FakeBackend(), parse_class_spec("person"), tmp_path / "run")
    session.cv2 = GuiStub(frames=77)
    summary = run_live(session, 0, window=False, auto_save=True, max_results=2)
    assert summary.results == 2 and len(summary.saved) == 2
    assert int(cv2.imread(str(summary.saved[0]))[0, 0, 0]) in range(70, 85)


def test_camera_window_shows_live_frames_until_quit(tmp_path):
    from boxdraft.live import run_live

    session = LiveSession(FakeBackend(), parse_class_spec("person"), tmp_path / "run")
    session.cv2 = gui = GuiStub(keys=[None] * 5 + ["q"], frames=50)
    summary = run_live(session, 0)
    assert len(gui.shown) == 6 and gui.closed
    assert summary.saved == []
