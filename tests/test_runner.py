import json

import pytest
from PIL import Image

from boxdraft.backends import ReplayBackend
from boxdraft.classes import parse_class_spec
from boxdraft.postprocess import Filters
from boxdraft.runner import find_images, fingerprint, load_labels, plan_prompts, run

CLASSES = parse_class_spec("person, bus, bottle, bowl, skateboard")


class Counting:
    """Wraps a backend and records every call."""

    def __init__(self, inner, ident="test-model"):
        self.inner, self.ident, self.calls = inner, ident, []

    def identity(self):
        return self.ident

    def detect(self, image, prompt):
        self.calls.append((image.name, prompt))
        return self.inner.detect(image, prompt)

    def close(self):
        pass


def test_find_images_recursive_sorted_and_excludes_output(dataset):
    out = dataset / "out"
    (out / "raw").mkdir(parents=True)
    Image.new("RGB", (4, 4)).save(out / "raw" / "skip.png")
    names = [p.relative_to(dataset).as_posix() for p in find_images(dataset, exclude=out)]
    assert names == ["coco_kitchen.jpg", "coco_skater.png", "street/bus.png"]


def test_run_with_recorded_detections(dataset, recorded, tmp_path):
    out = tmp_path / "out"
    backend = Counting(ReplayBackend(recorded))
    summary = run(dataset, out, CLASSES, backend)
    assert (summary.images, summary.detected, summary.failed) == (3, 3, 0)
    assert summary.boxes == 6 + 9 + 17
    labels = load_labels(out)
    kitchen = next(i for i in labels["images"] if i["file"] == "coco_kitchen.jpg")
    assert kitchen["width"] == 644 and kitchen["height"] == 448
    assert {b["class"] for b in kitchen["boxes"]} == {2}  # the recording has bottles only
    assert labels["prompts"] == [
        "Locate all the instances that matches the following description: "
        "person</c>bus</c>bottle</c>bowl</c>skateboard."
    ]
    assert (out / "raw" / "street" / "bus.png.json").is_file()


def test_second_run_uses_cache(dataset, recorded, tmp_path):
    out = tmp_path / "out"
    run(dataset, out, CLASSES, Counting(ReplayBackend(recorded)))
    again = Counting(ReplayBackend(recorded))
    summary = run(dataset, out, CLASSES, again, filters=Filters(min_size=30))
    assert again.calls == [] and summary.cached == 3
    assert summary.boxes < 32  # new filters applied to cached output


def test_cache_invalidated_by_new_classes_or_model(dataset, recorded, tmp_path):
    out = tmp_path / "out"
    run(dataset, out, CLASSES, Counting(ReplayBackend(recorded)))
    other_model = Counting(ReplayBackend(recorded), ident="other-model")
    run(dataset, out, CLASSES, other_model)
    assert len(other_model.calls) == 3
    fewer = Counting(ReplayBackend(recorded), ident="other-model")
    summary = run(dataset, out, parse_class_spec("person"), fewer)
    assert len(fewer.calls) == 3
    assert summary.boxes == 6 + 17
    kitchen = next(i for i in load_labels(out)["images"] if i["file"] == "coco_kitchen.jpg")
    assert kitchen["boxes"] == [] and kitchen["unmatched"].count("bottle") > 0


def test_per_class_prompts(dataset, recorded, tmp_path):
    backend = Counting(ReplayBackend(recorded))
    run(
        dataset,
        tmp_path / "out",
        parse_class_spec("person, vehicle=bus|car"),
        backend,
        prompt_mode="per-class",
    )
    prompts = sorted({p for _, p in backend.calls})
    assert prompts == [
        "Locate all the instances that matches the following description: bus</c>car.",
        "Locate all the instances that matches the following description: person.",
    ]
    assert len(backend.calls) == 6


def test_errors_are_recorded_and_not_cached(dataset, recorded, tmp_path):
    (dataset / "corrupt.png").write_bytes(b"not a png")
    Image.new("RGB", (10, 10)).save(dataset / "unrecorded.png")
    out = tmp_path / "out"
    summary = run(dataset, out, CLASSES, ReplayBackend(recorded))
    assert summary.failed == 2 and summary.detected == 3
    errors = {i["file"]: i["error"] for i in load_labels(out)["images"] if i["error"]}
    assert "cannot read image" in errors["corrupt.png"]
    assert "no recorded detections" in errors["unrecorded.png"]
    assert not (out / "raw" / "unrecorded.png.json").exists()


def test_fail_fast_stops(dataset, recorded, tmp_path):
    (dataset / "a_corrupt.png").write_bytes(b"x")
    summary = run(dataset, tmp_path / "out", CLASSES, ReplayBackend(recorded), fail_fast=True)
    assert summary.failed == 1 and summary.detected == 0


def test_limit_and_single_file(dataset, recorded, tmp_path):
    assert run(dataset, tmp_path / "a", CLASSES, ReplayBackend(recorded), limit=1).images == 1
    single = run(dataset / "coco_skater.png", tmp_path / "b", CLASSES, ReplayBackend(recorded))
    assert single.boxes == 17
    assert load_labels(tmp_path / "b")["images"][0]["file"] == "coco_skater.png"


def test_exif_rotation_is_flagged(tmp_path, recorded):
    src = tmp_path / "imgs"
    src.mkdir()
    exif = Image.Exif()
    exif[0x0112] = 6
    Image.new("RGB", (644, 504)).save(src / "coco_skater.jpg", exif=exif)
    run(src, tmp_path / "out", CLASSES, ReplayBackend(recorded))
    assert load_labels(tmp_path / "out")["images"][0]["exif_rotated"] is True


def test_corrupt_cache_is_ignored(dataset, recorded, tmp_path):
    out = tmp_path / "out"
    run(dataset, out, CLASSES, Counting(ReplayBackend(recorded)))
    (out / "raw" / "coco_skater.png.json").write_text("{broken")
    again = Counting(ReplayBackend(recorded))
    run(dataset, out, CLASSES, again)
    assert [c[0] for c in again.calls] == ["coco_skater.png"]


def test_fingerprint_and_plan():
    p = plan_prompts(CLASSES, "joint")
    assert fingerprint("a", p) != fingerprint("b", p)
    with pytest.raises(ValueError):
        plan_prompts(CLASSES, "random")


def test_load_labels_errors(tmp_path):
    with pytest.raises(FileNotFoundError, match="boxdraft label"):
        load_labels(tmp_path)
    (tmp_path / "labels.json").write_text(json.dumps({"format": "other"}))
    with pytest.raises(ValueError):
        load_labels(tmp_path)


def test_fatal_error_stops_run(dataset, tmp_path):
    from boxdraft.backends import FatalBackendError

    class Broken:
        def identity(self):
            return "broken"

        def detect(self, image, prompt):
            raise FatalBackendError("model did not load")

        def close(self):
            pass

    with pytest.raises(FatalBackendError):
        run(dataset, tmp_path / "out", CLASSES, Broken())
