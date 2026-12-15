import json
import xml.etree.ElementTree as ET

import pytest
from PIL import Image

from boxdraft.backends import ReplayBackend
from boxdraft.classes import parse_class_spec
from boxdraft.exporters import ExportError, export, flat_name, split_of
from boxdraft.runner import load_labels, run

CLASSES = parse_class_spec("person, bus, bottle, bowl, skateboard")


@pytest.fixture
def labels(dataset, recorded, tmp_path):
    run(dataset, tmp_path / "run", CLASSES, ReplayBackend(recorded))
    return load_labels(tmp_path / "run")


def _first_bus_box(labels):
    img = next(i for i in labels["images"] if i["file"] == "street/bus.png")
    return img, img["boxes"][1]


def test_yolo(labels, tmp_path):
    dest = tmp_path / "yolo"
    result = export(labels, dest, "yolo")
    assert (result.images, result.boxes, result.splits) == (3, 32, {"train": 3})
    lines = (dest / "labels/train/street__bus.txt").read_text().splitlines()
    assert len(lines) == 6
    img, box = _first_bus_box(labels)
    cls, cx, cy, w, h = lines[1].split()
    x1, y1, x2, y2 = box["box"]
    assert int(cls) == 0
    assert float(cx) * img["width"] == pytest.approx((x1 + x2) / 2, abs=0.01)
    assert float(h) * img["height"] == pytest.approx(y2 - y1, abs=0.01)
    assert (dest / "images/train/street__bus.png").is_file()
    yaml = (dest / "data.yaml").read_text()
    assert "val: images/train" in yaml and '  4: "skateboard"' in yaml


def test_coco(labels, tmp_path):
    dest = tmp_path / "coco"
    export(labels, dest, "coco")
    data = json.loads((dest / "annotations/instances_train.json").read_text())
    assert [c["name"] for c in data["categories"]] == CLASSES.names
    assert len(data["images"]) == 3 and len(data["annotations"]) == 32
    ids = {a["id"] for a in data["annotations"]}
    assert len(ids) == 32
    img, box = _first_bus_box(labels)
    coco_img = next(i for i in data["images"] if i["file_name"] == "street__bus.png")
    anns = [a for a in data["annotations"] if a["image_id"] == coco_img["id"]]
    x1, y1, x2, y2 = box["box"]
    assert anns[1]["bbox"] == pytest.approx([x1, y1, x2 - x1, y2 - y1], abs=0.001)
    assert anns[1]["category_id"] == 1


def test_voc(labels, tmp_path):
    dest = tmp_path / "voc"
    export(labels, dest, "voc")
    root = ET.parse(dest / "Annotations/coco_kitchen.xml").getroot()
    assert root.findtext("filename") == "coco_kitchen.jpg"
    assert root.findtext("size/width") == "644"
    objs = root.findall("object")
    assert len(objs) == 9 and {o.findtext("name") for o in objs} == {"bottle"}
    assert (dest / "ImageSets/Main/train.txt").read_text().split() == [
        "coco_kitchen",
        "coco_skater",
        "street__bus",
    ]


def test_val_split_is_deterministic():
    files = [f"img_{i}.jpg" for i in range(1000)]
    a = [split_of(f, 0.2) for f in files]
    assert a == [split_of(f, 0.2) for f in files]
    assert 150 < a.count("val") < 250
    assert {split_of(f, 0) for f in files} == {"train"}


def test_val_split_in_yolo(labels, tmp_path):
    result = export(labels, tmp_path / "y", "yolo", val_frac=0.5)
    assert sum(result.splits.values()) == 3
    yaml = (tmp_path / "y/data.yaml").read_text()
    if "val" in result.splits:
        assert "val: images/val" in yaml


def test_overwrite_guard_and_link(labels, tmp_path):
    dest = tmp_path / "out"
    export(labels, dest, "yolo", link=True)
    assert (dest / "images/train/coco_skater.png").is_symlink()
    with pytest.raises(ExportError, match="not empty"):
        export(labels, dest, "yolo")
    export(labels, dest, "yolo", overwrite=True)
    assert not (dest / "images/train/coco_skater.png").is_symlink()


def test_skips_failed_and_missing_images(labels, tmp_path):
    labels["images"][0]["error"] = "boom"
    (tmp_path / "images" / "coco_skater.png").unlink()
    result = export(labels, tmp_path / "e", "coco")
    assert result.images == 1 and result.skipped == 2
    assert any("no longer exists" in w for w in result.warnings)


def test_exif_warning(labels, tmp_path):
    labels["images"][0]["exif_rotated"] = True
    result = export(labels, tmp_path / "w", "yolo")
    assert any("EXIF" in w for w in result.warnings)


def test_name_collision(tmp_path, recorded):
    src = tmp_path / "imgs"
    src.mkdir()
    Image.new("RGB", (644, 504)).save(src / "coco_skater.png")
    Image.new("RGB", (644, 504)).save(src / "coco_skater.jpg")
    run(src, tmp_path / "r", CLASSES, ReplayBackend(recorded))
    with pytest.raises(ExportError, match="same label file"):
        export(load_labels(tmp_path / "r"), tmp_path / "x", "yolo")


def test_bad_arguments(labels, tmp_path):
    with pytest.raises(ExportError):
        export(labels, tmp_path / "a", "kitti")
    with pytest.raises(ExportError):
        export(labels, tmp_path / "a", "yolo", val_frac=1.0)
    assert flat_name("a/b/c.jpg") == "a__b__c.jpg"
