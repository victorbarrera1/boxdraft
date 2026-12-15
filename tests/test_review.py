import json
import re

import pytest

from boxdraft.backends import ReplayBackend
from boxdraft.classes import parse_class_spec
from boxdraft.review import format_stats, stats, write_review
from boxdraft.runner import load_labels, run

CLASSES = parse_class_spec("person, bus, bottle, bowl, skateboard")


@pytest.fixture
def labels(dataset, recorded, tmp_path):
    (dataset / "corrupt.png").write_bytes(b"x")
    run(dataset, tmp_path / "run", parse_class_spec("person, bottle"), ReplayBackend(recorded))
    return load_labels(tmp_path / "run")


def test_stats(labels):
    s = stats(labels)
    assert s["per_class"] == {"person": 23, "bottle": 9}
    assert s["boxes"] == 32 and s["images"] == 4
    assert s["unmatched_labels"] == {}
    assert [e["file"] for e in s["errors"]] == ["corrupt.png"]
    text = format_stats(s)
    assert "4 images, 32 boxes" in text and "1 images failed" in text


def test_stats_reports_unmatched(dataset, recorded, tmp_path):
    run(dataset, tmp_path / "r", parse_class_spec("person"), ReplayBackend(recorded))
    s = stats(load_labels(tmp_path / "r"))
    assert s["unmatched_labels"] == {"bottle": 9}
    assert s["images_without_boxes"] == ["coco_kitchen.jpg"]
    assert "labels not in the class map: bottle (9)" in format_stats(s)


def test_review_page(labels, tmp_path):
    page = write_review(labels, tmp_path / "run" / "review.html")
    text = page.read_text(encoding="utf-8")
    match = re.search(r'<script id="data" type="application/json">(.*?)</script>', text, re.S)
    data = json.loads(match.group(1))
    assert data["classes"] == ["person", "bottle"]
    srcs = {i["file"]: i["src"] for i in data["images"]}
    assert srcs["street/bus.png"] == "../images/street/bus.png"
    assert (page.parent / srcs["street/bus.png"]).is_file()
    assert "__DATA__" not in text and "__TITLE__" not in text


def test_review_escapes_script_breakout(labels, tmp_path):
    labels["images"][1]["unmatched"] = ["</script><script>alert(1)</script>"]
    text = write_review(labels, tmp_path / "x.html").read_text(encoding="utf-8")
    assert "</script><script>alert(1)" not in text
