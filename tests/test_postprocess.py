import pytest

from boxdraft.postprocess import Filters, clamp, clean, iou


def test_clamp_and_order():
    assert clamp((-5, 10, 120, 50), 100, 40) == (0, 10, 100, 40)
    assert clamp((50, 30, 10, 5), 100, 100) == (10, 5, 50, 30)


def test_iou():
    assert iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1
    assert iou((0, 0, 10, 10), (10, 10, 20, 20)) == 0
    assert iou((0, 0, 10, 10), (5, 0, 15, 10)) == pytest.approx(1 / 3)
    assert iou((0, 0, 0, 0), (0, 0, 0, 0)) == 0


def test_clean_drops_by_reason():
    boxes = [
        (0, (10, 10, 50, 50)),
        (0, (10.5, 10, 50, 50.5)),  # duplicate of the first
        (1, (10, 10, 50, 50)),  # same box, other class: kept
        (0, (60, 60, 61, 90)),  # 1 px wide: tiny
        (0, (0, 0, 100, 100)),  # whole image
    ]
    kept, dropped = clean(boxes, 100, 100, Filters(min_size=2, max_area=0.9, dedupe_iou=0.9))
    assert kept == [(0, (10, 10, 50, 50)), (1, (10, 10, 50, 50))]
    assert dropped == {"tiny": 1, "too_large": 1, "duplicate": 1}


def test_defaults_keep_whole_image_boxes_and_near_neighbours():
    kept, _ = clean([(0, (0, 0, 100, 100)), (0, (0, 0, 60, 100))], 100, 100, Filters())
    assert len(kept) == 2


def test_box_outside_image_is_dropped():
    kept, dropped = clean([(0, (200, 200, 300, 300))], 100, 100, Filters())
    assert kept == [] and dropped["tiny"] == 1
