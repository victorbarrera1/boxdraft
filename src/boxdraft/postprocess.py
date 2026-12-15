"""Clean up raw model boxes before they become draft labels.

LocateAnything gives no confidence score, so filtering is geometric: clamp to
the image, drop degenerate/tiny/whole-image boxes, and remove near-duplicate
boxes of the same class (keeping the one the model emitted first).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

from .detections import Box


@dataclass(frozen=True)
class Filters:
    min_size: float = 2.0  # px, shorter side
    max_area: float = 1.0  # fraction of image area; 1.0 keeps everything
    dedupe_iou: float = 0.9  # same-class boxes overlapping more than this are duplicates

    def to_json(self) -> dict[str, float]:
        return asdict(self)


def clamp(box: Box, width: int, height: int) -> Box:
    x1, y1, x2, y2 = box
    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1
    return (
        min(max(x1, 0.0), width),
        min(max(y1, 0.0), height),
        min(max(x2, 0.0), width),
        min(max(y2, 0.0), height),
    )


def iou(a: Box, b: Box) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def clean(
    boxes: list[tuple[int, Box]], width: int, height: int, filters: Filters
) -> tuple[list[tuple[int, Box]], dict[str, int]]:
    """Filter ``(class_id, box)`` pairs. Returns kept pairs and drop counts by reason."""
    dropped = {"tiny": 0, "too_large": 0, "duplicate": 0}
    kept: list[tuple[int, Box]] = []
    image_area = float(width * height)
    for cls, raw in boxes:
        box = clamp(raw, width, height)
        w, h = box[2] - box[0], box[3] - box[1]
        if min(w, h) < max(filters.min_size, 1e-9):
            dropped["tiny"] += 1
            continue
        if image_area > 0 and (w * h) / image_area > filters.max_area:
            dropped["too_large"] += 1
            continue
        if any(c == cls and iou(box, k) > filters.dedupe_iou for c, k in kept):
            dropped["duplicate"] += 1
            continue
        kept.append((cls, box))
    return kept, dropped
