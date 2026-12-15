"""Detection records and parsing of locate-anything.cpp output.

Both ``locate-anything-cli detect`` and the C API (``la_capi_locate_*``) emit::

    {"detections": [{"label": "person", "box": [x1, y1, x2, y2]}, ...]}

with boxes in pixels of the original image. The model gives no confidence
score, so detection order (the order the model emitted them) is preserved.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Any

Box = tuple[float, float, float, float]


class DetectionFormatError(ValueError):
    """Raised when backend output does not match the expected JSON shape."""


@dataclass(frozen=True)
class Detection:
    label: str
    box: Box  # x1, y1, x2, y2 in pixels

    def to_json(self) -> dict[str, Any]:
        return {"label": self.label, "box": [round(v, 3) for v in self.box]}


def parse_detections(payload: str | bytes | dict[str, Any]) -> list[Detection]:
    """Parse the JSON emitted by locate-anything.cpp into detections."""
    if isinstance(payload, (str, bytes)):
        try:
            payload = json.loads(payload)
        except json.JSONDecodeError as exc:
            raise DetectionFormatError(f"output is not valid JSON: {exc}") from exc
    if not isinstance(payload, dict) or not isinstance(payload.get("detections"), list):
        raise DetectionFormatError('expected an object with a "detections" list')

    out: list[Detection] = []
    for i, item in enumerate(payload["detections"]):
        if not isinstance(item, dict):
            raise DetectionFormatError(f"detection {i} is not an object")
        label, box = item.get("label"), item.get("box")
        if not isinstance(label, str):
            raise DetectionFormatError(f"detection {i} has no string label")
        if (
            not isinstance(box, list)
            or len(box) != 4
            or not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in box)
            or not all(math.isfinite(v) for v in box)
        ):
            raise DetectionFormatError(f"detection {i} box must be 4 finite numbers")
        out.append(Detection(label, tuple(float(v) for v in box)))  # type: ignore[arg-type]
    return out
