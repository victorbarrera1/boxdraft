"""Live mode: run LocateAnything on a webcam (or a video file) and draw the boxes.

The model takes seconds per frame on a CPU, so with a camera the picture keeps
moving while a background thread works on the newest frame, and the boxes are
redrawn each time a result comes back. Saving a frame stores the frame the
boxes belong to, plus its boxes, in a run folder that ``boxdraft review`` and
``boxdraft export`` read like the output of ``boxdraft label``.

OpenCV is only needed here, so it is imported lazily (``pip install 'boxdraft[live]'``).
"""

from __future__ import annotations

import tempfile
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from . import __version__
from .backends import Backend, BackendError, FatalBackendError
from .classes import ClassMap
from .postprocess import Filters
from .runner import LABELS_FILE, _write_json, label_image, load_labels, plan_prompts

JPEG_QUALITY = 95


class LiveError(RuntimeError):
    """Raised when live mode cannot start or keep going (no OpenCV, no camera...)."""


def require_cv2() -> Any:
    try:
        import cv2
    except ImportError as exc:
        raise LiveError(
            "live mode needs OpenCV: pip install 'boxdraft[live]' (or opencv-python)"
        ) from exc
    return cv2


def model_size(width: int, height: int, max_side: int) -> tuple[int, int, float]:
    """Size of the copy sent to the model, and the scale from frame to that copy."""
    if max_side <= 0 or max(width, height) <= max_side:
        return width, height, 1.0
    scale = max_side / max(width, height)
    return max(1, round(width * scale)), max(1, round(height * scale)), scale


@dataclass
class Result:
    """Detections for one frame, in that frame's pixels."""

    frame: Any  # BGR image (numpy array) the boxes belong to
    boxes: list[dict[str, Any]]
    unmatched: list[str]
    dropped: dict[str, int]
    seconds: float
    finished: float = field(default_factory=time.monotonic)
    error: str | None = None

    def summary(self, names: list[str]) -> str:
        if self.error:
            return f"error: {self.error}"
        counts: dict[str, int] = {}
        for b in self.boxes:
            counts[names[b["class"]]] = counts.get(names[b["class"]], 0) + 1
        found = ", ".join(f"{n} x{c}" if c > 1 else n for n, c in counts.items()) or "nothing"
        return f"{self.seconds:.1f} s, {len(self.boxes)} boxes: {found}"


class LiveSession:
    """Runs the model on single frames and saves frames with their boxes."""

    def __init__(
        self,
        backend: Backend,
        classmap: ClassMap,
        out: Path,
        *,
        prompt_mode: str = "joint",
        filters: Filters | None = None,
        max_side: int = 512,
    ):
        self.cv2 = require_cv2()
        self.backend = backend
        self.classmap = classmap
        self.out = Path(out)
        self.prompt_mode = prompt_mode
        self.prompts = plan_prompts(classmap, prompt_mode)
        self.filters = filters or Filters()
        self.max_side = max_side
        self.images_dir = self.out / "images"
        self.records = self._existing_records()
        self.saved = 0

    @property
    def names(self) -> list[str]:
        return self.classmap.names

    def _existing_records(self) -> list[dict[str, Any]]:
        """Keep adding to an earlier live session saved in the same folder."""
        if not (self.out / LABELS_FILE).exists():
            return []
        data = load_labels(self.out)
        same_folder = Path(data.get("source", "")) == self.images_dir.resolve()
        if not data.get("live") or not same_folder:
            raise LiveError(f"{self.out} already holds other labels; pick another --out")
        if data.get("classes") != self.classmap.to_json():
            raise LiveError(
                f"{self.out} was saved with other classes "
                f"({', '.join(c['name'] for c in data['classes'])}); pick another --out"
            )
        return list(data["images"])

    def process(self, frame: Any) -> Result:
        """Run every prompt on one frame. Backend errors come back in ``Result.error``."""
        cv2 = self.cv2
        height, width = frame.shape[:2]
        new_w, new_h, scale = model_size(width, height, self.max_side)
        small = frame if scale == 1.0 else cv2.resize(frame, (new_w, new_h), cv2.INTER_AREA)
        start = time.monotonic()
        runs = []
        try:
            with tempfile.TemporaryDirectory(prefix="boxdraft-live-") as tmp:
                path = Path(tmp) / "frame.jpg"
                if not cv2.imwrite(str(path), small, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY]):
                    raise BackendError("could not encode the frame as JPEG")
                for prompt, forced in self.prompts:
                    dets = self.backend.detect(path, prompt)
                    runs.append(
                        {
                            "prompt": prompt,
                            "class": forced,
                            "detections": [
                                {"label": d.label, "box": [v / scale for v in d.box]} for d in dets
                            ],
                        }
                    )
        except FatalBackendError:
            raise
        except BackendError as exc:
            return Result(frame, [], [], {}, time.monotonic() - start, error=str(exc))
        labeled = label_image(runs, self.classmap, width, height, self.filters)
        return Result(
            frame,
            labeled["boxes"],
            labeled["unmatched"],
            labeled["dropped"],
            time.monotonic() - start,
        )

    def save(self, result: Result) -> Path:
        """Save the frame a result belongs to and add it to ``labels.json``."""
        if result.error:
            raise LiveError("cannot save a frame whose detection failed")
        self.images_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        n = len(self.records) + 1
        path = self.images_dir / f"live-{stamp}-{n:04d}.jpg"
        while path.exists():
            n += 1
            path = self.images_dir / f"live-{stamp}-{n:04d}.jpg"
        params = [self.cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY]
        if not self.cv2.imwrite(str(path), result.frame, params):
            raise LiveError(f"could not write {path}")
        height, width = result.frame.shape[:2]
        self.records.append(
            {
                "file": path.name,
                "error": None,
                "width": width,
                "height": height,
                "exif_rotated": False,
                "boxes": result.boxes,
                "unmatched": result.unmatched,
                "dropped": result.dropped,
            }
        )
        self._write_labels()
        self.saved += 1
        return path

    def _write_labels(self) -> None:
        _write_json(
            self.out / LABELS_FILE,
            {
                "format": "boxdraft-labels/1",
                "tool": f"boxdraft {__version__}",
                "source": str(self.images_dir.resolve()),
                "backend": self.backend.identity(),
                "live": True,
                "max_side": self.max_side,
                "prompt_mode": self.prompt_mode,
                "prompts": [p for p, _ in self.prompts],
                "classes": self.classmap.to_json(),
                "filters": self.filters.to_json(),
                "images": self.records,
            },
        )
