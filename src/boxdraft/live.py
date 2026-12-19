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
import threading
import time
from collections.abc import Callable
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
WINDOW = "boxdraft live"
KEYS_HELP = "s save   space pause   q quit"
MAX_WINDOW = 1280
# Distinct BGR colors, one per class (cycled).
PALETTE = [
    (56, 56, 255),
    (151, 157, 255),
    (31, 112, 255),
    (29, 178, 255),
    (49, 210, 207),
    (10, 249, 72),
    (23, 204, 146),
    (134, 219, 61),
    (211, 188, 0),
    (255, 149, 0),
    (255, 55, 82),
    (236, 24, 203),
]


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


def draw(cv2: Any, image: Any, result: Result | None, names: list[str], status: list[str]) -> Any:
    """Copy of ``image`` with the result's boxes, class names and a status bar."""
    canvas = image.copy()
    height, width = canvas.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    if result is not None and not result.error:
        src_h, src_w = result.frame.shape[:2]
        sx, sy = width / src_w, height / src_h
        for b in result.boxes:
            color = PALETTE[b["class"] % len(PALETTE)]
            x1, y1, x2, y2 = b["box"]
            p1 = (round(x1 * sx), round(y1 * sy))
            p2 = (round(x2 * sx), round(y2 * sy))
            cv2.rectangle(canvas, p1, p2, color, 2)
            text = names[b["class"]]
            (tw, th), base = cv2.getTextSize(text, font, 0.5, 1)
            top = max(p1[1] - th - base - 2, 0)
            cv2.rectangle(canvas, (p1[0], top), (p1[0] + tw + 4, top + th + base + 2), color, -1)
            cv2.putText(canvas, text, (p1[0] + 2, top + th + 1), font, 0.5, (0, 0, 0), 1)
    line_h = 20
    bar_top = height - line_h * len(status) - 6
    if status:
        cv2.rectangle(canvas, (0, bar_top), (width, height), (0, 0, 0), -1)
    for i, line in enumerate(status):
        y = bar_top + line_h * (i + 1)
        cv2.putText(canvas, line, (6, y), font, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return canvas


class AsyncDetector:
    """Runs ``session.process`` on a background thread, always on the newest frame.

    Frames submitted while the model is busy replace each other, so the model never
    falls behind the camera; ``latest()`` returns the most recent finished result.
    """

    def __init__(self, session: LiveSession):
        self._session = session
        self._cond = threading.Condition()
        self._pending: Any = None
        self._result: Result | None = None
        self._stop = False
        self.busy = False
        self.fatal: BaseException | None = None
        self._thread = threading.Thread(target=self._loop, name="boxdraft-live", daemon=True)
        self._thread.start()

    def submit(self, frame: Any) -> None:
        with self._cond:
            self._pending = frame.copy()
            self._cond.notify()

    def latest(self) -> Result | None:
        with self._cond:
            if self.fatal is not None:
                raise self.fatal
            return self._result

    def _loop(self) -> None:
        while True:
            with self._cond:
                while self._pending is None and not self._stop:
                    self._cond.wait()
                if self._stop:
                    return
                frame, self._pending = self._pending, None
                self.busy = True
            try:
                result = self._session.process(frame)
            except BaseException as exc:  # surfaced to the UI thread by latest()
                with self._cond:
                    self.fatal = exc
                    self.busy = False
                return
            with self._cond:
                self._result = result
                self.busy = False

    def close(self, timeout: float = 1.0) -> None:
        with self._cond:
            self._stop = True
            self._cond.notify()
        self._thread.join(timeout)


@dataclass
class LiveSummary:
    results: int = 0
    failed: int = 0
    saved: list[Path] = field(default_factory=list)


def _open_source(cv2: Any, source: int | str) -> Any:
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        if isinstance(source, int):
            raise LiveError(
                f"could not open camera {source}. Check that no other app is using it; "
                "on macOS allow camera access for your terminal in System Settings > "
                "Privacy & Security > Camera, then try again (or try --camera 1)"
            )
        raise LiveError(f"could not open video {source}")
    return cap


def run_live(
    session: LiveSession,
    source: int | str,
    *,
    window: bool = True,
    auto_save: bool = False,
    stride: int = 1,
    max_results: int | None = None,
    say: Callable[[str], None] | None = None,
) -> LiveSummary:
    """Show detections on a camera (``int``) or a video file (path).

    With a camera the model runs in the background on the newest frame. A video file
    is read frame by frame instead: every ``stride``-th frame goes through the model
    and the file waits for it, so results do not depend on how fast the machine is.
    Keys in the window: ``s`` saves the frame the boxes belong to, space pauses
    detection, ``q`` or Esc quits.
    """
    cv2 = session.cv2
    say = say or (lambda _msg: None)
    camera = isinstance(source, int)
    cap = _open_source(cv2, source)
    summary = LiveSummary()
    detector = AsyncDetector(session) if camera else None
    shown: Result | None = None
    paused = False
    index = 0
    classes = ", ".join(session.names)
    if window:
        # Resizable, without the toolbar some OpenCV builds add.
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL | getattr(cv2, "WINDOW_GUI_NORMAL", 0))
    sized = False

    def handle(result: Result) -> None:
        summary.results += 1
        if result.error:
            summary.failed += 1
        say(f"[{summary.results}] {result.summary(session.names)}")
        if auto_save and not result.error:
            summary.saved.append(session.save(result))

    try:
        while max_results is None or summary.results < max_results:
            ok, image = cap.read()
            if not ok:
                if camera:
                    raise LiveError("the camera stopped sending frames")
                break
            if camera:
                assert detector is not None
                if not paused:
                    detector.submit(image)
                latest = detector.latest()
                if latest is not None and latest is not shown:
                    handle(latest)
                    shown = latest
            else:
                index += 1
                if (index - 1) % max(stride, 1):
                    continue
                shown = session.process(image)
                handle(shown)
            if not window:
                continue
            status = [f"{classes} | saved {session.saved}"]
            if paused:
                status[0] += " | paused"
            elif shown is None:
                status[0] += " | running the model on the first frame..."
            elif shown.error:
                status[0] += f" | error: {shown.error}"[:120]
            else:
                age = time.monotonic() - shown.finished
                status[0] += f" | {shown.seconds:.1f} s per frame, boxes from {age:.0f} s ago"
            status.append(KEYS_HELP)
            canvas = draw(cv2, image if camera else shown.frame, shown, session.names, status)
            if not sized:  # open at the frame's size, at most MAX_WINDOW on the long side
                height, width = canvas.shape[:2]
                fit = min(1.0, MAX_WINDOW / max(width, height))
                cv2.resizeWindow(WINDOW, round(width * fit), round(height * fit))
                sized = True
            cv2.imshow(WINDOW, canvas)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord(" "):
                paused = not paused
            elif key == ord("s"):
                if shown is not None and not shown.error:
                    path = session.save(shown)
                    summary.saved.append(path)
                    say(f"saved {path}")
                else:
                    say("nothing to save yet")
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        cap.release()
        if detector is not None:
            detector.close()
        if window:
            cv2.destroyAllWindows()
    return summary
