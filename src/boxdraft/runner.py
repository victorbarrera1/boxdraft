"""Run a backend over a folder of images and write draft labels.

Raw model output is cached per image under ``<out>/raw/``, keyed by the backend
identity (model file, decode mode) and the prompts. Re-running with the same
model and classes only re-applies the class map and filters, which takes
seconds instead of re-running a 3B model; changing the model, mode or classes
re-runs detection for that image.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from PIL import Image

from . import __version__
from .backends import Backend, BackendError, FatalBackendError
from .classes import ClassMap, build_prompt
from .detections import Detection, DetectionFormatError, parse_detections
from .postprocess import Filters, clean

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tga"}  # what stb_image in the engine decodes
LABELS_FILE = "labels.json"
PROMPT_MODES = ("joint", "per-class")
EXIF_ORIENTATION = 0x0112


@dataclass
class Summary:
    images: int = 0
    cached: int = 0
    detected: int = 0
    failed: int = 0
    boxes: int = 0
    errors: list[str] = field(default_factory=list)


def find_images(src: Path, exclude: Path | None = None) -> list[Path]:
    if src.is_file():
        return [src]
    if not src.is_dir():
        raise FileNotFoundError(f"no such file or directory: {src}")
    excluded = exclude.resolve() if exclude else None
    found = []
    for path in src.rglob("*"):
        if path.suffix.lower() not in IMAGE_EXTS or not path.is_file():
            continue
        if excluded and excluded in path.resolve().parents:
            continue
        found.append(path)
    return sorted(found, key=lambda p: p.relative_to(src).as_posix())


def plan_prompts(classmap: ClassMap, prompt_mode: str) -> list[tuple[str, int | None]]:
    """Prompts to run per image, each with the class it is forced to (per-class mode)."""
    if prompt_mode == "joint":
        return [(build_prompt(classmap.phrases()), None)]
    if prompt_mode == "per-class":
        return [(build_prompt(list(c.phrases)), i) for i, c in enumerate(classmap.classes)]
    raise ValueError(f"unknown prompt mode {prompt_mode!r}")


def fingerprint(identity: str, prompts: list[tuple[str, int | None]]) -> str:
    blob = json.dumps([identity, prompts], sort_keys=True).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:16]


def _image_info(path: Path) -> tuple[int, int, bool]:
    with Image.open(path) as im:
        orientation = im.getexif().get(EXIF_ORIENTATION, 1)
        return im.width, im.height, orientation not in (1, None)


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def _load_cached(path: Path, fp: str) -> list[dict[str, Any]] | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if data.get("fingerprint") != fp:
        return None
    try:
        for run in data["runs"]:
            parse_detections({"detections": run["detections"]})
    except (KeyError, TypeError, DetectionFormatError):
        return None
    return data["runs"]


def label_image(
    runs: list[dict[str, Any]], classmap: ClassMap, width: int, height: int, filters: Filters
) -> dict[str, Any]:
    assigned: list[tuple[int, tuple[float, float, float, float]]] = []
    unmatched: list[str] = []
    for run in runs:
        for det in parse_detections({"detections": run["detections"]}):
            cls = run["class"] if run["class"] is not None else classmap.match(det.label)
            if cls is None:
                unmatched.append(det.label)
            else:
                assigned.append((cls, det.box))
    kept, dropped = clean(assigned, width, height, filters)
    return {
        "boxes": [{"class": c, "box": [round(v, 3) for v in b]} for c, b in kept],
        "unmatched": unmatched,
        "dropped": dropped,
    }


def run(
    src: Path,
    out: Path,
    classmap: ClassMap,
    backend: Backend,
    *,
    prompt_mode: str = "joint",
    filters: Filters | None = None,
    fail_fast: bool = False,
    limit: int | None = None,
    progress: Callable[[str], None] | None = None,
) -> Summary:
    filters = filters or Filters()
    prompts = plan_prompts(classmap, prompt_mode)
    fp = fingerprint(backend.identity(), prompts)
    root = src if src.is_dir() else src.parent
    images = find_images(src, exclude=out)[:limit]
    summary = Summary(images=len(images))
    records = []
    say = progress or (lambda _msg: None)

    for n, path in enumerate(images, 1):
        rel = path.relative_to(root).as_posix()
        rec: dict[str, Any] = {"file": rel, "error": None}
        records.append(rec)
        try:
            width, height, rotated = _image_info(path)
        except OSError as exc:
            rec["error"] = f"cannot read image: {exc}"
            summary.failed += 1
            summary.errors.append(f"{rel}: {rec['error']}")
            say(f"[{n}/{len(images)}] {rel}: unreadable image")
            if fail_fast:
                break
            continue
        rec.update(width=width, height=height, exif_rotated=rotated)

        raw_path = out / "raw" / f"{rel}.json"
        runs = _load_cached(raw_path, fp)
        if runs is not None:
            summary.cached += 1
        else:
            try:
                runs = []
                for prompt, forced in prompts:
                    dets: list[Detection] = backend.detect(path, prompt)
                    runs.append(
                        {
                            "prompt": prompt,
                            "class": forced,
                            "detections": [d.to_json() for d in dets],
                        }
                    )
            except FatalBackendError:
                raise
            except BackendError as exc:
                rec["error"] = str(exc)
                summary.failed += 1
                summary.errors.append(f"{rel}: {exc}")
                say(f"[{n}/{len(images)}] {rel}: failed")
                if fail_fast:
                    break
                continue
            _write_json(raw_path, {"image": rel, "fingerprint": fp, "runs": runs})
            summary.detected += 1

        rec.update(label_image(runs, classmap, width, height, filters))
        summary.boxes += len(rec["boxes"])
        say(f"[{n}/{len(images)}] {rel}: {len(rec['boxes'])} boxes")

    _write_json(
        out / LABELS_FILE,
        {
            "format": "boxdraft-labels/1",
            "tool": f"boxdraft {__version__}",
            "source": str(root.resolve()),
            "backend": backend.identity(),
            "prompt_mode": prompt_mode,
            "prompts": [p for p, _ in prompts],
            "classes": classmap.to_json(),
            "filters": filters.to_json(),
            "images": records,
        },
    )
    return summary


def load_labels(out: Path) -> dict[str, Any]:
    path = out / LABELS_FILE if out.is_dir() else out
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"{path} not found; run `boxdraft label` first") from exc
    if data.get("format") != "boxdraft-labels/1":
        raise ValueError(f"{path} is not a boxdraft labels file")
    return data
