"""Summaries and a self-contained HTML page for reviewing draft labels."""

from __future__ import annotations

import html
import json
import os
from collections import Counter
from importlib.resources import files
from pathlib import Path
from typing import Any

PALETTE = [
    "#e6194b", "#3cb44b", "#4363d8", "#f58231", "#911eb4",
    "#42d4f4", "#f032e6", "#bfef45", "#469990", "#9a6324",
]  # fmt: skip


def stats(labels: dict[str, Any]) -> dict[str, Any]:
    names = [c["name"] for c in labels["classes"]]
    per_class: Counter[str] = Counter()
    unmatched: Counter[str] = Counter()
    dropped: Counter[str] = Counter()
    empty, errors, rotated = [], [], []
    for img in labels["images"]:
        if img.get("error"):
            errors.append({"file": img["file"], "error": img["error"]})
            continue
        if not img["boxes"]:
            empty.append(img["file"])
        if img.get("exif_rotated"):
            rotated.append(img["file"])
        per_class.update(names[b["class"]] for b in img["boxes"])
        unmatched.update(img["unmatched"])
        dropped.update(img["dropped"])
    return {
        "images": len(labels["images"]),
        "boxes": sum(per_class.values()),
        "per_class": {n: per_class.get(n, 0) for n in names},
        "images_without_boxes": empty,
        "unmatched_labels": dict(unmatched.most_common()),
        "dropped": dict(dropped),
        "exif_rotated": rotated,
        "errors": errors,
    }


def format_stats(s: dict[str, Any]) -> str:
    lines = [f"{s['images']} images, {s['boxes']} boxes"]
    width = max((len(n) for n in s["per_class"]), default=0)
    lines += [f"  {n:<{width}}  {c}" for n, c in s["per_class"].items()]
    if s["images_without_boxes"]:
        lines.append(f"{len(s['images_without_boxes'])} images have no boxes")
    if s["unmatched_labels"]:
        top = ", ".join(f"{k} ({v})" for k, v in list(s["unmatched_labels"].items())[:8])
        lines.append(f"labels not in the class map: {top}")
    if any(s["dropped"].values()):
        lines.append("dropped: " + ", ".join(f"{k} {v}" for k, v in s["dropped"].items() if v))
    if s["exif_rotated"]:
        lines.append(f"{len(s['exif_rotated'])} images carry an EXIF rotation (see README)")
    if s["errors"]:
        lines.append(f"{len(s['errors'])} images failed:")
        lines += [f"  {e['file']}: {e['error']}" for e in s["errors"][:10]]
    return "\n".join(lines)


def write_review(labels: dict[str, Any], html_path: Path) -> Path:
    html_path.parent.mkdir(parents=True, exist_ok=True)
    source = Path(labels["source"])
    base = html_path.parent.resolve()
    images = []
    for img in labels["images"]:
        src = Path(os.path.relpath(source / img["file"], base)).as_posix()
        images.append({**img, "src": src})
    payload = {
        "classes": [c["name"] for c in labels["classes"]],
        "colors": [PALETTE[i % len(PALETTE)] for i in range(len(labels["classes"]))],
        "images": images,
        "stats": stats(labels),
    }
    data = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")
    title = html.escape(f"boxdraft review: {source.name}")
    template = files("boxdraft").joinpath("review_template.html").read_text(encoding="utf-8")
    html_path.write_text(
        template.replace("__TITLE__", title).replace("__DATA__", data), encoding="utf-8"
    )
    return html_path
