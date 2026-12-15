"""Write draft labels as YOLO, COCO or Pascal VOC datasets."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape

FORMATS = ("yolo", "coco", "voc")


class ExportError(RuntimeError):
    pass


@dataclass
class ExportResult:
    images: int = 0
    boxes: int = 0
    skipped: int = 0
    splits: dict[str, int] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


def split_of(rel: str, val_frac: float) -> str:
    """Deterministic train/val split from the file path (stable across runs)."""
    if val_frac <= 0:
        return "train"
    bucket = int(hashlib.sha256(rel.encode("utf-8")).hexdigest()[:8], 16) / 0xFFFFFFFF
    return "val" if bucket < val_frac else "train"


def flat_name(rel: str) -> str:
    return rel.replace("/", "__")


def _place(src: Path, dst: Path, link: bool) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    if link:
        os.symlink(src.resolve(), dst)
    else:
        shutil.copy2(src, dst)


def _prepare(dest: Path, overwrite: bool) -> None:
    if dest.exists() and any(dest.iterdir()) and not overwrite:
        raise ExportError(f"{dest} is not empty; pass --overwrite to write into it")
    dest.mkdir(parents=True, exist_ok=True)


def _usable(labels: dict[str, Any], result: ExportResult) -> list[dict[str, Any]]:
    images = []
    source = Path(labels["source"])
    for img in labels["images"]:
        if img.get("error"):
            result.skipped += 1
            continue
        if not (source / img["file"]).is_file():
            result.skipped += 1
            result.warnings.append(f"{img['file']}: image no longer exists, skipped")
            continue
        if img.get("exif_rotated"):
            result.warnings.append(
                f"{img['file']}: has an EXIF rotation; boxes are in stored-pixel orientation, "
                "so tools that auto-rotate images will misplace them"
            )
        images.append(img)
    return images


def export(
    labels: dict[str, Any],
    dest: Path,
    fmt: str,
    *,
    val_frac: float = 0.0,
    link: bool = False,
    overwrite: bool = False,
) -> ExportResult:
    if fmt not in FORMATS:
        raise ExportError(f"unknown format {fmt!r}; use one of {', '.join(FORMATS)}")
    if not 0 <= val_frac < 1:
        raise ExportError("--val-frac must be in [0, 1)")
    result = ExportResult()
    images = _usable(labels, result)
    stems: dict[str, str] = {}
    for img in images:
        stem = Path(flat_name(img["file"])).stem
        if stem in stems:
            raise ExportError(
                f"{stems[stem]} and {img['file']} would get the same label file; rename one"
            )
        stems[stem] = img["file"]
    _prepare(dest, overwrite)
    names = [c["name"] for c in labels["classes"]]
    source = Path(labels["source"])
    by_split: dict[str, list[dict[str, Any]]] = {}
    for img in images:
        by_split.setdefault(split_of(img["file"], val_frac), []).append(img)
        _place(
            source / img["file"],
            dest / "images" / split_of(img["file"], val_frac) / flat_name(img["file"]),
            link,
        )
        result.images += 1
        result.boxes += len(img["boxes"])
    result.splits = {k: len(v) for k, v in sorted(by_split.items())}
    {"yolo": _yolo, "coco": _coco, "voc": _voc}[fmt](by_split, names, dest)
    return result


def _yolo(by_split: dict[str, list[dict[str, Any]]], names: list[str], dest: Path) -> None:
    for split, images in by_split.items():
        for img in images:
            w, h = img["width"], img["height"]
            lines = []
            for b in img["boxes"]:
                x1, y1, x2, y2 = b["box"]
                lines.append(
                    f"{b['class']} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} "
                    f"{(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}"
                )
            path = dest / "labels" / split / (Path(flat_name(img["file"])).stem + ".txt")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("".join(line + "\n" for line in lines), encoding="utf-8")
    val = "images/val" if "val" in by_split else "images/train"
    yaml = [f"path: {json.dumps(str(dest.resolve()))}", "train: images/train", f"val: {val}"]
    yaml.append("names:")
    yaml += [f"  {i}: {json.dumps(n)}" for i, n in enumerate(names)]
    (dest / "data.yaml").write_text("\n".join(yaml) + "\n", encoding="utf-8")


def _coco(by_split: dict[str, list[dict[str, Any]]], names: list[str], dest: Path) -> None:
    categories = [{"id": i + 1, "name": n, "supercategory": "object"} for i, n in enumerate(names)]
    for split, images in by_split.items():
        coco_images, annotations = [], []
        for image_id, img in enumerate(images, 1):
            coco_images.append(
                {
                    "id": image_id,
                    "file_name": flat_name(img["file"]),
                    "width": img["width"],
                    "height": img["height"],
                }
            )
            for b in img["boxes"]:
                x1, y1, x2, y2 = b["box"]
                w, h = round(x2 - x1, 3), round(y2 - y1, 3)
                annotations.append(
                    {
                        "id": len(annotations) + 1,
                        "image_id": image_id,
                        "category_id": b["class"] + 1,
                        "bbox": [x1, y1, w, h],
                        "area": round(w * h, 3),
                        "iscrowd": 0,
                    }
                )
        path = dest / "annotations" / f"instances_{split}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "info": {"description": "Draft labels generated by boxdraft (review before use)"},
            "images": coco_images,
            "annotations": annotations,
            "categories": categories,
        }
        path.write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")


def _voc(by_split: dict[str, list[dict[str, Any]]], names: list[str], dest: Path) -> None:
    (dest / "Annotations").mkdir(parents=True, exist_ok=True)
    (dest / "ImageSets" / "Main").mkdir(parents=True, exist_ok=True)
    for split, images in by_split.items():
        ids = []
        for img in images:
            name = flat_name(img["file"])
            stem = Path(name).stem
            ids.append(stem)
            objects = "".join(
                "  <object>\n"
                f"    <name>{escape(names[b['class']])}</name>\n"
                "    <pose>Unspecified</pose>\n    <truncated>0</truncated>\n"
                "    <difficult>0</difficult>\n"
                "    <bndbox>"
                f"<xmin>{b['box'][0]:.1f}</xmin><ymin>{b['box'][1]:.1f}</ymin>"
                f"<xmax>{b['box'][2]:.1f}</xmax><ymax>{b['box'][3]:.1f}</ymax>"
                "</bndbox>\n  </object>\n"
                for b in img["boxes"]
            )
            xml = (
                "<annotation>\n"
                f"  <folder>images/{split}</folder>\n"
                f"  <filename>{escape(name)}</filename>\n"
                f"  <size><width>{img['width']}</width><height>{img['height']}</height>"
                "<depth>3</depth></size>\n"
                f"{objects}</annotation>\n"
            )
            (dest / "Annotations" / f"{stem}.xml").write_text(xml, encoding="utf-8")
        (dest / "ImageSets" / "Main" / f"{split}.txt").write_text(
            "".join(i + "\n" for i in ids), encoding="utf-8"
        )
