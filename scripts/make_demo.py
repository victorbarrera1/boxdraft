"""Render docs/demo.gif from a real boxdraft run.

Usage: python scripts/make_demo.py <run folder> <output gif>

It runs nothing itself: it draws the terminal output of the commands below
(captured by running them) and the draft boxes stored in <run>/labels.json.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

W, H = 960, 600
BG, FG, DIM, ACCENT = (24, 24, 27), (236, 236, 239), (150, 150, 160), (94, 234, 212)
COLORS = [(230, 25, 75), (60, 180, 75), (67, 99, 216), (245, 130, 49), (145, 30, 180)]
MONO = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"
SANS = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"


def font(path: str, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(path, size)


def terminal(lines: list[tuple[str, tuple[int, int, int]]], title: str) -> Image.Image:
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, W, 34], fill=(39, 39, 42))
    for i, c in enumerate([(255, 95, 86), (255, 189, 46), (39, 201, 63)]):
        d.ellipse([14 + i * 22, 11, 26 + i * 22, 23], fill=c)
    d.text((W // 2, 17), title, fill=DIM, font=font(SANS, 14), anchor="mm")
    f = font(MONO, 15)
    y = 50
    for text, color in lines:
        d.text((18, y), text, fill=color, font=f)
        y += 22
    return im


def wrap(cmd: str, width: int = 96) -> list[str]:
    out, line = [], "$ "
    for word in cmd.split(" "):
        if len(line) + len(word) > width:
            out.append(line + "\\")
            line = "    "
        line += word + " "
    return out + [line.rstrip()]


def boxes_frame(run: Path, labels: dict, img: dict, caption: str) -> Image.Image:
    src = Image.open(Path(labels["source"]) / img["file"]).convert("RGB")
    scale = min((W - 40) / src.width, (H - 90) / src.height)
    shown = src.resize((int(src.width * scale), int(src.height * scale)))
    im = Image.new("RGB", (W, H), BG)
    ox, oy = (W - shown.width) // 2, 20
    im.paste(shown, (ox, oy))
    d = ImageDraw.Draw(im)
    names = [c["name"] for c in labels["classes"]]
    f = font(SANS, 13)
    for b in img["boxes"]:
        x1, y1, x2, y2 = (v * scale for v in b["box"])
        c = COLORS[b["class"] % len(COLORS)]
        d.rectangle([ox + x1, oy + y1, ox + x2, oy + y2], outline=c, width=3)
        d.text(
            (ox + x1 + 3, oy + y1 + 2),
            names[b["class"]],
            fill=(255, 255, 255),
            font=f,
            stroke_width=2,
            stroke_fill=(0, 0, 0),
        )
    d.text((W // 2, H - 40), caption, fill=FG, font=font(SANS, 17), anchor="mm")
    d.text(
        (W // 2, H - 16),
        f"{img['file']} · {len(img['boxes'])} draft boxes",
        fill=DIM,
        font=font(SANS, 13),
        anchor="mm",
    )
    return im


def sh(cmd: list[str]) -> list[str]:
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return (proc.stderr + proc.stdout).strip().splitlines()


def main(run: Path, out: Path, images: Path, recorded: Path) -> None:
    frames: list[tuple[Image.Image, int]] = []
    label_cmd = [
        "boxdraft", "label", str(images), "--out", str(run), "--classes", "person, bottle",
        "--backend", "replay", "--replay-dir", str(recorded),
    ]  # fmt: skip
    shown = (
        f'boxdraft label {images.name}/ --classes "person, bottle" --out {run.name} '
        f"--backend replay --replay-dir recorded/"
    )
    lines: list[tuple[str, tuple[int, int, int]]] = []
    for part in wrap(shown):
        lines.append((part, ACCENT))
    frames.append((terminal(lines, "boxdraft"), 1400))
    for text in sh(label_cmd):
        lines.append((text.replace(str(run), run.name), FG))
        frames.append((terminal(lines, "boxdraft"), 350))
    frames[-1] = (frames[-1][0], 1500)

    lines.append(("", FG))
    lines.append((f"$ boxdraft export {run.name} --format yolo --overwrite", ACCENT))
    frames.append((terminal(lines, "boxdraft"), 700))
    for text in sh(["boxdraft", "export", str(run), "--format", "yolo", "--overwrite"]):
        lines.append((text.replace(str(run), run.name), FG))
    frames.append((terminal(lines, "boxdraft"), 1800))

    labels = json.loads((run / "labels.json").read_text(encoding="utf-8"))
    caption = "Draft boxes from LocateAnything-3B (recorded run), ready for review"
    for img in labels["images"]:
        frames.append((boxes_frame(run, labels, img, caption), 2200))

    lines = [(f"$ boxdraft stats {run.name}", ACCENT)]
    lines += [(t, FG) for t in sh(["boxdraft", "stats", str(run)])]
    lines += [("", FG), (f"$ head -3 {run.name}/yolo/labels/train/coco_skater.txt", ACCENT)]
    label_file = run / "yolo" / "labels" / "train" / "coco_skater.txt"
    lines += [(t, FG) for t in label_file.read_text().splitlines()[:3]]
    review = f"$ boxdraft review {run.name}   # open review.html, flag bad boxes"
    lines += [("", FG), (review, ACCENT)]
    frames.append((terminal(lines, "boxdraft"), 3500))

    first, *rest = [f for f, _ in frames]
    first.save(
        out,
        save_all=True,
        append_images=rest,
        duration=[ms for _, ms in frames],
        loop=0,
        optimize=True,
    )


if __name__ == "__main__":
    if len(sys.argv) != 5:
        sys.exit("usage: make_demo.py <run dir> <out.gif> <images dir> <recorded dir>")
    main(*(Path(a) for a in sys.argv[1:]))
