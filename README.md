# boxdraft

**Draft object-detection datasets from a text prompt, locally.**

[![CI](https://github.com/victorbarrera1/boxdraft/actions/workflows/ci.yml/badge.svg)](https://github.com/victorbarrera1/boxdraft/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)

<p align="center">
  <img src="docs/demo.gif" width="90%" alt="boxdraft labels two images from the prompt 'person, bottle', exports a YOLO dataset and prints per-class counts">
</p>

boxdraft turns a folder of images and a list of class names into a labeled
detection dataset (YOLO, COCO or Pascal VOC) using NVIDIA's open-vocabulary
detector [LocateAnything-3B](https://huggingface.co/nvidia/LocateAnything-3B),
run on your own machine through
[locate-anything.cpp](https://github.com/mudler/locate-anything.cpp), the
C++/ggml port by the LocalAI team. No cloud API, no PyTorch, no GPU required.

The labels are **drafts**: a 3B vision-language model is good, not perfect, and
it gives no confidence scores. boxdraft is built around that fact. It caches
every model answer, lets you change classes and filters without re-running the
model, reports which labels it could not map, and writes a review page where you
flag images to fix before you train.

A typical use is bootstrapping a small, fast detector (for example a YOLO model
for a camera or a phone) for classes no public dataset covers, without labeling
thousands of boxes by hand.

## How it works

```
images/ ──► LocateAnything-3B ──► raw answers ──► class map ──► filters ──► labels.json ──► YOLO / COCO / VOC
            (CLI or C API)        (cached per      (synonyms,    (clamp, tiny,              └► review.html
                                   image)           plurals)      whole-image, duplicates)
```

1. For each image boxdraft sends the prompt format the model was trained on,
   `Locate all the instances that matches the following description: person</c>car.`
2. The model answers with labeled boxes in pixels. boxdraft stores the raw
   answer under `<run>/raw/`, keyed by the model file, decode mode and prompt.
3. Labels are mapped to your classes (with synonyms and simple plurals),
   boxes are cleaned, and the result goes to `<run>/labels.json`.
4. `export` writes a dataset; `review` writes an HTML page; `stats` summarizes.

## Install

boxdraft needs Python 3.10+ and a build of locate-anything.cpp.

```sh
pip install git+https://github.com/victorbarrera1/boxdraft
# with the webcam mode: pip install 'boxdraft[live] @ git+https://github.com/victorbarrera1/boxdraft'
```

Build locate-anything.cpp and download a model, following
[its README](https://github.com/mudler/locate-anything.cpp#build):

```sh
git clone --recursive https://github.com/mudler/locate-anything.cpp
cd locate-anything.cpp
cmake -B build -DLA_SHARED=ON -DLA_BUILD_CLI=ON && cmake --build build -j
# then download a GGUF, e.g. locate-anything-q8_0.gguf (box-identical to f32)
# from https://huggingface.co/mudler/locate-anything.cpp-gguf
```

Point boxdraft at the build once, or pass the paths as flags:

```sh
export LOCATE_ANYTHING_MODEL=/models/locate-anything-q8_0.gguf
export LOCATE_ANYTHING_CLI=/path/to/locate-anything.cpp/build/examples/cli/locate-anything-cli
export LOCATE_ANYTHING_LIB=/path/to/locate-anything.cpp/build/liblocate_anything.so
```

## Quick start

```sh
# 1. detect (slow the first time, cached afterwards)
boxdraft label photos/ --out run --classes "person, forklift, pallet, safety vest=safety vest|hi-vis vest"

# 2. look at what you got
boxdraft stats run
boxdraft review run          # open run/review.html, flag wrong images (F key)

# 3. tighten filters without re-running the model (uses the cache)
boxdraft label photos/ --out run --classes "..." --min-size 8 --max-area 0.9

# 4. write a dataset
boxdraft export run --format yolo --val-frac 0.2
yolo train data=run/yolo/data.yaml model=yolo11n.pt   # or any YOLO/COCO/VOC trainer
```

`boxdraft prompt --classes "..."` prints the exact prompt that will be sent.

## Live mode (webcam)

```sh
pip install 'boxdraft[live]'      # adds OpenCV
boxdraft live --classes "person, cup, phone=cell phone|phone"
```

`boxdraft live` shows your camera with the boxes LocateAnything-3B finds for your classes.
Press `s` to save the frame the boxes belong to, space to pause, `q` to quit. Saved frames
form a run folder (`boxdraft-live/` by default), so `boxdraft review boxdraft-live` and
`boxdraft export boxdraft-live --format yolo` work as usual. `--video clip.mp4` reads a
file instead of the camera, and `--auto-save` keeps every frame the model finishes.

It is not real time: the model takes seconds per frame on a CPU, so the picture keeps
moving while the newest frame is detected in the background. It uses the `capi` backend
by default, which keeps the model loaded between frames.
[docs/live.md](docs/live.md) walks through building the engine on macOS, Linux and
Windows, choosing a model and the speed to expect.

## Classes

`--classes` takes a comma-separated list; `--classes-file` takes one entry per
line (`#` starts a comment). An entry is a class name, optionally followed by
`=` and the phrases to ask the model for, separated by `|`:

```
person
vehicle=car|truck|van|bus     # four phrases, one class
traffic light
```

Every phrase goes into the prompt and any label the model returns for a phrase
(or for the class name, in any case, with simple plurals) maps to that class.
Labels that match nothing are counted under *unmatched* in `stats` and on the
review page, so you can add them as synonyms.

## Backends

| `--backend` | Runs | When to use |
| --- | --- | --- |
| `cli` (default) | `locate-anything-cli detect` per image | simplest; nothing to link |
| `capi` | `liblocate_anything` through its C API (ctypes) | large folders: the model loads once and stays in memory |
| `replay` | recorded `<image stem>.json` files in the CLI's output format | relabel results produced on another machine, tests, demos |

`--mode hybrid|slow|fast` and `--threads N` are passed to the engine. If the
model fails to load, boxdraft stops at once instead of failing every image.

## Prompt modes

- `joint` (default): one prompt with every phrase, one model call per image.
- `per-class`: one prompt per class. Slower, but each box takes its class from
  the prompt instead of the model's label text, and recall on crowded scenes
  can improve because each call asks for fewer things.

## Filters

LocateAnything has no confidence scores, so filtering is geometric:

| flag | default | effect |
| --- | --- | --- |
| `--min-size` | `2` | drop boxes whose shorter side is under N pixels |
| `--max-area` | `1.0` | drop boxes covering more than this share of the image |
| `--dedupe-iou` | `0.9` | drop same-class boxes overlapping an earlier box above this IoU |

Boxes are always clamped to the image. Drop counts per reason are kept in
`labels.json` and shown by `stats`.

## Run folder

```
run/
├── raw/<relative path>.json   # cached model answers (one file per image)
├── labels.json                # draft labels, classes, prompts, filters, errors
├── review.html                # review page (after `boxdraft review`)
└── yolo/ | coco/ | voc/       # exports (after `boxdraft export`)
```

Images that fail (unreadable file, engine error) are recorded with their error
and skipped by exports; the rest of the run continues (`--fail-fast` stops).

## Export formats

| format | layout |
| --- | --- |
| `yolo` | `images/{train,val}/`, `labels/{train,val}/*.txt` (normalized cx cy w h), `data.yaml` |
| `coco` | `images/{train,val}/`, `annotations/instances_{train,val}.json` (category ids start at 1) |
| `voc` | `images/{train,val}/`, `Annotations/*.xml`, `ImageSets/Main/{train,val}.txt` |

`--val-frac` splits by a hash of each file path, so the split is stable across
runs. Images in subfolders get flattened names (`street/bus.png` becomes
`street__bus.png`). Images are copied, or symlinked with `--link`.

## Limitations

- **Review before training.** In the demo the model labels cans and a bucket as
  "bottle". Open-vocabulary detectors confuse similar objects, miss small or
  crowded ones and sometimes box the whole image. boxdraft makes the mistakes
  easy to find; it does not remove them.
- **No scores.** You cannot threshold by confidence; use the filters, synonyms
  and `per-class` mode instead.
- **EXIF orientation.** The engine reads stored pixels and ignores EXIF
  rotation. boxdraft keeps boxes in that orientation and warns about rotated
  images, because trainers that auto-rotate would misplace those boxes. Rotate
  such photos before labeling.
- **Speed.** Expect seconds per image on a CPU (see the
  [upstream benchmarks](https://github.com/mudler/locate-anything.cpp/blob/main/benchmarks/BENCHMARK.md));
  the cache makes every later step instant.
- **Model license.** locate-anything.cpp is MIT; the LocateAnything-3B weights
  are NVIDIA's, under their own license. Check the
  [model card](https://huggingface.co/nvidia/LocateAnything-3B) before using
  generated labels commercially.

## Development

```sh
pip install -e '.[dev]'
pytest
ruff check . && ruff format --check .
```

The tests need no model. They use a fake CLI and a fake C library (compiled
on the fly) with the same interface as the real ones, plus real
LocateAnything-3B detections recorded by the locate-anything.cpp project (see
[`tests/data/recorded/NOTICE.md`](tests/data/recorded/NOTICE.md)). To also test
against a real build:

```sh
BOXDRAFT_REAL_CLI=/path/to/locate-anything-cli BOXDRAFT_REAL_LIB=/path/to/liblocate_anything.so pytest
```

See [CONTRIBUTING.md](CONTRIBUTING.md).

## Acknowledgements

- [locate-anything.cpp](https://github.com/mudler/locate-anything.cpp) by Ettore
  Di Giacinto, Richard Palethorpe and the LocalAI team (MIT).
- [LocateAnything-3B](https://huggingface.co/nvidia/LocateAnything-3B) by NVIDIA.
- Demo images are COCO images bundled with the locate-anything.cpp benchmarks.

## License

MIT. See [LICENSE](LICENSE).
