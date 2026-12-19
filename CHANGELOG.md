# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [Unreleased]

## [0.2.1] - 2026-12-19

### Fixed

- `boxdraft live` now rejects `--camera 0` together with `--video` on Python
  3.10 to 3.12, where argparse let the pair through.

## [0.2.0] - 2026-12-19

### Added

- `boxdraft live`: show detections on a webcam or a video file, with the model
  running in the background on the newest frame. Keys save the frame the boxes
  belong to, pause detection or quit; saved frames form a run folder that
  `review` and `export` read. Options for camera index, model input size,
  auto-save, frame stride and a window-less mode.
- `live` extra (`pip install 'boxdraft[live]'`) that installs OpenCV.
- [docs/live.md](docs/live.md): building locate-anything.cpp on macOS, Linux
  and Windows, choosing a model, and the speed to expect.

## [0.1.0] - 2026-12-15

### Added

- `boxdraft label`: run LocateAnything-3B over a folder of images through
  locate-anything.cpp (`cli` or `capi` backend) or replay recorded detections,
  with a per-image cache keyed by model, decode mode and prompt.
- Class specs with synonyms (`car=car|truck`), class files, plural-tolerant
  label matching and `joint` / `per-class` prompt modes.
- Geometric filters: clamping, minimum size, maximum area and same-class
  duplicate removal, with drop counts per reason.
- `boxdraft export` to YOLO, COCO and Pascal VOC with a stable train/val split.
- `boxdraft review`: a self-contained HTML page to inspect boxes and flag images.
- `boxdraft stats` and `boxdraft prompt`.
- The run stops at once when the model cannot be loaded.

[Unreleased]: https://github.com/victorbarrera1/boxdraft/compare/v0.2.1...HEAD
[0.2.1]: https://github.com/victorbarrera1/boxdraft/compare/v0.2.0...v0.2.1
[0.2.0]: https://github.com/victorbarrera1/boxdraft/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/victorbarrera1/boxdraft/releases/tag/v0.1.0
