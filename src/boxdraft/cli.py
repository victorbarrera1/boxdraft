"""Command line interface: ``boxdraft label | live | export | review | stats | prompt``."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__
from .backends import Backend, BackendError, make_backend
from .classes import ClassMap, ClassSpecError, load_class_file, parse_class_spec
from .exporters import FORMATS, ExportError, export
from .live import LiveError, LiveSession, require_cv2, run_live
from .postprocess import Filters
from .review import format_stats, stats, write_review
from .runner import PROMPT_MODES, load_labels, plan_prompts, run


def _classes(args: argparse.Namespace) -> ClassMap:
    if bool(args.classes) == bool(args.classes_file):
        raise ClassSpecError("give exactly one of --classes or --classes-file")
    return parse_class_spec(args.classes) if args.classes else load_class_file(args.classes_file)


def _add_class_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--classes", help='e.g. "person, car=car|truck, traffic light"')
    p.add_argument("--classes-file", help="one class per line, same syntax")
    p.add_argument(
        "--prompt-mode",
        choices=PROMPT_MODES,
        default="joint",
        help="one prompt with every class (default) or one prompt per class (slower, "
        "labels come from the prompt instead of the model's text)",
    )


def _add_backend_args(p: argparse.ArgumentParser, *, backend: str, mode: str) -> None:
    p.add_argument("--backend", choices=["cli", "capi", "replay"], default=backend)
    p.add_argument("--model", help="LocateAnything GGUF (or LOCATE_ANYTHING_MODEL)")
    p.add_argument("--cli-bin", help="locate-anything-cli path (or LOCATE_ANYTHING_CLI)")
    p.add_argument("--lib", help="liblocate_anything shared library (or LOCATE_ANYTHING_LIB)")
    p.add_argument("--replay-dir", help="folder of recorded <image stem>.json detections")
    p.add_argument("--mode", choices=["hybrid", "slow", "fast"], default=mode)
    p.add_argument("--threads", type=int, default=0, help="CPU threads, 0 = auto")
    p.add_argument("--timeout", type=float, help="seconds per image (cli backend)")


def _add_filter_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--min-size", type=float, default=2.0, help="drop boxes thinner than this (px)")
    p.add_argument(
        "--max-area", type=float, default=1.0, help="drop boxes covering more of the image"
    )
    p.add_argument(
        "--dedupe-iou", type=float, default=0.9, help="IoU above which same-class boxes merge"
    )


def _backend(args: argparse.Namespace) -> Backend:
    return make_backend(
        args.backend,
        model=args.model,
        mode=args.mode,
        threads=args.threads,
        cli_bin=args.cli_bin,
        lib=args.lib,
        replay_dir=args.replay_dir,
        timeout=args.timeout,
    )


def _filters(args: argparse.Namespace) -> Filters:
    return Filters(min_size=args.min_size, max_area=args.max_area, dedupe_iou=args.dedupe_iou)


def cmd_label(args: argparse.Namespace) -> int:
    classmap = _classes(args)
    backend = _backend(args)
    filters = _filters(args)
    progress = None if args.quiet else (lambda msg: print(msg, file=sys.stderr))
    try:
        summary = run(
            Path(args.source),
            Path(args.out),
            classmap,
            backend,
            prompt_mode=args.prompt_mode,
            filters=filters,
            fail_fast=args.fail_fast,
            limit=args.limit,
            progress=progress,
        )
    finally:
        backend.close()
    print(
        f"{summary.images} images: {summary.detected} detected, {summary.cached} from cache, "
        f"{summary.failed} failed; {summary.boxes} boxes -> {Path(args.out) / 'labels.json'}"
    )
    return 1 if summary.failed and args.fail_fast else 0


def cmd_live(args: argparse.Namespace) -> int:
    classmap = _classes(args)
    require_cv2()  # fail before loading a multi-GB model
    if args.backend == "cli":
        print(
            "warning: the cli backend reloads the model for every frame; "
            "--backend capi keeps it loaded and is much faster",
            file=sys.stderr,
        )
    say = (lambda msg: None) if args.quiet else (lambda msg: print(msg, file=sys.stderr))
    say("loading the model...")
    backend = _backend(args)
    out = Path(args.out)
    try:
        session = LiveSession(
            backend,
            classmap,
            out,
            prompt_mode=args.prompt_mode,
            filters=_filters(args),
            max_side=args.size,
        )
        source = args.video if args.video else args.camera
        summary = run_live(
            session,
            source,
            window=not args.no_window,
            auto_save=args.auto_save,
            stride=args.stride,
            max_results=args.max_frames,
            say=say,
        )
    finally:
        backend.close()
    print(
        f"{summary.results} frames detected ({summary.failed} failed), "
        f"{len(summary.saved)} saved -> {out / 'images'}"
    )
    if session.records:
        print(f"next: boxdraft review {out}   or   boxdraft export {out} --format yolo")
    return 0


def cmd_export(args: argparse.Namespace) -> int:
    labels = load_labels(Path(args.run))
    dest = Path(args.dest) if args.dest else Path(args.run) / args.format
    result = export(
        labels,
        dest,
        args.format,
        val_frac=args.val_frac,
        link=args.link,
        overwrite=args.overwrite,
    )
    for warning in result.warnings:
        print(f"warning: {warning}", file=sys.stderr)
    splits = ", ".join(f"{k} {v}" for k, v in result.splits.items()) or "none"
    print(
        f"{args.format}: {result.images} images ({splits}), {result.boxes} boxes, "
        f"{result.skipped} skipped -> {dest}"
    )
    return 0


def cmd_review(args: argparse.Namespace) -> int:
    labels = load_labels(Path(args.run))
    page = write_review(labels, Path(args.html) if args.html else Path(args.run) / "review.html")
    print(f"review page -> {page}")
    return 0


def cmd_stats(args: argparse.Namespace) -> int:
    s = stats(load_labels(Path(args.run)))
    print(json.dumps(s, indent=1, ensure_ascii=False) if args.json else format_stats(s))
    return 0


def cmd_prompt(args: argparse.Namespace) -> int:
    for prompt, _ in plan_prompts(_classes(args), args.prompt_mode):
        print(prompt)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="boxdraft",
        description="Draft object-detection datasets from a text prompt with locate-anything.cpp.",
    )
    parser.add_argument("--version", action="version", version=f"boxdraft {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("label", help="detect objects in a folder of images and write draft labels")
    p.add_argument("source", help="image file or folder (searched recursively)")
    p.add_argument("--out", required=True, help="run folder (cache, labels.json, exports)")
    _add_class_args(p)
    _add_backend_args(p, backend="cli", mode="hybrid")
    _add_filter_args(p)
    p.add_argument("--limit", type=int, help="only the first N images")
    p.add_argument("--fail-fast", action="store_true", help="stop at the first failed image")
    p.add_argument("--quiet", action="store_true")
    p.set_defaults(func=cmd_label)

    p = sub.add_parser("live", help="show detections on a webcam or video and save labeled frames")
    src = p.add_mutually_exclusive_group()
    src.add_argument("--camera", type=int, default=0, help="camera index (default 0)")
    src.add_argument("--video", help="video file instead of a camera")
    p.add_argument(
        "--out", default="boxdraft-live", help="run folder for saved frames (default boxdraft-live)"
    )
    _add_class_args(p)
    _add_backend_args(p, backend="capi", mode="slow")
    p.add_argument(
        "--size",
        type=int,
        default=512,
        help="longest side of the copy sent to the model, 0 = full frame (smaller is faster)",
    )
    _add_filter_args(p)
    p.add_argument("--auto-save", action="store_true", help="save every detected frame")
    p.add_argument("--stride", type=int, default=1, help="video files: detect every Nth frame")
    p.add_argument("--max-frames", type=int, help="stop after N detected frames")
    p.add_argument("--no-window", action="store_true", help="print detections, show no window")
    p.add_argument("--quiet", action="store_true")
    p.set_defaults(func=cmd_live)

    p = sub.add_parser("export", help="write the draft labels as a YOLO, COCO or VOC dataset")
    p.add_argument("run", help="run folder given to `label --out`")
    p.add_argument("--format", choices=FORMATS, required=True)
    p.add_argument("--dest", help="output folder (default: <run>/<format>)")
    p.add_argument("--val-frac", type=float, default=0.0, help="share of images for val")
    p.add_argument("--link", action="store_true", help="symlink images instead of copying")
    p.add_argument("--overwrite", action="store_true")
    p.set_defaults(func=cmd_export)

    p = sub.add_parser("review", help="write an HTML page to review the draft boxes")
    p.add_argument("run")
    p.add_argument("--html", help="output file (default: <run>/review.html)")
    p.set_defaults(func=cmd_review)

    p = sub.add_parser("stats", help="per-class counts, unmatched labels and failures")
    p.add_argument("run")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_stats)

    p = sub.add_parser("prompt", help="print the prompt(s) boxdraft would send to the model")
    _add_class_args(p)
    p.set_defaults(func=cmd_prompt)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except (
        BackendError,
        ClassSpecError,
        ExportError,
        LiveError,
        FileNotFoundError,
        ValueError,
    ) as exc:
        print(f"boxdraft: error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
