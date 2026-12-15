"""Ways to run LocateAnything-3B (or replay its recorded output).

* ``cli``    runs the ``locate-anything-cli detect`` binary once per prompt.
* ``capi``   loads ``liblocate_anything`` through its C API with ctypes, so the
             model is loaded once and stays in memory for the whole run.
* ``replay`` reads detections recorded earlier as ``<image stem>.json`` files,
             in the same format the CLI writes. Useful for tests, demos and for
             relabeling results produced on another machine.
"""

from __future__ import annotations

import ctypes
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Protocol

from .detections import Detection, DetectionFormatError, parse_detections

MODES = {"hybrid": 0, "slow": 1, "fast": 2}
CAPI_ABI_VERSION = 1


class BackendError(RuntimeError):
    """Raised when a backend cannot produce detections for an image."""


class FatalBackendError(BackendError):
    """Raised when no image can succeed (e.g. the model does not load): stop the run."""


class Backend(Protocol):
    def identity(self) -> str:
        """A string that changes whenever results could change (used for caching)."""

    def detect(self, image: Path, prompt: str) -> list[Detection]: ...

    def close(self) -> None: ...


def _model_identity(model: Path) -> str:
    st = model.stat()
    return f"{model.resolve()}:{st.st_size}"


def _check_mode(mode: str) -> str:
    if mode not in MODES:
        raise BackendError(f"unknown mode {mode!r}; use one of {', '.join(MODES)}")
    return mode


def _check_model(model: str | Path | None) -> Path:
    if not model:
        raise BackendError("a model GGUF is required (--model or LOCATE_ANYTHING_MODEL)")
    path = Path(model)
    if not path.is_file():
        raise BackendError(f"model not found: {path}")
    return path


class CliBackend:
    def __init__(
        self,
        model: str | Path | None,
        binary: str | None = None,
        mode: str = "hybrid",
        threads: int = 0,
        timeout: float | None = None,
    ):
        self.model = _check_model(model)
        found = shutil.which(binary or "locate-anything-cli")
        if not found:
            raise BackendError(
                f"locate-anything-cli not found ({binary or 'not on PATH'}); "
                "pass --cli-bin or set LOCATE_ANYTHING_CLI"
            )
        self.binary = found
        self.mode = _check_mode(mode)
        self.threads = threads
        self.timeout = timeout

    def identity(self) -> str:
        return f"locate-anything:{_model_identity(self.model)}:{self.mode}"

    def detect(self, image: Path, prompt: str) -> list[Detection]:
        with tempfile.TemporaryDirectory(prefix="boxdraft-") as tmp:
            out = Path(tmp) / "detections.json"
            cmd = [
                self.binary,
                "detect",
                "--model",
                str(self.model),
                "--input",
                str(image),
                "--prompt",
                prompt,
                "--mode",
                self.mode,
                "--threads",
                str(self.threads),
                "--output",
                str(out),
            ]
            try:
                proc = subprocess.run(cmd, capture_output=True, text=True, timeout=self.timeout)
            except subprocess.TimeoutExpired as exc:
                raise BackendError(f"locate-anything-cli timed out on {image}") from exc
            if proc.returncode != 0:
                output = (proc.stderr or proc.stdout).strip()
                tail = " | ".join(output.splitlines()[-3:])
                if "failed to load model" in output:
                    raise FatalBackendError(
                        f"locate-anything-cli could not load {self.model}: {tail}"
                    )
                raise BackendError(
                    f"locate-anything-cli failed on {image} (exit {proc.returncode}): {tail}"
                )
            try:
                return parse_detections(out.read_text(encoding="utf-8"))
            except (OSError, DetectionFormatError) as exc:
                raise BackendError(f"could not read CLI output for {image}: {exc}") from exc

    def close(self) -> None:
        pass


class CapiBackend:
    def __init__(
        self,
        model: str | Path | None,
        library: str | None = None,
        mode: str = "hybrid",
        threads: int = 0,
    ):
        self.model = _check_model(model)
        self.mode = _check_mode(mode)
        if not library:
            raise BackendError(
                "path to liblocate_anything is required (--lib or LOCATE_ANYTHING_LIB); "
                "build it with -DLA_SHARED=ON"
            )
        try:
            lib = ctypes.CDLL(library)
        except OSError as exc:
            raise BackendError(f"could not load {library}: {exc}") from exc
        lib.la_capi_abi_version.restype = ctypes.c_int
        lib.la_capi_load.argtypes = [ctypes.c_char_p, ctypes.c_int]
        lib.la_capi_load.restype = ctypes.c_void_p
        lib.la_capi_free.argtypes = [ctypes.c_void_p]
        lib.la_capi_locate_path.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_char_p,
            ctypes.c_int,
        ]
        lib.la_capi_locate_path.restype = ctypes.c_void_p  # keep the pointer to free it
        lib.la_capi_free_string.argtypes = [ctypes.c_void_p]
        lib.la_capi_last_error.argtypes = [ctypes.c_void_p]
        lib.la_capi_last_error.restype = ctypes.c_char_p
        abi = lib.la_capi_abi_version()
        if abi != CAPI_ABI_VERSION:
            raise BackendError(
                f"liblocate_anything ABI {abi} is not supported (expected {CAPI_ABI_VERSION})"
            )
        self._lib = lib
        self._ctx = lib.la_capi_load(os.fsencode(self.model), int(threads))
        if not self._ctx:
            raise BackendError(f"liblocate_anything could not load model {self.model}")

    def identity(self) -> str:
        return f"locate-anything:{_model_identity(self.model)}:{self.mode}"

    def detect(self, image: Path, prompt: str) -> list[Detection]:
        if not self._ctx:
            raise BackendError("backend is closed")
        ptr = self._lib.la_capi_locate_path(
            self._ctx, os.fsencode(image), prompt.encode("utf-8"), MODES[self.mode]
        )
        if not ptr:
            err = (self._lib.la_capi_last_error(self._ctx) or b"").decode("utf-8", "replace")
            raise BackendError(f"locate failed on {image}: {err or 'unknown error'}")
        try:
            text = ctypes.string_at(ptr).decode("utf-8", "replace")
        finally:
            self._lib.la_capi_free_string(ptr)
        try:
            return parse_detections(text)
        except DetectionFormatError as exc:
            raise BackendError(f"unexpected C API output for {image}: {exc}") from exc

    def close(self) -> None:
        if getattr(self, "_ctx", None):
            self._lib.la_capi_free(self._ctx)
            self._ctx = None


class ReplayBackend:
    def __init__(self, directory: str | Path | None):
        if not directory or not Path(directory).is_dir():
            raise BackendError(f"replay directory not found: {directory}")
        self.directory = Path(directory)

    def identity(self) -> str:
        return f"replay:{self.directory.resolve()}"

    def detect(self, image: Path, prompt: str) -> list[Detection]:
        path = self.directory / f"{image.stem}.json"
        if not path.is_file():
            raise BackendError(f"no recorded detections for {image.name} in {self.directory}")
        try:
            return parse_detections(path.read_text(encoding="utf-8"))
        except DetectionFormatError as exc:
            raise BackendError(f"{path}: {exc}") from exc

    def close(self) -> None:
        pass


def make_backend(
    kind: str,
    *,
    model: str | None = None,
    mode: str = "hybrid",
    threads: int = 0,
    cli_bin: str | None = None,
    lib: str | None = None,
    replay_dir: str | None = None,
    timeout: float | None = None,
) -> Backend:
    model = model or os.environ.get("LOCATE_ANYTHING_MODEL")
    if kind == "cli":
        return CliBackend(
            model, cli_bin or os.environ.get("LOCATE_ANYTHING_CLI"), mode, threads, timeout
        )
    if kind == "capi":
        return CapiBackend(model, lib or os.environ.get("LOCATE_ANYTHING_LIB"), mode, threads)
    if kind == "replay":
        return ReplayBackend(replay_dir)
    raise BackendError(f"unknown backend {kind!r}; use cli, capi or replay")
