import json
import os
from pathlib import Path

import pytest

from boxdraft.backends import (
    BackendError,
    CapiBackend,
    CliBackend,
    FatalBackendError,
    ReplayBackend,
    make_backend,
)
from boxdraft.classes import build_prompt
from boxdraft.detections import Detection

PROMPT = build_prompt(["person", "car"])


def test_cli_passes_upstream_arguments(fake_cli, model, tmp_path, monkeypatch):
    log = tmp_path / "argv.log"
    monkeypatch.setenv("FAKE_CLI_LOG", str(log))
    be = CliBackend(model, str(fake_cli), mode="slow", threads=4)
    dets = be.detect(Path("street.jpg"), PROMPT)
    assert dets == [Detection("person", (10, 20, 50, 90))]
    argv = json.loads(log.read_text().splitlines()[0])
    opts = dict(zip(argv[1::2], argv[2::2], strict=False))
    assert argv[0] == "detect"
    assert opts["--model"] == str(model)
    assert opts["--prompt"] == PROMPT
    assert opts["--mode"] == "slow" and opts["--threads"] == "4"


def test_cli_failure_is_reported(fake_cli, model):
    be = CliBackend(model, str(fake_cli))
    with pytest.raises(BackendError, match="exit 1.*failed to load image"):
        be.detect(Path("broken.jpg"), PROMPT)


def test_cli_model_load_failure_is_fatal(fake_cli, tmp_path):
    bad = tmp_path / "invalid.gguf"
    bad.write_bytes(b"x")
    with pytest.raises(FatalBackendError, match="could not load"):
        CliBackend(bad, str(fake_cli)).detect(Path("a.jpg"), PROMPT)


def test_cli_missing_binary_or_model(model, tmp_path):
    with pytest.raises(BackendError, match="not found"):
        CliBackend(model, str(tmp_path / "nope"))
    with pytest.raises(BackendError, match="model not found"):
        CliBackend(tmp_path / "missing.gguf", "true")
    with pytest.raises(BackendError, match="model GGUF is required"):
        CliBackend(None, "true")
    with pytest.raises(BackendError, match="unknown mode"):
        CliBackend(model, "true", mode="turbo")


def test_capi_roundtrip(fake_lib, model):
    be = CapiBackend(model, str(fake_lib), mode="fast")
    dets = be.detect(Path("ñandú.jpg"), PROMPT)
    assert dets[0] == Detection("person</c>car.", (1, 2, 30, 40))
    assert dets[1].label == "mode2"
    with pytest.raises(BackendError, match="cannot decode"):
        be.detect(Path("broken.png"), PROMPT)
    be.close()
    be.close()  # idempotent
    with pytest.raises(BackendError, match="closed"):
        be.detect(Path("a.jpg"), PROMPT)


def test_capi_load_failure(fake_lib, tmp_path):
    bad = tmp_path / "bad.gguf"
    bad.write_bytes(b"x")
    with pytest.raises(BackendError, match="could not load model"):
        CapiBackend(bad, str(fake_lib))
    with pytest.raises(BackendError, match="LOCATE_ANYTHING_LIB"):
        CapiBackend(bad, None)
    with pytest.raises(BackendError, match="could not load"):
        CapiBackend(bad, str(tmp_path / "missing.so"))


def test_replay(tmp_path):
    (tmp_path / "a.json").write_text('{"detections":[{"label":"x","box":[1,2,3,4]}]}')
    (tmp_path / "b.json").write_text("{}")
    be = ReplayBackend(tmp_path)
    assert be.detect(Path("imgs/a.png"), PROMPT)[0].label == "x"
    with pytest.raises(BackendError, match="no recorded"):
        be.detect(Path("c.png"), PROMPT)
    with pytest.raises(BackendError, match="detections"):
        be.detect(Path("b.png"), PROMPT)


def test_identity_changes_with_mode(model, fake_cli):
    a = CliBackend(model, str(fake_cli), mode="hybrid").identity()
    b = CliBackend(model, str(fake_cli), mode="slow").identity()
    assert a != b


def test_make_backend_reads_env(monkeypatch, model, fake_cli):
    monkeypatch.setenv("LOCATE_ANYTHING_MODEL", str(model))
    monkeypatch.setenv("LOCATE_ANYTHING_CLI", str(fake_cli))
    assert isinstance(make_backend("cli"), CliBackend)
    with pytest.raises(BackendError, match="unknown backend"):
        make_backend("onnx")


# --- Against the real locate-anything.cpp build, when available -------------------
# Set BOXDRAFT_REAL_CLI / BOXDRAFT_REAL_LIB to a real build to run these.

REAL_CLI = os.environ.get("BOXDRAFT_REAL_CLI")
REAL_LIB = os.environ.get("BOXDRAFT_REAL_LIB")


@pytest.mark.skipif(not REAL_CLI, reason="BOXDRAFT_REAL_CLI not set")
def test_real_cli_reports_invalid_model(tmp_path):
    bad = tmp_path / "not-a-model.gguf"
    bad.write_bytes(b"not a gguf")
    img = tmp_path / "x.png"
    img.write_bytes(b"")
    with pytest.raises(FatalBackendError, match="failed to load model"):
        CliBackend(bad, REAL_CLI).detect(img, PROMPT)


@pytest.mark.skipif(not REAL_LIB, reason="BOXDRAFT_REAL_LIB not set")
def test_real_capi_abi_and_invalid_model(tmp_path):
    bad = tmp_path / "not-a-model.gguf"
    bad.write_bytes(b"not a gguf")
    with pytest.raises(BackendError, match="could not load model"):
        CapiBackend(bad, REAL_LIB)
