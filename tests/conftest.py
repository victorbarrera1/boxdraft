import os
import shutil
import stat
import subprocess
import sys
from pathlib import Path

import pytest

FAKES = Path(__file__).parent / "fakes"


@pytest.fixture
def fake_cli(tmp_path):
    """An executable that behaves like locate-anything-cli."""
    exe = tmp_path / "locate-anything-cli"
    exe.write_text(f"#!{sys.executable}\nexec(open({str(FAKES / 'fake_cli.py')!r}).read())\n")
    exe.chmod(exe.stat().st_mode | stat.S_IEXEC)
    return exe


@pytest.fixture(scope="session")
def fake_lib(tmp_path_factory):
    """A shared library exposing the la_capi_* ABI, compiled on the fly."""
    cc = shutil.which(os.environ.get("CC", "cc"))
    if not cc:
        pytest.skip("no C compiler available")
    out = tmp_path_factory.mktemp("lib") / "libfake_la.so"
    subprocess.run([cc, "-shared", "-fPIC", "-o", str(out), str(FAKES / "fake_capi.c")], check=True)
    return out


@pytest.fixture
def model(tmp_path):
    """A placeholder model file (fakes only check that it exists)."""
    path = tmp_path / "model.gguf"
    path.write_bytes(b"GGUF placeholder")
    return path


RECORDED = Path(__file__).parent / "data" / "recorded"
SIZES = {"bus": (812, 1092), "coco_kitchen": (644, 448), "coco_skater": (644, 504)}


@pytest.fixture
def dataset(tmp_path):
    """Blank images with the sizes of the recorded scenes, plus a nested one."""
    from PIL import Image

    root = tmp_path / "images"
    (root / "street").mkdir(parents=True)
    Image.new("RGB", SIZES["bus"], "gray").save(root / "street" / "bus.png")
    Image.new("RGB", SIZES["coco_kitchen"], "white").save(root / "coco_kitchen.jpg")
    Image.new("RGB", SIZES["coco_skater"], "black").save(root / "coco_skater.png")
    (root / "notes.txt").write_text("not an image")
    return root


@pytest.fixture
def recorded():
    return RECORDED
