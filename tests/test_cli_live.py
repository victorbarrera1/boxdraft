import pytest

from boxdraft.cli import main

cv2 = pytest.importorskip("cv2")
np = pytest.importorskip("numpy")


@pytest.fixture
def video(tmp_path):
    path = tmp_path / "clip.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (320, 240))
    for v in range(0, 250, 50):
        writer.write(np.full((240, 320, 3), v, dtype=np.uint8))
    writer.release()
    return path


def test_live_on_a_video_with_the_capi_backend_then_review_and_export(
    video, fake_lib, model, tmp_path, capsys
):
    out = tmp_path / "live"
    code = main([
        "live", "--video", str(video), "--out", str(out), "--model", str(model),
        "--lib", str(fake_lib), "--classes", "person, bottle", "--no-window",
        "--auto-save", "--stride", "2",
    ])  # fmt: skip
    captured = capsys.readouterr()
    assert code == 0
    assert "3 frames detected (0 failed), 3 saved" in captured.out
    assert "loading the model..." in captured.err
    assert len(list((out / "images").glob("live-*.jpg"))) == 3

    assert main(["review", str(out)]) == 0
    assert main(["export", str(out), "--format", "coco"]) == 0
    assert "coco: 3 images" in capsys.readouterr().out


def test_live_with_the_cli_backend_warns_about_reloading(video, fake_cli, model, tmp_path, capsys):
    code = main([
        "live", "--video", str(video), "--out", str(tmp_path / "live"), "--backend", "cli",
        "--cli-bin", str(fake_cli), "--model", str(model), "--classes", "person",
        "--no-window", "--max-frames", "1",
    ])  # fmt: skip
    captured = capsys.readouterr()
    assert code == 0
    assert "reloads the model for every frame" in captured.err
    assert "1 frames detected (0 failed), 0 saved" in captured.out


def test_live_invalid_model_stops_with_a_clear_error(video, fake_cli, tmp_path, capsys):
    bad = tmp_path / "invalid.gguf"
    bad.write_bytes(b"x")
    code = main([
        "live", "--video", str(video), "--out", str(tmp_path / "live"), "--backend", "cli",
        "--cli-bin", str(fake_cli), "--model", str(bad), "--classes", "person", "--no-window",
    ])  # fmt: skip
    assert code == 2
    assert "could not load" in capsys.readouterr().err


def test_live_missing_video_and_conflicting_sources(fake_lib, model, tmp_path, capsys):
    code = main([
        "live", "--video", str(tmp_path / "none.mp4"), "--out", str(tmp_path / "live"),
        "--model", str(model), "--lib", str(fake_lib), "--classes", "person", "--no-window",
    ])  # fmt: skip
    assert code == 2
    assert "could not open video" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        main(["live", "--camera", "0", "--video", "x.mp4", "--classes", "person"])


def test_live_without_opencv_explains_how_to_install(monkeypatch, capsys):
    monkeypatch.setitem(__import__("sys").modules, "cv2", None)
    assert main(["live", "--classes", "person", "--no-window"]) == 2
    assert "pip install 'boxdraft[live]'" in capsys.readouterr().err
