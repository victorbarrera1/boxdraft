import json
import subprocess
import sys

from boxdraft.cli import main


def test_full_pipeline_with_recorded_detections(dataset, recorded, tmp_path, capsys):
    out = tmp_path / "run"
    code = main([
        "label", str(dataset), "--out", str(out), "--backend", "replay",
        "--replay-dir", str(recorded), "--classes", "person, bottle", "--quiet",
    ])  # fmt: skip
    assert code == 0
    assert "3 images: 3 detected, 0 from cache, 0 failed; 32 boxes" in capsys.readouterr().out

    assert main(["stats", str(out), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["per_class"] == {"person": 23, "bottle": 9}

    for fmt in ("yolo", "coco", "voc"):
        assert main(["export", str(out), "--format", fmt]) == 0
        assert f"{fmt}: 3 images (train 3), 32 boxes" in capsys.readouterr().out
    assert (out / "yolo" / "data.yaml").is_file()

    assert main(["review", str(out)]) == 0
    assert (out / "review.html").is_file()


def test_label_with_cli_backend(dataset, fake_cli, model, tmp_path, capsys):
    code = main([
        "label", str(dataset), "--out", str(tmp_path / "r"), "--model", str(model),
        "--cli-bin", str(fake_cli), "--classes", "person", "--mode", "fast",
    ])  # fmt: skip
    assert code == 0
    captured = capsys.readouterr()
    assert "3 boxes" in captured.out and "[3/3]" in captured.err


def test_label_with_capi_backend_and_class_file(dataset, fake_lib, model, tmp_path, capsys):
    classes = tmp_path / "classes.txt"
    classes.write_text("person\n", encoding="utf-8")
    code = main([
        "label", str(dataset), "--out", str(tmp_path / "r"), "--backend", "capi",
        "--model", str(model), "--lib", str(fake_lib), "--classes-file", str(classes),
        "--prompt-mode", "per-class", "--quiet",
    ])  # fmt: skip
    assert code == 0
    # per-class mode: labels come from the prompt, so the echoed label still maps to "person"
    assert "6 boxes" in capsys.readouterr().out


def test_prompt_command(capsys):
    assert main(["prompt", "--classes", "person, car=car|truck"]) == 0
    assert capsys.readouterr().out.strip() == (
        "Locate all the instances that matches the following description: person</c>car</c>truck."
    )


def test_errors_are_short(tmp_path, capsys):
    assert main(["prompt", "--classes", "a, a"]) == 2
    assert "duplicate class name" in capsys.readouterr().err
    assert main(["prompt"]) == 2
    assert main(["stats", str(tmp_path)]) == 2
    assert "run `boxdraft label` first" in capsys.readouterr().err
    code = main(["label", str(tmp_path), "--out", str(tmp_path / "o"), "--classes", "x",
                 "--model", str(tmp_path / "none.gguf")])  # fmt: skip
    assert code == 2 and "model not found" in capsys.readouterr().err


def test_fail_fast_exit_code(dataset, recorded, tmp_path):
    (dataset / "a.png").write_bytes(b"x")
    code = main([
        "label", str(dataset), "--out", str(tmp_path / "r"), "--backend", "replay",
        "--replay-dir", str(recorded), "--classes", "person", "--fail-fast", "--quiet",
    ])  # fmt: skip
    assert code == 1


def test_module_entry_point():
    proc = subprocess.run(
        [sys.executable, "-m", "boxdraft", "--version"], capture_output=True, text=True
    )
    assert proc.returncode == 0 and proc.stdout.startswith("boxdraft ")
