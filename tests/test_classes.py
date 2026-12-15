import pytest

from boxdraft.classes import (
    ClassMap,
    ClassSpecError,
    build_prompt,
    load_class_file,
    normalize,
    parse_class_spec,
)


def test_prompt_matches_upstream_format():
    # Same string the upstream tests use (tests/test_engine.cpp).
    assert build_prompt(["cat", "remote"]) == (
        "Locate all the instances that matches the following description: cat</c>remote."
    )


def test_spec_with_aliases():
    cm = parse_class_spec("person, car=car|truck|van , traffic light")
    assert cm.names == ["person", "car", "traffic light"]
    assert cm.phrases() == ["person", "car", "truck", "van", "traffic light"]
    assert cm.match("Truck") == 1
    assert cm.match("traffic  light.") == 2
    assert cm.match("cars") == 1
    assert cm.match("buses") is None


def test_class_name_matches_even_if_not_prompted():
    cm = parse_class_spec("vehicle=car|truck")
    assert cm.phrases() == ["car", "truck"]
    assert cm.match("vehicle") == 0


@pytest.mark.parametrize(
    "spec",
    ["", " , ", "a, a", "a=x, b=x", "a=b</c>c", "a=", "a=x||y", "<b>"],
)
def test_invalid_specs(spec):
    with pytest.raises(ClassSpecError):
        parse_class_spec(spec)


def test_normalize():
    assert normalize("  Traffic   Light. ") == "traffic light"


def test_class_file(tmp_path):
    f = tmp_path / "classes.txt"
    f.write_text("# my classes\nperson\ncar=car|truck  # vehicles\n\n", encoding="utf-8")
    cm = load_class_file(f)
    assert cm.names == ["person", "car"]
    f.write_text("a, b\n", encoding="utf-8")
    with pytest.raises(ClassSpecError):
        load_class_file(f)


def test_json_roundtrip():
    cm = parse_class_spec("person, car=car|truck")
    again = ClassMap.from_json(cm.to_json())
    assert again.names == cm.names and again.phrases() == cm.phrases()
