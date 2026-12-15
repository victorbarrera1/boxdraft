import pytest

from boxdraft.detections import Detection, DetectionFormatError, parse_detections

# Exact byte format produced by la_capi.cpp / locate-anything-cli.
REAL = (
    '{"detections":[{"label":"person","box":[0.000,559.104,79.576,882.336]},'
    '{"label":"traffic light","box":[1.5,2.5,3.5,4.5]}]}'
)


def test_parses_real_output_format():
    dets = parse_detections(REAL)
    assert dets == [
        Detection("person", (0.0, 559.104, 79.576, 882.336)),
        Detection("traffic light", (1.5, 2.5, 3.5, 4.5)),
    ]


def test_empty_detections():
    assert parse_detections('{"detections":[]}') == []


def test_accepts_dict_and_bytes():
    assert len(parse_detections(REAL.encode())) == 2
    assert parse_detections({"detections": [{"label": "a", "box": [1, 2, 3, 4]}]})[0].box == (
        1.0,
        2.0,
        3.0,
        4.0,
    )


@pytest.mark.parametrize(
    "bad",
    [
        "not json",
        "[]",
        '{"boxes": []}',
        '{"detections": [1]}',
        '{"detections": [{"box": [1,2,3,4]}]}',
        '{"detections": [{"label": "a", "box": [1,2,3]}]}',
        '{"detections": [{"label": "a", "box": [1,2,3,"4"]}]}',
        '{"detections": [{"label": "a", "box": [1,2,3,true]}]}',
        '{"detections": [{"label": "a", "box": [1,2,3,NaN]}]}',
    ],
)
def test_rejects_malformed(bad):
    with pytest.raises(DetectionFormatError):
        parse_detections(bad)


def test_to_json_rounds():
    assert Detection("a", (1.23456, 2, 3, 4)).to_json() == {"label": "a", "box": [1.235, 2, 3, 4]}
