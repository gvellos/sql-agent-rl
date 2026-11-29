import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training" / "data"))

from convert_deeppcb import parse_annotation  # noqa: E402


def test_parse_annotation_normalises_boxes(tmp_path):
    ann = tmp_path / "a.txt"
    ann.write_text("0,0,64,32,1\n320 320 384 384 6\n")
    boxes = parse_annotation(ann)
    assert boxes[0] == (0, 0.05, 0.025, 0.1, 0.05)
    assert boxes[1][0] == 5
    assert abs(boxes[1][1] - 0.55) < 1e-9
