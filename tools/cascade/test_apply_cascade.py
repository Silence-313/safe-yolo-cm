"""apply_cascade 的结构性断言：级联只改类别，绝不动框与分数。

这是该方法「不引入新假阳性」的前提——若框数、坐标或分数发生任何变化，
增益就不再是纯粹的「修类别」，结论不成立。运行：

    python tools/cascade/test_apply_cascade.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from apply_cascade import apply_gate  # noqa: E402


def main():
    dets = [
        {"image_id": 1, "category_id": 3, "bbox": [10, 20, 30, 40], "score": 0.9},
        {"image_id": 1, "category_id": 5, "bbox": [50, 60, 20, 20], "score": 0.2},
        {"image_id": 2, "category_id": 7, "bbox": [1, 2, 3, 4], "score": 0.5},
    ]
    probs = np.array(
        [
            [0.0, 0.0, 0.0, 0.05, 0.0, 0.9, 0.0, 0.05],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.9, 0.1, 0.0],
            [0.0, 0.0, 0.9, 0.0, 0.0, 0.0, 0.0, 0.1],
        ],
        dtype=np.float32,
    )
    out, switched = apply_gate(dets, probs, tau=0.8, apply_above=0.25, margin=0.0)

    assert len(out) == len(dets), "框数量必须不变"
    for a, b in zip(dets, out):
        assert a["bbox"] == b["bbox"], "框坐标必须不变"
        assert a["score"] == b["score"], "分数必须不变"
        assert set(a) == set(b), "不得增删字段"
    assert switched == 2, f"预期改 2 个，实际 {switched}"
    assert [d["category_id"] for d in out] == [5, 5, 2], "改判结果不符"

    _, sw = apply_gate(dets, probs, tau=0.8, apply_above=0.95, margin=0.0)
    assert sw == 0, "apply_above 应屏蔽所有低分框"

    print("OK: 框数/坐标/分数不变，apply_above 门槛生效")


if __name__ == "__main__":
    main()
