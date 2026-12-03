"""把「补全后的训练标签」组装成一个可训练的数据根，val/test 仍指向官方标注。

Ultralytics 通过把路径中的 `/images/` 替换成 `/labels/` 来定位标签，所以补全后的
训练集必须放在独立的 `<root>/images` + `<root>/labels` 目录下（图像用软链接，不复制）。

产出：
  <out-root>/images/*.jpg   -> 软链到官方训练图（仅训练集，17,438 张）
  <out-root>/labels/*.txt   -> 补全标签
  <yaml>                    -> train 指向上述目录，val/test 仍指向官方

用法
----
python tools/cascade/make_completed_dataset.py \
  --data-root "$PWD/Pest24" \
  --train-list configs/data/splits/segment_v1/train.txt \
  --completed-labels Pest24/labels_completed \
  --out-root Pest24_train_c \
  --out-yaml configs/data/splits/segment_v1/data_completed.yaml
"""

from __future__ import annotations

import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=str(ROOT / "Pest24"))
    ap.add_argument("--train-list", default=str(ROOT / "configs/data/splits/segment_v1/train.txt"))
    ap.add_argument("--completed-labels", required=True)
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--out-yaml", required=True)
    ap.add_argument("--base-yaml", default=str(ROOT / "configs/data/splits/segment_v1/data_local.yaml"))
    args = ap.parse_args()

    d = Path(args.data_root).resolve()
    out = Path(args.out_root).resolve()
    img_out = out / "images"
    lab_out = out / "labels"
    img_out.mkdir(parents=True, exist_ok=True)
    lab_out.mkdir(parents=True, exist_ok=True)

    lines = [ln.strip() for ln in Path(args.train_list).read_text().splitlines() if ln.strip()]
    # 划分文件里可能是绝对路径，也可能只是文件名；统一取 stem
    names = [Path(ln).stem for ln in lines]
    src_img = d / "images"
    comp = Path(args.completed_labels).resolve()

    missing_img = missing_lab = linked = 0
    kept_names = []
    for n in names:
        src = src_img / f"{n}.jpg"
        lab = comp / f"{n}.txt"
        if not src.exists():
            missing_img += 1
            continue
        if not lab.exists():
            missing_lab += 1
            continue
        dst = img_out / f"{n}.jpg"
        if not dst.exists():
            dst.symlink_to(src)
        # 标签必须落在 <out-root>/labels，Ultralytics 靠替换 /images/ -> /labels/ 定位
        dst_lab = lab_out / f"{n}.txt"
        if not dst_lab.exists():
            dst_lab.symlink_to(lab)
        linked += 1
        kept_names.append(n)

    print(f"[ok] 软链 {linked} 张训练图（缺图 {missing_img}，缺标签 {missing_lab}）")

    # 训练列表用绝对路径，避免依赖 path 字段
    train_txt = out / "train.txt"
    train_txt.write_text("\n".join(str(img_out / f"{n}.jpg") for n in kept_names) + "\n")

    base = Path(args.base_yaml).read_text()
    lines = []
    for line in base.splitlines():
        if line.startswith("train:"):
            lines.append(f"train: {train_txt}")
        elif line.startswith("path:"):
            lines.append(f"path: {d}")
        elif line.startswith("val:") or line.startswith("test:"):
            # 保持相对 data-root 的官方划分
            key = line.split(":")[0]
            name = "segment_v1/val.txt" if key == "val" else "segment_v1/test.txt"
            lines.append(f"{key}: {ROOT / 'configs/data/splits' / name}")
        else:
            lines.append(line)
    out_yaml = Path(args.out_yaml)
    out_yaml.write_text("\n".join(lines) + "\n")
    print(f"[ok] 写出 {out_yaml}")
    print("     train ->", train_txt)
    print("     val/test -> 官方划分（未改动）")


if __name__ == "__main__":
    main()