"""比对两份 Pest24 标注是否一致，判断本地副本是否被截断。

支持 zip 里是 YOLO txt 或 Pascal VOC xml 两种情况。

    python tools/audit/compare_pest24.py \
        --zip ~/Downloads/pest24_check/pest24_kaggle.zip \
        --local ~/Desktop/vscode/yolo-cm-new/Pest24
"""

import argparse
import re
import zipfile
from collections import Counter
from pathlib import Path


def count_yolo(text):
    return sum(1 for line in text.splitlines() if line.strip())


def count_voc(text):
    return len(re.findall(r"<object[ >]", text))


def local_counts(root):
    labels = Path(root) / "labels"
    out = {}
    for f in labels.glob("*.txt"):
        out[f.stem] = sum(1 for line in f.read_text().splitlines() if line.strip())
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--zip", required=True)
    parser.add_argument("--local", required=True)
    parser.add_argument("--sample", type=int, default=8)
    args = parser.parse_args()

    local = local_counts(args.local)
    print(f"本地: {len(local)} 个标签文件，标注总数 {sum(local.values()):,}\n")

    with zipfile.ZipFile(args.zip) as zf:
        names = zf.namelist()
        txt = [n for n in names if n.lower().endswith(".txt") and "label" in n.lower()]
        xml = [n for n in names if n.lower().endswith(".xml")]
        jpg = [n for n in names if n.lower().endswith((".jpg", ".jpeg", ".png"))]
        print(f"压缩包: {len(names)} 项 | 图片 {len(jpg)} | txt {len(txt)} | xml {len(xml)}")

        if xml:
            print("→ 含原始 XML 标注，按 <object> 计数")
            remote = {Path(n).stem: count_voc(zf.read(n).decode("utf-8", "ignore")) for n in xml}
        elif txt:
            print("→ 含 YOLO txt 标注，按行计数")
            remote = {Path(n).stem: count_yolo(zf.read(n).decode("utf-8", "ignore")) for n in txt}
        else:
            print("→ 压缩包里没有标注文件，只有图片；无法比对")
            for n in names[:10]:
                print("   ", n)
            return

        print(f"远端: {len(remote)} 个标签，标注总数 {sum(remote.values()):,}\n")

        common = set(local) & set(remote)
        print(f"共同文件名 {len(common)}")
        if not common:
            print("文件名对不上，无法逐图比对（可能命名规则不同）")
            return

        diffs = [(stem, local[stem], remote[stem]) for stem in common if local[stem] != remote[stem]]
        print(f"标注数不一致的图: {len(diffs)} / {len(common)} ({len(diffs) / len(common):.1%})")
        if diffs:
            delta = Counter(r - l for _, l, r in diffs)
            print("  差异分布 (远端 - 本地):", dict(sorted(delta.items())[:10]))
            missing = sum(max(0, r - l) for _, l, r in diffs)
            extra = sum(max(0, l - r) for _, l, r in diffs)
            print(f"  远端多出的框合计 {missing:,}，本地多出的框合计 {extra:,}")
            print("  样例:")
            for stem, l, r in diffs[: args.sample]:
                print(f"    {stem}: 本地 {l} vs 远端 {r}")

        same = len(common) - len(diffs)
        print(f"\n完全一致的图 {same} ({same / len(common):.1%})")
        if not diffs:
            print("结论：两份标注逐图完全一致，本地副本没有丢框。")


if __name__ == "__main__":
    main()