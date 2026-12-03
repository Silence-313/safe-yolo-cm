# 投稿稿（LaTeX）

## 编译

本地没有 TeX Live，用 `tectonic`（已通过 brew 安装，会自动下载所需宏包）：

```bash
cd research/air-sod/paper
tectonic main.tex          # 输出 main.pdf
```

`tectonic` 只支持 XeTeX，所以稿子用 `fontspec` + Latin Modern OTF（见 main.tex 导言区）。
如果换到有 TeX Live 的机器上用 pdflatex 编译，把 fontspec/unicode-math 那几行换成
`\usepackage{lmodern}` + `\usepackage[T1]{fontenc}` 即可。

## 文件

| 文件 | 说明 |
|---|---|
| `main.tex` | 正文，elsarticle 格式（Elsevier preprint） |
| `refs.bib` | 参考文献，元数据从 OpenAlex 核对过 |
| `figures/pareto.pdf` | 主图（由 `../experiment/fig_pareto.py --stacked` 生成） |

## 当前状态

- 14 页，4 张表 + 1 张图，编译无错误（仅页脚 2.6pt overfull）。
- **待补**：AI-TOD 第二数据集的实验（数据在下载）、作者信息与单位、投稿目标期刊确认。
- 所有数字都来自 `../REPORT.md` 记录的实验，未做任何修饰。

## 改图

```bash
python3 ../experiment/fig_pareto.py --eval-dir <评测 JSON 目录> \
        --out ../figures/pareto_stacked --stacked
cp ../figures/pareto_stacked.pdf figures/pareto.pdf
```
