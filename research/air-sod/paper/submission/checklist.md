# 投稿清单（Neurocomputing / Elsevier Editorial Manager）

来源：Elsevier [生成式 AI 政策](https://www.elsevier.com/en-au/about/policies-and-standards/generative-ai-policies-for-journals)、
Neurocomputing Guide for Authors、Editorial Manager 提交流程。
**投稿前请以官方页面为准**，期刊要求会更新。

作者：Mo Chen（陈墨），北京工商大学，ORCID 0009-0004-3182-3525，单作者。

## 已就绪

| 项 | 文件 | 状态 |
|---|---|---|
| 正文（含图表的 PDF） | `../main.pdf` | ✅ 21 页，7 图 5 表 |
| LaTeX 源文件 | `../main.tex`, `../refs.bib`, `../figures/*.pdf` | ✅ 可编译 |
| 图（单独文件） | `../figures/fig_*.pdf` | ✅ 矢量 PDF，单文件 < 1 MB |
| 数据可用性声明 | 正文内 | ✅ |
| 利益冲突声明 | 正文内 | ✅ |
| 生成式 AI 使用声明 | 正文内（含占位符） | ⚠️ 需填工具名与用途 |
| Highlights | `highlights.txt` | ✅ 5 条，均 ≤85 字符 |
| Cover letter | `cover_letter.md` | ⚠️ 需填占位符 |

## 待补（只有作者能提供）

| 项 | 说明 |
|---|---|
| ~~作者姓名与单位~~ | ✅ 已填：Mo Chen，北京工商大学计算机与人工智能学院（英文全称见正文） |
| **CRediT 作者贡献声明** | 单作者版本已写好（见下），确认后粘贴 |
| ~~ORCID iD~~ | ✅ 0009-0004-3182-3525（已写入正文脚注） |
| **推荐审稿人 3–5 位** | 需无利益冲突，附单位与邮箱。列表过窄会拖慢处理 |
| **代码仓库链接** | Cover letter 与正文都写了"release with the paper"，需给出真实 URL |
| **AI 声明的工具名与用途** | 如 `DeepSeek` / `improve readability and organisation` |

## CRediT 模板（按实际分工修改）

```
CRediT authorship contribution statement

Mo Chen: Conceptualization, Methodology, Software, Validation, Formal analysis,
Investigation, Data curation, Visualization, Writing – original draft, Writing – review & editing.
```

## Editorial Manager 上传顺序建议

1. Cover Letter
2. Manuscript（含图表的完整 PDF）
3. Highlights
4. Figures（逐个文件，10 MB 以内）
5. Graphical Abstract（**可选**，但能显著提升处理观感——本刊鼓励）
6. LaTeX 源文件（`main.tex` + `refs.bib` + `figures/`，压缩为 zip）
7. Declaration of interest / Data availability（若系统要求单独文件）

## 一个需要留意的风险

Neurocomputing 的编辑筛选标准是"**神经计算/学习系统的方法论贡献**，而不是把标准模型套到新数据集上的应用工作"。
本文是受控分析型工作，需要在摘要与引言里让方法论贡献显性化。我们已经把
`append-and-fuse` 规则、零初始化门控、以及"分辨率 vs 尺度"的受控对比写进贡献列表，
投稿前建议再核对一次：**编辑只读摘要、图和方法，能否看出这是方法论贡献而非应用报告。**
