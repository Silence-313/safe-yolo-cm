# Cover letter (draft)

> 用法：替换 `[...]` 占位符；投稿时粘贴到 Editorial Manager 的 cover letter 框，或作为 PDF 上传。
> 注意：Neurocomputing 采用单盲评审，稿件正文应含作者姓名与单位。

Dear Editor-in-Chief,

We submit for consideration in *Neurocomputing* the manuscript entitled **"More Pixels or More
Scales? Input Resolution Dominates High-Resolution Architectural Branches for Aerial Small-Object
Detection"** by Mo Chen (the sole author).

**What the paper contributes.** Adding a stride-4 ("P2") detection level is the standard remedy for
small-object detection in aerial imagery, and a substantial literature proposes new fusion blocks for
it. Our study asks a prior question that this literature does not answer: at a fixed compute budget,
is it better to add a detection level or simply to add pixels? Holding everything else fixed and
running three seeds per configuration, we find that raising the input resolution from 640 to 1152
raises AP from 0.1458 to 0.2331 on VisDrone, roughly five times the largest gain any architectural
variant achieved, at 71% of the most expensive design's GFLOPs and with no measurable increase in
single-image latency. At every matched compute level the resolution route leads by 0.02 to 0.07 AP,
and on UAVDT, where every architectural variant is neutral or harmful, it is the only intervention
that is not negative. We also give a mechanism for this: adding a fine level moves 79-92% of positive
anchor assignments onto that level, so the detector's operating scale shifts whether or not the data
needs it.

**Why it fits the journal.** The contribution is methodological and analytical rather than a
domain application: a layer-level cost accounting of high-resolution fusion, a controlled
head-to-head comparison of two ways of spending compute, an interpretable mechanism, and a
configuration rule (*append-and-fuse*) together with a zero-initialised gate that makes the
architectural route robust when it is used. Every claim is supported by ablations, and the paper
reports four implemented and falsified alternatives as well as three occasions on which our own
single-seed conclusions reversed, because in this area the effect sizes are close to the seed noise.

**Reproducibility.** All configuration files, training and evaluation scripts and analysis tools
are released at https://github.com/Silence-313/safe-yolo-cm. The three benchmarks are public. The evaluation fixes ignore
regions as `iscrowd` and uses `maxDets=500`.

**Declarations.** The manuscript is original and is not under consideration elsewhere; it has a
single author, who approves the submission. The author declares no competing interests. A declaration of
generative AI use in manuscript preparation is included in the manuscript, as required by Elsevier
policy.

We suggest the following reviewers, none of whom has a conflict of interest with the author (no shared
institution, no co-authorship in the last five years, no current collaboration):

[REVIEWER 1 - name, affiliation, email, one line on why: expertise in small-object detection or feature-pyramid design]
[REVIEWER 2 - ... expertise in efficient detection / sparse or cascaded high-resolution computation]
[REVIEWER 3 - ... expertise in aerial / UAV benchmark methodology or evaluation protocol]
[REVIEWER 4 - optional, international, expertise in resolution-adaptive or super-resolution detection]

Thank you for considering our work.

Sincerely,
Mo Chen
School of Computer Science and Engineering,
Beijing Technology and Business University, Beijing 100048, China
ORCID: 0009-0004-3182-3525
