# Sources

All sources were accessed on 2026-12-01. Commits are the repository HEAD recorded with `git ls-remote` or a depth-1 clone on that date. LICENSE and README files were read through raw.githubusercontent.com at the default branch.

## Chosen paper and code

| Source | URL | Version or commit | License | Used for |
|---|---|---|---|---|
| Paper PDF | https://arxiv.org/abs/2605.31559v1 | arXiv v1, 29 May 2026; sha256 7b0bec49db1299885de037b15f93ed2092f195ccde12ef1290e37281517a6d4d | CC BY 4.0 (arXiv abstract page) | Full read of all 26 pages and 12 figures |
| Paper source bundle | https://arxiv.org/e-print/2605.31559v1 | sha256 7c8cb75cfa2e9939f96af2fcd59c35e6ad8f1bce351b5d2b4261e76ebbc38cad | CC BY 4.0 | All 20 LaTeX files read; Figure 2 (bottom) values read from the plotted vertices of `figure/figure7.pdf` |
| FUNCATTN repository | https://github.com/xjffff/FUNCATTN | e7daa0f71633f9881a23f40f80f20b23928ab5d6 (2026-08-11) | MIT, Copyright (c) 2026 Jiefang Xiao | Code for the reproduced component: `Few-Shot-Regression/` (6 Python files, 730 lines) plus the READMEs, requirements and LICENSE |
| FuncAttn checkpoints | https://huggingface.co/JayXI/FuncAttn | file list checked, nothing downloaded | MIT tag on the model card | Checked and not used: PyTorch `.pt` pickles for the PDE tasks only |

## Professor's official pages

| Source | URL | Used for |
|---|---|---|
| UT Austin ECE faculty page | https://ece.utexas.edu/people/faculty/guandao-yang | Title, department, research areas, link to personal site |
| UT Austin ECE news item, September 16, 2026 | https://ece.utexas.edu/news/texas-ece-welcomes-kun-woo-cho-and-guandao-yang-faculty | Start at UT Austin (Fall 2026) |
| UT Austin ECE lab listing | https://ece.utexas.edu/research/groups/spatial-and-physical-intelligence-lab | Lab name |
| Personal homepage | https://www.guandaoyang.com/ | Role, research summary, news items |
| Group page | https://www.guandaoyang.com/group/ | Group members and research areas |
| Publications page | https://www.guandaoyang.com/publications/ | Candidate list, equal-contribution marks, code links |
| News page | https://www.guandaoyang.com/news/ | Acceptance dates; FiVA arXiv id |

## Candidate screening

| Source | URL | Version or commit | License | Used for |
|---|---|---|---|---|
| arXiv API | http://export.arxiv.org/api/query | queried for 2605.31559, 2312.05984, 2606.23489, 2504.01786, 2406.17763, 2409.15394, 2310.20685, 2410.02786, 2401.04092 | arXiv metadata | Titles, authors, versions, dates, comments |
| Candidate PDFs, first page only | https://arxiv.org/pdf/2312.05984v2, 2606.23489v2, 2406.17763v2, 2504.01786v1, 2409.15394v1, 2410.02786v1, 2401.04092v2 | versions as listed | per arXiv listing, not checked | Author blocks and affiliations; the 2310.20685v2 download was truncated, so that author block was not checked |
| hnf-derivatives | https://github.com/justachetan/hnf-derivatives | d2186198ac463cf27ef0c65f4f8ec3d6b91fe627 | MIT | LICENSE, README and `setup/README.md` (tiny-cuda-nn and `jax[cuda]` requirement) |
| MeshFlow | https://github.com/qiisun/MeshFlow | cd7b47db3290e7483b0b782838bf4e13ccd440c5 | MIT | LICENSE; README lines on CUDA, FlashAttention and training hardware |
| MeshFlow data | https://huggingface.co/datasets/qsun2001/meshflow | API metadata | MIT tag | Data license |
| BlenderGym-Open | https://github.com/richard-guyunqi/BlenderGym-Open | 67c8b48bf8c548c701b6873db6fcc6527d756385 | none found (LICENSE, LICENSE.md, LICENSE.txt, license all absent at the default-branch root) | License gate; README on API and local models |
| BlenderGym data | https://huggingface.co/datasets/richard-guyunqi/BG_bench_data | API metadata | no license field | Data license gate |
| DiffusionPDE | https://github.com/jhhuangchloe/DiffusionPDE and https://github.com/generativepde/DiffusionPDE | both 1e2bc8b9e312f3a936630a30d2f49aedabf0cea7 | CC BY-NC-SA 4.0 (identical LICENSE files) | License; README on data, checkpoints and multi-GPU training |
| NeuralCache | https://github.com/ZiluLii/NeuralCache | e184a7bfcd86ba5a962a664a6ac6f5b7d31da1bd | none found at the main root | License gate; README (JAX implementation) |
| PL-NeRF | https://github.com/mikacuy/PL-NeRF | e4f647429bf0e569c62b45305344ec81210d2718 | MIT | LICENSE; README on data sources and GPUs |
| GPTEval3D | https://github.com/3DTopia/GPTEval3D | 2382bdd4b46adc5b86a8e80081d51ae0c37fa58c | none found at the main root | License gate; README (OpenAI API key required) |

## Tools

poppler (`pdftotext`, `pdftoppm`, `pdfimages`, `pdftocairo`) for text extraction, page images and the SVG conversion of `figure7.pdf`; `shasum -a 256` for checksums; Python 3 standard library for reading the SVG path vertices.

## Added in stages 4 to 8 (2026-12-01)

| Source | URL | Version or commit | License | Used for |
|---|---|---|---|---|
| FUNCATTN `Few-Shot-Regression/` files | https://github.com/xjffff/FUNCATTN | e7daa0f71633f9881a23f40f80f20b23928ab5d6 | MIT, Copyright (c) 2026 Jiefang Xiao | Copied unmodified into `src/upstream/` with the LICENSE: `data.py`, `models.py`, `trainer.py`, `train.py`, `plot_fig2.py` |
| torch | https://pypi.org/project/torch/ | 2.15.0 | Apache-2.0 AND Apache-2.0 WITH LLVM-exception AND BSD-2-Clause AND BSD-3-Clause AND BSL-1.0 AND ISC AND MIT AND Zlib (wheel metadata) | Training and evaluation |
| numpy | https://pypi.org/project/numpy/ | 2.4.6 | BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0 (wheel metadata) | Seeding as in `train.py`, bootstrap and analysis |
| pytest | https://pypi.org/project/pytest/ | 9.2.0 | MIT (wheel metadata) | Tests |
| arXiv API | https://export.arxiv.org/api/query | queried 2026-12-01 (queries and hits in `private/novelty/arxiv-search.json`) | arXiv metadata | Novelty check in IDEAS.md |
| Semantic Scholar Graph API, citations of arXiv 2605.31559 | https://api.semanticscholar.org/graph/v1/paper/arXiv:2605.31559/citations | queried 2026-12-01 (`private/novelty/s2-citations.json`) | API terms | Later work citing the paper |
| Garnelo and Czarnecki 2023 | https://arxiv.org/abs/2305.10203 | v1 | arXiv listing | Abstract only: the Intention baseline |
| Akyurek et al. 2022 | https://arxiv.org/abs/2211.15661 | v3 | arXiv listing | Abstract only: prior work on noise in in-context regression |
| Bai et al. 2023 | https://arxiv.org/abs/2306.04637 | v2 | arXiv listing | Abstract only: prior work on noise in in-context regression |
| Garg et al. 2022 | https://arxiv.org/abs/2208.01066 | v3 | arXiv listing | Abstract only: prior work |
| Kim et al. 2019, Attentive Neural Processes | https://arxiv.org/abs/1901.05761 | v2 | arXiv listing | Abstract only: prior work |
| Does Transolver really need a Transformer? | https://arxiv.org/abs/2609.32525 | v2 | arXiv listing | Abstract only: later work on Transolver's slicing |
| HiPPO Functional Memory | https://arxiv.org/abs/2610.24501 | v3 | arXiv listing | Abstract only: work citing the paper |
| ReDT | https://arxiv.org/abs/2610.25517 | v1 | arXiv listing | Abstract only: work citing the paper |
