# Paper selection

Checked 2026-12-01. Ten candidates from 2023 on, all listed on the professor's publications page (https://www.guandaoyang.com/publications/). Authorship was checked three ways: the paper's own author block (arXiv PDF or source), the co-author overlap with his Ph.D. advisors and postdoc hosts named on the UT ECE faculty page (Belongie, Hariharan, Guibas, Wetzstein), and his own list. Licenses were read from the LICENSE file at the repository's default branch, with the HEAD commit recorded. An earlier eligibility preliminary review was re-verified claim by claim; the corrections are noted inline.

Feasibility gate (hard): authorship, open-access text, artifact (runnable or reimplementable), licensed data, compute fit on a CPU-only Apple laptop with free tools, and a scale at which the paper's effect should still show. Substance scores (out of 100) are given only to candidates that pass the gate.

No candidate was named by the professor, so the ranking below decides.

## C1. Functional Attention: From Pairwise Affinities to Functional Correspondences

- Venue, year: ICML 2026 (PMLR 306). arXiv 2605.31559v1, 29 May 2026, 26 pages, CC BY 4.0.
- Authors: Jiefang Xiao, Maolin Gao, Simon Weber, Guandao Yang, Daniel Cremers. Yang is 4 of 5. Author block: "ECE, University of Texas at Austin, USA". The other authors are at TUM and MCML (Xiao, Gao, Cremers) and Oxford (Weber).
- Open access: https://arxiv.org/abs/2605.31559
- Code: https://github.com/xjffff/FUNCATTN, MIT ("Copyright (c) 2026 Jiefang Xiao"), HEAD e7daa0f (2026-08-11).
- Data: the few-shot sinusoid tasks are generated in code (`Few-Shot-Regression/data.py`: amplitude in [0.1, 5], phase in [0, pi], x in [-6, 6]), so no external data or data license is involved. The PDE sets are Google Drive folders linked from the repository READMEs with no license statement I could find; they are not needed here. The Hugging Face checkpoints (JayXI/FuncAttn, tagged MIT) are PyTorch `.pt` pickles for the PDE tasks only and are not used.
- Gate: authorship pass; access pass; artifact pass (the authors' own code for the sinusoid experiment, 730 lines of Python importing only torch, numpy and matplotlib); data pass (synthetic); compute fit pass, expected but not yet measured: Figure 2 needs 4 reported models trained twice (K = 4 and K = 32), 50,000 Adam steps each at batch size 8 with MLP widths of 128 to 1,000; scale pass, because the sinusoid experiment runs at the paper's own scale. The PDE tables (A40 GPU, 500 epochs, Table 10) are out of scope.
- Substance: scientific value 21/30, centrality 15/25, headroom 16/20, scale invariance 15/15, application and fit 6/10. Total 73.
  - Value: the paper reports FuncAttn MSE "up to three orders of magnitude lower than vanilla attention and Transolver, and one order of magnitude lower than Intention" on few-shot sine regression (Figure 2). A study can test which part of the mechanism produces the gap: the least-squares solve, the soft slicing, or the shared encoder.
  - Centrality: his most recent accepted paper (news item dated 2026-04-30), but he is a middle author and the lead group is TUM. The topic touches the geometry and physical-intelligence interests on his group page through functional maps and operator learning.
  - Headroom: the paper lists a simple softmax basis, no approximation guarantees, an unstudied compression ratio k/n and untried regularizers as limitations. The sinusoid task leaves noisy observations, frequency shift and the choice of k untested. The code also differs from the paper's description in ways that can be tested directly (see SOURCES.md and READ_COVERAGE.json open questions).
  - Fit: a small, software-only reproduction of an attention mechanism for in-context prediction.

## C2. Accurate Differential Operators for Hybrid Neural Fields

- Venue, year: CVPR 2025 (pp. 530-539). arXiv 2312.05984v2, updated 2025-06-01, 20 pages.
- Authors: Aditya Chetan, Guandao Yang, Zichen Wang, Steve Marschner, Bharath Hariharan. Yang is 2 of 5. Author block: Cornell University (his Cornell address). Hariharan was his Ph.D. advisor.
- Open access: https://arxiv.org/abs/2312.05984
- Code: https://github.com/justachetan/hnf-derivatives, MIT ("Copyright (c) 2023 Aditya Chetan"), HEAD d218619 (2025-06-05).
- Data: `data/armadillo.obj` and `data/sphere.obj` in the repository. The preliminary review attributes the armadillo to the Stanford 3D Scanning Repository; I did not re-check those terms in this stage. The sphere is synthetic and has exact derivatives.
- Gate: authorship pass; access pass; artifact conditional: `setup/README.md` installs tiny-cuda-nn from its git source and `jax[cuda]`, neither of which runs on a CPU-only Mac, so the hash-grid field would have to be reimplemented in pure PyTorch and the baseline would not be the authors' code; data pass with the caveat above; compute fit pass after reimplementation (one shape); scale pass.
- Substance: scientific value 22/30, centrality 18/25, headroom 14/20, scale invariance 11/15, application and fit 5/10. Total 70. Centrality is higher than C1 because he is second author and neural-field geometry has been his line of work since 2021. Scale invariance is lower because a PyTorch hash grid differs from tiny-cuda-nn (precision, hashing), so a mismatch with the paper's numbers would be hard to attribute.

## C3. DiffusionPDE: Generative PDE-Solving Under Partial Observation

- Venue, year: NeurIPS 2024. arXiv 2406.17763v2 (his publications page links arXiv 2412.07674, which his news page uses for FiVA; the arXiv API returns DiffusionPDE at 2406.17763).
- Authors: Jiahe Huang, Guandao Yang, Zichen Wang, Jeong Joon Park. Yang is 2 of 4. Author block: Stanford University for Yang, University of Michigan for the others.
- Code: https://github.com/jhhuangchloe/DiffusionPDE and https://github.com/generativepde/DiffusionPDE, both HEAD 1e2bc8b with the same LICENSE: CC BY-NC-SA 4.0 ("Attribution-NonCommercial-ShareAlike 4.0 International"), copyright 2024 the four authors.
- Data: training sets, test sets and pretrained models on Google Drive (README); no separate data license found.
- Gate: authorship pass; access pass; artifact pass for non-commercial use, with share-alike terms on any derived code; data unclear; compute fit marginal: training uses `torchrun --nproc_per_node=3`, and inference runs a guided diffusion sampler per instance. The preliminary review reported 2,000 guided steps per instance and a float64 sampler; I did not re-check either in this stage.
- Substance: scientific value 23/30, centrality 18/25, headroom 13/20, scale invariance 4/15, application and fit 5/10. Total 63. Only a few instances would fit the budget, far below the test sets behind its claims.

## C4. MeshFlow: Mesh Generation with Equivariant Flow Matching

- Venue, year: SIGGRAPH 2026. arXiv 2606.23489v2 (2026-08-21).
- Authors: Qi Sun, Kiyohiro Nakayama, Jing Nathan Yan, Qixing Huang, Alexander Rush, Leonidas Guibas, Gordon Wetzstein, Jing Liao, Guandao Yang. Yang is 9 of 9. Author block: The University of Texas, Austin.
- Code: https://github.com/qiisun/MeshFlow, MIT ("Copyright (c) 2026 qiisun"), HEAD cd7b47d. Data: Hugging Face qsun2001/meshflow, card license tag MIT; the upstream mesh sources' own terms were not checked.
- Gate: fail on compute fit. The README says the code "is tested with Python 3.10, PyTorch 2.4.1, CUDA 12.4, and FlashAttention 2.6.3" and reports training on "8xNVIDIA RTX 4090 24G (4xA100) for about 2-3 days". No CPU-scale component shows the paper's effect.

## C5. BlenderGym: Benchmarking Foundational Model Systems for Graphics Editing

- Venue, year: CVPR 2025 (Highlight). arXiv 2504.01786v1.
- Authors: Yunqi Gu, Ian Huang, Jihyeon Je, Guandao Yang, Leonidas Guibas. Yang is 4 of 5. Author block: Stanford University.
- Code: https://github.com/richard-guyunqi/BlenderGym-Open, HEAD 67c8b48: no LICENSE, LICENSE.md, LICENSE.txt or license file at the root of the default branch. Data: Hugging Face richard-guyunqi/BG_bench_data, no license field in the dataset card metadata.
- Gate: fail on artifact license and data license. It also needs Blender plus vision-language models, either through paid APIs or local open models.

## C6. Neural Control Variates with Automatic Integration

- Venue, year: SIGGRAPH 2024. arXiv 2409.15394v1, 9 pages. His publications page titles it "via Automatic Integration".
- Authors: Zilu Li, Guandao Yang, Qingqing Zhao, Xi Deng, Leonidas Guibas, Bharath Hariharan, Gordon Wetzstein. His page marks Li and Yang as equal contribution. Author block: Stanford University for Yang.
- Code: none linked from his publications page or the arXiv record.
- Gate: fail on artifact. A reimplementation from the paper alone would have no reference code to check fidelity against.

## C7. Neural Caches for Monte Carlo Partial Differential Equation Solvers

- Venue, year: SIGGRAPH Asia 2023, DOI 10.1145/3610548.3618141.
- Authors (his publications page): Zilu Li, Guandao Yang (equal contribution), Xi Deng, Christopher De Sa, Bharath Hariharan, Steve Marschner. The author block was not checked: his page links only the ACM Digital Library, which blocks scripted access, and no arXiv version is linked.
- Code: https://github.com/ZiluLii/NeuralCache, HEAD e184a7b, a JAX implementation per its README, with no LICENSE file at the root of main.
- Gate: fail on artifact license; open-access text not confirmed.

## C8. NeRF Revisited: Fixing Quadrature Instability in Volume Rendering

- Venue, year: NeurIPS 2023. arXiv 2310.20685v2.
- Authors: Mikaela Angelina Uy, Kiyohiro Nakayama, Guandao Yang, Rahul Krishna Thomas, Leonidas Guibas, Ke Li. Yang is 3 of 6. The author block was not checked because the PDF download was truncated at check time; authorship rests on his publications page and the Guibas and Nakayama co-authorship.
- Code: https://github.com/mikacuy/PL-NeRF, MIT ("Copyright (c) 2023 Mikaela Uy"), HEAD e4f6474. Data: Blender scenes from Google Drive and a Stanford download server (README); dataset terms not checked.
- Gate: fail on compute fit. The README says it "was tested with CUDA 11.3 using an NVIDIA V100, A5000 and RTX GPUs", and per-scene NeRF training is GPU-scale.

## C9. GPT-4V(ision) is a Human-Aligned Evaluator for Text-to-3D Generation

- Venue, year: CVPR 2024. arXiv 2401.04092v2.
- Authors: Tong Wu, Guandao Yang, Zhibing Li, Kai Zhang, Ziwei Liu, Leonidas Guibas, Dahua Lin, Gordon Wetzstein. His page marks the first three as equal contribution. Stanford University appears in the author block; the per-author mapping was not checked.
- Code: https://github.com/3DTopia/GPTEval3D, HEAD 2382bdd, no LICENSE file at the root of main. The README requires an OpenAI API key.
- Gate: fail (paid API, no code license).

## C10. Robust Symmetry Detection via Riemannian Langevin Dynamics

- Venue, year: SIGGRAPH Asia 2024. arXiv 2410.02786v1.
- Authors: Jihyeon Je, Jiayi Liu, Guandao Yang, Boyang Deng (equal contribution), Shengqu Cai, Gordon Wetzstein, Or Litany, Leonidas Guibas. Author block: Stanford University.
- Code: none linked from his publications page (project website only).
- Gate: fail on artifact.

## Scores of the gate survivors

| Candidate | Value /30 | Centrality /25 | Headroom /20 | Scale /15 | Fit /10 | Total |
|---|---:|---:|---:|---:|---:|---:|
| C1 Functional Attention (sinusoid regression) | 21 | 15 | 16 | 15 | 6 | 73 |
| C2 Hybrid neural field derivatives | 22 | 18 | 14 | 11 | 5 | 70 |
| C3 DiffusionPDE | 23 | 18 | 13 | 4 | 5 | 63 |

## Chosen paper and why it won

Chosen: C1, Functional Attention (ICML 2026), reproducing its few-shot sinusoid regression experiment (Section 5.1, Figure 2, Appendix C.1, Table 8).

- It is the only survivor whose experiment runs on the authors' own MIT code, with pip-installable dependencies and data generated in code, at the paper's own scale. C2 is close on substance (70 against 73), but its original code needs a compile-from-source CUDA library, so it would be a reimplementation from the first step. C3 cannot reach the scale its claims rest on.
- The experiment has a measurable claim with a stated mechanism: FuncAttn "regresses spectral coefficients via least-squares" while attention "interpolates values through normalized affinities". That claim can be tested directly at this scale.
- Main weakness of the choice: Yang is a middle author on this paper, so it is less central to his own lead projects than C2 or C3. It is still his newest accepted paper and sits inside the interests his group page lists.
