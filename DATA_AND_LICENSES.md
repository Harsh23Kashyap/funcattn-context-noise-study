# Data and licenses

## Data

- No external dataset. Every task is a synthetic sinusoid from the paper's few-shot regression family (Section 5.1), generated from fixed seeds by `common.make_episodes` under the rules in PROTOCOL.md, Data: amplitude uniform on [0.1, 5], phase uniform on [0, pi], 200 positions uniform on [-6, 6], K context points drawn from those 200.
- Evaluation cohort: 2,000 episodes at each of K = 5, 10, 20 and 40, with the same tasks, positions and noise draws for every method and noise level. The per-K sha256 is in `results/extension/eval/meta.json` (K = 40 prefix `4967677e63f5`).
- Models: four checkpoints trained here at seed 0 with the authors' code (`results/baseline-dev/checkpoints/`, sealed). The authors' Hugging Face checkpoints cover the PDE tasks and were not used.
- Outputs: `results/` (per-episode errors, analysis, validation, rerun) and `website/public/` (projected from validated results only).
- Paper: arXiv 2605.31559v1, CC BY 4.0. The PDF is not redistributed. BASELINE_FIDELITY.md quotes Figure 2 (bottom) values read from the paper's vector source, with attribution.

## Licenses

| Part | License | Holder |
|---|---|---|
| Our code, text, results and site source (everything not listed below) | MIT, `LICENSE` | Harsh Kashyap |
| `src/upstream/` (five files from FUNCATTN e7daa0f) | MIT, `src/upstream/LICENSE` | Jiefang Xiao, 2026 |
| Fonts shipped in `website/dist/` | SIL Open Font License 1.1 | The Hanken Grotesk Project Authors; the Source Serif 4 authors (license file in the npm package) |
| Python dependencies (installed from `environment/uv.lock`, not shipped) | license expressions in SOURCES.md | their authors |
| Site build tools (not shipped) | MIT and Apache-2.0, listed in THIRD_PARTY_NOTICES.md | their authors |

No dependency requires a license other than MIT for our code.
