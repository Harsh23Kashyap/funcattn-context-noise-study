# Third-party notices

Checked at the handoff stage (2026-12-01) against `deployment/PUBLIC_ALLOWLIST.txt`: the third-party material in allowlisted paths is the upstream code in `src/upstream/`, the two fonts in `website/dist/`, and the paper values quoted in BASELINE_FIDELITY.md. `website/node_modules/` must not be shipped.

## Code this study runs

- Functional Attention, few-shot regression files from the authors' FUNCATTN repository at commit e7daa0f, MIT License, "Copyright (c) 2026 Jiefang Xiao". Copied unmodified into `src/upstream/` with its `LICENSE`.
- Python dependencies (torch 2.15.0, numpy 2.4.6, pytest 9.2.0 and their requirements) are installed from `environment/uv.lock` and not shipped. Their license expressions, read from the wheel metadata, are in SOURCES.md.

## Website

Shipped in `website/dist/`:

- Hanken Grotesk, SIL Open Font License 1.1, Copyright 2021 The Hanken Grotesk Project Authors (https://github.com/marcologous/hanken-grotesk). Latin subset, from the npm package `@fontsource-variable/hanken-grotesk` 5.3.0.
- Source Serif 4, SIL Open Font License 1.1, license file shipped in the npm package `@fontsource-variable/source-serif-4` 5.3.1. Latin subset.

Build tools only, not shipped: Vite 7.3.8 (MIT), TypeScript 5.9.3 (Apache-2.0), esbuild 0.28.2 (MIT), Rollup 4.69.1 (MIT), PostCSS 8.5.34 (MIT). Exact versions are in `website/package-lock.json`.

## Design review method

- Unslop by Damir Sokolovsky (https://x.com/heydamir, https://heydamir.design/unslop), licensed under CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/), commit 620163e. Its SKILL.md and references/signs.md were the checklist for the screenshot review in `website/UNSLOP_REVIEW.md` and for the direction in `website/UI-SPEC.md`. No Unslop text, code or image is copied into the site; the review names signs in short form.

## Paper material

- Figure 2 (bottom) values in BASELINE_FIDELITY.md and FINDINGS.md were read from the vector source of "Functional Attention: From Pairwise Affinities to Functional Correspondences" (Xiao, Gao, Weber, Yang and Cremers, arXiv 2605.31559v1), licensed under CC BY 4.0. Short quotes from the paper's text are attributed where they appear. The PDF and its source bundle are not redistributed.
