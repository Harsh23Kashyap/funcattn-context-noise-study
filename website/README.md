# Site: FuncAttn's lead when the context values carry noise

Static site for study-004, built from the package's validated results. Built from the toolkit's site starter; the design is in `UI-SPEC.md` and the screenshot review in `UNSLOP_REVIEW.md`.

## Build

```
npm ci
npm run build        # writes public/data.json and public/cases-<K>.json, type-checks, then dist/
npm run check        # compares every field in dist/ with claims.json and results/
```

`npm run build` needs only Node and the system `python3`. Two inputs are committed so it does not need torch:

- `build/cohort-extract.json`, written by `npm run cohort` (`build/extract_cohort.py`, run with `../environment/.venv/bin/python`). It regenerates the evaluation tasks from PROTOCOL.md, Data, and refuses to write unless the sha256 matches `results/extension/eval/meta.json` at all four K.
- Claims C23 to C26 in `../claims.json`, written by `npm run claims` (`build/site_claims.py`) from the raw files.

## Files

- `index.html`, `404.html`, `src/`: the page. Claim sentences are written into the HTML at build time by the plugin in `vite.config.ts`.
- `build/project_data.py`: refuses to build unless every validation passed, its inputs are unchanged, the rerun matched and the per-episode file matches `MANIFEST.sha256`.
- `tools/check_case_export.py <file> [--selftest]`: checks a case-bench export against the per-episode file; `--selftest` also requires four planted corruptions to be rejected.
- `claims-allow.txt`: structural numbers on the page that are not results.
- `qa.config.json`: input for `node ../../../toolkit/qa/qa.mjs <package>`.
- `palette.json`, `design-entry.json`: contrast pairs and the design registry entry.

The base path comes from `SITE_BASE` (default `./`). Nothing here is deployed.
