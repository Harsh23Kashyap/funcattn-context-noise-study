# Unslop review: study-004 site

Method: Unslop by Damir Sokolovsky (CC BY 4.0, commit 620163e), SKILL.md and references/signs.md, applied to the QA screenshots in `qa/screenshots/` viewed as images. Crops used for the review are in `qa/review/`.

## Direction

- Product: an independent check of whether Functional Attention's lead over Intention on the paper's few-shot sine task holds when Gaussian noise is added to the context values.
- Character: exact, level, unhurried.
- World: a signal bench notebook. Cool grey paper, graphite pencil for the true curve and Intention, one sepia ink for FuncAttn and for the noise.
- Moments: the saved task drawn as its sine curve with its 20 context points, and the closing-gap chart beside the finding.
- Signature: noise stems, a ring on the true curve with a stem to the value the model read. Used in the saved task and its key only.

The amount of slop was light (polish mode), so the sections, their order and the content stayed as built.

## QA runs

| Run | Report generated (IST) | Passed | Failed | Kept in |
|---|---|---|---|---|
| 1 | 10:13:57 | 36 | 7 | `qa/history/qa-report-2026-12-01T04-50-45-634Z.json` |
| 2 | 10:21:28 | 43 | 0 | `qa/history/qa-report-2026-12-01T04-56-56-328Z.json` |
| 3 | 10:27:38 | 43 | 0 | `qa/history/qa-report-2026-12-01T05-00-21-904Z.json` |
| 4 | 10:31:02 | 43 | 0 | `qa/qa-report.json` |

Run 1 failed on page overflow at phone width and at 200% and 250% text, on two text elements squeezed to 1 px (a visually hidden status line and a visually hidden heading) and on Lighthouse layout shift (0.18 mobile, 0.26 desktop, desktop performance 87). Runs 2 to 4 followed the fixes below; run 4 has Lighthouse performance 100 and accessibility 100 on both presets with layout shift 0.

## Signs found, where, and the fix

1. Layout, phone and enlarged text: the case bench figure and the method selects pushed the page to 577 px at phone width and 1,502 px at 250% text, because grid tracks took the width of the 30rem table and selects took the width of their longest option. Fix: `minmax(0, 1fr)` tracks, `min-width: 0` on grid children, selects capped at the field width.
2. Layout shift: claim sentences were filled in by script after `data.json` arrived, so the first screen moved. Fix: the build writes every claim into the HTML, plot boxes reserve their aspect ratio, and the loading line sits over the plot box instead of above it.
3. Type: automatic hyphenation split numbers across lines ("8.57e-" then "4") and broke words in claims. Fix: manual hyphenation in reading text; e-notation numbers are kept on one line.
4. Type: Source Serif 4 set old-style figures in prose next to lining figures in tables. Fix: lining figures everywhere, proportional in prose and tabular in tables.
5. Components: the "tie" marker in the 20-cell table was a bordered pill, and the cell class reused its name, so every tie cell drew a box. Fix: plain muted text and a one-step surface tint on tie cells.
6. Color: at 2 px the dark sepia stems and FuncAttn line read as black next to graphite on the light theme. Fix: a mid sepia chart ink, #8b5a3c (5.3 to 1 on paper, declared in `palette.json`), for lines, markers and stems; the darker accent stays for text, links and the button.
7. Spacing: the readout kept a three-line minimum height on desktop, leaving an empty band above the playback row. Fix: one line at desktop width, three below it.
8. Chart: the 1.18× bracket label at noise 0.3 sat on the dashed Intention line. Fix: the last bracket and its label are drawn right of the points, with the two end labels above and below.
9. Chart text: charts drawn at a fixed 640 unit width shrank 12 px labels to about 6 px on a phone and under 11 px in the bench. Fix: each chart is drawn at its host's width and redrawn on resize.
10. Tables: a column cut at the edge of a scroll region on a narrow screen looked like missing data. Fix: a muted line "Scroll sideways to see every column" appears only when a table is wider than its region.
11. Copy: "least squares" in lower case as a table row label. Fix: "Least squares" in tables, lower case inside sentences.
12. Controls: the bench's Previous and Next buttons were transparent beside a white number field. Fix: one control surface for all bench controls.
13. Not a sign, but the same pass: the first accent, petrol #11616e, ended up 0.3 CIEDE2000 from #0c616e, which another site registered at 10:18 while this site was being built. The accent became sepia #613b2b, at least 18.3 from every registry entry; `prt registry-check` passes.

Checked and not found: hue gradients, gradient text, glows, colored shadows, blobs, emoji, sparkles, uppercase tracked labels, weights above 600, italic emphasis, pulsing or looping motion, `transition-all`, hover scaling, hype words, exclamation marks, trailing periods on labels and buttons, badges, stat-card decoration, more than one primary action per section, a greeting headline.

Template check: with another product's name the page would not fit. The headline, the curve with its noise stems and the closing-gap chart only describe this study.

## Enlarged text

- `qa/screenshots/tablet-text-200.png` (768 by 16,025 px) is complete and reads cleanly: one column, no overflow, no squeezed text, tables scroll inside their regions with the hint shown. Four disclosures are closed by default so the page fits under Chrome's 16,384 px capture limit; the expanded screenshots show them open.
- `qa/screenshots/phone-text-250.png` is 41,436 px tall. Chrome's full-page capture stops at 16,384 px and repeats the top of the page below that line, so the PNG is faithful only above it. The rest was reviewed from 50 viewport captures at the same settings (390 by 844, 250% root text), kept as eight-tile sheets in `qa/review/phone250-tiles-1.png` to `-7.png`. They read cleanly: one column, long file paths wrap inside their line, nothing overlaps or leaves the viewport.

## Left as is

- Claim C22 prints 3.070e-3 and 2.015e-3 to four significant figures while the rest of the page uses three. Claim text is kept verbatim from claims.json.
- At some widths the 1.52× label touches the dashed Intention line near noise 0.1.
- Chart text is in CSS pixels. Browser zoom scales it with the page, but the QA's 200% and 250% runs scale only rem-based text, so chart labels stay at 12 px there.
- Not checked by any run here: a spoken screen-reader session and a usability test with people (listed as unverified in `qa/qa-report.json`).
