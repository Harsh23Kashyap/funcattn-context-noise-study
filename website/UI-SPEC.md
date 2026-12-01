# UI spec: FuncAttn's lead when the context values carry noise

Written before any site code. The research object sets the look: one few-shot task is a sine curve, the model sees K points of it, and in our test each of those points is moved up or down by Gaussian noise before the model reads it. The page draws exactly that, and then draws what the noise does to each model's error.

## Audience and job

- Readers: Professor Guandao Yang and his co-authors first, then people who work on neural operators and attention. They know the paper. They do not know this study.
- Job of the first screen: say what was asked, give the primary finding with its interval and denominator, give the control, show one real saved task and offer one action (open the case bench).
- Two halves, kept apart and labelled: the paper (what it set out to do, the method in plain terms, what we reproduced and how close we came) and our study (the noise test, its result, the case bench).
- Rules from CLAIMS.md: C1 always with C2 and C20; C3 or C4 next to C1; the baseline claims C14 to C17 always with C18 and never as a headline; the K = 40 hash prefix, if shown, is `4967677e63f5`. The finding is marked sensitive in LOCAL_STATUS.json, so the site is built and checked locally only and nothing is deployed.

## Direction (Unslop five lines)

- Product: an independent check of whether Functional Attention's lead over Intention on the paper's few-shot sine task holds when Gaussian noise is added to the context values.
- Character: exact, level, unhurried.
- World: a signal bench notebook. Cool grey paper, graphite pencil for the true curve and for Intention, one sepia ink for FuncAttn and for the noise.
- Moments: the saved task drawn as its sine curve with its 20 context points (first screen), and the closing-gap chart of mean error against noise level beside it.
- Signature: noise stems. Each context point is a small ring on the true curve with a short sepia stem to the value the model actually read. The stem appears in the saved task and in the bench legend, nowhere else.

## Type pairing

- Hanken Grotesk (variable, OFL-1.1, @fontsource-variable/hanken-grotesk 5.3.0): headings, labels, controls, chart text and every figure, with tabular numerals.
- Source Serif 4 (variable, OFL-1.1, @fontsource-variable/source-serif-4 5.3.1): paragraphs and claim sentences. The halves read like a short paper; the bench reads like an instrument.
- Weights 400 and 500, 600 only for the h1. Sentence case everywhere. No uppercase tracked labels, no italic for emphasis, no mono data labels.
- Scale in rem on a 16 px root: 0.8125 caption, 0.875 small, 1 body (serif at 1.0625), 1.25 card title, 1.5 section heading, 2.375 h1 desktop and 1.875 phone. Line height 1.6 for text, 1.2 for headings. Reading measure 66ch.
- Latin subsets only, self-hosted, `font-display: optional`, so a late font never shifts the layout.

## Palette with contrast

Measured with `python3 -m prt contrast website/palette.json` (every declared pair, light and dark).

| Role | Light | Dark | Lowest ratio |
|---|---|---|---|
| Paper (page) | #f4f5f3 | #121616 | |
| Surface (figures, bench) | #ffffff | #1a1f1f | |
| Primary text | #1b2021 | #e4e8e7 | 13.49 |
| Secondary text | #434b4c | #bac2c1 | 8.17 |
| Muted text | #5a6465 | #9aa4a3 | 5.57 |
| Accent (sepia ink): FuncAttn, noise stems, links, primary button, focus ring | #613b2b | #d9a688 | 7.75 |
| Text on accent | #ffffff | #121616 | 8.47 |
| Intention line and true curve (graphite) | #2f3536 | #d3d9d8 | 11.41 |
| Attention and Transolver lines | #6e7778 | #8f9998 | 4.2 |
| Least-squares floor line | #5f6869 | #a2abaa | 5.23 |
| Control border | #737c7d | #7f8988 | 3.91 |
| Error text | #a1301f | #f0a08f | 6.49 |

The accent marks FuncAttn, the noise stems, links, the primary button and the focus ring. Nothing else. Hairlines (#dfe3e2 light, #2b3232 dark) are decorative and carry no information. No gradients, glows or tinted surfaces.

## Spacing

4 px grid. Tokens 4, 8, 12, 16, 24, 32, 48, 64. Page edges 32 (phone 16), figure and bench padding 24 (phone 16), gaps inside a group 8 to 12, between groups 24 to 32, between sections 48 to 64. Controls at least 44 px tall. Radius 8 on controls, 12 on panels; an inner radius is the outer radius minus the padding, never under 4.

## Layout archetype

Split first screen: the question, the primary finding and the control in the left column (about 5 of 12 columns); the saved task drawn to scale in the right column, with the closing-gap chart under it. One primary action (Open the case bench) and one secondary action (Play the noise levels) sit with the figure. At 1440 px the two columns share one height; on tablet and phone they stack in reading order, figure after the finding.

Below the first screen, three short statements (what we reproduced, what we extended and measured, what the bench does), then the two halves:

1. The paper: what it set out to do, the method in plain terms, what we reproduced and how close we came (a disclosure, open by default).
2. Our study: the setup, all 20 combinations, noise 0.3, the least-squares floor, the mechanism, the checks and what was not run.
3. The case bench: pick K and a task, see its curve and its error at every noise level for all five methods, compare two methods, export the record.
4. Disclosures: methods and limits, evidence and checks, sources and licenses.

## Signature visualisation

The saved task (task 0 of 2,000 at K = 20, picked by position): the true curve A sin(x minus phase) over the scored range in graphite, the 20 context points as rings on it, and from each ring a sepia stem to the value the models read at the selected noise level. The noise draws are fixed per task (common random numbers), so moving between levels only rescales the stems. A readout under it gives FuncAttn's and Intention's error on this task at that level, from claim C23.

The closing-gap chart: mean squared error on a log axis against the five noise levels at K = 20, FuncAttn in sepia (solid, ring markers) and Intention in graphite (dashed, square markers), each labelled at its right end so colour is never the only cue. A bracket between the two lines at noise 0, 0.1 and 0.3 carries the ratio from C3, C1 and C7. A table under the chart lists the same ten means (C26).

The bench reuses the curve (without stems, since only the saved task's noise draws are stored) and adds a noise ladder: one row per method, five cells per row, each the task's error at one noise level, with the two compared methods drawn first.

## Control states

- Buttons, selects and the number field: rest, hover (surface step inside `@media (hover: hover)`), focus-visible (3 px accent ring, 2 px offset), active (scale 0.98), disabled (muted text, no pointer).
- Noise-level chips are a radio group of buttons with `aria-pressed`.
- Data: loading (`aria-busy` status line), an explained error with a Retry button, ready (`data-ready` on `#app`). Storage denied or corrupt: preferences fall back to defaults and the page keeps working.
- Export: a status line names the file after the download.

## Motion

No entrance motion. One user-started playback: Play the noise levels steps the saved task through noise 0, 0.01, 0.03, 0.1 and 0.3, one level every 900 ms, then stops. Pause and Reset are always there; a hidden tab pauses it. Under `prefers-reduced-motion` the play controls are hidden and the figure shows noise 0.1, the primary level, with its readout. Transitions name their properties (color, background-color, border-color, opacity, transform), 120 ms, one ease-out curve.

## Copy tone

Plain and specific. Claim sentences are inserted verbatim from claims.json with their id in small muted text. No number appears that is not in a claim, except axis ticks, structural numbers listed in `claims-allow.txt` and the per-task values in the bench, which come from the 200,000 values of the run of record (C24) and are compared back by `build/check_projection.py` and the export checker. Headings name their own setting, so a claim about noise 0.3 never sits under a heading about noise 0.1. Labels and headings have no trailing periods. No hype, no exclamation marks, no em or en dashes.

## References used

1. Unslop by Damir Sokolovsky (CC BY 4.0, commit 620163e), SKILL.md and references/signs.md: one rich moment (the saved task and its chart) over quiet chrome, one accent per chart, sentence case, no stat-card decoration; the screenshot audit in UNSLOP_REVIEW.md follows its sign list.
2. The /ui skill's design-lead method, banned palette and five default looks: a token plan written before code, and cool grey paper with graphite and a dark sepia ink instead of cream, a high-contrast serif and terracotta, or near-black with one acid accent.
3. Figure 2 of the paper (MSE against the number of observations on a log axis): our chart keeps a log error axis and the same method names, so a reader can hold it next to the paper's figure, but puts noise level on the x axis.
4. PROTOCOL.md, Data: tasks are A sin(x minus phase) with A in [0.1, 5], phase in [0, pi], positions in [-6, 6] and one noise draw per context point reused at every level. The curve's axes, the fixed stems and the rescaling between levels follow it.
5. The WCAG 2.2 contrast thresholds as implemented by `prt contrast` (4.5 for text, 3 for large text and lines): every colour pair above is measured, not judged from a screenshot.

The /ui skill's floating toolbar, custom cursor and in-page editor are for self-contained HTML drafts. They are left out because this is a static site under the package standard, and they would add controls a reader does not need.

## As built (added after the build; the sections above are unchanged except the accent)

- Accent: the first choice, petrol #11616e (dark #6cc0c9), came within 0.3 CIEDE2000 of #0c616e, which another site registered at 10:18 while this one was being built. The spec and palette now use sepia #613b2b (dark #d9a688); `prt registry-check` passes with at least 18.3 to every entry. This entry is checked, not registered: `prt registry-claim` writes outside the package.
- Charts use a mid sepia ink, #8b5a3c (5.3 to 1 on paper), for the FuncAttn line, its markers and the noise stems, because the dark accent read as black next to graphite at 2 px. Text, links and the button keep #613b2b.
- The stem appears in the saved task and its key only. The bench draws each task's true curve without stems, since only the saved task's noise draws are kept on the page.
- Claim sentences are written into the HTML at build time (`vite.config.ts`), so the reading text does not wait for `data.json`, nothing shifts when it arrives (layout shift 0) and the site gate's claims scan sees every printed number.
- Charts are drawn at their host's width and redrawn on resize, so 12 px chart text stays 12 px on a phone.
- The reproduction, setup, mean-error and 20-cell disclosures are closed by default, so the 200% text page fits under Chrome's 16,384 px full-page capture. A visible paragraph, "How close we came without noise, one training seed", keeps the reproduction's outcome on the page.
- Tables wider than their region show "Scroll sideways to see every column".
