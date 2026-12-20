import "./base.css";
import "./style.css";
import { loadData, loadCases, type StudyData, type CaseFile } from "./data";
import { drawCurve, drawGap } from "./charts";
import { Playback, reducedMotion } from "./playback";
import { readPrefs, writePrefs } from "./prefs";
import { downloadJson } from "./export";

const $ = <T extends HTMLElement>(sel: string) => document.querySelector<T>(sel)!;
const status = $("#status");
const errorBox = $("#error");
const app = $("#app");
const PREFS_KEY = "study004-bench";
const LEVEL_NAMES = ["0", "0.01", "0.03", "0.1", "0.3"];
const PRIMARY_LEVEL = 3;

// One number format for errors across the page: three significant figures in e notation, as in the claims.
export function sci(v: number): string {
  if (v === 0) return "0";
  const [m, e] = v.toExponential(2).split("e");
  return `${m}e${Number(e)}`;
}
// toPrecision keeps trailing zeros (1.80 beside 3.73), so every ratio in a row shows three significant figures.
const ratio3 = (v: number) => (!Number.isFinite(v) ? "not defined" : Math.abs(v) >= 1000 ? Math.round(v).toLocaleString("en-US") : v.toPrecision(3));

let data: StudyData;
const caseFiles = new Map<number, CaseFile>();
let level = PRIMARY_LEVEL;
let playback: Playback | undefined;

interface BenchPrefs { K: number; task: number; a: string; b: string }
const defaults: BenchPrefs = { K: 20, task: 0, a: "FuncAttn", b: "Intention" };
let bench: BenchPrefs = { ...defaults };

function fillClaims(): void {
  const byId = new Map(data.claims.map((c) => [c.id, c]));
  document.querySelectorAll<HTMLElement>("[data-claim]").forEach((node) => {
    const c = byId.get(node.dataset.claim!);
    // The build already wrote each claim into the page; this keeps the page and data.json in step.
    if (c && node.textContent !== c.text) node.textContent = c.text;
    const tag = node.nextElementSibling;
    if (c && tag?.classList.contains("cid")) tag.setAttribute("title", `Evidence label: ${c.label}`);
  });
}

function drawSaved(): void {
  const s = data.saved;
  const sigma = data.sigmas[level];
  const reach = Math.max(s.amplitude, ...s.y_clean.map((y, i) => Math.abs(y + data.sigmas[4] * s.z[i])));
  drawCurve($("#saved-plot"), {
    amplitude: s.amplitude, phase: s.phase, yMax: Math.ceil(reach * 1.1 * 2) / 2,
    points: s.x.map((x, i) => ({ x, y: s.y_clean[i], read: s.y_clean[i] + sigma * s.z[i] })),
    title: `Saved task 0, curve ${s.curve_label}, 20 context points at noise ${LEVEL_NAMES[level]}`,
  });
  document.querySelectorAll<HTMLButtonElement>(".levels .chip").forEach((b) => b.setAttribute("aria-pressed", String(Number(b.dataset.level) === level)));
  const fa = s.mse_display.FuncAttn[level], it = s.mse_display.Intention[level];
  $("#readout").textContent = `Task 0 at noise ${LEVEL_NAMES[level]}: FuncAttn ${fa}, Intention ${it} (mean squared error, C23)`;
}

function setLevel(i: number): void {
  level = i;
  drawSaved();
}

function drawTables(): void {
  const c = data.chart;
  drawGap($("#gap-chart"), {
    sigmas: data.sigmas, funcattn: c.mean_mse.FuncAttn, intention: c.mean_mse.Intention,
    brackets: c.brackets.map((b) => ({ index: data.sigmas.indexOf(b.sigma), label: b.label })),
    title: "Mean squared error at 20 context points against noise level, FuncAttn and Intention",
  });
  const rows = (["FuncAttn", "Intention"] as const).map((m) => `<tr><th scope="row">${m}</th>${c.mean_display[m].map((v) => `<td>${v}</td>`).join("")}</tr>`);
  $("#means-table tbody").innerHTML = rows.join("");
  const byK = new Map<number, string[]>();
  for (const cell of data.cells) {
    const [r, lo, hi] = cell.display;
    const mark = cell.category === "tie" ? `<span class="tie">tie</span>` : "";
    const list = byK.get(cell.K) ?? [];
    list.push(`<td class="cat-${cell.category}">${r} <span class="ci">(${lo} to ${hi})</span>${mark}</td>`);
    byK.set(cell.K, list);
  }
  $("#cells-table tbody").innerHTML = [...byK].map(([K, tds]) => `<tr><th scope="row">${K}</th>${tds.join("")}</tr>`).join("");
  $("#provenance").textContent = `Package version ${data.package_version}. Data sha256 ${data.data_sha256}. Per-episode file sha256 ${data.per_episode_sha256}.`;
}

function setupPlayback(): void {
  const play = $<HTMLButtonElement>("#play"), pause = $<HTMLButtonElement>("#pause"), reset = $<HTMLButtonElement>("#reset");
  const state = $("#playstate");
  const sync = () => { $("#playback").hidden = reducedMotion.matches; };
  sync();
  reducedMotion.addEventListener("change", () => { playback?.pause(); sync(); if (reducedMotion.matches) setLevel(PRIMARY_LEVEL); });
  playback = new Playback(LEVEL_NAMES.length, 900, setLevel, (s) => {
    state.textContent = s === "playing" ? "Playing" : s === "paused" ? "Paused" : "Done";
    play.disabled = s === "playing";
    pause.disabled = s !== "playing";
  });
  play.addEventListener("click", () => {
    if (level === LEVEL_NAMES.length - 1) playback!.jump(0);
    playback!.play();
  });
  pause.addEventListener("click", () => playback!.pause());
  reset.addEventListener("click", () => { playback!.reset(); state.textContent = "Not started"; });
  document.querySelectorAll<HTMLButtonElement>(".levels .chip").forEach((b) =>
    b.addEventListener("click", () => { playback!.pause(); playback!.jump(Number(b.dataset.level)); }));
}

function methodOptions(sel: HTMLSelectElement, value: string): void {
  sel.innerHTML = data.methods.map((m) => `<option value="${m}">${m === "FamilyOLS" ? "Least squares on sin and cos" : m}</option>`).join("");
  sel.value = value;
}

const methodName = (m: string) => (m === "FamilyOLS" ? "least squares" : m);
const rowName = (m: string) => (m === "FamilyOLS" ? "Least squares" : m);

function validPrefs(p: BenchPrefs): BenchPrefs {
  const K = data.K_grid.includes(Number(p.K)) ? Number(p.K) : defaults.K;
  const task = Number.isInteger(Number(p.task)) && p.task >= 0 && p.task <= 1999 ? Number(p.task) : defaults.task;
  const a = data.methods.includes(p.a) ? p.a : defaults.a;
  const b = data.methods.includes(p.b) && p.b !== a ? p.b : a === defaults.b ? defaults.a : defaults.b;
  return { K, task, a, b };
}

async function ensureCases(K: number): Promise<CaseFile> {
  const cached = caseFiles.get(K);
  if (cached) return cached;
  const file = await loadCases(data.cases[String(K)].file, K);
  caseFiles.set(K, file);
  return file;
}

function renderBench(file: CaseFile): void {
  const { K, task, a, b } = bench;
  const amp = file.amplitude[task], phase = file.phase[task];
  $("#case-title").textContent = `Task ${task} of 2,000 at K = ${K}`;
  drawCurve($("#case-plot"), { amplitude: amp, phase, yMax: 5.5, title: `True curve of task ${task} at K = ${K}` });
  $("#case-curve").textContent = `True curve ${amp.toFixed(2)} sin(x - ${phase.toFixed(2)}), drawn at the scale shared by all tasks. Only the saved task above keeps its noise draws on this page.`;
  const order = [a, b, ...data.methods.filter((m) => m !== a && m !== b)];
  const rows = order.map((m, i) => {
    const vals = file.mse[m][task];
    const cls = i === 0 ? "pick-a" : i === 1 ? "pick-b" : "";
    return `<tr class="${cls}"><th scope="row">${rowName(m)}</th>${vals.map((v) => `<td>${sci(v)}</td>`).join("")}</tr>`;
  });
  const ra = file.mse[a][task], rb = file.mse[b][task];
  const ratios = rb.map((v, i) => v / ra[i]);
  rows.push(`<tr class="ratio-row"><th scope="row">${rowName(b)} over ${methodName(a)}</th>${ratios.map((r) => `<td>${ratio3(r)}</td>`).join("")}</tr>`);
  $("#ladder-body").innerHTML = rows.join("");
  $("#ladder-caption").textContent = `Task ${task} at K = ${K}: mean squared error at each noise level`;
  let summary = `On this task ${methodName(b)}'s error is ${ratio3(ratios[0])} times ${methodName(a)}'s without noise and ${ratio3(ratios[PRIMARY_LEVEL])} times at noise 0.1.`;
  const pair = new Set([a, b]);
  if (pair.has("FuncAttn") && pair.has("Intention")) {
    const cell = data.cells.find((c) => c.K === K && c.sigma === 0.1)!;
    summary += ` Over all 2,000 tasks at K = ${K}, Intention over FuncAttn at noise 0.1 is ${cell.display[0]} (95% interval ${cell.display[1]} to ${cell.display[2]}), ${cell.category === "tie" ? "a tie under the factor-of-2 margin" : "an advantage that persists"} (C25).`;
  }
  $("#compare-summary").textContent = summary;
  writePrefs(PREFS_KEY, bench);
  markOverflow();
}

async function updateBench(): Promise<void> {
  const K = bench.K;
  const benchStatus = $("#bench-status"), benchError = $("#bench-error");
  const exportButton = $<HTMLButtonElement>("#export");
  exportButton.disabled = true;
  benchStatus.setAttribute("aria-busy", "true");
  benchStatus.textContent = `Loading the task file for K = ${K}`;
  benchError.hidden = true;
  try {
    const file = await ensureCases(K);
    if (bench.K !== K) return;
    renderBench(file);
    benchStatus.textContent = "";
    exportButton.disabled = false;
  } catch {
    if (bench.K === K) {
      benchStatus.textContent = "";
      benchError.hidden = false;
    }
  } finally {
    if (bench.K === K) benchStatus.setAttribute("aria-busy", "false");
  }
}

let benchWired = false;

function setupBench(): void {
  bench = validPrefs(readPrefs<BenchPrefs>(PREFS_KEY, defaults));
  if (benchWired) return;
  benchWired = true;
  const kSel = $<HTMLSelectElement>("#bench-k"), taskIn = $<HTMLInputElement>("#bench-task");
  const aSel = $<HTMLSelectElement>("#bench-a"), bSel = $<HTMLSelectElement>("#bench-b");
  methodOptions(aSel, bench.a);
  methodOptions(bSel, bench.b);
  const syncComparisonOptions = () => {
    for (const option of Array.from(bSel.options)) {
      option.disabled = option.value === aSel.value;
    }
  };
  syncComparisonOptions();
  kSel.value = String(bench.K);
  taskIn.value = String(bench.task);
  const setTask = (t: number) => { bench.task = Math.max(0, Math.min(1999, Math.round(Number.isFinite(t) ? t : 0))); taskIn.value = String(bench.task); void updateBench(); };
  kSel.addEventListener("change", () => { bench.K = Number(kSel.value); void updateBench(); });
  taskIn.addEventListener("change", () => setTask(Number(taskIn.value)));
  $("#bench-form").addEventListener("submit", (e) => { e.preventDefault(); setTask(Number(taskIn.value)); });
  $("#bench-prev").addEventListener("click", () => setTask(bench.task - 1));
  $("#bench-next").addEventListener("click", () => setTask(bench.task + 1));
  const pick = () => {
    if (aSel.value === bSel.value) bSel.value = data.methods.find((m) => m !== aSel.value)!;
    bench.a = aSel.value; bench.b = bSel.value;
    syncComparisonOptions();
    void updateBench();
  };
  aSel.addEventListener("change", pick);
  bSel.addEventListener("change", pick);
  $("#bench-retry").addEventListener("click", () => void updateBench());
  $("#export").addEventListener("click", () => {
    const file = caseFiles.get(bench.K);
    if (!file) return;
    const { K, task, a, b } = bench;
    const values: Record<string, Record<string, number>> = {};
    for (const m of data.methods) values[m] = Object.fromEntries(LEVEL_NAMES.map((s, i) => [s, file.mse[m][task][i]]));
    const ratios = Object.fromEntries(LEVEL_NAMES.map((s, i) => [s, file.mse[b][task][i] / file.mse[a][task][i]]));
    const name = `study-004-K${K}-task${String(task).padStart(4, "0")}.json`;
    downloadJson(name, {
      case: { K, task, amplitude: file.amplitude[task], phase: file.phase[task], mse: values,
        source: file.source, source_sha256: file.source_sha256, cases_file: data.cases[String(K)].file, cases_sha256: data.cases[String(K)].sha256 },
      compare: { a, b, ratio_b_over_a: ratios },
    }, data, ["C24", "C21", "C25"]);
    $("#export-status").textContent = `Saved ${name}`;
  });
}

async function start(): Promise<void> {
  status.hidden = false;
  status.setAttribute("aria-busy", "true");
  status.textContent = "Loading saved results";
  errorBox.hidden = true;
  try {
    data = await loadData();
    fillClaims();
    drawSaved();
    drawTables();
    if (!playback) setupPlayback();
    if (reducedMotion.matches) setLevel(PRIMARY_LEVEL);
    setupBench();
    await updateBench();
    markOverflow();
    app.setAttribute("data-ready", "");
    status.setAttribute("aria-busy", "false");
    status.textContent = "";
    status.hidden = true;
  } catch {
    status.setAttribute("aria-busy", "false");
    status.textContent = "";
    status.hidden = true;
    errorBox.hidden = false;
  }
}

// A table wider than its region gets a visible hint, since a cut-off column looks like missing data.
function markOverflow(): void {
  document.querySelectorAll<HTMLElement>(".scroll-region").forEach((region) => {
    const hint = region.previousElementSibling;
    if (hint instanceof HTMLElement && hint.classList.contains("scroll-hint")) hint.hidden = region.scrollWidth <= region.clientWidth + 1;
  });
}
document.addEventListener("toggle", () => markOverflow(), true);

let resizeFrame = 0;
let lastWidth = window.innerWidth;
window.addEventListener("resize", () => {
  if (!data || window.innerWidth === lastWidth) return;
  lastWidth = window.innerWidth;
  cancelAnimationFrame(resizeFrame);
  resizeFrame = requestAnimationFrame(() => {
    drawSaved();
    drawTables();
    const file = caseFiles.get(bench.K);
    if (file) renderBench(file);
    markOverflow();
  });
});

$("#retry").addEventListener("click", () => void start());
void start();

function revealLinkedSection(): void {
  let id: string;
  try { id = decodeURIComponent(location.hash.slice(1)); } catch { return; }
  if (!id) return;
  const target = document.getElementById(id);
  if (!target) return;
  for (let node: HTMLElement | null = target; node; node = node.parentElement) {
    if (node instanceof HTMLDetailsElement) node.open = true;
  }
  if (target.closest("summary")) target.closest("details")?.setAttribute("open", "");
  requestAnimationFrame(() => target.scrollIntoView());
}
window.addEventListener("hashchange", revealLinkedSection);
revealLinkedSection();
