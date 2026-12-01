// Inline SVG figures. Colours come from CSS classes, so light and dark schemes share one drawing.
const NS = "http://www.w3.org/2000/svg";

type Attrs = Record<string, string | number>;

function el(tag: string, attrs: Attrs = {}, text?: string): SVGElement {
  const node = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, String(v));
  if (text !== undefined) node.textContent = text;
  return node;
}

function svg(width: number, height: number, title: string): SVGSVGElement {
  const root = el("svg", { viewBox: `0 0 ${width} ${height}`, role: "presentation", focusable: "false" }) as SVGSVGElement;
  root.append(el("title", {}, title));
  return root;
}

const scale = (d0: number, d1: number, r0: number, r1: number) => (v: number) => r0 + ((v - d0) / (d1 - d0)) * (r1 - r0);

// Draw at the host's own width, so 12 px chart text stays 12 px on a phone; the height keeps the ratio the CSS reserves.
function size(host: HTMLElement, ratio: number): [number, number] {
  const W = Math.max(300, Math.round(host.clientWidth || 640));
  return [W, Math.round(W * ratio)];
}

export interface CurveSpec {
  amplitude: number;
  phase: number;
  yMax: number;
  points?: { x: number; y: number; read: number }[];
  title: string;
}

// The task's true curve over the scored range [-6, 6], optionally with its context points and noise stems.
export function drawCurve(host: HTMLElement, spec: CurveSpec): void {
  const [W, H] = size(host, 300 / 640);
  const L = 44, R = 12, T = 12, B = 34;
  const sx = scale(-6, 6, L, W - R);
  const sy = scale(-spec.yMax, spec.yMax, H - B, T);
  const root = svg(W, H, spec.title);
  const step = spec.yMax > 3 ? 2 : 1;
  for (let v = -Math.floor(spec.yMax / step) * step; v <= spec.yMax + 1e-9; v += step) {
    root.append(el("line", { x1: L, x2: W - R, y1: sy(v), y2: sy(v), class: v === 0 ? "axis" : "grid" }));
    root.append(el("text", { x: L - 8, y: sy(v) + 4, class: "tick", "text-anchor": "end" }, String(v)));
  }
  for (const v of [-6, -3, 0, 3, 6]) {
    root.append(el("line", { x1: sx(v), x2: sx(v), y1: T, y2: H - B, class: "grid" }));
    root.append(el("text", { x: sx(v), y: H - B + 18, class: "tick", "text-anchor": "middle" }, String(v)));
  }
  let d = "";
  for (let i = 0; i <= 240; i++) {
    const x = -6 + (12 * i) / 240;
    d += `${i ? "L" : "M"}${sx(x).toFixed(1)} ${sy(spec.amplitude * Math.sin(x - spec.phase)).toFixed(1)}`;
  }
  root.append(el("path", { d, class: "true-curve" }));
  for (const p of spec.points ?? []) {
    const g = el("g", { class: "ctx" });
    const x = sx(p.x), y0 = sy(p.y), y1 = sy(p.read);
    if (Math.abs(y1 - y0) > 0.5) {
      g.append(el("line", { x1: x, x2: x, y1: y0, y2: y1, class: "stem" }));
      g.append(el("circle", { cx: x, cy: y1, r: 2.6, class: "stem-end" }));
    }
    g.append(el("circle", { cx: x, cy: y0, r: 4.2, class: "ring" }));
    root.append(g);
  }
  host.replaceChildren(root);
}

export interface GapSpec {
  sigmas: number[];
  funcattn: number[];
  intention: number[];
  brackets: { index: number; label: string }[];
  title: string;
}

// Mean error against noise level on a log axis, with the ratio bracket at the claimed levels.
export function drawGap(host: HTMLElement, spec: GapSpec): void {
  const [W, H] = size(host, 250 / 640);
  const L = 48, R = 92, T = 14, B = 40;
  const lo = -5, hi = -1;
  const sx = (i: number) => L + (i * (W - L - R)) / (spec.sigmas.length - 1);
  const sy = scale(lo, hi, H - B, T);
  const root = svg(W, H, spec.title);
  for (let e = lo; e <= hi; e++) {
    root.append(el("line", { x1: L, x2: W - R, y1: sy(e), y2: sy(e), class: "grid" }));
    root.append(el("text", { x: L - 8, y: sy(e) + 4, class: "tick", "text-anchor": "end" }, `1e${e}`));
  }
  spec.sigmas.forEach((s, i) => {
    root.append(el("text", { x: sx(i), y: H - B + 18, class: "tick", "text-anchor": "middle" }, String(s)));
  });
  root.append(el("text", { x: (L + W - R) / 2, y: H - 6, class: "axis-label", "text-anchor": "middle" }, "Noise standard deviation"));
  const line = (vals: number[], cls: string) => {
    const d = vals.map((v, i) => `${i ? "L" : "M"}${sx(i).toFixed(1)} ${sy(Math.log10(v)).toFixed(1)}`).join("");
    root.append(el("path", { d, class: cls }));
  };
  line(spec.intention, "line-intention");
  line(spec.funcattn, "line-funcattn");
  spec.intention.forEach((v, i) => root.append(el("rect", { x: sx(i) - 3.5, y: sy(Math.log10(v)) - 3.5, width: 7, height: 7, class: "mark-intention" })));
  spec.funcattn.forEach((v, i) => root.append(el("circle", { cx: sx(i), cy: sy(Math.log10(v)), r: 4, class: "mark-funcattn" })));
  const last = spec.sigmas.length - 1;
  for (const b of spec.brackets) {
    const x = sx(b.index) + (b.index === last ? 12 : 14);
    const y0 = sy(Math.log10(spec.intention[b.index])), y1 = sy(Math.log10(spec.funcattn[b.index]));
    root.append(el("path", { d: `M${x - 4} ${y0}H${x}V${y1}H${x - 4}`, class: "bracket" }));
    root.append(el("text", { x: x + 6, y: (y0 + y1) / 2 + 4, class: "bracket-label" }, `${b.label}×`));
  }
  const yi = sy(Math.log10(spec.intention[last])), yf = sy(Math.log10(spec.funcattn[last]));
  root.append(el("text", { x: sx(last) + 4, y: yi - 12, class: "end-label intention" }, "Intention"));
  root.append(el("text", { x: sx(last) + 4, y: yf + 24, class: "end-label funcattn" }, "FuncAttn"));
  host.replaceChildren(root);
}
