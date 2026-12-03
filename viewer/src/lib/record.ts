// Recording mode. HTML overlays aren't part of a WebGL canvas, so for video we draw the
// 3D frame and a 2D version of the HUD into one canvas and record that canvas.

import { type Episode, interval, outcomeLabel, sampleAt, turnIndexAt } from "./replay";
import { actionSummary, pilotName, signed, tail, thought, typedLength } from "./text";

export type RecordShape = "portrait" | "landscape";

export const SIZES: Record<RecordShape, { w: number; h: number }> = {
  portrait: { w: 1080, h: 1920 },
  landscape: { w: 1920, h: 1080 },
};

export interface PanelRect {
  x: number;
  y: number;
  w: number;
  h: number;
}

/** Where each episode goes in the frame: stacked for phones, side by side for wide. */
export function panelRects(shape: RecordShape, n: number): PanelRect[] {
  const { w, h } = SIZES[shape];
  if (n <= 1) return [{ x: 0, y: 0, w, h }];
  if (shape === "portrait") {
    return [
      { x: 0, y: 0, w, h: h / 2 },
      { x: 0, y: h / 2, w, h: h / 2 },
    ];
  }
  return [
    { x: 0, y: 0, w: w / 2, h },
    { x: w / 2, y: 0, w: w / 2, h },
  ];
}

const FONT = 'system-ui, -apple-system, "Segoe UI", Roboto, sans-serif';
const MONO = 'ui-monospace, "SF Mono", Menlo, Consolas, monospace';

function wrap(ctx: CanvasRenderingContext2D, text: string, maxW: number): string[] {
  const words = text.split(" ");
  const lines: string[] = [];
  let line = "";
  for (const w of words) {
    const next = line ? `${line} ${w}` : w;
    if (ctx.measureText(next).width > maxW && line) {
      lines.push(line);
      line = w;
    } else line = next;
  }
  if (line) lines.push(line);
  return lines;
}

function box(ctx: CanvasRenderingContext2D, x: number, y: number, w: number, h: number, r: number) {
  ctx.beginPath();
  ctx.roundRect(x, y, w, h, r);
  ctx.fill();
}

/** Draw one panel's HUD, thought and end tag. `u` is one design unit in pixels. */
export function drawPanel(ctx: CanvasRenderingContext2D, ep: Episode, t: number, r: PanelRect, label?: string) {
  const u = Math.min(r.w, r.h * 0.75) / 540;
  const pad = 22 * u;
  const s = sampleAt(ep, t);
  ctx.save();
  ctx.beginPath();
  ctx.rect(r.x, r.y, r.w, r.h);
  ctx.clip();

  // name, top left
  ctx.fillStyle = "rgba(10,12,16,0.55)";
  ctx.font = `700 ${26 * u}px ${FONT}`;
  const name = label ?? pilotName(ep);
  const nameW = ctx.measureText(name).width;
  box(ctx, r.x + pad, r.y + pad, nameW + 28 * u, 66 * u, 12 * u);
  ctx.fillStyle = "#ffffff";
  ctx.textBaseline = "top";
  ctx.fillText(name, r.x + pad + 14 * u, r.y + pad + 10 * u);
  ctx.font = `400 ${16 * u}px ${FONT}`;
  ctx.fillStyle = "#c9d1d9";
  ctx.fillText(`${ep.header.tier} tier · seed ${ep.header.seed}`, r.x + pad + 14 * u, r.y + pad + 42 * u);

  // telemetry, top right
  const lines = [
    `T+${Math.min(t, ep.duration).toFixed(1)} s`,
    `alt ${s.z.toFixed(0)} m`,
    `vz ${signed(s.vz, 1)} m/s`,
    `tilt ${signed((s.theta * 180) / Math.PI, 1)}°`,
    `fuel ${Math.round((s.fuel / ep.fuelCapacity) * 100)}%`,
  ];
  ctx.font = `500 ${18 * u}px ${MONO}`;
  const tw = Math.max(...lines.map((l) => ctx.measureText(l).width)) + 28 * u;
  const th = lines.length * 26 * u + 18 * u;
  ctx.fillStyle = "rgba(10,12,16,0.55)";
  box(ctx, r.x + r.w - pad - tw, r.y + pad, tw, th, 12 * u);
  ctx.fillStyle = "#ffffff";
  lines.forEach((l, i) => ctx.fillText(l, r.x + r.w - pad - tw + 14 * u, r.y + pad + 10 * u + i * 26 * u));

  // throttle bar under the telemetry
  const by = r.y + pad + th + 10 * u;
  ctx.fillStyle = "rgba(10,12,16,0.55)";
  box(ctx, r.x + r.w - pad - tw, by, tw, 14 * u, 7 * u);
  ctx.fillStyle = "#ffb35c";
  box(ctx, r.x + r.w - pad - tw, by, tw * Math.max(0, Math.min(1, s.throttle)), 14 * u, 7 * u);

  // the model's words, bottom
  const i = turnIndexAt(ep, Math.min(t, ep.duration));
  const turn = i >= 0 ? ep.turns[i] : null;
  if (turn && t < ep.duration) {
    const words = ep.scripted ? "scripted controller: no words, just maths" : tail(thought(turn), 260);
    const shown = ep.scripted ? words : words.slice(0, typedLength(words, t - turn.t, interval(ep)));
    ctx.font = `400 ${19 * u}px ${FONT}`;
    const maxW = r.w - 2 * pad - 28 * u;
    let wrapped = wrap(ctx, shown || " ", maxW);
    if (wrapped.length > 4) wrapped = wrapped.slice(wrapped.length - 4);
    const act = actionSummary(turn);
    const bh = wrapped.length * 26 * u + 52 * u;
    const y0 = r.y + r.h - pad - bh - 24 * u; // room for the footer link
    ctx.fillStyle = "rgba(10,12,16,0.62)";
    box(ctx, r.x + pad, y0, r.w - 2 * pad, bh, 12 * u);
    ctx.fillStyle = ep.scripted ? "#9aa4ae" : "#f0f3f6";
    wrapped.forEach((l, k) => ctx.fillText(l, r.x + pad + 14 * u, y0 + 12 * u + k * 26 * u));
    ctx.font = `600 ${17 * u}px ${MONO}`;
    ctx.fillStyle = "#ffc35a";
    ctx.fillText(act, r.x + pad + 14 * u, y0 + 16 * u + wrapped.length * 26 * u);
  }

  // outcome tag at the end
  if (t >= ep.duration && ep.result) {
    const tag = outcomeLabel(ep);
    const good = ep.result.outcome === "success";
    ctx.font = `800 ${46 * u}px ${FONT}`;
    const w = ctx.measureText(tag).width + 56 * u;
    const h = 82 * u;
    const cx = r.x + r.w / 2 - w / 2;
    const cy = r.y + r.h * 0.42 - h / 2;
    ctx.fillStyle = "rgba(10,12,16,0.78)";
    box(ctx, cx, cy, w, h, 16 * u);
    ctx.strokeStyle = good ? "#3ddc84" : "#ff7a45";
    ctx.lineWidth = 4 * u;
    ctx.beginPath();
    ctx.roundRect(cx, cy, w, h, 16 * u);
    ctx.stroke();
    ctx.fillStyle = "#ffffff";
    ctx.textBaseline = "middle";
    ctx.fillText(tag, cx + 28 * u, cy + h / 2 + 2 * u);
  }
  ctx.restore();
}

export function drawFooter(ctx: CanvasRenderingContext2D, w: number, h: number) {
  const u = Math.min(w, h * 0.75) / 1080;
  ctx.save();
  ctx.font = `500 ${22 * u}px ${FONT}`;
  ctx.fillStyle = "rgba(255,255,255,0.7)";
  ctx.textBaseline = "bottom";
  ctx.textAlign = "center";
  ctx.fillText("github.com/Optimus2007/rocketland-env", w / 2, h - 10 * u);
  ctx.restore();
}

export function pickMime(): string {
  // MP4 first: X and most phones take it as is (Chrome and Safari can record it)
  const options = [
    "video/mp4;codecs=avc1.640028",
    "video/mp4;codecs=avc1",
    "video/mp4",
    "video/webm;codecs=vp9",
    "video/webm",
  ];
  return options.find((m) => typeof MediaRecorder !== "undefined" && MediaRecorder.isTypeSupported(m)) ?? "";
}
