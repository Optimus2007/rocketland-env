// Recording mode. HTML overlays aren't part of a WebGL canvas, so for video we draw the
// 3D frame and a 2D version of the HUD into one canvas and record that canvas.

import { type Flight, pilotStatus } from "./pilots";
import { type Episode, interval, outcomeLabel, sampleAt, turnIndexAt } from "./replay";
import { actionSummary, pilotName, tail, thought, typedLength } from "./text";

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

const FONT = 'Inter, system-ui, -apple-system, "Segoe UI", Roboto, sans-serif';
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

const C = {
  text: "#eef1f6",
  muted: "#8b93a3",
  faint: "#5b6373",
  hoop: "#59d0ff",
  hit: "#3ddc84",
  miss: "#ff6b5a",
  thr: "#ffb35c",
  fuel: "#7cc4ff",
  glass: "rgba(8,11,18,0.62)",
};

/** Draw one panel's overlay, matching the on screen one. `u` is one design pixel. */
export function drawPanel(ctx: CanvasRenderingContext2D, ep: Episode, t: number, r: PanelRect, label?: string) {
  // big enough to read on a phone: a 1080 wide frame gets about 2.5x the screen sizes
  const u = Math.min(r.w / 430, r.h / 520);
  const now = Math.min(t, ep.duration);
  const s = sampleAt(ep, now);
  ctx.save();
  ctx.beginPath();
  ctx.rect(r.x, r.y, r.w, r.h);
  ctx.clip();
  ctx.textBaseline = "alphabetic";
  ctx.shadowColor = "rgba(0,0,0,0.6)";
  ctx.shadowBlur = 3 * u;

  // name, top left
  const x0 = r.x + 20 * u;
  ctx.fillStyle = C.text;
  ctx.font = `650 ${22 * u}px ${FONT}`;
  ctx.fillText(label ?? pilotName(ep), x0, r.y + 40 * u);
  ctx.fillStyle = C.muted;
  ctx.font = `500 ${12 * u}px ${FONT}`;
  ctx.fillText(`${ep.header.tier} tier · seed ${ep.header.seed}`.toUpperCase(), x0, r.y + 60 * u);
  ctx.shadowBlur = 0;

  // telemetry tile, top right
  const tw = 210 * u;
  const th = 120 * u;
  const tx = r.x + r.w - tw - 16 * u;
  const ty = r.y + 16 * u;
  ctx.fillStyle = C.glass;
  box(ctx, tx, ty, tw, th, 12 * u);
  const m = Math.floor(now / 60);
  ctx.fillStyle = C.muted;
  ctx.font = `500 ${13 * u}px ${MONO}`;
  ctx.fillText(`T+ ${String(m).padStart(2, "0")}:${(now - m * 60).toFixed(1).padStart(4, "0")}`, tx + 14 * u, ty + 24 * u);
  const col = (cx: number, head: string, value: string, unit: string, warn = false) => {
    ctx.fillStyle = C.muted;
    ctx.font = `600 ${10 * u}px ${FONT}`;
    ctx.fillText(head.toUpperCase(), cx, ty + 44 * u);
    ctx.fillStyle = warn ? C.miss : C.text;
    ctx.font = `600 ${26 * u}px ${MONO}`;
    ctx.fillText(value, cx, ty + 72 * u);
    const vw = ctx.measureText(value).width;
    ctx.fillStyle = C.faint;
    ctx.font = `500 ${11 * u}px ${FONT}`;
    ctx.fillText(unit, cx + vw + 4 * u, ty + 72 * u);
  };
  col(tx + 14 * u, "altitude", s.z.toFixed(0), "m");
  col(tx + 110 * u, s.vz <= 0 ? "falling" : "climbing", Math.abs(s.vz).toFixed(1), "m/s", s.z < 40 && s.vz < -2);
  const bar = (y: number, name: string, f: number, color: string) => {
    ctx.fillStyle = C.muted;
    ctx.font = `500 ${11 * u}px ${FONT}`;
    ctx.fillText(name, tx + 14 * u, y + 4 * u);
    ctx.fillStyle = "rgba(255,255,255,0.1)";
    box(ctx, tx + 72 * u, y, tw - 86 * u, 4 * u, 2 * u);
    ctx.fillStyle = color;
    box(ctx, tx + 72 * u, y, (tw - 86 * u) * Math.max(0, Math.min(1, f)), 4 * u, 2 * u);
  };
  bar(ty + 92 * u, "throttle", s.throttle, C.thr);
  bar(ty + 108 * u, "fuel", s.fuel / ep.fuelCapacity, C.fuel);

  // altitude tape, left middle
  const i = turnIndexAt(ep, now);
  const cur = i >= 0 ? ep.turns[i] : null;
  const prev = i >= 1 ? ep.turns[i - 1] : null;
  const since = cur ? now - cur.t : 1;
  const tol = ep.header.config.sim.pred_tol_alt ?? 10;
  const H = 300 * u;
  const tx0 = r.x + 44 * u;
  const tyc = r.y + r.h * 0.5;
  const span = 120;
  const ty0 = tyc - H / 2;
  const yOf = (alt: number) => tyc - ((alt - s.z) / span) * H;
  ctx.save();
  ctx.beginPath();
  ctx.rect(r.x, ty0, r.w, H);
  ctx.clip();
  ctx.strokeStyle = "rgba(255,255,255,0.35)";
  ctx.lineWidth = 1 * u;
  ctx.beginPath();
  ctx.moveTo(tx0, ty0);
  ctx.lineTo(tx0, ty0 + H);
  ctx.stroke();
  ctx.font = `500 ${10 * u}px ${MONO}`;
  ctx.textAlign = "right";
  for (let a = Math.ceil((s.z - span / 2) / 10) * 10; a <= s.z + span / 2; a += 10) {
    if (a < 0) continue;
    const y = yOf(a);
    ctx.strokeStyle = "rgba(255,255,255,0.45)";
    ctx.beginPath();
    ctx.moveTo(tx0 - (a % 50 === 0 ? 10 : 5) * u, y);
    ctx.lineTo(tx0, y);
    ctx.stroke();
    if (a % 50 === 0) {
      ctx.fillStyle = "rgba(255,255,255,0.6)";
      ctx.fillText(String(a), tx0 - 14 * u, y + 3.5 * u);
    }
  }
  ctx.textAlign = "left";
  const band = (alt: number, color: string, alpha: number) => {
    const top = yOf(alt + tol);
    const bot = yOf(alt - tol);
    ctx.globalAlpha = alpha;
    ctx.fillStyle = color + "2e";
    box(ctx, tx0 + 4 * u, top, 80 * u, bot - top, 3 * u);
    ctx.strokeStyle = color;
    ctx.lineWidth = 1.5 * u;
    ctx.setLineDash([3 * u, 3 * u]);
    ctx.beginPath();
    ctx.moveTo(tx0 + 4 * u, yOf(alt));
    ctx.lineTo(tx0 + 90 * u, yOf(alt));
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.globalAlpha = 1;
  };
  const live = t <= ep.duration;
  if (live && prev?.prediction && prev.hit !== null && since < 0.9) band(prev.prediction.alt_m, prev.hit ? C.hit : C.miss, 1 - since / 0.9);
  if (live && cur?.prediction) band(cur.prediction.alt_m, C.hoop, 0.35 + 0.65 * cur.prediction.confidence);
  ctx.restore();
  ctx.fillStyle = "#fff";
  ctx.beginPath();
  ctx.moveTo(tx0, tyc);
  ctx.lineTo(tx0 + 8 * u, tyc - 6 * u);
  ctx.lineTo(tx0 + 8 * u, tyc + 6 * u);
  ctx.fill();
  ctx.strokeStyle = "#fff";
  ctx.lineWidth = 1.5 * u;
  ctx.beginPath();
  ctx.moveTo(tx0 + 8 * u, tyc);
  ctx.lineTo(tx0 + 90 * u, tyc);
  ctx.stroke();
  ctx.font = `500 ${11.5 * u}px ${MONO}`;
  if (live && cur?.prediction) {
    ctx.fillStyle = C.hoop;
    ctx.fillText(`in 1 s: ${cur.prediction.alt_m.toFixed(0)} m, ${Math.round(cur.prediction.confidence * 100)}% sure`, tx0, ty0 + H + 18 * u);
  }
  if (live && prev?.prediction && prev.pred_error && prev.hit !== null && since < 0.9) {
    ctx.fillStyle = prev.hit ? C.hit : C.miss;
    ctx.fillText(`${prev.hit ? "✓ right" : "✗ wrong"}, off by ${Math.abs(prev.pred_error.alt_m).toFixed(1)} m`, tx0, ty0 + H + 36 * u);
  }

  // the model's words and its action, bottom centre
  if (cur && live) {
    const words = ep.scripted ? "scripted controller, no words" : tail(thought(cur), 220);
    const shown = ep.scripted ? words : words.slice(0, typedLength(words, now - cur.t, interval(ep)));
    ctx.font = `400 ${17 * u}px ${FONT}`;
    const maxW = r.w - 60 * u;
    let lines = shown ? wrap(ctx, shown, maxW) : [];
    if (lines.length > 3) lines = lines.slice(lines.length - 3);
    const chips = actionSummary(cur);
    const lh = 24 * u;
    const base = r.y + r.h - 56 * u;
    if (lines.length) {
      const bw = Math.max(...lines.map((l) => ctx.measureText(l).width)) + 24 * u;
      const bh = lines.length * lh + 12 * u;
      ctx.fillStyle = "rgba(5,7,12,0.55)";
      box(ctx, r.x + r.w / 2 - bw / 2, base - bh - 10 * u, bw, bh, 8 * u);
      ctx.fillStyle = ep.scripted ? C.muted : C.text;
      ctx.textAlign = "center";
      lines.forEach((l, k) => ctx.fillText(l, r.x + r.w / 2, base - bh - 10 * u + 6 * u + (k + 0.8) * lh));
    }
    ctx.textAlign = "center";
    ctx.font = `500 ${12.5 * u}px ${MONO}`;
    ctx.fillStyle = "#ffd49a";
    ctx.fillText(chips, r.x + r.w / 2, base + 12 * u);
    ctx.textAlign = "left";
  }

  // outcome at the end
  if (t >= ep.duration && ep.result) {
    const tag = outcomeLabel(ep);
    const good = ep.result.outcome === "success";
    ctx.font = `750 ${44 * u}px ${FONT}`;
    const w = Math.max(ctx.measureText(tag).width + 64 * u, 300 * u);
    const h = 96 * u;
    const cx = r.x + r.w / 2 - w / 2;
    const cy = r.y + r.h * 0.1;
    ctx.fillStyle = "rgba(8,11,18,0.72)";
    box(ctx, cx, cy, w, h, 14 * u);
    ctx.textAlign = "center";
    ctx.fillStyle = good ? C.hit : "#ff9a6b";
    ctx.fillText(tag, r.x + r.w / 2, cy + 54 * u);
    const hits = ep.turns.filter((x) => x.hit === true).length;
    const graded = ep.turns.filter((x) => x.hit !== null && x.prediction).length;
    const facts = [
      ep.result.touchdown ? `touchdown ${ep.result.touchdown.impact_speed.toFixed(1)} m/s` : "",
      graded ? `predictions right ${hits}/${graded}` : "",
    ]
      .filter(Boolean)
      .join("   ·   ");
    ctx.fillStyle = C.muted;
    ctx.font = `500 ${13 * u}px ${FONT}`;
    ctx.fillText(facts, r.x + r.w / 2, cy + 80 * u);
    ctx.textAlign = "left";
  }
  ctx.restore();
}

/** Who is who in ghost mode, under the telemetry tile. */
export function drawLegend(ctx: CanvasRenderingContext2D, flights: Flight[], selected: number, t: number, r: PanelRect) {
  const u = Math.min(r.w / 430, r.h / 520);
  const w = 210 * u;
  const row = 22 * u;
  const x = r.x + r.w - w - 16 * u;
  const y = r.y + 144 * u;
  ctx.save();
  ctx.fillStyle = C.glass;
  box(ctx, x, y, w, row * flights.length + 10 * u, 10 * u);
  ctx.textBaseline = "middle";
  flights.forEach((f, i) => {
    const cy = y + 5 * u + row * (i + 0.5);
    const on = f.slot === selected;
    ctx.fillStyle = f.color;
    ctx.beginPath();
    ctx.arc(x + 16 * u, cy, 7 * u, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = "#10131a";
    ctx.textAlign = "center";
    ctx.font = `700 ${10 * u}px ${FONT}`;
    ctx.fillText(String(f.slot + 1), x + 16 * u, cy + 0.5 * u);
    ctx.fillStyle = on ? C.text : C.muted;
    ctx.font = `${on ? 650 : 500} ${11 * u}px ${FONT}`;
    ctx.textAlign = "right";
    const status = pilotStatus(f.ep, t);
    ctx.fillText(status, x + w - 10 * u, cy);
    const room = w - 46 * u - ctx.measureText(status).width;
    let name = f.label;
    while (name.length > 4 && ctx.measureText(name).width > room) name = `${name.slice(0, -2).trimEnd()}…`;
    ctx.textAlign = "left";
    ctx.fillText(name, x + 28 * u, cy);
  });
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
