// Turning a decision turn into the words shown on screen.

import type { Episode, Turn } from "./replay";

/** Where the action JSON starts in a reply (models write `{"predict"` with or without spaces). */
function jsonStart(reply: string): number {
  let at = -1;
  for (const m of reply.matchAll(/\{\s*"predict"/g)) at = m.index ?? at;
  return at;
}

/** What the model was thinking: its reasoning field, or the prose it wrote before the JSON. */
export function thought(turn: Turn | null): string {
  if (!turn) return "";
  let text = (turn.reasoning ?? "").trim();
  if (!text) {
    const reply = turn.reply ?? "";
    const cut = jsonStart(reply);
    text = (cut >= 0 ? reply.slice(0, cut) : "").trim().replace(/^`+|`+$/g, "").trim();
  }
  return text.split(/\s+/).filter(Boolean).join(" ");
}

/** The JSON the model sent, or a note when it couldn't be read. */
export function replyJson(turn: Turn | null): string {
  if (!turn?.reply) return "";
  const cut = jsonStart(turn.reply);
  return (cut >= 0 ? turn.reply.slice(cut) : turn.reply).trim().replace(/`+$/g, "").trim();
}

export function actionSummary(turn: Turn | null): string {
  if (!turn) return "";
  const a = turn.action;
  const steer =
    a.target_tilt_deg !== null && a.target_tilt_deg !== undefined
      ? `tilt ${signed(a.target_tilt_deg, 1)}°`
      : `nozzle ${signed(a.gimbal_deg, 1)}°`;
  const bad = turn.format_ok ? "" : "  (reply unreadable)";
  return `throttle ${a.throttle.toFixed(2)}  ·  ${steer}${bad}`;
}

export function predictionSummary(turn: Turn | null): string {
  const p = turn?.prediction;
  if (!p) return "";
  return `predicts alt ${p.alt_m.toFixed(0)} m, vz ${signed(p.vz_mps, 1)} m/s · ${Math.round(
    p.confidence * 100,
  )}% sure`;
}

export function signed(v: number, digits = 1): string {
  const s = v.toFixed(digits);
  return v >= 0 ? `+${s}` : s;
}

/** How many characters to show so the text types out over most of the turn. */
export function typedLength(text: string, sinceTurnStart: number, turnLength: number): number {
  if (sinceTurnStart <= 0) return 0;
  const k = Math.min(1, sinceTurnStart / (turnLength * 0.7));
  return Math.ceil(text.length * k);
}

/** Keep the end of a long text: the latest thinking matters most. */
export function tail(text: string, max: number): string {
  if (text.length <= max) return text;
  const cut = text.slice(text.length - max);
  const sp = cut.indexOf(" ");
  return "… " + (sp >= 0 && sp < 30 ? cut.slice(sp + 1) : cut);
}

export function pilotName(ep: Episode): string {
  const m = ep.header.model;
  if (m === "pd" || m === "pd_tilt" || m.startsWith("pd")) return "scripted controller";
  if (m === "random") return "random actions";
  return m.replace(/^openai\//, "");
}
