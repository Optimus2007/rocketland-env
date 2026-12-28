// Ghost mode: several pilots flying the same start in one scene.

import { type Episode, outcomeLabel, sampleAt } from "./replay";

export const MAX_PILOTS = 4;

// away from the cyan, green and red that belong to the prediction rings, and numbered on
// screen so colour is never the only way to tell pilots apart
export const PILOT_COLORS = ["#ffd23f", "#8f8bff", "#ff7ac8", "#f2f4f8"];

export interface Flight {
  ep: Episode;
  label: string;
  color: string;
  slot: number;
}

/** Same tier, seed and first logged state, so the flights really did start together. */
export function sameStart(a: Episode, b: Episode): boolean {
  const p = a.steps[0];
  const q = b.steps[0];
  return a.header.tier === b.header.tier && a.header.seed === b.header.seed && p.x === q.x && p.z === q.z && p.vx === q.vx && p.vz === q.vz;
}

/** One short status for the legend: altitude while flying, the outcome once it's over. */
export function pilotStatus(ep: Episode, t: number): string {
  return t >= ep.duration ? outcomeLabel(ep).toLowerCase() : `${sampleAt(ep, t).z.toFixed(0)} m`;
}
