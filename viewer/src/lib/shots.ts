// The shot list for the cinematic camera. Every shot is a plain function of the replay
// time, timed from the logged touchdown, so it follows the shared clock when you pause,
// scrub or change speed. The camera moves around the flight; the flight never changes.

import { type Episode, sampleAt } from "./replay";

export type ShotName = "wide" | "chase" | "pad";
export type Vec3 = [number, number, number];

export interface Shot {
  name: ShotName;
  position: Vec3;
  look: Vec3;
  fov: number;
}

const DEG = Math.PI / 180;
const MID = 7.3; // m above the feet, the middle of the rocket
const smooth = (k: number) => {
  const c = Math.max(0, Math.min(1, k));
  return c * c * (3 - 2 * c);
};
const mix = (a: number, b: number, k: number) => a + (b - a) * k;

export interface Cuts {
  wideEnd: number;
  /** null when it never touches down: there's nothing to see from the pad */
  padStart: number | null;
  touchdown: number | null;
}

export function cuts(ep: Episode): Cuts {
  const touchdown = ep.result?.touchdown?.t ?? null;
  const end = touchdown ?? ep.duration;
  return {
    wideEnd: Math.min(3.5, end * 0.28),
    padStart: touchdown === null ? null : end - Math.min(5, end * 0.38),
    touchdown,
  };
}

export function shotName(ep: Episode, t: number): ShotName {
  const c = cuts(ep);
  if (t < c.wideEnd) return "wide";
  return c.padStart !== null && t >= c.padStart ? "pad" : "chase";
}

export function shotAt(ep: Episode, t: number): Shot {
  const c = cuts(ep);
  const s = sampleAt(ep, t);
  const y = s.z + MID;
  const name = shotName(ep, t);

  if (name === "wide") {
    // far out on the side away from the sun, pushing in slowly
    const k = smooth(t / c.wideEnd);
    const d = mix(1, 0.8, k);
    return { name, position: [s.x + 85 * d, y + 16, 125 * d], look: [s.x, y - 9, 0], fov: 40 };
  }

  if (name === "chase") {
    // starts level with the rocket and climbs above it, so the ground rises to meet it
    const end = c.padStart ?? ep.duration;
    const k = smooth((t - c.wideEnd) / Math.max(0.1, end - c.wideEnd));
    return {
      name,
      position: [s.x + mix(27, 15, k), Math.max(2.5, y + mix(-3, 24, k)), mix(50, 45, k)],
      look: [s.x, y - mix(0, 3, k), 0],
      fov: 38,
    };
  }

  // on the ground beside the touchdown point, tilting down with the rocket
  const td = c.touchdown as number;
  const x = ep.result?.touchdown?.x ?? s.x;
  const k = smooth((t - (c.padStart as number)) / (td - (c.padStart as number) + 2));
  const position: Vec3 = [x + mix(21, 16, k), 1.7, mix(39, 34, k)];
  // once it's down, widen and look up a little so the result card doesn't sit on the rocket
  const after = smooth((t - td) / 1.4);
  const look: Vec3 = [s.x, y - 1.5 + 7 * after, 0];
  const dist = Math.hypot(position[0] - look[0], position[1] - look[1], position[2]);
  const fov = Math.max(12, Math.min(46, (2 * Math.atan(15 / dist)) / DEG));
  return { name, position, look, fov: mix(fov, 62, after) };
}
