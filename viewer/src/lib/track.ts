// Everything the effects need to know about a flight, worked out from the log alone.
// Smoke, dust and scorch are functions of the replay time, so scrubbing back and forth
// always gives the same picture and nothing here can feed back into the rocket's motion.

import { type Episode, sampleAt } from "./replay";

const RAD = Math.PI / 180;
export const TRACK_DT = 0.05; // the sim's own step
export const TRACK_WIDTH = 1024; // texels per row in the packed track
export const DUST_HEIGHT = 30; // m, below this the exhaust reaches the ground
/** m/s a puff drifts for each m/s² of logged wind push (the streaks use the same number) */
export const WIND_SPEED = 6;

/** Where the rocket is drawn: exactly the logged state, with three.js' sign for rotation. */
export function rocketPose(ep: Episode, t: number) {
  const s = sampleAt(ep, t);
  // three.js turns counter clockwise for positive z, the sim leans right for positive theta
  return { x: s.x, y: s.z, rotZ: -s.theta };
}

/** Logged throttle while the engine is burning, 0 when it's off, out of fuel or the log is over. */
export function enginePower(ep: Episode, t: number): number {
  if (t < 0 || t > ep.duration) return 0;
  const s = sampleAt(ep, t);
  return s.throttle > 0.001 && s.fuel > 0.01 ? s.throttle : 0;
}

/** 0 above DUST_HEIGHT, rising to 1 at the ground. */
export function groundEffect(height: number): number {
  const k = Math.max(0, Math.min(1, 1 - height / DUST_HEIGHT));
  return k ** 1.5;
}

const drifts = new WeakMap<Episode, Float64Array>();

/** How far air has carried a speck sideways by time t (m), from the logged wind. */
export function driftAt(ep: Episode, t: number): number {
  let d = drifts.get(ep);
  if (!d) {
    d = new Float64Array(ep.steps.length);
    for (let i = 1; i < ep.steps.length; i++) {
      const a = ep.steps[i - 1];
      const b = ep.steps[i];
      d[i] = d[i - 1] + WIND_SPEED * ((a.wind + b.wind) / 2) * (b.t - a.t);
    }
    drifts.set(ep, d);
  }
  const s = ep.steps;
  const last = s.length - 1;
  if (t <= s[0].t) return 0;
  // after the log ends the air keeps the last logged wind, so smoke doesn't stop dead
  if (t >= s[last].t) return d[last] + WIND_SPEED * s[last].wind * (t - s[last].t);
  let lo = 0;
  let hi = last;
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1;
    if (s[mid].t <= t) lo = mid;
    else hi = mid;
  }
  const dt = t - s[lo].t;
  const w1 = s[lo].wind + ((s[hi].wind - s[lo].wind) * dt) / (s[hi].t - s[lo].t);
  return d[lo] + WIND_SPEED * ((s[lo].wind + w1) / 2) * dt;
}

export interface PackedTrack {
  width: number;
  height: number;
  count: number;
  /** x, altitude, theta, engine power */
  pose: Float32Array;
  /** nozzle angle (rad), wind drift, vx, vz */
  motion: Float32Array;
}

/** The flight as two float textures, so the particle shader can look up the moment a puff was born. */
export function packTrack(ep: Episode): PackedTrack {
  const count = Math.ceil(ep.duration / TRACK_DT) + 2;
  const height = Math.ceil(count / TRACK_WIDTH);
  const pose = new Float32Array(TRACK_WIDTH * height * 4);
  const motion = new Float32Array(TRACK_WIDTH * height * 4);
  for (let i = 0; i < count; i++) {
    const t = i * TRACK_DT + 1e-6; // land just after the logged step, not just before it
    const s = sampleAt(ep, t);
    pose.set([s.x, s.z, s.theta, enginePower(ep, t)], i * 4);
    motion.set([s.gimbal_deg * RAD, driftAt(ep, t), s.vx, s.vz], i * 4);
  }
  return { width: TRACK_WIDTH, height, count, pose, motion };
}

export interface Scorch {
  x: number;
  radius: number;
  t0: number;
  t1: number;
  heat: number;
}

export const MAX_SCORCH = 20;

/**
 * Burn marks: the low part of the flight cut into short spans, each one heating the spot
 * the exhaust was pointing at. A mark only ever grows, and only while the engine fires.
 */
export function scorchMarks(ep: Episode, nozzleY = 1): Scorch[] {
  const hot: { t: number; x: number; h: number; heat: number }[] = [];
  for (let t = 0; t < ep.duration; t += TRACK_DT) {
    const power = enginePower(ep, t + 1e-6);
    const s = sampleAt(ep, t + 1e-6);
    if (power === 0 || s.z >= DUST_HEIGHT) continue;
    const a = s.theta + s.gimbal_deg * RAD;
    if (Math.abs(a) > 1.2) continue; // exhaust going sideways never reaches the ground
    const x = s.x + nozzleY * Math.sin(s.theta) - Math.tan(a) * (s.z + nozzleY * Math.cos(s.theta));
    hot.push({ t, x, h: s.z, heat: power * groundEffect(s.z) * TRACK_DT });
  }
  const per = Math.max(1, Math.ceil(hot.length / MAX_SCORCH));
  const marks: Scorch[] = [];
  for (let i = 0; i < hot.length; i += per) {
    const g = hot.slice(i, i + per);
    const heat = g.reduce((a, q) => a + q.heat, 0);
    if (heat <= 0) continue;
    const mean = (f: (q: (typeof g)[number]) => number) => g.reduce((a, q) => a + f(q) * q.heat, 0) / heat;
    marks.push({ x: mean((q) => q.x), radius: 2 + 0.14 * mean((q) => q.h), t0: g[0].t, t1: g[g.length - 1].t + TRACK_DT, heat });
  }
  return marks;
}

/** Total heat put into the ground by time t. */
export function burnAt(marks: Scorch[], t: number): number {
  return marks.reduce((a, m) => a + m.heat * Math.max(0, Math.min(1, (t - m.t0) / (m.t1 - m.t0))), 0);
}
