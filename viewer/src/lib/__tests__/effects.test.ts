import { readFileSync, readdirSync } from "node:fs";
import { join } from "node:path";
import { describe, expect, it } from "vitest";
import { sameStart } from "../pilots";
import { type Episode, parseEpisode } from "../replay";
import { cuts, shotAt, shotName } from "../shots";
import { DUST_HEIGHT, TRACK_DT, WIND_SPEED, burnAt, driftAt, enginePower, packTrack, rocketPose, scorchMarks } from "../track";

const PUBLIC = join(__dirname, "../../../public");
const DIR = join(PUBLIC, "episodes");
const files = readdirSync(DIR).filter((f) => f.endsWith(".jsonl") && !f.startsWith("._"));
const load = (f: string) => parseEpisode(readFileSync(join(DIR, f), "utf8"));

describe.each(files)("%s", (f) => {
  const ep = load(f);

  it("draws the rocket exactly where the log puts it", () => {
    for (const s of ep.steps) {
      const p = rocketPose(ep, s.t);
      expect(p.x).toBeCloseTo(s.x, 9);
      expect(p.y).toBeCloseTo(s.z, 9);
      expect(p.rotZ).toBeCloseTo(-s.theta, 9);
    }
    const last = ep.steps[ep.steps.length - 1];
    expect(rocketPose(ep, ep.duration + 2)).toEqual({ x: last.x, y: last.z, rotZ: -last.theta });
  });

  it("only makes smoke while the logged throttle is above 0", () => {
    const tr = packTrack(ep);
    // the last step is cut short at touchdown, so compare the regular ones
    for (let i = 0; i < ep.steps.length - 2; i++) {
      const s = ep.steps[i];
      const power = tr.pose[i * 4 + 3];
      if (s.throttle === 0) expect(power).toBe(0);
      if (s.fuel > 0.01) expect(power).toBeCloseTo(s.throttle, 5);
      expect(tr.pose[i * 4]).toBeCloseTo(s.x, 2);
      expect(tr.pose[i * 4 + 1]).toBeCloseTo(s.z, 1);
    }
    expect(enginePower(ep, ep.duration + 0.1)).toBe(0);
    expect(tr.count * TRACK_DT).toBeGreaterThan(ep.duration + TRACK_DT);
  });

  it("drifts smoke by the logged wind and nothing else", () => {
    if (ep.steps.every((s) => s.wind === 0)) expect(driftAt(ep, ep.duration + 2)).toBe(0);
    for (let i = 1; i < ep.steps.length; i += 25) {
      const [a, b] = [ep.steps[i - 1], ep.steps[i]];
      const want = (WIND_SPEED * (a.wind + b.wind) * (b.t - a.t)) / 2;
      expect(driftAt(ep, b.t) - driftAt(ep, a.t)).toBeCloseTo(want, 6);
    }
  });

  it("scorches the ground only when the engine burned low, and the mark never shrinks", () => {
    const marks = scorchMarks(ep);
    const low = ep.steps.some((s) => s.z < DUST_HEIGHT && s.throttle > 0);
    expect(marks.length > 0).toBe(low);
    let before = 0;
    for (let t = 0; t <= ep.duration + 1; t += 0.25) {
      const now = burnAt(marks, t);
      expect(now).toBeGreaterThanOrEqual(before - 1e-9);
      before = now;
    }
  });

  it("has a cinematic shot for every moment, cut on the logged touchdown", () => {
    const c = cuts(ep);
    expect(c.touchdown).toBe(ep.result?.touchdown?.t ?? null);
    const order = ["wide", "chase", "pad"];
    let at = 0;
    for (let t = 0; t <= ep.duration + 2.5; t += 0.05) {
      const s = shotAt(ep, t);
      for (const v of [...s.position, ...s.look, s.fov]) expect(Number.isFinite(v)).toBe(true);
      expect(s.position[1]).toBeGreaterThan(1); // never under the ground
      // the rocket is always near the middle of the frame, so its ring is too
      const p = rocketPose(ep, t);
      expect(Math.abs(s.look[0] - p.x)).toBeLessThan(0.01);
      const i = order.indexOf(s.name);
      expect(i).toBeGreaterThanOrEqual(at);
      at = i;
    }
    expect(shotName(ep, ep.duration)).toBe(c.touchdown === null ? "chase" : "pad");
  });
});

describe("ghost mode", () => {
  const index = JSON.parse(readFileSync(join(DIR, "index.json"), "utf8")) as { episodes: { file: string; tier: string; seed: number }[] };

  it("finds that every flight listed with the same tier and seed really starts the same", () => {
    const first = new Map<string, Episode>();
    for (const e of index.episodes) {
      const key = `${e.tier} ${e.seed}`;
      const ep = load(e.file);
      const other = first.get(key);
      if (other) expect(sameStart(other, ep)).toBe(true);
      else {
        for (const o of first.values()) expect(sameStart(o, ep)).toBe(false);
        first.set(key, ep);
      }
    }
  });
});
