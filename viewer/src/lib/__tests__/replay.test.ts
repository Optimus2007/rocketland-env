import { readFileSync, readdirSync } from "node:fs";
import { join } from "node:path";
import { describe, expect, it } from "vitest";
import { outcomeLabel, parseEpisode, sampleAt, stepIndex, turnIndexAt } from "../replay";
import { replyJson, thought } from "../text";

const DIR = join(__dirname, "../../../public/episodes");
// skip the ._ files macOS leaves on non-Apple drives
const files = readdirSync(DIR).filter((f) => f.endsWith(".jsonl") && !f.startsWith("._"));

describe("every shipped replay", () => {
  it("has some files to test", () => expect(files.length).toBeGreaterThan(0));

  for (const f of files) {
    it(`${f} parses and the pose at each logged step matches the log`, () => {
      const ep = parseEpisode(readFileSync(join(DIR, f), "utf8"));
      expect(ep.result).not.toBeNull();
      for (const s of ep.steps) {
        const got = sampleAt(ep, s.t);
        expect(got.x).toBeCloseTo(s.x, 6);
        expect(got.z).toBeCloseTo(s.z, 6);
        expect(got.theta).toBeCloseTo(s.theta, 6);
      }
    });
  }
});

describe("sampling", () => {
  const text = [
    { type: "header", model: "m", tier: "easy", seed: 1, config: { sim: { decision_interval: 1 }, tier: { name: "easy", max_turns: 2 } } },
    { type: "step", t: 0, x: 0, z: 100, theta: 0, vx: 0, vz: -10, omega: 0, throttle: 0.5, gimbal_deg: 0, fuel: 10, wind: 0 },
    { type: "step", t: 1, x: 2, z: 90, theta: 0.2, vx: 0, vz: -10, omega: 0, throttle: 0.7, gimbal_deg: 1, fuel: 9, wind: 0 },
    { type: "turn", turn: 0, t: 0, reply: 'thinking out loud {"predict": {"alt_m": 90}}', action: { throttle: 0.5, gimbal_deg: 0 }, prediction: null, pred_error: null, hit: null, format_ok: true },
    { type: "turn", turn: 1, t: 1, reply: '{"predict":{"alt_m":80}}', action: { throttle: 0.7, gimbal_deg: 1 }, prediction: null, pred_error: null, hit: null, format_ok: true },
    { type: "result", outcome: "oob", touchdown: null, turns: 2, fuel_start: 10, fuel_end: 9, reward: { landing: 0, fuel: 0, prediction: 0, calibration: 0, total: 0 } },
  ]
    .map((r) => JSON.stringify(r))
    .join("\n");
  const ep = parseEpisode(text);

  it("interpolates position but holds the controls of the current step", () => {
    const s = sampleAt(ep, 0.5);
    expect(s.x).toBeCloseTo(1);
    expect(s.z).toBeCloseTo(95);
    expect(s.throttle).toBe(0.5);
  });

  it("clamps outside the episode", () => {
    expect(sampleAt(ep, -3).z).toBe(100);
    expect(sampleAt(ep, 99).z).toBe(90);
    expect(stepIndex(ep.steps, 0.99)).toBe(0);
  });

  it("finds the turn in force", () => {
    expect(turnIndexAt(ep, 0.4)).toBe(0);
    expect(turnIndexAt(ep, 1)).toBe(1);
  });

  it("splits the thought from the JSON, with or without spaces", () => {
    expect(thought(ep.turns[0])).toBe("thinking out loud");
    expect(replyJson(ep.turns[1])).toBe('{"predict":{"alt_m":80}}');
    expect(thought(ep.turns[1])).toBe("");
  });

  it("calls a mid air loss of control by what happened", () => {
    expect(outcomeLabel(ep)).toBe("LOST CONTROL");
  });
});
