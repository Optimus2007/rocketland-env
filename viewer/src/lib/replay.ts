// Reads the JSONL replay files the Python side writes (rocketland/logging_utils.py)
// and answers "what was the rocket doing at time t".

export interface Step {
  t: number;
  x: number;
  z: number;
  theta: number; // rad, positive leans right
  vx: number;
  vz: number;
  omega: number;
  throttle: number;
  gimbal_deg: number;
  fuel: number;
  wind: number; // m/s^2 sideways push
}

export interface Prediction {
  alt_m: number;
  vz_mps: number;
  confidence: number;
}

export interface Turn {
  turn: number;
  t: number;
  observation: string | null;
  reply: string | null;
  reasoning?: string | null;
  action: {
    throttle: number;
    gimbal_deg: number;
    target_tilt_deg?: number | null;
    clamped?: boolean;
  };
  prediction: Prediction | null;
  pred_error: { alt_m: number; vz_mps: number } | null;
  hit: boolean | null;
  format_ok: boolean;
}

export interface Touchdown {
  t: number;
  x: number;
  vx: number;
  vz: number;
  theta_deg: number;
  impact_speed: number;
}

export type Outcome = "success" | "crash" | "timeout" | "oob";

export interface Result {
  outcome: Outcome;
  touchdown: Touchdown | null;
  turns: number;
  fuel_start: number;
  fuel_end: number;
  reward: {
    landing: number;
    fuel: number;
    prediction: number;
    calibration: number;
    total: number;
  };
}

export interface Header {
  model: string;
  tier: string;
  seed: number;
  config: {
    sim: Record<string, number>;
    tier: { name: string; max_turns: number } & Record<string, unknown>;
  };
}

export interface Episode {
  header: Header;
  steps: Step[];
  turns: Turn[];
  result: Result | null;
  duration: number;
  fuelCapacity: number;
  padRadius: number;
  scripted: boolean; // no text replies: the hand written controller or random policy
}

export function parseEpisode(text: string): Episode {
  let header: Header | null = null;
  const steps: Step[] = [];
  const turns: Turn[] = [];
  let result: Result | null = null;
  for (const line of text.split("\n")) {
    if (!line.trim()) continue;
    const rec = JSON.parse(line);
    if (rec.type === "header") header = rec;
    else if (rec.type === "step") steps.push(rec);
    else if (rec.type === "turn") turns.push(rec);
    else if (rec.type === "result") result = rec;
  }
  if (!header) throw new Error("no header line: is this a RocketLand replay file?");
  if (steps.length === 0) throw new Error("replay has no physics steps");
  steps.sort((a, b) => a.t - b.t);
  turns.sort((a, b) => a.t - b.t);
  const sim = header.config.sim;
  return {
    header,
    steps,
    turns,
    result,
    duration: steps[steps.length - 1].t,
    fuelCapacity: sim.fuel_capacity ?? 500,
    padRadius: sim.success_x ?? 10,
    scripted: turns.every((t) => !t.reply),
  };
}

const lerp = (a: number, b: number, k: number) => a + (b - a) * k;

/** Index of the last step with step.t <= t (0 if t is before the start). */
export function stepIndex(steps: Step[], t: number): number {
  let lo = 0;
  let hi = steps.length - 1;
  if (t <= steps[0].t) return 0;
  if (t >= steps[hi].t) return hi;
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1;
    if (steps[mid].t <= t) lo = mid;
    else hi = mid;
  }
  return lo;
}

/** Interpolated state at time t, clamped to the episode. */
export function sampleAt(ep: Episode, t: number): Step {
  const s = ep.steps;
  const i = stepIndex(s, t);
  const a = s[i];
  const b = s[Math.min(i + 1, s.length - 1)];
  if (a === b || b.t === a.t) return a;
  const k = Math.min(1, Math.max(0, (t - a.t) / (b.t - a.t)));
  return {
    t,
    x: lerp(a.x, b.x, k),
    z: lerp(a.z, b.z, k),
    theta: lerp(a.theta, b.theta, k),
    vx: lerp(a.vx, b.vx, k),
    vz: lerp(a.vz, b.vz, k),
    omega: lerp(a.omega, b.omega, k),
    // controls are held over a step, so don't blend them
    throttle: a.throttle,
    gimbal_deg: a.gimbal_deg,
    fuel: lerp(a.fuel, b.fuel, k),
    wind: lerp(a.wind, b.wind, k),
  };
}

/** The decision turn in force at time t (the last one that started at or before t). */
export function turnIndexAt(ep: Episode, t: number): number {
  let idx = -1;
  for (let i = 0; i < ep.turns.length; i++) {
    if (ep.turns[i].t <= t + 1e-9) idx = i;
    else break;
  }
  return idx;
}

/** Decision interval in seconds (1 s in every tier so far). */
export function interval(ep: Episode): number {
  return ep.header.config.sim.decision_interval ?? 1;
}

export interface Bounds {
  minX: number;
  maxX: number;
  maxZ: number;
}

export function bounds(ep: Episode): Bounds {
  let minX = -ep.padRadius;
  let maxX = ep.padRadius;
  let maxZ = 0;
  for (const s of ep.steps) {
    minX = Math.min(minX, s.x);
    maxX = Math.max(maxX, s.x);
    maxZ = Math.max(maxZ, s.z);
  }
  return { minX, maxX, maxZ };
}

export const OUTCOME_LABEL: Record<Outcome, string> = {
  success: "LANDED",
  crash: "CRASHED",
  timeout: "OUT OF TIME",
  oob: "LOST CONTROL",
};

/** Plain words for an outcome, using the end state to tell tipping over from flying away. */
export function outcomeLabel(ep: Episode): string {
  const r = ep.result;
  if (!r) return "UNFINISHED";
  if (r.outcome !== "oob") return OUTCOME_LABEL[r.outcome];
  // same rule as analysis/make_media.py so GIFs and the viewer agree
  const last = ep.steps[ep.steps.length - 1];
  const sim = ep.header.config.sim;
  if (Math.abs((last.theta * 180) / Math.PI) >= (sim.oob_theta_deg ?? 90) - 1) return "TIPPED OVER";
  if (last.z > (sim.oob_z ?? 2000) - 100) return "FLEW AWAY";
  return OUTCOME_LABEL.oob;
}
