import { Canvas, advance, useFrame } from "@react-three/fiber";
import { type CSSProperties, type ReactNode, useEffect, useState } from "react";
import { flushSync } from "react-dom";
import * as THREE from "three";
import { ROCKET_H } from "../components/Rocket";
import { Scene } from "../components/Scene";
import { clock } from "../lib/clock";
import { type Episode, outcomeLabel, parseEpisode, sampleAt, turnIndexAt } from "../lib/replay";
import { replyJson } from "../lib/text";

export const FPS = 60;
const DEG = Math.PI / 180;

// ---------------------------------------------------------------- timing helpers

const clamp01 = (x: number) => Math.max(0, Math.min(1, x));
const easeOut = (x: number) => 1 - (1 - clamp01(x)) ** 3;
const easeInOut = (x: number) => {
  const k = clamp01(x);
  return k < 0.5 ? 4 * k * k * k : 1 - (-2 * k + 2) ** 3 / 2;
};

/** Fade and rise in at `a`, fade out at `b`. */
function show(u: number, a: number, b = Infinity, rise = 22): CSSProperties {
  const i = easeOut((u - a) / 0.5);
  const o = 1 - easeOut((u - b) / 0.35);
  return { opacity: Math.min(i, o), transform: `translateY(${(1 - i) * rise}px)` };
}

// ---------------------------------------------------------------- shots

interface CamSpec {
  pos: THREE.Vector3;
  look: THREE.Vector3;
  fov: number;
}

interface CamCtx {
  u: number; // seconds into the shot
  sim: number; // replay time
  ep: Episode;
  rocket: THREE.Vector3; // middle of the rocket
  aspect: number;
}

interface Shot {
  id: string;
  dur: number;
  files: string[];
  sim: (u: number) => number;
  cam: (c: CamCtx) => CamSpec;
  Over: (p: { u: number; sim: number; eps: Episode[] }) => ReactNode;
  dark?: number; // dim the 3D behind cards
  blur?: boolean; // soften it too
}

const V = (x: number, y: number, z: number) => new THREE.Vector3(x, y, z);

/** Rocket centre at replay time t. */
function rocketAt(ep: Episode, t: number) {
  const s = sampleAt(ep, Math.max(0, Math.min(t, ep.duration)));
  return V(s.x, s.z + ROCKET_H * 0.45, 0);
}

/** Field of view that makes something `size` metres tall fill `frac` of the frame from `dist`. */
function fovFor(size: number, frac: number, dist: number, lo = 6, hi = 55) {
  return Math.max(lo, Math.min(hi, (2 * Math.atan(size / frac / 2 / dist)) / DEG));
}

/** A small deterministic shake after a crash. */
function shake(ep: Episode, sim: number, amp = 1.4) {
  if (ep.result?.outcome !== "crash") return V(0, 0, 0);
  const age = sim - (ep.result.touchdown?.t ?? ep.duration);
  if (age < 0 || age > 0.8) return V(0, 0, 0);
  const a = amp * (1 - age / 0.8);
  return V(Math.sin(age * 91) * a, Math.sin(age * 73 + 1) * a, 0);
}

/**
 * Where to aim so `target` shows up at (fx, fy) on screen, -1 to 1 from the centre.
 * Lets the cameras keep the rocket clear of the titles.
 */
function aimFor(pos: THREE.Vector3, target: THREE.Vector3, fov: number, aspect: number, fx: number, fy: number) {
  const fwd = target.clone().sub(pos).normalize();
  const right = fwd.clone().cross(V(0, 1, 0)).normalize();
  const up = right.clone().cross(fwd).normalize();
  const d = pos.distanceTo(target);
  const th = Math.tan((fov * DEG) / 2);
  return target.clone().addScaledVector(right, -fx * d * th * aspect).addScaledVector(up, -fy * d * th);
}

/** Follow the rocket from a fixed offset (it reads as a chase helicopter). */
function follow(off: THREE.Vector3, lookOff = V(0, 0, 0), fov = 38) {
  return ({ rocket }: CamCtx): CamSpec => ({ pos: rocket.clone().add(off), look: rocket.clone().add(lookOff), fov });
}

const F = {
  hook: "m3_qwen3_1.7b_sft_grpo__short_100013.jsonl",
  explain: "m3_qwen3_1.7b_sft__short_100049.jsonl",
  gemini: "m2_gemini_flash_lite_latest_easy_t0.7__easy_100003.jsonl",
  oss120: "m2_gpt_oss_120b_easy_first15__easy_100003.jsonl",
  oss20: "m2_openai_gpt_oss_20b_first3__easy_100003.jsonl",
  before: "m3_qwen3_1.7b_base__short_100032.jsonl",
  after: "m3_qwen3_1.7b_sft_grpo__short_100032.jsonl",
  pdShort: "m1_pd_tilt_eval__short_100032.jsonl",
  pdEasy: "m1_pd_tilt_eval__easy_100003.jsonl",
};

const SHOTS: Shot[] = [
  {
    id: "hook",
    dur: 6.4,
    files: [F.hook],
    sim: (u) => 1.9 + u,
    cam: ({ u, sim, ep, rocket, aspect }) => {
      // a tracking camera on the ground, well back from the pad, drifting slowly sideways
      const pos = V(70 - u * 2.5, 2.4, 120 - u * 2).add(shake(ep, sim));
      const target = rocket.clone();
      target.y = Math.max(target.y, 7);
      const fov = fovFor(ROCKET_H, 0.34, pos.distanceTo(target), 6, 30);
      return { pos, look: aimFor(pos, target, fov, aspect, 0.42, -0.05), fov };
    },
    Over: ({ u }) => (
      <>
        <Brand u={u + 1} />
        <div className="hook">
          <h1 style={show(u, -1, 4.7)}>
            a 1.7B language model
            <br />
            is flying this rocket
          </h1>
          <h1 className="red" style={show(u, 5.45)}>
            landing it is hard
          </h1>
        </div>
      </>
    ),
  },
  {
    id: "explain",
    dur: 12.8,
    files: [F.explain],
    sim: (u) => 0.15 + u,
    cam: ({ u, rocket, aspect }) => {
      // a slow arc around the rocket, framed so it sits right of the text card
      const a = (28 - u * 4.2) * DEG;
      const r = 50;
      const pos = rocket.clone().add(V(Math.sin(a) * r, -4 + u * 0.3, Math.cos(a) * r));
      if (pos.y < 2) pos.y = 2;
      return { pos, look: aimFor(pos, rocket, 40, aspect, 0.5, -0.12), fov: 40 };
    },
    Over: ({ u, sim, eps }) => <Explain u={u} sim={sim} ep={eps[0]} />,
  },
  {
    id: "big",
    dur: 10.2,
    files: [F.gemini, F.oss120, F.oss20],
    sim: (u) => u, // each cut picks its own replay time below
    cam: () => ({ pos: V(0, 0, 1), look: V(0, 0, 0), fov: 40 }),
    Over: () => null,
  },
  {
    id: "train",
    dur: 11.2,
    files: [F.before, F.after],
    sim: (u) => 0.1 + u * 1.42,
    cam: ({ u, rocket, aspect }) => {
      const pos = rocket.clone().add(V(17 - u * 0.4, 1.5, 50));
      if (pos.y < 2) pos.y = 2;
      return { pos, look: aimFor(pos, rocket, 44, aspect, 0, -0.3), fov: 44 };
    },
    Over: ({ u, sim, eps }) => <Train u={u} sim={sim} eps={eps} />,
  },
  {
    id: "results",
    dur: 8.6,
    files: [F.pdShort],
    sim: (u) => 16 + u,
    dark: 0.7,
    blur: true,
    cam: ({ u }) => {
      const a = (-30 + u * 3) * DEG;
      return { pos: V(Math.sin(a) * 42, 5, Math.cos(a) * 42), look: V(0, 7, 0), fov: 36 };
    },
    Over: ({ u }) => <Results u={u} />,
  },
  {
    id: "end",
    dur: 8,
    files: [F.pdEasy],
    sim: (u) => 8.6 + u * 0.95,
    cam: ({ u }) => {
      const k = easeInOut(u / 8);
      return { pos: V(-34 + k * 8, 2.6, 66 - k * 10), look: V(-15 + k * 3, 13, 0), fov: 36 };
    },
    dark: 0.15,
    Over: ({ u }) => <End u={u} />,
  },
];

// the "big models" shot is three quick cuts, each with its own replay window and camera
const BIG_CUTS = [
  {
    file: 0,
    from: 4,
    speed: 4,
    off: V(26, -6, 70),
    name: "gemini flash lite",
    what: "hovers 250 m up until time runs out",
  },
  { file: 1, from: 5.1, speed: 2.6, off: V(10, -4, 95), name: "gpt-oss-120b", what: "tips over" },
  { file: 2, from: 7.2, speed: 4, off: V(24, -12, 64), name: "gpt-oss-20b", what: "keeps climbing and flies away" },
];
const BIG_CUT = SHOTS[2].dur / BIG_CUTS.length;
function bigCut(u: number) {
  const i = Math.min(BIG_CUTS.length - 1, Math.floor(u / BIG_CUT));
  const v = u - i * BIG_CUT;
  return { i, v, c: BIG_CUTS[i], sim: BIG_CUTS[i].from + v * BIG_CUTS[i].speed };
}

export const STARTS = SHOTS.reduce<number[]>((a, _s, i) => [...a, i ? a[i - 1] + SHOTS[i - 1].dur : 0], []);
export const TOTAL = STARTS[STARTS.length - 1] + SHOTS[SHOTS.length - 1].dur;

function shotAt(t: number) {
  let i = 0;
  while (i < SHOTS.length - 1 && t >= STARTS[i + 1]) i++;
  return { i, shot: SHOTS[i], u: t - STARTS[i] };
}

// ---------------------------------------------------------------- 3D

const film = { u: 0, sim: 0 };

function FilmCamera({ shot, ep, panel }: { shot: Shot; ep: Episode; panel: number }) {
  useFrame(({ camera, size }) => {
    const cam = camera as THREE.PerspectiveCamera;
    let spec: CamSpec;
    if (shot.id === "big") {
      const { c, sim } = bigCut(film.u);
      const rocket = rocketAt(ep, sim);
      spec = follow(c.off, V(0, -3, 0), 40)({ u: film.u, sim, ep, rocket, aspect: 1 });
    } else {
      spec = shot.cam({ u: film.u, sim: film.sim, ep, rocket: rocketAt(ep, film.sim), aspect: size.width / size.height });
    }
    void panel;
    cam.position.copy(spec.pos);
    cam.near = 0.5;
    cam.far = 20000;
    if (cam.fov !== spec.fov) cam.fov = spec.fov;
    cam.updateProjectionMatrix();
    cam.lookAt(spec.look);
  });
  return null;
}

function Panel({ shot, ep, panel, style }: { shot: Shot; ep: Episode; panel: number; style?: CSSProperties }) {
  return (
    <div className={`panel3d${shot.blur ? " blur" : ""}`} style={style}>
      <Canvas
        frameloop="never"
        shadows
        flat
        dpr={1}
        gl={{ preserveDrawingBuffer: true, antialias: false }}
        camera={{ fov: 38, near: 0.5, far: 20000, position: [0, 20, 60] }}
      >
        <Scene ep={ep} camera="none" />
        <FilmCamera shot={shot} ep={ep} panel={panel} />
      </Canvas>
    </div>
  );
}

// ---------------------------------------------------------------- the film

/** What the soundtrack needs to follow the picture, worked out from the same timeline. */
interface Cues {
  fps: number;
  total: number;
  throttle: number[]; // engine level on screen, per frame (loudest panel)
  height: number[]; // altitude of that rocket, for the ground rumble
  events: { t: number; kind: "cut" | "crash" | "touchdown" | "hit" | "miss" }[];
  shots: { id: string; start: number; dur: number }[];
}

function cues(eps: Record<string, Episode>): Cues {
  const total = Math.round(TOTAL * FPS);
  const throttle: number[] = [];
  const height: number[] = [];
  const events: Cues["events"] = [];
  let prev: { key: string; sim: number; turns: number[] } | null = null;
  for (let f = 0; f < total; f++) {
    const time = f / FPS;
    const { i, shot, u } = shotAt(time);
    const big = shot.id === "big" ? bigCut(u) : null;
    const sim = big ? big.sim : shot.sim(u);
    const list = big ? [eps[shot.files[big.i]]] : shot.files.map((x) => eps[x]);
    const key = `${i}:${big?.i ?? -1}`;
    let thr = 0;
    let h = 1000;
    for (const ep of list) {
      const s = sampleAt(ep, Math.min(sim, ep.duration));
      const on = sim <= ep.duration && s.fuel > 0.01 ? s.throttle : 0;
      if (on >= thr) {
        thr = on;
        h = s.z;
      }
    }
    throttle.push(thr);
    height.push(h);
    const turns = list.map((ep) => turnIndexAt(ep, sim));
    if (prev && prev.key !== key) events.push({ t: time, kind: "cut" });
    if (prev && prev.key === key) {
      list.forEach((ep, k) => {
        const td = ep.result?.touchdown?.t;
        if (td !== undefined && prev!.sim < td && sim >= td) {
          events.push({ t: time, kind: ep.result!.outcome === "crash" ? "crash" : "touchdown" });
        }
        // a prediction gets graded when the next turn starts
        if (shot.id === "explain" && turns[k] > prev!.turns[k] && turns[k] >= 1) {
          const graded = ep.turns[turns[k] - 1];
          if (graded?.hit !== null && graded?.hit !== undefined) events.push({ t: time, kind: graded.hit ? "hit" : "miss" });
        }
      });
    }
    prev = { key, sim, turns };
  }
  return { fps: FPS, total, throttle, height, events, shots: SHOTS.map((s, i) => ({ id: s.id, start: STARTS[i], dur: s.dur })) };
}

declare global {
  interface Window {
    film: {
      ready: boolean;
      total: number;
      fps: number;
      render: (frame: number) => Promise<void>;
      cues: () => Cues;
    };
  }
}

export function Film() {
  const [eps, setEps] = useState<Record<string, Episode> | null>(null);
  const [t, setT] = useState(() => Number(new URLSearchParams(location.search).get("t") ?? 0));

  useEffect(() => {
    const files = [...new Set(SHOTS.flatMap((s) => s.files))];
    Promise.all(files.map((f) => fetch(`episodes/${f}`).then((r) => r.text()))).then((texts) => {
      const map: Record<string, Episode> = {};
      files.forEach((f, i) => (map[f] = parseEpisode(texts[i])));
      setEps(map);
    });
  }, []);

  useEffect(() => {
    if (!eps) return;
    let lastShot = -1;
    let lastCut = -1;
    window.film = {
      ready: true,
      cues: () => cues(eps),
      total: Math.round(TOTAL * FPS),
      fps: FPS,
      render: async (frame: number) => {
        const time = frame / FPS;
        const { i, shot, u } = shotAt(time);
        const cut = shot.id === "big" ? bigCut(u).i : -1;
        film.u = u;
        film.sim = shot.id === "big" ? bigCut(u).sim : shot.sim(u);
        clock.time = film.sim;
        flushSync(() => setT(time));
        if (i !== lastShot || cut !== lastCut) {
          // a new canvas needs a moment to set up before its first frame is right
          await new Promise((r) => setTimeout(r, 400));
          for (let k = 0; k < 3; k++) {
            advance(time - (3 - k) / FPS);
            await new Promise((r) => requestAnimationFrame(r));
          }
          lastShot = i;
          lastCut = cut;
        }
        advance(time);
        await new Promise((r) => requestAnimationFrame(() => r(null)));
      },
    };
    // for looking at a single frame by hand: film.html?t=12.5
    window.film.render(Math.round(t * FPS));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [eps]);

  if (!eps) return <div className="stage" />;
  const { shot, u } = shotAt(t);
  const shotEps = shot.files.map((f) => eps[f]);
  const sim = shot.id === "big" ? bigCut(u).sim : shot.sim(u);

  // short dips to black between shots
  const fadeIn = shot === SHOTS[0] ? 1 : easeOut(u / 0.18);
  const fadeOut = 1 - easeOut((u - (shot.dur - 0.16)) / 0.16);
  const black = shot === SHOTS[SHOTS.length - 1] ? 1 - fadeIn : 1 - Math.min(fadeIn, fadeOut);

  let panels: ReactNode;
  if (shot.id === "big") {
    const { i } = bigCut(u);
    panels = <Panel key={`big${i}`} shot={shot} ep={shotEps[i]} panel={0} />;
  } else if (shotEps.length === 2) {
    panels = shotEps.map((ep, k) => (
      <Panel key={`${shot.id}${k}`} shot={shot} ep={ep} panel={k} style={{ left: k * 963, width: 957 }} />
    ));
  } else {
    panels = <Panel key={shot.id} shot={shot} ep={shotEps[0]} panel={0} />;
  }

  return (
    <div className="stage">
      {panels}
      {shot.dark ? <div className="dim" style={{ opacity: shot.dark }} /> : null}
      <div className="over">
        {shot.id === "big" ? <Big u={u} eps={shotEps} /> : <shot.Over u={u} sim={sim} eps={shotEps} />}
      </div>
      <div className="black" style={{ opacity: black }} />
    </div>
  );
}

// ---------------------------------------------------------------- overlays

function Brand({ u }: { u: number }) {
  return (
    <div className="brand" style={show(u, 0.1, Infinity, 0)}>
      <span className="dot" /> RocketLand
    </div>
  );
}

function Readout({ ep, sim, style }: { ep: Episode; sim: number; style?: CSSProperties }) {
  const s = sampleAt(ep, Math.min(sim, ep.duration));
  const up = s.vz > 0.05;
  return (
    <div className="readout" style={style}>
      <div>
        <small>altitude</small>
        <b>{Math.max(0, s.z).toLocaleString("en-US", { maximumFractionDigits: 0 })}</b> m
      </div>
      <div>
        <small>{up ? "climbing" : "falling"}</small>
        <b>{Math.abs(s.vz).toFixed(1)}</b> m/s
      </div>
    </div>
  );
}

function Explain({ u, sim, ep }: { u: number; sim: number; ep: Episode }) {
  const i = Math.max(0, turnIndexAt(ep, sim));
  const turn = ep.turns[i];
  const prev = i > 0 ? ep.turns[i - 1] : null;
  const since = sim - turn.t;
  const obs = (turn.observation ?? "").replace(/ \| /g, "  ·  ");
  const reply = replyJson(turn);
  const obsShown = obs.slice(0, Math.ceil(obs.length * clamp01(since / 0.3)));
  const replyShown = reply.slice(0, Math.ceil(reply.length * clamp01((since - 0.35) / 0.4)));
  const cut = reply.indexOf("}") + 1; // end of the prediction part
  const graded = prev?.hit !== null && prev?.hit !== undefined && since < 0.95;
  const second = u >= 6;
  return (
    <>
      <Brand u={u + 1} />
      <div className="caption top left" key={second ? "b" : "a"} style={show(u, second ? 6 : 0.2, second ? Infinity : 5.7)}>
        {second ? (
          <>
            it also has to predict where the rocket will be <em>1 second later</em>
            <span className="sub">the ring is that guess: green if it was right, red if not</span>
          </>
        ) : (
          <>
            every second it reads the telemetry <em>as text</em> and replies with throttle and tilt
          </>
        )}
      </div>
      <div className="card io" style={show(u, 0.6, Infinity, 30)}>
        <div className="head">
          <span>telemetry in</span>
          <span>turn {turn.turn + 1}</span>
        </div>
        <pre className="obs">{obsShown}</pre>
        <div className="head">
          <span>model replies</span>
        </div>
        <pre className="reply">
          <span className="pred">{replyShown.slice(0, cut)}</span>
          <span className="act">{replyShown.slice(cut)}</span>
        </pre>
        <div className={`verdict ${graded ? (prev!.hit ? "hit" : "miss") : ""}`} style={{ opacity: graded ? 1 - clamp01((since - 0.7) / 0.25) : 0 }}>
          {graded && prev?.pred_error
            ? `${prev.hit ? "✓ last guess was right" : "✗ last guess was off"}, by ${Math.abs(prev.pred_error.alt_m).toFixed(1)} m`
            : " "}
        </div>
      </div>
      <Readout ep={ep} sim={sim} style={{ ...show(u, 0.9), right: 64, bottom: 64 }} />
    </>
  );
}

function Big({ u, eps }: { u: number; eps: Episode[] }) {
  const { i, v, c, sim } = bigCut(u);
  return (
    <>
      <Brand u={u + 1} />
      <div className="caption top" style={show(u, 0.1)}>
        bigger API models I tried: <em className="red">0 landings</em>
        <span className="sub">gemini flash lite 0 of 20 · gpt-oss-120b 0 of 15</span>
      </div>
      <div className="chip" key={i} style={show(v, 0.15, BIG_CUT - 0.3, 16)}>
        <b>{c.name}</b>
        <span>{c.what}</span>
      </div>
      <Readout ep={eps[i]} sim={sim} style={{ ...show(v, 0.15, BIG_CUT - 0.3, 16), right: 64, bottom: 64 }} />
      <div className="speed" style={show(v, 0.15, BIG_CUT - 0.3, 0)}>
        {c.speed}× speed
      </div>
    </>
  );
}

function Train({ u, sim, eps }: { u: number; sim: number; eps: Episode[] }) {
  const tags = ["before training", "after training"];
  return (
    <>
      <div className="divider" />
      <div className="caption top wide" style={show(u, 0.15, 4.6)}>
        so I trained <em>Qwen3 1.7B</em> on free Kaggle GPUs
        <span className="sub">first copy a scripted pilot, then reinforcement learning (GRPO)</span>
      </div>
      <div className="caption top wide" style={show(u, 4.9)}>
        same start, same model, before and after
        <span className="sub" style={show(u, 9.1, Infinity, 8)}>
          a lucky flight: after training it landed 2 of 100 held out flights
        </span>
      </div>
      {eps.map((ep, k) => {
        const ended = sim >= ep.duration;
        const good = ep.result?.outcome === "success";
        return (
          <div key={k} className="half" style={{ left: k * 963, width: 957 }}>
            <div className="tag" style={show(u, 0.5 + k * 0.15, Infinity, 12)}>
              {tags[k]}
            </div>
            <Readout ep={ep} sim={sim} style={{ ...show(u, 0.7), left: 40, right: "auto", bottom: 48 }} />
            <div className={`outcome ${good ? "good" : "bad"}`} style={show(sim, ep.duration + 0.05, Infinity, 18)}>
              {ended ? outcomeLabel(ep).toLowerCase() : ""}
            </div>
          </div>
        );
      })}
    </>
  );
}

const ROWS = [
  { name: "no training", landed: 0, err: 9.96 },
  { name: "copy the scripted pilot", landed: 4, err: 2.4 },
  { name: "copy, then RL (GRPO)", landed: 2, err: 1.44 },
];

function Results({ u }: { u: number }) {
  return (
    <>
      <Brand u={u + 1} />
      <div className="results" style={show(u, 0.15, Infinity, 30)}>
        <div className="rtitle">Qwen3 1.7B on 100 held out flights</div>
        <div className="rgrid">
          <span />
          <span className="colh">landed</span>
          <span className="colh">speed guess off by</span>
          {ROWS.map((r, k) => {
            const a = 0.9 + k * 0.55;
            const n = easeOut((u - a) / 0.8);
            return (
              <div className="rrow" key={r.name} style={show(u, a, Infinity, 14)}>
                <span className="rname">{r.name}</span>
                <span className="rnum">
                  <b>{r.landed}</b> / 100
                </span>
                <span className="rbar">
                  <i style={{ width: `${(r.err / 10) * 100 * n}%` }} />
                  <b>{r.err.toFixed(2)}</b> m/s
                </span>
              </div>
            );
          })}
        </div>
        <div className="rnote" style={show(u, 3.2)}>
          for reference, the scripted pilot lands 100 of 100
        </div>
      </div>
      <div className="caption bottom" style={show(u, 4.4)}>
        RL made its predictions sharper. <em>It didn't make it land more.</em>
      </div>
    </>
  );
}

function End({ u }: { u: number }) {
  return (
    <div className="end">
      <div className="title" style={show(u, 0.3, Infinity, 26)}>
        RocketLand
      </div>
      <div className="line" style={show(u, 0.8)}>
        an open RL environment where a language model flies a rocket and has to predict its own next move
      </div>
      <div className="parts" style={show(u, 1.4)}>
        simulator · Verifiers env on the Prime Intellect Hub · OpenEnv · trained model · 3D replays
      </div>
      <div className="url" style={show(u, 2)}>
        github.com/Optimus2007/rocketland-env
      </div>
      <div className="by" style={show(u, 2.5)}>
        built by Aditya Raj
      </div>
    </div>
  );
}
