// HTML drawn over one episode's canvas: telemetry tile, altitude tape, captions, end card.

import { useClock } from "../lib/clock";
import { type Episode, interval, outcomeLabel, sampleAt, turnIndexAt } from "../lib/replay";
import { pilotName, signed, tail, thought, typedLength } from "../lib/text";

const DEG = 180 / Math.PI;

function clockText(t: number) {
  const m = Math.floor(t / 60);
  const s = t - m * 60;
  return `T+ ${String(m).padStart(2, "0")}:${s.toFixed(1).padStart(4, "0")}`;
}

export function Overlay({ ep, label, compact }: { ep: Episode; label?: string; compact?: boolean }) {
  const c = useClock();
  const t = Math.min(c.time, ep.duration);
  const s = sampleAt(ep, t);
  const maxTurns = Number(ep.header.config.tier.max_turns ?? 30);
  const timeLeft = Math.max(0, maxTurns * interval(ep) - t);
  const ended = c.time >= ep.duration;

  return (
    <div className={`overlay ${compact ? "compact" : ""}`}>
      <div className="title">
        <div className="pilot">{label ?? pilotName(ep)}</div>
        <div className="sub">
          {ep.header.tier} tier · seed {ep.header.seed}
        </div>
      </div>

      <div className="tile">
        <div className="clock">{clockText(t)}</div>
        <div className="big">
          <div>
            <span>altitude</span>
            <b>{s.z.toFixed(0)}</b>
            <i>m</i>
          </div>
          <div>
            <span>{s.vz <= 0 ? "falling" : "climbing"}</span>
            <b className={s.z < 40 && s.vz < -2 ? "warn" : ""}>{Math.abs(s.vz).toFixed(1)}</b>
            <i>m/s</i>
          </div>
        </div>
        {!compact && (
          <div className="small">
            <span>sideways {signed(s.vx, 1)} m/s</span>
            <span>tilt {signed(s.theta * DEG, 1)}°</span>
            <span>time left {timeLeft.toFixed(0)} s</span>
            {s.wind !== 0 && <span>wind {signed(s.wind, 2)} m/s²</span>}
          </div>
        )}
        <Meter k="throttle" frac={s.throttle} cls="thr" />
        <Meter k="fuel" frac={s.fuel / ep.fuelCapacity} cls="fuel" />
      </div>

      <Tape ep={ep} t={c.time} />
      <Caption ep={ep} t={c.time} compact={compact} />
      {ended && <EndCard ep={ep} compact={compact} />}
    </div>
  );
}

function Meter({ k, frac, cls }: { k: string; frac: number; cls: string }) {
  const f = Math.max(0, Math.min(1, frac));
  return (
    <div className="meter">
      <span>{k}</span>
      <div className="track">
        <div className={`fill ${cls}`} style={{ width: `${f * 100}%` }} />
      </div>
      <b>{Math.round(f * 100)}%</b>
    </div>
  );
}

/**
 * Altitude tape, like an aircraft's: the rocket's height in the middle, and the model's
 * prediction for one second later as a band as wide as the tolerance it's graded against.
 */
function Tape({ ep, t }: { ep: Episode; t: number }) {
  const now = Math.min(t, ep.duration);
  const s = sampleAt(ep, now);
  const tol = ep.header.config.sim.pred_tol_alt ?? 10;
  const H = 300;
  const W = 120;
  const span = 120; // metres shown top to bottom
  const y = (alt: number) => H / 2 - ((alt - s.z) / span) * H;
  const ticks: number[] = [];
  for (let a = Math.ceil((s.z - span / 2) / 10) * 10; a <= s.z + span / 2; a += 10) if (a >= 0) ticks.push(a);

  const i = turnIndexAt(ep, now);
  const cur = i >= 0 ? ep.turns[i] : null;
  const prev = i >= 1 ? ep.turns[i - 1] : null;
  const since = cur ? now - cur.t : 1;
  const showPrev = prev?.prediction && prev.hit !== null && since < 0.9 && t <= ep.duration;
  const band = (alt: number, cls: string, opacity = 1) => {
    const top = Math.max(0, Math.min(H, y(alt + tol)));
    const bot = Math.max(0, Math.min(H, y(alt - tol)));
    if (bot - top < 1) return null;
    return (
      <g className={cls} opacity={opacity}>
        <rect x={34} y={top} width={W - 40} height={bot - top} rx={3} />
        {y(alt) > 0 && y(alt) < H && <line x1={34} x2={W - 6} y1={y(alt)} y2={y(alt)} />}
      </g>
    );
  };

  return (
    <div className="tape">
      <svg width={W} height={H} viewBox={`0 0 ${W} ${H}`}>
        <defs>
          <linearGradient id="tapefade" x1="0" x2="0" y1="0" y2="1">
            <stop offset="0" stopColor="#fff" stopOpacity="0" />
            <stop offset="0.18" stopColor="#fff" stopOpacity="1" />
            <stop offset="0.82" stopColor="#fff" stopOpacity="1" />
            <stop offset="1" stopColor="#fff" stopOpacity="0" />
          </linearGradient>
          <mask id="tapemask">
            <rect width={W} height={H} fill="url(#tapefade)" />
          </mask>
        </defs>
        <g mask="url(#tapemask)">
          <line className="spine" x1={30} x2={30} y1={0} y2={H} />
          {ticks.map((a) => (
            <g key={a} className="tick">
              <line x1={a % 50 === 0 ? 20 : 25} x2={30} y1={y(a)} y2={y(a)} />
              {a % 50 === 0 && (
                <text x={16} y={y(a) + 3.5} textAnchor="end">
                  {a}
                </text>
              )}
            </g>
          ))}
          {showPrev && prev?.prediction && band(prev.prediction.alt_m, prev.hit ? "band hit" : "band miss", 1 - since / 0.9)}
          {cur?.prediction && t <= ep.duration && band(cur.prediction.alt_m, "band pending", 0.35 + 0.65 * cur.prediction.confidence)}
        </g>
        {/* the rocket now */}
        <g className="now">
          <path d={`M30 ${H / 2} l8 -6 v12 z`} />
          <line x1={38} x2={W - 6} y1={H / 2} y2={H / 2} />
        </g>
      </svg>
      <div className="tapelabel">
        {cur?.prediction && t <= ep.duration ? (
          <>
            <b>in 1 s:</b> {cur.prediction.alt_m.toFixed(0)} m, {Math.round(cur.prediction.confidence * 100)}% sure
          </>
        ) : (
          ""
        )}
      </div>
      {showPrev && prev?.pred_error && (
        <div className={`verdict ${prev.hit ? "hit" : "miss"}`}>
          {prev.hit ? "✓ right" : "✗ wrong"}, off by {Math.abs(prev.pred_error.alt_m).toFixed(1)} m
        </div>
      )}
    </div>
  );
}

function Caption({ ep, t, compact }: { ep: Episode; t: number; compact?: boolean }) {
  if (t > ep.duration) return null;
  const i = turnIndexAt(ep, t);
  const turn = i >= 0 ? ep.turns[i] : null;
  if (!turn) return null;
  const words = ep.scripted ? "" : tail(thought(turn), compact ? 160 : 320);
  const shown = words.slice(0, typedLength(words, t - turn.t, interval(ep)));
  const a = turn.action;
  const steer =
    a.target_tilt_deg !== null && a.target_tilt_deg !== undefined
      ? `tilt ${signed(a.target_tilt_deg, 1)}°`
      : `nozzle ${signed(a.gimbal_deg, 1)}°`;
  return (
    <div className="caption">
      {ep.scripted ? (
        <div className="words dim">scripted controller, no words</div>
      ) : shown ? (
        <div className="words">
          {shown}
          {shown.length < words.length && <span className="caret" />}
        </div>
      ) : words ? null : (
        <div className="words dim">(nothing written this turn)</div>
      )}
      <div className="chips">
        <span className="chip">turn {turn.turn + 1}</span>
        <span className="chip act">throttle {a.throttle.toFixed(2)}</span>
        <span className="chip act">{steer}</span>
        {!turn.format_ok && <span className="chip bad">reply unreadable</span>}
      </div>
    </div>
  );
}

function EndCard({ ep, compact }: { ep: Episode; compact?: boolean }) {
  const r = ep.result;
  const label = outcomeLabel(ep);
  const good = r?.outcome === "success";
  const hits = ep.turns.filter((t) => t.hit === true).length;
  const graded = ep.turns.filter((t) => t.hit !== null && t.prediction).length;
  return (
    <div className={`endcard ${good ? "good" : "bad"}`}>
      <div className="outcome">{label}</div>
      {r && (
        <div className="facts">
          {r.touchdown && <span>touchdown {r.touchdown.impact_speed.toFixed(1)} m/s</span>}
          {r.touchdown && <span>{Math.abs(r.touchdown.x).toFixed(1)} m from centre</span>}
          {graded > 0 && (
            <span>
              predictions right {hits}/{graded}
            </span>
          )}
          <span>reward {r.reward.total.toFixed(2)}</span>
        </div>
      )}
      {!compact && r && (
        <div className="reward">
          {(["landing", "fuel", "prediction", "calibration"] as const).map((k) => (
            <div key={k} className="meter">
              <span>{k}</span>
              <div className="track">
                <div className="fill" style={{ width: `${Math.max(0, Math.min(1, r.reward[k])) * 100}%` }} />
              </div>
              <b>{r.reward[k].toFixed(2)}</b>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
