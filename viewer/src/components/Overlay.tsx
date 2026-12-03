// HTML panels drawn over one episode's canvas: HUD, reasoning, end card.

import { useClock } from "../lib/clock";
import { type Episode, interval, outcomeLabel, sampleAt, turnIndexAt } from "../lib/replay";
import { actionSummary, pilotName, predictionSummary, replyJson, signed, tail, thought, typedLength } from "../lib/text";

const DEG = 180 / Math.PI;

export function Overlay({ ep, label, compact }: { ep: Episode; label?: string; compact?: boolean }) {
  const c = useClock();
  const t = c.time;
  const s = sampleAt(ep, t);
  const maxTurns = Number(ep.header.config.tier.max_turns ?? 30);
  const timeLeft = Math.max(0, maxTurns * interval(ep) - Math.min(t, ep.duration));
  const ended = t >= ep.duration;

  return (
    <div className="overlay">
      <div className="title">
        <div className="pilot">{label ?? pilotName(ep)}</div>
        <div className="sub">
          {ep.header.tier} tier · seed {ep.header.seed}
        </div>
      </div>

      <div className="hud">
        <Row k="T+" v={`${Math.min(t, ep.duration).toFixed(1)} s`} />
        <Row k="time left" v={`${timeLeft.toFixed(0)} s`} />
        <Row k="altitude" v={`${s.z.toFixed(1)} m`} />
        <Row k="down speed" v={`${signed(s.vz, 1)} m/s`} warn={s.z < 30 && s.vz < -2} />
        <Row k="side speed" v={`${signed(s.vx, 1)} m/s`} />
        <Row k="tilt" v={`${signed(s.theta * DEG, 1)}°`} warn={Math.abs(s.theta * DEG) > 5 && s.z < 30} />
        {s.wind !== 0 && <Row k="wind push" v={`${signed(s.wind, 2)} m/s²`} />}
        <Bar k="throttle" frac={s.throttle} color="#ffb35c" />
        <Bar k="fuel" frac={s.fuel / ep.fuelCapacity} color="#7cc4ff" />
        <Gimbal deg={s.gimbal_deg} />
      </div>

      {!compact && <Reasoning ep={ep} t={t} />}
      {compact && <ReasoningLine ep={ep} t={t} />}

      {ended && <EndCard ep={ep} compact={compact} />}
    </div>
  );
}

function Row({ k, v, warn }: { k: string; v: string; warn?: boolean }) {
  return (
    <div className="row">
      <span>{k}</span>
      <b className={warn ? "warn" : ""}>{v}</b>
    </div>
  );
}

function Bar({ k, frac, color }: { k: string; frac: number; color: string }) {
  const f = Math.max(0, Math.min(1, frac));
  return (
    <div className="bar">
      <span>{k}</span>
      <div className="track">
        <div className="fill" style={{ width: `${f * 100}%`, background: color }} />
      </div>
      <b>{Math.round(f * 100)}%</b>
    </div>
  );
}

function Gimbal({ deg }: { deg: number }) {
  // ±10° nozzle range shown as a needle
  const x = Math.max(-1, Math.min(1, deg / 10));
  return (
    <div className="bar">
      <span>nozzle</span>
      <div className="track gimbal">
        <div className="mid" />
        <div className="needle" style={{ left: `${50 + x * 50}%` }} />
      </div>
      <b>{signed(deg, 1)}°</b>
    </div>
  );
}

function Reasoning({ ep, t }: { ep: Episode; t: number }) {
  const i = turnIndexAt(ep, Math.min(t, ep.duration));
  const turn = i >= 0 ? ep.turns[i] : null;
  if (!turn) return null;
  const since = t - turn.t;
  const think = tail(thought(turn), 700);
  const json = replyJson(turn);
  const shown = think.slice(0, typedLength(think, since, interval(ep)));
  const typedDone = shown.length >= think.length;
  return (
    <div className="reasoning">
      <div className="head">turn {turn.turn + 1}</div>
      {ep.scripted ? (
        <div className="think dim">scripted controller: no words, just maths</div>
      ) : think ? (
        <div className="think">
          {shown}
          {!typedDone && <span className="caret">▍</span>}
        </div>
      ) : (
        <div className="think dim">(no reasoning written this turn)</div>
      )}
      {(typedDone || ep.scripted) && (
        <>
          {json && !ep.scripted && <div className="json">{json}</div>}
          <div className="action">{actionSummary(turn)}</div>
          <div className="predict">{predictionSummary(turn)}</div>
        </>
      )}
      <PreviousResult ep={ep} index={i} />
    </div>
  );
}

function ReasoningLine({ ep, t }: { ep: Episode; t: number }) {
  const i = turnIndexAt(ep, Math.min(t, ep.duration));
  const turn = i >= 0 ? ep.turns[i] : null;
  if (!turn) return null;
  const think = tail(thought(turn), 220);
  const shown = think.slice(0, typedLength(think, t - turn.t, interval(ep)));
  return (
    <div className="reasoning compact">
      {ep.scripted ? <div className="think dim">scripted controller</div> : <div className="think">{shown || " "}</div>}
      <div className="action">{actionSummary(turn)}</div>
    </div>
  );
}

function PreviousResult({ ep, index }: { ep: Episode; index: number }) {
  const prev = index >= 1 ? ep.turns[index - 1] : null;
  if (!prev?.prediction || !prev.pred_error || prev.hit === null) return null;
  return (
    <div className={`last ${prev.hit ? "hit" : "miss"}`}>
      last prediction {prev.hit ? "hit" : "missed"}: alt off by {Math.abs(prev.pred_error.alt_m).toFixed(1)} m, speed by{" "}
      {Math.abs(prev.pred_error.vz_mps).toFixed(1)} m/s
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
    <div className={`endcard ${good ? "good" : "bad"} ${compact ? "compact" : ""}`}>
      <div className="outcome">{label}</div>
      {!compact && r && (
        <div className="details">
          {r.touchdown && <div>touchdown at {r.touchdown.impact_speed.toFixed(1)} m/s, {Math.abs(r.touchdown.x).toFixed(1)} m from centre</div>}
          <div>fuel used {(((r.fuel_start - r.fuel_end) / ep.fuelCapacity) * 100).toFixed(0)}%</div>
          {graded > 0 && (
            <div>
              predictions within tolerance {hits}/{graded}
            </div>
          )}
          <div className="reward">
            {(["landing", "fuel", "prediction", "calibration"] as const).map((k) => (
              <div key={k} className="rbar">
                <span>{k}</span>
                <div className="track">
                  <div className="fill" style={{ width: `${Math.max(0, Math.min(1, r.reward[k])) * 100}%` }} />
                </div>
                <b>{r.reward[k].toFixed(2)}</b>
              </div>
            ))}
            <div className="total">
              reward <b>{r.reward.total.toFixed(3)}</b>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
