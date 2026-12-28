import { Canvas } from "@react-three/fiber";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import type { CameraMode } from "./components/CameraRig";
import { Legend } from "./components/Legend";
import { Overlay } from "./components/Overlay";
import { Scene } from "./components/Scene";
import { clock, useClock } from "./lib/clock";
import { type Flight, MAX_PILOTS, PILOT_COLORS, sameStart } from "./lib/pilots";
import { type Quality, SETTINGS, initialQuality, saveQuality } from "./lib/quality";
import { type RecordShape, SIZES, drawFooter, drawLegend, drawPanel, panelRects, pickMime } from "./lib/record";
import { type Episode, outcomeLabel, parseEpisode } from "./lib/replay";
import { pilotName } from "./lib/text";

interface IndexEntry {
  file: string;
  pilot: string;
  tier: string;
  seed: number;
  outcome: string;
  note?: string;
}
interface IndexPair {
  a: string;
  b: string;
  title: string;
}
interface EpisodeIndex {
  episodes: IndexEntry[];
  pairs: IndexPair[];
}

const CAMERAS: { id: CameraMode; label: string }[] = [
  { id: "chase", label: "chase" },
  { id: "side", label: "side" },
  { id: "pad", label: "pad" },
  { id: "orbit", label: "free" },
  { id: "cinematic", label: "cinematic" },
];
const SPEEDS = [0.25, 0.5, 1, 2, 4];

type Files = (string | null)[]; // up to four slots; a and b are the two in compare view
const SLOTS = ["a", "b", "c", "d"] as const;

/** a, b and cam are the original parameters. c, d, ghost and sel only appear in ghost mode. */
function readHash() {
  const p = new URLSearchParams(location.hash.slice(1));
  const cam = CAMERAS.find((c) => c.id === p.get("cam"))?.id ?? "chase";
  return {
    files: SLOTS.map((s) => p.get(s)) as Files,
    cam,
    ghost: p.get("ghost") === "1",
    selected: Math.max(0, SLOTS.indexOf((p.get("sel") ?? "a") as "a")),
  };
}

async function fetchEpisode(file: string): Promise<Episode> {
  const res = await fetch(`episodes/${file}`);
  if (!res.ok) throw new Error(`couldn't load ${file} (${res.status})`);
  return parseEpisode(await res.text());
}

/** Parsed episodes by file name. Dropped files are put in here directly. */
function useEpisodes(files: Files, onError: (e: string) => void) {
  const [loaded, setLoaded] = useState<Record<string, Episode>>({});
  const asked = useRef(new Set<string>());
  useEffect(() => {
    for (const f of files) {
      if (!f || f.startsWith("local:") || asked.current.has(f)) continue;
      asked.current.add(f);
      fetchEpisode(f).then(
        (ep) => setLoaded((l) => ({ ...l, [f]: ep })),
        (e) => {
          asked.current.delete(f);
          onError(String(e));
        },
      );
    }
  }, [files, onError]);
  const add = useCallback((name: string, ep: Episode) => setLoaded((l) => ({ ...l, [name]: ep })), []);
  return { loaded, add };
}

/** What one canvas shows: a single flight, or the ghost mode group. */
interface Panel {
  flights: Flight[];
  selected: number;
}

export default function App() {
  const start = useMemo(readHash, []);
  const [index, setIndex] = useState<EpisodeIndex | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [files, setFiles] = useState<Files>(start.ghost ? start.files : [start.files[0], start.files[1], null, null]);
  const [ghost, setGhost] = useState(start.ghost);
  const [selected, setSelected] = useState(start.selected);
  const [camera, setCamera] = useState<CameraMode>(start.cam);
  const [quality, setQuality] = useState<Quality>(initialQuality);
  const [record, setRecord] = useState<RecordShape | null>(null);
  const { loaded, add } = useEpisodes(files, setError);
  const [fileA, fileB] = files;

  useEffect(() => clock.start(), []);

  useEffect(() => {
    fetch("episodes/index.json")
      .then((r) => r.json())
      .then((idx: EpisodeIndex) => {
        setIndex(idx);
        if (readHash().files[0]) return;
        const p = idx.pairs[0];
        if (p) setFiles([p.a, p.b, null, null]);
        else if (idx.episodes.length) setFiles([idx.episodes[0].file, null, null, null]);
      })
      .catch(() => setError("couldn't load episodes/index.json"));
  }, []);

  /** Every shipped flight with the same tier and seed as this one. */
  const partnersOf = useCallback(
    (file: string | null): string[] => {
      if (!file) return [];
      const me = loaded[file]?.header ?? index?.episodes.find((e) => e.file === file);
      if (!me) return [];
      return (index?.episodes ?? []).filter((e) => e.file !== file && e.tier === me.tier && e.seed === me.seed).map((e) => e.file);
    },
    [index, loaded],
  );

  /** Put new files in the two pickers, and in ghost mode fill up with others from the same start. */
  const choose = useCallback(
    (a: string | null, b: string | null, wantGhost: boolean) => {
      const partners = partnersOf(a);
      const bFits = !!b && (partners.includes(b) || (!!loaded[a ?? ""] && !!loaded[b] && sameStart(loaded[a ?? ""], loaded[b])));
      const on = wantGhost && !!a && (partners.length > 0 || bFits);
      if (on) {
        const group = [...new Set([a, ...(bFits ? [b] : []), ...partners])].slice(0, MAX_PILOTS);
        setFiles(SLOTS.map((_, i) => group[i] ?? null));
        setSelected(0);
      } else setFiles([a, b, null, null]);
      setGhost(on);
    },
    [partnersOf, loaded],
  );
  const pick = (a: string | null, b: string | null) => {
    restart.current = true;
    choose(a, b, ghost && !!b);
  };
  const canGhost = partnersOf(fileA).length > 0 || (!!fileA && !!fileB && !!loaded[fileA] && !!loaded[fileB] && sameStart(loaded[fileA], loaded[fileB]));

  /** Tick a pilot on or off in ghost mode, keeping between two and four. */
  const togglePilot = useCallback(
    (file: string) => {
      const at = files.indexOf(file);
      const count = files.filter(Boolean).length;
      if (at >= 0 && count > 2) {
        const next = files.map((f, i) => (i === at ? null : f));
        // slot a is the one links and the first picker use, so it always holds a flight
        if (at === 0) {
          const from = next.findIndex(Boolean);
          next[0] = next[from];
          next[from] = null;
          if (selected === from || selected === 0) setSelected(0);
        } else if (selected === at) setSelected(0);
        setFiles(next);
      } else if (at < 0 && count < MAX_PILOTS) {
        const free = files.indexOf(null);
        setFiles(files.map((f, i) => (i === free ? file : f)));
      }
    },
    [files, selected],
  );

  // the picker's names say more than the replay header (which control mode, which model)
  const labelOf = useCallback(
    (file: string) => index?.episodes.find((e) => e.file === file)?.pilot ?? (loaded[file] ? pilotName(loaded[file]) : file),
    [index, loaded],
  );

  const panels = useMemo<Panel[]>(() => {
    const flights = files.flatMap((f, slot) =>
      f && loaded[f] ? [{ ep: loaded[f], label: labelOf(f), color: PILOT_COLORS[slot], slot }] : [],
    );
    if (!ghost) return flights.map((f) => ({ flights: [f], selected: 0 }));
    // a hand edited link could ask for flights that don't belong together
    const group = flights.filter((f) => sameStart(flights[0].ep, f.ep));
    if (group.length === 0) return [];
    return [{ flights: group, selected: Math.max(0, group.findIndex((f) => f.slot === selected)) }];
  }, [files, loaded, labelOf, ghost, selected]);

  const duration = Math.max(0, ...panels.flatMap((p) => p.flights.map((f) => f.ep.duration)));
  useEffect(() => {
    if (duration > 0) clock.set({ duration });
  }, [duration]);
  // start over once newly picked flights are in, but not when a ghost joins or leaves
  const restart = useRef(true);
  useEffect(() => {
    if (!restart.current || !files.some(Boolean) || files.some((f) => f && !loaded[f])) return;
    restart.current = false;
    clock.restart();
  }, [files, loaded]);

  useEffect(() => {
    const p = new URLSearchParams();
    files.forEach((f, i) => f && !f.startsWith("local:") && p.set(SLOTS[i], f));
    p.set("cam", camera);
    if (ghost) {
      p.set("ghost", "1");
      if (selected > 0) p.set("sel", SLOTS[selected]);
    }
    history.replaceState(null, "", `#${p}`);
  }, [files, camera, ghost, selected]);

  useEffect(() => {
    const key = (e: KeyboardEvent) => {
      if ((e.target as HTMLElement)?.tagName === "SELECT") return;
      if (e.code === "Space") {
        e.preventDefault();
        clock.toggle();
      } else if (e.key === "ArrowRight") clock.set({ time: clock.time + 1 });
      else if (e.key === "ArrowLeft") clock.set({ time: clock.time - 1 });
      else if (ghost && files[Number(e.key) - 1]) setSelected(Number(e.key) - 1);
    };
    addEventListener("keydown", key);
    return () => removeEventListener("keydown", key);
  }, [ghost, files]);

  const loadLocal = useCallback(
    async (list: FileList | null, slot: "a" | "b") => {
      const f = list?.[0];
      if (!f) return;
      try {
        const ep = parseEpisode(await f.text());
        const name = `local:${f.name}`;
        add(name, ep);
        setGhost(false);
        setFiles(([a, b]) => (slot === "a" ? [name, b, null, null] : [a, name, null, null]));
        restart.current = true;
        setError(null);
      } catch (e) {
        setError(`${f.name}: ${e instanceof Error ? e.message : e}`);
      }
    },
    [add],
  );

  const changeQuality = (q: Quality) => {
    setQuality(q);
    saveQuality(q);
  };
  const candidates = ghost && fileA ? [...new Set([...(files.filter(Boolean) as string[]), ...partnersOf(fileA)])] : [];

  return (
    <div
      className="app"
      onDragOver={(e) => e.preventDefault()}
      onDrop={(e) => {
        e.preventDefault();
        loadLocal(e.dataTransfer.files, "a");
      }}
    >
      <header>
        <div className="brand">
          <b>RocketLand</b>
          <span className="muted">flight replays</span>
          <a href="https://github.com/Optimus2007/rocketland-env" target="_blank" rel="noreferrer">
            github
          </a>
        </div>
        <div className="pickers">
          {index && index.pairs.length > 0 && (
            <select
              value=""
              onChange={(e) => {
                const p = index.pairs[Number(e.target.value)];
                if (p) pick(p.a, p.b);
              }}
            >
              <option value="">same start, two pilots…</option>
              {index.pairs.map((p, i) => (
                <option key={p.title} value={i}>
                  {p.title}
                </option>
              ))}
            </select>
          )}
          <Picker index={index} value={fileA} onChange={(f) => pick(f, fileB)} onLocal={(f) => loadLocal(f, "a")} />
          <span className="vs">vs</span>
          <Picker index={index} value={fileB} onChange={(f) => pick(fileA, f)} onLocal={(f) => loadLocal(f, "b")} allowNone />
        </div>
      </header>

      {error && (
        <div className="error" onClick={() => setError(null)}>
          {error} (click to hide)
        </div>
      )}

      {record ? (
        <RecordStage panels={panels} camera={camera} quality={quality} shape={record} onClose={() => setRecord(null)} />
      ) : (
        <main className={panels.length > 1 ? "split" : ""}>
          {panels.map((p, i) => {
            const f = p.flights[p.selected];
            return (
              <div className="panel" key={i}>
                <View panel={p} camera={camera} quality={quality} dpr={viewDpr(quality, camera)} />
                <Overlay ep={f.ep} label={f.label} compact={panels.length > 1} />
                {ghost && (
                  <Legend
                    flights={p.flights}
                    selected={f.slot}
                    onSelect={setSelected}
                    candidates={candidates.map((file) => ({ file, label: labelOf(file), slot: files.indexOf(file) }))}
                    onToggle={togglePilot}
                  />
                )}
              </div>
            );
          })}
          {panels.length === 0 && <div className="empty">loading… or drop a replay .jsonl file here</div>}
        </main>
      )}

      <Controls
        camera={camera}
        setCamera={setCamera}
        record={record}
        setRecord={setRecord}
        ghost={ghost}
        canGhost={canGhost}
        setGhost={(on) => (on ? choose(fileA, fileB, true) : (setGhost(false), setFiles([fileA, fileB, null, null])))}
        quality={quality}
        setQuality={changeQuality}
      />
    </div>
  );
}

/** Focus blur is the costliest effect and softens the picture anyway, so it gets fewer pixels. */
function viewDpr(quality: Quality, camera: CameraMode): [number, number] {
  const [lo, hi] = SETTINGS[quality].dpr;
  return [lo, camera === "cinematic" ? Math.min(hi, 1.5) : hi];
}

function View({ panel, camera, quality, dpr }: { panel: Panel; camera: CameraMode; quality: Quality; dpr: number | [number, number] }) {
  // shadows are fixed when a canvas is made, so changing quality makes a new one
  return (
    <Canvas
      key={quality}
      shadows={SETTINGS[quality].shadows}
      flat
      dpr={dpr}
      gl={{ preserveDrawingBuffer: true, antialias: false }}
      camera={{ fov: 38, near: 0.5, far: 20000, position: [0, 20, 60] }}
    >
      <Scene flights={panel.flights} selected={panel.selected} camera={camera} quality={quality} />
    </Canvas>
  );
}

function Picker({
  index,
  value,
  onChange,
  onLocal,
  allowNone,
}: {
  index: EpisodeIndex | null;
  value: string | null;
  onChange: (v: string | null) => void;
  onLocal: (f: FileList | null) => void;
  allowNone?: boolean;
}) {
  const input = useRef<HTMLInputElement>(null);
  const groups = useMemo(() => {
    const g = new Map<string, IndexEntry[]>();
    for (const e of index?.episodes ?? []) g.set(e.pilot, [...(g.get(e.pilot) ?? []), e]);
    return g;
  }, [index]);
  return (
    <>
      <select
        value={value ?? ""}
        onChange={(e) => {
          if (e.target.value === "__file") input.current?.click();
          else onChange(e.target.value || null);
        }}
      >
        {allowNone && <option value="">(nothing, single view)</option>}
        {value?.startsWith("local:") && <option value={value}>{value.slice(6)}</option>}
        {[...groups].map(([pilot, list]) => (
          <optgroup key={pilot} label={pilot}>
            {list.map((e) => (
              <option key={e.file} value={e.file}>
                {e.tier} {e.seed} · {e.outcome}
                {e.note ? ` · ${e.note}` : ""}
              </option>
            ))}
          </optgroup>
        ))}
        <option value="__file">open a replay file…</option>
      </select>
      <input ref={input} type="file" accept=".jsonl" hidden onChange={(e) => onLocal(e.target.files)} />
    </>
  );
}

function Controls({
  camera,
  setCamera,
  record,
  setRecord,
  ghost,
  canGhost,
  setGhost,
  quality,
  setQuality,
}: {
  camera: CameraMode;
  setCamera: (c: CameraMode) => void;
  record: RecordShape | null;
  setRecord: (r: RecordShape | null) => void;
  ghost: boolean;
  canGhost: boolean;
  setGhost: (on: boolean) => void;
  quality: Quality;
  setQuality: (q: Quality) => void;
}) {
  const c = useClock();
  return (
    <footer>
      <button className="play" onClick={() => clock.toggle()} title="space">
        {c.playing ? "❚❚" : "▶"}
      </button>
      <button onClick={() => clock.restart()} title="restart">
        ↺
      </button>
      <input
        className="scrub"
        type="range"
        min={0}
        max={c.end}
        step={0.01}
        value={c.time}
        onChange={(e) => clock.set({ time: Number(e.target.value), playing: false })}
      />
      <span className="time">
        {Math.min(c.time, c.duration).toFixed(1)} / {c.duration.toFixed(1)} s
      </span>
      <select value={c.speed} onChange={(e) => clock.set({ speed: Number(e.target.value) })}>
        {SPEEDS.map((s) => (
          <option key={s} value={s}>
            {s}×
          </option>
        ))}
      </select>
      <div className="seg">
        {CAMERAS.map((m) => (
          <button key={m.id} className={camera === m.id ? "on" : ""} onClick={() => setCamera(m.id)}>
            {m.label}
          </button>
        ))}
      </div>
      <button
        className={ghost ? "on" : ""}
        disabled={!ghost && !canGhost}
        onClick={() => setGhost(!ghost)}
        title={canGhost || ghost ? "fly every pilot from this start in one view" : "no other flight here has the same start"}
      >
        ghosts
      </button>
      <button
        className={quality === "low" ? "on" : ""}
        onClick={() => setQuality(quality === "low" ? "normal" : "low")}
        title="turns off bloom, shadows and focus blur, and thins the smoke"
      >
        low quality
      </button>
      <div className="seg">
        <button className={record === "portrait" ? "on" : ""} onClick={() => setRecord(record === "portrait" ? null : "portrait")}>
          record 9:16
        </button>
        <button className={record === "landscape" ? "on" : ""} onClick={() => setRecord(record === "landscape" ? null : "landscape")}>
          16:9
        </button>
      </div>
    </footer>
  );
}

/**
 * Recording mode: the 3D canvases render off screen at exact video pixels, and a visible
 * canvas composites them with a drawn HUD every frame. That canvas is what gets recorded.
 */
function RecordStage({
  panels,
  camera,
  quality,
  shape,
  onClose,
}: {
  panels: Panel[];
  camera: CameraMode;
  quality: Quality;
  shape: RecordShape;
  onClose: () => void;
}) {
  const { w, h } = SIZES[shape];
  const eps = panels.flatMap((p) => p.flights.map((f) => f.ep));
  const rects = useMemo(() => panelRects(shape, panels.length), [shape, panels.length]);
  const out = useRef<HTMLCanvasElement>(null);
  const holders = useRef<(HTMLDivElement | null)[]>([]);
  const [recording, setRecording] = useState(false);
  const [status, setStatus] = useState("");

  useEffect(() => {
    let raf = 0;
    const draw = () => {
      const ctx = out.current?.getContext("2d");
      if (ctx) {
        ctx.fillStyle = "#0d1117";
        ctx.fillRect(0, 0, w, h);
        panels.forEach((p, i) => {
          const f = p.flights[p.selected];
          const gl = holders.current[i]?.querySelector("canvas");
          const r = rects[i];
          if (gl && gl.width > 0) ctx.drawImage(gl, r.x, r.y, r.w, r.h);
          drawPanel(ctx, f.ep, clock.time, r, f.label);
          if (p.flights.length > 1) drawLegend(ctx, p.flights, f.slot, clock.time, r);
        });
        if (panels.length > 1) {
          ctx.fillStyle = "#0d1117";
          if (shape === "portrait") ctx.fillRect(0, h / 2 - 3, w, 6);
          else ctx.fillRect(w / 2 - 3, 0, 6, h);
        }
        drawFooter(ctx, w, h);
      }
      raf = requestAnimationFrame(draw);
    };
    raf = requestAnimationFrame(draw);
    return () => cancelAnimationFrame(raf);
  }, [panels, rects, w, h, shape]);

  const start = () => {
    const canvas = out.current;
    if (!canvas) return;
    const mime = pickMime();
    if (!mime) {
      setStatus("this browser can't record video (try Chrome or Firefox)");
      return;
    }
    const stream = canvas.captureStream(60);
    const rec = new MediaRecorder(stream, { mimeType: mime, videoBitsPerSecond: 16_000_000 });
    const chunks: Blob[] = [];
    rec.ondataavailable = (e) => e.data.size && chunks.push(e.data);
    rec.onstop = () => {
      const blob = new Blob(chunks, { type: mime });
      const a = document.createElement("a");
      const names = eps.map((e) => `${pilotName(e).replace(/[^a-z0-9.]+/gi, "-")}_${e.header.seed}`).join("_vs_");
      a.href = URL.createObjectURL(blob);
      a.download = `rocketland_${names}_${shape}.${mime.includes("mp4") ? "mp4" : "webm"}`;
      a.click();
      setRecording(false);
      setStatus(
        mime.includes("mp4")
          ? `saved ${(blob.size / 1e6).toFixed(1)} MB MP4`
          : `saved ${(blob.size / 1e6).toFixed(1)} MB. For X convert it: ffmpeg -i in.webm -c:v libx264 -pix_fmt yuv420p out.mp4`,
      );
    };
    clock.set({ time: 0, playing: true });
    rec.start(250);
    setRecording(true);
    setStatus("recording… it stops by itself at the end");
    const watch = setInterval(() => {
      if (!clock.playing || clock.time >= clock.end) {
        clearInterval(watch);
        if (rec.state === "recording") rec.stop();
      }
    }, 100);
  };

  // each 3D canvas renders at half the video size with dpr 2, so its pixels match exactly
  return (
    <div className="record">
      <div className="offscreen">
        {panels.map((p, i) => (
          <div
            key={i}
            ref={(el) => {
              holders.current[i] = el;
            }}
            style={{ width: rects[i].w / 2, height: rects[i].h / 2 }}
          >
            <View panel={p} camera={camera} quality={quality} dpr={2} />
          </div>
        ))}
      </div>
      <canvas ref={out} width={w} height={h} className={`preview ${shape}`} />
      <div className="recbar">
        <button className="rec" disabled={recording} onClick={start}>
          {recording ? "● recording" : "● start recording"}
        </button>
        <button onClick={onClose} disabled={recording}>
          close
        </button>
        <span>
          {w}×{h} · {eps.map((e) => `${pilotName(e)} (${outcomeLabel(e).toLowerCase()})`).join(" vs ")}
        </span>
        <span className="status">{status}</span>
      </div>
    </div>
  );
}
