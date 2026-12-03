import { Canvas } from "@react-three/fiber";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Overlay } from "./components/Overlay";
import { type CameraMode, Scene } from "./components/Scene";
import { clock, useClock } from "./lib/clock";
import { type RecordShape, SIZES, drawFooter, drawPanel, panelRects, pickMime } from "./lib/record";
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
];
const SPEEDS = [0.25, 0.5, 1, 2, 4];

function readHash() {
  const p = new URLSearchParams(location.hash.slice(1));
  return { a: p.get("a"), b: p.get("b"), cam: p.get("cam") as CameraMode | null };
}

async function fetchEpisode(file: string): Promise<Episode> {
  const res = await fetch(`episodes/${file}`);
  if (!res.ok) throw new Error(`couldn't load ${file} (${res.status})`);
  return parseEpisode(await res.text());
}

export default function App() {
  const [index, setIndex] = useState<EpisodeIndex | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [fileA, setFileA] = useState<string | null>(readHash().a);
  const [fileB, setFileB] = useState<string | null>(readHash().b);
  const [epA, setEpA] = useState<Episode | null>(null);
  const [epB, setEpB] = useState<Episode | null>(null);
  const [camera, setCamera] = useState<CameraMode>(readHash().cam ?? "chase");
  const [record, setRecord] = useState<RecordShape | null>(null);

  useEffect(() => clock.start(), []);

  useEffect(() => {
    fetch("episodes/index.json")
      .then((r) => r.json())
      .then((idx: EpisodeIndex) => {
        setIndex(idx);
        if (!readHash().a && idx.pairs.length) {
          setFileA(idx.pairs[0].a);
          setFileB(idx.pairs[0].b);
        } else if (!readHash().a && idx.episodes.length) setFileA(idx.episodes[0].file);
      })
      .catch(() => setError("couldn't load episodes/index.json"));
  }, []);

  // load whichever files are picked; a dropped local file sets the episode directly
  useEffect(() => {
    if (!fileA || fileA.startsWith("local:")) return;
    fetchEpisode(fileA).then(setEpA, (e) => setError(String(e)));
  }, [fileA]);
  useEffect(() => {
    if (!fileB) return setEpB(null);
    if (fileB.startsWith("local:")) return;
    fetchEpisode(fileB).then(setEpB, (e) => setError(String(e)));
  }, [fileB]);

  useEffect(() => {
    const d = Math.max(epA?.duration ?? 0, epB?.duration ?? 0);
    if (d > 0) {
      clock.set({ duration: d });
      clock.restart();
    }
  }, [epA, epB]);

  useEffect(() => {
    const p = new URLSearchParams();
    if (fileA && !fileA.startsWith("local:")) p.set("a", fileA);
    if (fileB && !fileB.startsWith("local:")) p.set("b", fileB);
    p.set("cam", camera);
    history.replaceState(null, "", `#${p}`);
  }, [fileA, fileB, camera]);

  useEffect(() => {
    const key = (e: KeyboardEvent) => {
      if ((e.target as HTMLElement)?.tagName === "SELECT") return;
      if (e.code === "Space") {
        e.preventDefault();
        clock.toggle();
      } else if (e.key === "ArrowRight") clock.set({ time: clock.time + 1 });
      else if (e.key === "ArrowLeft") clock.set({ time: clock.time - 1 });
    };
    addEventListener("keydown", key);
    return () => removeEventListener("keydown", key);
  }, []);

  const loadLocal = useCallback(async (files: FileList | null, slot: "a" | "b") => {
    const f = files?.[0];
    if (!f) return;
    try {
      const ep = parseEpisode(await f.text());
      if (slot === "a") {
        setFileA(`local:${f.name}`);
        setEpA(ep);
      } else {
        setFileB(`local:${f.name}`);
        setEpB(ep);
      }
      setError(null);
    } catch (e) {
      setError(`${f.name}: ${e instanceof Error ? e.message : e}`);
    }
  }, []);

  const eps = [epA, fileB ? epB : null].filter(Boolean) as Episode[];
  // the picker's names say more than the replay header (which control mode, which model)
  const labelOf = (file: string | null) => index?.episodes.find((e) => e.file === file)?.pilot;
  const labels = [labelOf(fileA), labelOf(fileB)];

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
                if (p) {
                  setFileA(p.a);
                  setFileB(p.b);
                }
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
          <Picker index={index} value={fileA} onChange={setFileA} onLocal={(f) => loadLocal(f, "a")} />
          <span className="vs">vs</span>
          <Picker index={index} value={fileB} onChange={setFileB} onLocal={(f) => loadLocal(f, "b")} allowNone />
        </div>
      </header>

      {error && (
        <div className="error" onClick={() => setError(null)}>
          {error} (click to hide)
        </div>
      )}

      {record ? (
        <RecordStage eps={eps} labels={labels} camera={camera} shape={record} onClose={() => setRecord(null)} />
      ) : (
        <main className={eps.length > 1 ? "split" : ""}>
          {eps.map((ep, i) => (
            <div className="panel" key={i}>
              <Canvas
                shadows
                flat
                dpr={[1, 2]}
                gl={{ preserveDrawingBuffer: true, antialias: false }}
                camera={{ fov: 38, near: 0.5, far: 20000, position: [0, 20, 60] }}
              >
                <Scene ep={ep} camera={camera} />
              </Canvas>
              <Overlay ep={ep} label={labels[i]} compact={eps.length > 1} />
            </div>
          ))}
          {eps.length === 0 && <div className="empty">loading… or drop a replay .jsonl file here</div>}
        </main>
      )}

      <Controls camera={camera} setCamera={setCamera} record={record} setRecord={setRecord} />
    </div>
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
}: {
  camera: CameraMode;
  setCamera: (c: CameraMode) => void;
  record: RecordShape | null;
  setRecord: (r: RecordShape | null) => void;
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
  eps,
  labels,
  camera,
  shape,
  onClose,
}: {
  eps: Episode[];
  labels: (string | undefined)[];
  camera: CameraMode;
  shape: RecordShape;
  onClose: () => void;
}) {
  const { w, h } = SIZES[shape];
  const rects = useMemo(() => panelRects(shape, eps.length), [shape, eps.length]);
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
        eps.forEach((ep, i) => {
          const gl = holders.current[i]?.querySelector("canvas");
          const r = rects[i];
          if (gl && gl.width > 0) ctx.drawImage(gl, r.x, r.y, r.w, r.h);
          drawPanel(ctx, ep, clock.time, r, labels[i]);
        });
        if (eps.length > 1) {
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
  }, [eps, labels, rects, w, h, shape]);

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
        {eps.map((ep, i) => (
          <div
            key={i}
            ref={(el) => {
              holders.current[i] = el;
            }}
            style={{ width: rects[i].w / 2, height: rects[i].h / 2 }}
          >
            <Canvas
              shadows
              flat
              dpr={2}
              gl={{ preserveDrawingBuffer: true, antialias: false }}
              camera={{ fov: 38, near: 0.5, far: 20000 }}
            >
              <Scene ep={ep} camera={camera} />
            </Canvas>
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
