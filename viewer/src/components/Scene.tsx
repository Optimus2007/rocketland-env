// Everything inside the 3D canvas for one episode. Reads the shared clock each frame.

import { Grid, Line, OrbitControls, Sky } from "@react-three/drei";
import { useFrame, useThree } from "@react-three/fiber";
import { useEffect, useMemo, useRef } from "react";
import * as THREE from "three";
import type { Line2 } from "three-stdlib";
import { clock } from "../lib/clock";
import { type Episode, bounds, interval, sampleAt, turnIndexAt } from "../lib/replay";
import { NOZZLE_Y, RocketBody } from "./Rocket";

export type CameraMode = "chase" | "side" | "pad" | "orbit";

const DEG = Math.PI / 180;
const GHOST_PENDING = new THREE.Color("#9fd3ff");
const GHOST_HIT = new THREE.Color("#3ddc84");
const GHOST_MISS = new THREE.Color("#ff5a5a");

// small deterministic random so effects look the same on every replay
function rng(seed: number) {
  let s = seed >>> 0;
  return () => {
    s = (s * 1664525 + 1013904223) >>> 0;
    return s / 4294967296;
  };
}

export function Scene({ ep, camera }: { ep: Episode; camera: CameraMode }) {
  // seen from far away the real 15 m rocket is a speck, so the side view draws it bigger
  const scale = useMemo(() => (camera === "side" ? Math.max(1, (bounds(ep).maxZ + 40) / 110) : 1), [ep, camera]);
  return (
    <>
      <Sky distance={9000} sunPosition={[-400, 420, -900]} turbidity={4} rayleigh={2.2} mieCoefficient={0.003} mieDirectionalG={0.85} />
      <fog attach="fog" args={["#c9d6e3", 900, 5200]} />
      <hemisphereLight args={["#dfe9f5", "#6b5a45", 0.75]} />
      <SunLight ep={ep} />
      <Ground />
      <Pad radius={ep.padRadius} />
      <Trail ep={ep} />
      <Flight ep={ep} scale={scale} />
      <Ghosts ep={ep} scale={scale} />
      <Wind ep={ep} />
      <Dust ep={ep} />
      <CameraRig ep={ep} mode={camera} />
    </>
  );
}

function SunLight({ ep }: { ep: Episode }) {
  const light = useRef<THREE.DirectionalLight>(null);
  const target = useMemo(() => new THREE.Object3D(), []);
  useFrame(() => {
    // keep the shadow box around the rocket so shadows stay sharp at any altitude
    const s = sampleAt(ep, clock.time);
    const l = light.current;
    if (!l) return;
    const fx = s.x;
    const fy = Math.min(s.z, 80);
    target.position.set(fx, fy * 0.5, 0);
    l.position.set(fx - 60, fy + 120, 80);
    target.updateMatrixWorld();
  });
  return (
    <>
      <primitive object={target} />
      <directionalLight
        ref={light}
        target={target}
        intensity={2.2}
        color="#fff4e2"
        castShadow
        shadow-mapSize={[2048, 2048]}
        shadow-camera-left={-60}
        shadow-camera-right={60}
        shadow-camera-top={60}
        shadow-camera-bottom={-60}
        shadow-camera-near={1}
        shadow-camera-far={400}
        shadow-bias={-0.0004}
      />
    </>
  );
}

function Ground() {
  return (
    <>
      <mesh rotation={[-Math.PI / 2, 0, 0]} receiveShadow>
        <planeGeometry args={[12000, 12000]} />
        <meshStandardMaterial color="#8d7a5f" roughness={1} />
      </mesh>
      <Grid
        position={[0, 0.02, 0]}
        args={[400, 400]}
        cellSize={5}
        cellThickness={0.5}
        cellColor="#7a6a52"
        sectionSize={50}
        sectionThickness={1}
        sectionColor="#6a5a44"
        fadeDistance={600}
        fadeStrength={1.5}
        infiniteGrid
      />
    </>
  );
}

function Pad({ radius }: { radius: number }) {
  return (
    <group position={[0, 0.04, 0]} rotation={[-Math.PI / 2, 0, 0]}>
      <mesh receiveShadow>
        <circleGeometry args={[radius, 64]} />
        <meshStandardMaterial color="#4a4b50" roughness={0.9} />
      </mesh>
      <mesh position={[0, 0, 0.01]}>
        <ringGeometry args={[radius - 0.6, radius, 64]} />
        <meshStandardMaterial color="#f2c14e" roughness={0.7} />
      </mesh>
      {/* the H */}
      {[-1.6, 1.6].map((x) => (
        <mesh key={x} position={[x, 0, 0.01]}>
          <planeGeometry args={[0.7, 5]} />
          <meshStandardMaterial color="#eeeeee" />
        </mesh>
      ))}
      <mesh position={[0, 0, 0.01]}>
        <planeGeometry args={[3.2, 0.7]} />
        <meshStandardMaterial color="#eeeeee" />
      </mesh>
    </group>
  );
}

function Flight({ ep, scale }: { ep: Episode; scale: number }) {
  const rocket = useRef<THREE.Group>(null);
  const flame = useRef<THREE.Group>(null);
  const outer = useRef<THREE.Mesh>(null);
  const inner = useRef<THREE.Mesh>(null);
  const cones = useMemo(() => ({ outer: hangingCone(0.75, 20), inner: hangingCone(0.4, 16) }), []);

  useFrame((state) => {
    const t = clock.time;
    const s = sampleAt(ep, t);
    const g = rocket.current;
    if (!g) return;
    g.position.set(s.x, s.z, 0);
    g.scale.setScalar(scale);
    // three.js rotates counter clockwise for positive z, the sim leans right for positive theta
    g.rotation.z = -s.theta;

    const f = flame.current;
    if (!f || !outer.current || !inner.current) return;
    const on = s.throttle > 0.001 && t <= ep.duration && s.fuel > 0.01;
    f.visible = on;
    if (!on) return;
    f.rotation.z = -s.gimbal_deg * DEG;
    const flicker = 1 + 0.08 * Math.sin(state.clock.elapsedTime * 47) + 0.05 * Math.sin(state.clock.elapsedTime * 83);
    const len = (2.5 + 11 * s.throttle) * flicker;
    outer.current.scale.set(1, len, 1);
    inner.current.scale.set(1, len * 0.55, 1);
  });

  return (
    <group ref={rocket}>
      <RocketBody />
      <group ref={flame} position={[0, NOZZLE_Y, 0]}>
        {/* unit tall cones hanging down from the nozzle, stretched by throttle */}
        <mesh ref={outer} geometry={cones.outer}>
          <meshBasicMaterial
            color="#ff9a3c"
            transparent
            opacity={0.55}
            blending={THREE.AdditiveBlending}
            depthWrite={false}
            side={THREE.DoubleSide}
          />
        </mesh>
        <mesh ref={inner} geometry={cones.inner}>
          <meshBasicMaterial
            color="#fff1b8"
            transparent
            opacity={0.85}
            blending={THREE.AdditiveBlending}
            depthWrite={false}
            side={THREE.DoubleSide}
          />
        </mesh>
        <pointLight color="#ffb35c" intensity={60} distance={40} decay={1.6} position={[0, -2, 0]} />
      </group>
    </group>
  );
}

/** A 1 m cone with its base at the origin and the tip hanging down, so scale.y = length. */
function hangingCone(radius: number, segments: number) {
  const g = new THREE.ConeGeometry(radius, 1, segments, 1, true);
  g.applyMatrix4(new THREE.Matrix4().makeRotationX(Math.PI));
  g.applyMatrix4(new THREE.Matrix4().makeTranslation(0, -0.5, 0));
  return g;
}

/** The predicted rocket: where the model said it would be at the end of this turn. */
function Ghosts({ ep, scale }: { ep: Episode; scale: number }) {
  const pending = useRef<THREE.Group>(null);
  const revealed = useRef<THREE.Group>(null);
  const pendingMat = useMemo(
    () => new THREE.MeshBasicMaterial({ color: GHOST_PENDING, transparent: true, opacity: 0.3, depthWrite: false }),
    [],
  );
  const revealedMat = useMemo(
    () => new THREE.MeshBasicMaterial({ color: GHOST_HIT, transparent: true, opacity: 0.3, depthWrite: false }),
    [],
  );
  const dt = interval(ep);

  useFrame(() => {
    const t = clock.time;
    const i = turnIndexAt(ep, t);
    const p = pending.current;
    const r = revealed.current;
    if (!p || !r) return;
    p.visible = false;
    r.visible = false;
    // a touch smaller than the real rocket: a spot on prediction hides inside it instead
    // of tinting it, and any miss sticks out
    p.scale.setScalar(scale * 0.96);
    r.scale.setScalar(scale * 0.96);
    if (t > ep.duration) return;

    const cur = i >= 0 ? ep.turns[i] : null;
    if (cur?.prediction) {
      const at = sampleAt(ep, Math.min(cur.t + dt, ep.duration));
      p.visible = true;
      p.position.set(at.x, Math.max(0, cur.prediction.alt_m), 0);
      p.rotation.z = -at.theta;
      pendingMat.opacity = 0.06 + 0.22 * cur.prediction.confidence;
    }
    // the previous turn's ghost, now that we know if it was right
    const prev = i >= 1 ? ep.turns[i - 1] : null;
    const since = cur ? t - cur.t : 1;
    if (prev?.prediction && prev.hit !== null && since < 0.8) {
      const at = sampleAt(ep, prev.t + dt);
      r.visible = true;
      r.position.set(at.x, Math.max(0, prev.prediction.alt_m), 0);
      r.rotation.z = -at.theta;
      revealedMat.color.copy(prev.hit ? GHOST_HIT : GHOST_MISS);
      revealedMat.opacity = (0.1 + 0.25 * prev.prediction.confidence) * (1 - since / 0.8);
    }
  });

  return (
    <>
      <group ref={pending} visible={false}>
        <RocketBody material={pendingMat} />
      </group>
      <group ref={revealed} visible={false}>
        <RocketBody material={revealedMat} />
      </group>
    </>
  );
}

function Trail({ ep }: { ep: Episode }) {
  const ref = useRef<Line2>(null);
  const points = useMemo(() => {
    const pts: [number, number, number][] = [];
    for (let i = 0; i < ep.steps.length; i += 2) {
      const s = ep.steps[i];
      pts.push([s.x, s.z + 6, 0]);
    }
    const last = ep.steps[ep.steps.length - 1];
    pts.push([last.x, last.z + 6, 0]);
    return pts;
  }, [ep]);
  const times = useMemo(() => {
    const ts: number[] = [];
    for (let i = 0; i < ep.steps.length; i += 2) ts.push(ep.steps[i].t);
    ts.push(ep.duration);
    return ts;
  }, [ep]);

  useFrame(() => {
    const line = ref.current;
    if (!line) return;
    let n = 0;
    while (n < times.length && times[n] <= clock.time) n++;
    // a Line2 draws one instance per segment
    (line.geometry as unknown as { instanceCount: number }).instanceCount = Math.max(0, n - 1);
  });

  return <Line ref={ref} points={points} color="#ffffff" lineWidth={2} transparent opacity={0.55} />;
}

function Wind({ ep }: { ep: Episode }) {
  const tier = ep.header.config.tier as Record<string, unknown>;
  const windy = Number(tier.wind_sigma ?? 0) > 0 || Number(tier.wind_mean_max ?? 0) > 0;
  const N = 500;
  const BOX = { x: 160, y: 90, z: 120 };
  const ref = useRef<THREE.Points>(null);
  const base = useMemo(() => {
    const r = rng(ep.header.seed);
    const a = new Float32Array(N * 3);
    for (let i = 0; i < N; i++) {
      a[i * 3] = r() * BOX.x;
      a[i * 3 + 1] = r() * BOX.y - BOX.y / 2;
      a[i * 3 + 2] = r() * BOX.z - BOX.z / 2;
    }
    return a;
  }, [ep]);
  const pos = useMemo(() => new Float32Array(N * 3), []);
  // how far a particle carried by the wind has moved by each step: integral of a visual speed
  const drift = useMemo(() => {
    const d = new Float64Array(ep.steps.length);
    for (let i = 1; i < ep.steps.length; i++) {
      const a = ep.steps[i - 1];
      const b = ep.steps[i];
      d[i] = d[i - 1] + 6 * ((a.wind + b.wind) / 2) * (b.t - a.t);
    }
    return d;
  }, [ep]);

  useFrame(() => {
    const p = ref.current;
    if (!p) return;
    const s = sampleAt(ep, clock.time);
    let i = 0;
    while (i < ep.steps.length - 1 && ep.steps[i + 1].t <= clock.time) i++;
    const off = drift[i];
    const cx = s.x - BOX.x / 2;
    for (let k = 0; k < N; k++) {
      const x = ((((base[k * 3] + off - s.x) % BOX.x) + BOX.x) % BOX.x) + cx;
      pos[k * 3] = x;
      pos[k * 3 + 1] = Math.max(0.5, s.z + base[k * 3 + 1]);
      pos[k * 3 + 2] = base[k * 3 + 2];
    }
    const attr = p.geometry.getAttribute("position") as THREE.BufferAttribute;
    attr.needsUpdate = true;
  });

  if (!windy) return null;
  return (
    <points ref={ref} frustumCulled={false}>
      <bufferGeometry>
        <bufferAttribute attach="attributes-position" args={[pos, 3]} />
      </bufferGeometry>
      <pointsMaterial color="#ffffff" size={0.35} transparent opacity={0.5} depthWrite={false} />
    </points>
  );
}

/** Dust when the rocket meets the ground: a puff for a landing, a burst for a crash. */
function Dust({ ep }: { ep: Episode }) {
  const outcome = ep.result?.outcome;
  const hit = outcome === "success" || outcome === "crash";
  const crash = outcome === "crash";
  const N = crash ? 500 : 220;
  const t0 = ep.result?.touchdown?.t ?? ep.duration;
  const x0 = ep.steps[ep.steps.length - 1].x;
  const ref = useRef<THREE.Points>(null);
  const mat = useRef<THREE.PointsMaterial>(null);
  const dirs = useMemo(() => {
    const r = rng(ep.header.seed + 7);
    const a = new Float32Array(N * 4);
    for (let i = 0; i < N; i++) {
      const ang = r() * Math.PI * 2;
      a[i * 4] = Math.cos(ang);
      a[i * 4 + 1] = Math.sin(ang);
      a[i * 4 + 2] = (crash ? 6 : 2.5) + r() * (crash ? 14 : 5); // speed
      a[i * 4 + 3] = r() * (crash ? 5 : 1.5); // upward
    }
    return a;
  }, [ep, N, crash]);
  const pos = useMemo(() => new Float32Array(N * 3), [N]);

  useFrame(() => {
    const p = ref.current;
    if (!p || !mat.current) return;
    const age = clock.time - t0;
    p.visible = age > 0 && age < 3;
    if (!p.visible) return;
    const k = 1 - Math.exp(-age * 1.6); // decelerating spread
    for (let i = 0; i < N; i++) {
      const sp = dirs[i * 4 + 2];
      pos[i * 3] = x0 + dirs[i * 4] * sp * k;
      pos[i * 3 + 1] = 0.3 + dirs[i * 4 + 3] * k * (1.2 - k);
      pos[i * 3 + 2] = dirs[i * 4 + 1] * sp * k;
    }
    (p.geometry.getAttribute("position") as THREE.BufferAttribute).needsUpdate = true;
    mat.current.opacity = 0.7 * (1 - age / 3);
  });

  if (!hit) return null;
  return (
    <points ref={ref} frustumCulled={false} visible={false}>
      <bufferGeometry>
        <bufferAttribute attach="attributes-position" args={[pos, 3]} />
      </bufferGeometry>
      <pointsMaterial ref={mat} color={crash ? "#7a6248" : "#b5a181"} size={crash ? 1.1 : 0.8} transparent depthWrite={false} />
    </points>
  );
}

function CameraRig({ ep, mode }: { ep: Episode; mode: CameraMode }) {
  const { camera, size } = useThree();
  const look = useRef(new THREE.Vector3());
  const controls = useRef<React.ComponentRef<typeof OrbitControls>>(null);
  const lastRocket = useRef(new THREE.Vector3());
  const box = useMemo(() => bounds(ep), [ep]);
  const crashT = ep.result?.outcome === "crash" ? (ep.result.touchdown?.t ?? ep.duration) : null;

  // jump instead of gliding when the mode or episode changes
  const snap = useRef(true);
  useEffect(() => {
    snap.current = true;
  }, [mode, ep]);

  useFrame((_, delta) => {
    const cam = camera as THREE.PerspectiveCamera;
    const s = sampleAt(ep, clock.time);
    const rocket = new THREE.Vector3(s.x, s.z + 6, 0);
    const k = snap.current ? 1 : 1 - Math.exp(-delta * 4);

    if (mode === "orbit") {
      const c = controls.current;
      if (c) {
        // carry the orbit along with the rocket
        const move = rocket.clone().sub(lastRocket.current);
        if (snap.current) {
          cam.position.copy(rocket).add(new THREE.Vector3(30, 10, 60));
          c.target.copy(rocket);
        } else {
          cam.position.add(move);
          c.target.add(move);
        }
        c.update();
      }
      lastRocket.current.copy(rocket);
      snap.current = false;
      return;
    }

    const want = new THREE.Vector3();
    let fov = 50;
    if (mode === "chase") {
      const up = s.vz > 0 ? -4 : 6; // look a bit ahead of the way it's moving
      want.set(s.x + 8, s.z + 6 + up, 48);
      look.current.lerp(rocket, k);
    } else if (mode === "side") {
      // whole flight in frame, like the GIFs
      const w = box.maxX - box.minX + 40;
      const h = box.maxZ + 40;
      const aspect = size.width / size.height;
      const half = (fov * DEG) / 2;
      const dist = Math.max(h / 2 / Math.tan(half), w / 2 / Math.tan(half) / aspect) * 1.08;
      const cx = (box.minX + box.maxX) / 2;
      want.set(cx, h / 2, dist);
      look.current.set(cx, h / 2, 0);
    } else {
      // from the pad, zooming like a tracking camera so the rocket stays a similar size
      want.set(ep.padRadius * 2.2, 2.2, 26);
      look.current.lerp(rocket, k);
      const dist = want.distanceTo(rocket);
      fov = Math.min(55, Math.max(6, 2 * Math.atan(16 / dist) / DEG));
    }
    if (snap.current || mode === "side") cam.position.copy(want);
    else cam.position.lerp(want, k);

    if (crashT !== null) {
      const age = clock.time - crashT;
      if (age > 0 && age < 0.7) {
        const amp = 0.9 * (1 - age / 0.7);
        cam.position.x += (Math.random() - 0.5) * amp;
        cam.position.y += (Math.random() - 0.5) * amp;
      }
    }
    if (cam.fov !== fov) {
      cam.fov = snap.current ? fov : cam.fov + (fov - cam.fov) * k;
      cam.updateProjectionMatrix();
    }
    cam.lookAt(look.current);
    snap.current = false;
  });

  return mode === "orbit" ? <OrbitControls ref={controls} makeDefault enableDamping={false} /> : null;
}
