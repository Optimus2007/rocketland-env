// Everything inside the 3D canvas for one episode. Reads the shared clock every frame.

import { Environment, Lightformer } from "@react-three/drei";
import { useFrame, useThree } from "@react-three/fiber";
import { Bloom, DepthOfField, EffectComposer, ToneMapping, Vignette } from "@react-three/postprocessing";
import { type DepthOfFieldEffect, ToneMappingMode } from "postprocessing";
import { useCallback, useMemo, useRef, useState } from "react";
import * as THREE from "three";
import { Line2 } from "three/examples/jsm/lines/Line2.js";
import { LineGeometry } from "three/examples/jsm/lines/LineGeometry.js";
import { LineMaterial } from "three/examples/jsm/lines/LineMaterial.js";
import { clock } from "../lib/clock";
import type { Flight } from "../lib/pilots";
import { type Quality, SETTINGS } from "../lib/quality";
import { type Bounds, type Episode, bounds, interval, sampleAt, turnIndexAt } from "../lib/replay";
import { badgeTexture, softDot } from "../lib/textures";
import { driftAt, enginePower, rocketPose } from "../lib/track";
import { type CameraMode, CameraRig } from "./CameraRig";
import { Ground } from "./Ground";
import { Plume } from "./Plume";
import { CODE_NOZZLE, MODEL_NOZZLE, ROCKET_H, RocketBody } from "./Rocket";
import { KEY_DIR, PALETTE, SUN_DIR } from "./palette";

const DEG = Math.PI / 180;

// small deterministic random so effects look the same on every replay
function rng(seed: number) {
  let s = seed >>> 0;
  return () => {
    s = (s * 1664525 + 1013904223) >>> 0;
    return s / 4294967296;
  };
}

interface SceneProps {
  /** one flight, or several from the same start in ghost mode */
  flights: Flight[];
  /** which of them the camera, rings and smoke belong to */
  selected: number;
  camera: CameraMode;
  quality: Quality;
}

export function Scene({ flights, selected, camera, quality }: SceneProps) {
  const q = SETTINGS[quality];
  const ep = flights[selected].ep;
  // the side view has to fit every flight on screen
  const box = useMemo(() => flights.map((f) => bounds(f.ep)).reduce(union), [flights]);
  // seen from far away the real 16 m rocket is a speck, so the side view draws it bigger
  const scale = camera === "side" ? Math.max(1, (box.maxZ + 40) / 120) : 1;
  const [nozzle, setNozzle] = useState(CODE_NOZZLE);
  const onReady = useCallback(() => setNozzle(MODEL_NOZZLE), []);
  return (
    <>
      <SkyDome />
      <fog attach="fog" args={[PALETTE.fog, 250, 7000]} />
      <Lights ep={ep} shadows={q.shadows} />
      <Ground ep={ep} nozzleY={nozzle.y} normals={q.normals} />
      <Motes count={q.motes} />
      {(camera === "side" || camera === "orbit") && flights.map((f) => <Trail key={f.slot} ep={f.ep} color={flights.length > 1 ? f.color : "#a9c2ec"} />)}
      {flights.map((f, i) => (
        <Rocket key={f.slot} flight={f} scale={scale} ghost={i !== selected} badge={flights.length > 1} nozzle={nozzle} onReady={onReady} />
      ))}
      {flights.map((f) => (
        <Impact key={f.slot} ep={f.ep} />
      ))}
      <Plume ep={ep} kind="smoke" count={q.smoke} scale={scale} nozzleY={nozzle.y} />
      <Plume ep={ep} kind="dust" count={q.dust} nozzleY={nozzle.y} />
      <Hoops ep={ep} scale={scale} />
      <Wind ep={ep} />
      <CameraRig ep={ep} mode={camera} box={box} />
      <Effects ep={ep} quality={quality} focus={camera === "cinematic"} />
    </>
  );
}

const union = (a: Bounds, b: Bounds): Bounds => ({
  minX: Math.min(a.minX, b.minX),
  maxX: Math.max(a.maxX, b.maxX),
  maxZ: Math.max(a.maxZ, b.maxZ),
});

/** Post processing. Low quality keeps only the tone mapping, so the colours still match. */
function Effects({ ep, quality, focus }: { ep: Episode; quality: Quality; focus: boolean }) {
  const q = SETTINGS[quality];
  const target = useMemo(() => new THREE.Vector3(), []);
  // held on the rocket, which is also the distance of the prediction rings
  const dof = useCallback(
    (e: DepthOfFieldEffect | null) => {
      if (e) e.target = target;
    },
    [target],
  );
  useFrame(() => {
    const p = rocketPose(ep, clock.time);
    target.set(p.x, p.y + ROCKET_H * 0.45, 0);
  });
  const passes = [<ToneMapping key="tone" mode={ToneMappingMode.ACES_FILMIC} />, <Vignette key="vignette" offset={0.3} darkness={0.55} />];
  if (q.bloom) passes.unshift(<Bloom key="bloom" mipmapBlur luminanceThreshold={1} luminanceSmoothing={0.25} intensity={0.85} radius={0.72} />);
  if (q.bloom && focus) passes.unshift(<DepthOfField key="dof" ref={dof} worldFocusRange={70} bokehScale={2.2} resolutionScale={0.5} />);
  return (
    <EffectComposer key={`${quality}-${focus}`} multisampling={q.msaa}>
      {passes}
    </EffectComposer>
  );
}

/** Gradient sky that follows the camera: dark blue overhead, a warm band at the horizon. */
function SkyDome() {
  const ref = useRef<THREE.Mesh>(null);
  const mat = useMemo(
    () =>
      new THREE.ShaderMaterial({
        side: THREE.BackSide,
        depthWrite: false,
        fog: false,
        uniforms: {
          zenith: { value: new THREE.Color(PALETTE.zenith) },
          mid: { value: new THREE.Color(PALETTE.mid) },
          horizon: { value: new THREE.Color(PALETTE.horizon) },
          below: { value: new THREE.Color(PALETTE.below) },
          sunDir: { value: SUN_DIR },
        },
        vertexShader: /* glsl */ `
          varying vec3 vDir;
          void main() {
            vDir = normalize(position);
            vec4 p = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
            gl_Position = p.xyww;
          }`,
        fragmentShader: /* glsl */ `
          uniform vec3 zenith, mid, horizon, below, sunDir;
          varying vec3 vDir;
          void main() {
            vec3 d = normalize(vDir);
            float h = d.y;
            float toward = max(dot(normalize(vec3(d.x, 0.0, d.z)), normalize(vec3(sunDir.x, 0.0, sunDir.z))), 0.0);
            // the warm band is wider on the sun side
            vec3 warm = mix(mix(mid, horizon, 0.55), horizon, pow(toward, 3.0));
            vec3 col = mix(warm, mid, smoothstep(0.0, 0.12 + 0.12 * toward, h));
            col = mix(col, zenith, smoothstep(0.1, 0.75, h));
            col = mix(col, below, smoothstep(0.0, -0.06, h));
            float s = max(dot(d, sunDir), 0.0);
            col += horizon * (pow(s, 900.0) * 6.0 + pow(s, 24.0) * 0.5);
            gl_FragColor = vec4(col, 1.0);
            #include <colorspace_fragment>
          }`,
      }),
    [],
  );
  useFrame(({ camera }) => ref.current?.position.copy(camera.position));
  return (
    <mesh ref={ref} material={mat} renderOrder={-1} frustumCulled={false}>
      <sphereGeometry args={[9000, 48, 24]} />
    </mesh>
  );
}

function Lights({ ep, shadows }: { ep: Episode; shadows: boolean }) {
  const sun = useRef<THREE.DirectionalLight>(null);
  const target = useMemo(() => new THREE.Object3D(), []);
  useFrame(() => {
    // keep the shadow box around the rocket so shadows stay sharp at any height
    const s = sampleAt(ep, clock.time);
    const l = sun.current;
    if (!l) return;
    target.position.set(s.x, Math.min(s.z, 60) * 0.5, 0);
    target.updateMatrixWorld();
    l.position.copy(target.position).addScaledVector(KEY_DIR, 200);
  });
  return (
    <>
      {/* reflections: a warm strip where the sun is setting and a cool sky above */}
      <Environment resolution={256} frames={1}>
        <Lightformer form="rect" color="#ffb383" intensity={3} position={[-60, 6, -50]} scale={[120, 8, 1]} target={[0, 6, 0]} />
        <Lightformer form="rect" color="#4b63a8" intensity={0.9} position={[0, 80, 0]} rotation-x={Math.PI / 2} scale={[200, 200, 1]} />
        <Lightformer form="rect" color="#2a3554" intensity={0.6} position={[60, 20, 50]} scale={[100, 30, 1]} target={[0, 6, 0]} />
      </Environment>
      <hemisphereLight args={["#5d76b8", "#2b241f", 0.55]} />
      <primitive object={target} />
      <directionalLight position={SUN_DIR.clone().multiplyScalar(100)} color="#ff9e66" intensity={2.2} />
      <directionalLight
        ref={sun}
        target={target}
        color="#ffd2a8"
        intensity={2.4}
        castShadow={shadows}
        shadow-mapSize={[2048, 2048]}
        shadow-camera-left={-45}
        shadow-camera-right={45}
        shadow-camera-top={45}
        shadow-camera-bottom={-45}
        shadow-camera-near={10}
        shadow-camera-far={500}
        shadow-bias={-0.0005}
        shadow-normalBias={0.04}
      />
    </>
  );
}

/** Particles with their own size and fade, so dust can thin out as it spreads. */
function useParticles(n: number, color: string, blending: THREE.Blending = THREE.NormalBlending) {
  return useMemo(() => {
    const geom = new THREE.BufferGeometry();
    const pos = new Float32Array(n * 3);
    const alpha = new Float32Array(n);
    const size = new Float32Array(n);
    geom.setAttribute("position", new THREE.BufferAttribute(pos, 3));
    geom.setAttribute("aAlpha", new THREE.BufferAttribute(alpha, 1));
    geom.setAttribute("aSize", new THREE.BufferAttribute(size, 1));
    const mat = new THREE.ShaderMaterial({
      transparent: true,
      depthWrite: false,
      blending,
      uniforms: {
        map: { value: softDot() },
        color: { value: new THREE.Color(color) },
        scale: { value: 600 },
      },
      vertexShader: /* glsl */ `
        attribute float aAlpha;
        attribute float aSize;
        uniform float scale;
        varying float vAlpha;
        void main() {
          vAlpha = aAlpha;
          vec4 mv = modelViewMatrix * vec4(position, 1.0);
          gl_PointSize = aSize * scale / -mv.z;
          gl_Position = projectionMatrix * mv;
        }`,
      fragmentShader: /* glsl */ `
        uniform sampler2D map;
        uniform vec3 color;
        varying float vAlpha;
        void main() {
          vec4 t = texture2D(map, gl_PointCoord);
          gl_FragColor = vec4(color, t.a * vAlpha);
          #include <colorspace_fragment>
        }`,
    });
    const points = new THREE.Points(geom, mat);
    points.frustumCulled = false;
    const update = () => {
      geom.attributes.position.needsUpdate = true;
      geom.attributes.aAlpha.needsUpdate = true;
      geom.attributes.aSize.needsUpdate = true;
    };
    return { points, pos, alpha, size, update, mat };
  }, [n, color, blending]);
}

/** Faint specks hanging in the air, so you can feel the rocket moving past them. */
function Motes({ count }: { count: number }) {
  const p = useParticles(count, "#9fb2d6");
  useMemo(() => {
    const r = rng(3);
    for (let i = 0; i < count; i++) {
      p.pos[i * 3] = (r() - 0.5) * 700;
      p.pos[i * 3 + 1] = 5 + r() * 2300;
      p.pos[i * 3 + 2] = -260 + r() * 300;
      p.alpha[i] = 0.12 + r() * 0.25;
      p.size[i] = 0.4 + r() * 0.8;
    }
    p.update();
  }, [p, count]);
  return <primitive object={p.points} />;
}

function hangingCone(radius: number, segments: number) {
  // a 1 m cone with its base at the origin and the tip hanging down, so scale.y = length
  const g = new THREE.ConeGeometry(radius, 1, segments, 8, true);
  g.applyMatrix4(new THREE.Matrix4().makeRotationX(Math.PI));
  g.applyMatrix4(new THREE.Matrix4().makeTranslation(0, -0.5, 0));
  return g;
}

function flameMaterial(core: string, edge: string, gain: number) {
  return new THREE.ShaderMaterial({
    transparent: true,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
    side: THREE.DoubleSide,
    uniforms: {
      uTime: { value: 0 },
      uPower: { value: 0 },
      uCore: { value: new THREE.Color(core) },
      uEdge: { value: new THREE.Color(edge) },
      uGain: { value: gain },
    },
    vertexShader: /* glsl */ `
      varying float vT;
      varying vec3 vN;
      varying vec3 vV;
      varying float vAng;
      void main() {
        vT = -position.y;
        vAng = atan(position.z, position.x);
        vec4 mv = modelViewMatrix * vec4(position, 1.0);
        vV = normalize(-mv.xyz);
        vN = normalize(normalMatrix * normal);
        gl_Position = projectionMatrix * mv;
      }`,
    fragmentShader: /* glsl */ `
      uniform float uTime, uPower, uGain;
      uniform vec3 uCore, uEdge;
      varying float vT;
      varying vec3 vN;
      varying vec3 vV;
      varying float vAng;
      float hash(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }
      float noise(vec2 p) {
        vec2 i = floor(p), f = fract(p);
        vec2 u = f * f * (3.0 - 2.0 * f);
        return mix(mix(hash(i), hash(i + vec2(1, 0)), u.x), mix(hash(i + vec2(0, 1)), hash(i + vec2(1, 1)), u.x), u.y);
      }
      void main() {
        float rim = pow(abs(dot(normalize(vN), normalize(vV))), 1.8);
        float n = noise(vec2(vT * 7.0 - uTime * 14.0, vAng * 1.6)) * 0.6 + noise(vec2(vT * 15.0 - uTime * 23.0, vAng * 3.0)) * 0.4;
        float along = 1.0 - smoothstep(0.0, 1.0, vT + (n - 0.5) * 0.35);
        float a = rim * along * (0.55 + 0.45 * n) * uPower;
        vec3 col = mix(uEdge, uCore, pow(along, 2.5)) * uGain * (0.6 + along);
        gl_FragColor = vec4(col, a);
      }`,
  });
}

// stacked upwards on screen, so badges stay readable while the rockets overlap
const BADGE_CENTER = [0, 1, 2, 3].map((i) => new THREE.Vector2(0.5, -i * 1.05));

interface RocketProps {
  flight: Flight;
  scale: number;
  ghost: boolean;
  badge: boolean;
  nozzle: { y: number; r: number };
  onReady: () => void;
}

function Rocket({ flight, scale, ghost, badge, nozzle, onReady }: RocketProps) {
  const ep = flight.ep;
  const power = useRef(0);
  const rocket = useRef<THREE.Group>(null);
  const plume = useRef<THREE.Group>(null);
  const light = useRef<THREE.PointLight>(null);
  const glow = useRef<THREE.Sprite>(null);
  const cones = useMemo(() => ({ outer: hangingCone(0.62, 32), inner: hangingCone(0.3, 24) }), []);
  const fm = useMemo(
    () => ({ outer: flameMaterial("#ffd49a", "#ff6a1a", 2.2), inner: flameMaterial("#ffffff", "#9fd2ff", 3.5) }),
    [],
  );
  const glowMat = useMemo(
    () =>
      new THREE.SpriteMaterial({
        map: softDot(),
        color: new THREE.Color("#ffc27a").multiplyScalar(4),
        blending: THREE.AdditiveBlending,
        depthWrite: false,
        toneMapped: false,
      }),
    [],
  );

  const badgeMat = useMemo(
    () => new THREE.SpriteMaterial({ map: badgeTexture(flight.slot + 1, flight.color), sizeAttenuation: false, alphaTest: 0.5, fog: false }),
    [flight.slot, flight.color],
  );

  useFrame((state) => {
    const t = clock.time;
    const s = sampleAt(ep, t);
    const g = rocket.current;
    if (!g) return;
    const pose = rocketPose(ep, t);
    g.position.set(pose.x, pose.y, 0);
    g.scale.setScalar(scale);
    g.rotation.z = pose.rotZ;

    const p = enginePower(ep, t);
    const on = p > 0;
    power.current = p;
    const time = state.clock.elapsedTime;
    const flicker = 1 + 0.06 * Math.sin(time * 41) + 0.04 * Math.sin(time * 67);
    if (plume.current) {
      plume.current.visible = on;
      plume.current.rotation.z = -s.gimbal_deg * DEG;
      const len = (4 + 16 * p) * flicker;
      plume.current.children[0].scale.set(1 + 0.4 * p, len, 1 + 0.4 * p);
      plume.current.children[1].scale.set(1, len * 0.45, 1);
    }
    for (const m of [fm.outer, fm.inner]) {
      m.uniforms.uTime.value = time;
      m.uniforms.uPower.value = (0.35 + 0.65 * p) * (ghost ? 0.5 : 1);
    }
    if (light.current) light.current.intensity = p * 900 * flicker;
    if (glow.current) {
      glow.current.visible = on;
      glow.current.scale.setScalar((2.2 + 3 * p) * (ghost ? 0.6 : 1) * flicker);
    }
  });

  return (
    <group ref={rocket}>
      <RocketBody power={power} ghost={ghost ? flight.color : null} onReady={onReady} />
      {badge && (
        <sprite position={[0, ROCKET_H + 1.5, 0]} center={BADGE_CENTER[flight.slot]} scale={(ghost ? 0.03 : 0.042) / scale} material={badgeMat} renderOrder={20} />
      )}
      {/* the flame starts at the bell's exit and is as wide as the bell */}
      <group ref={plume} position={[0, nozzle.y, 0]} scale={[nozzle.r / CODE_NOZZLE.r, 1, nozzle.r / CODE_NOZZLE.r]}>
        <mesh geometry={cones.outer} material={fm.outer} />
        <mesh geometry={cones.inner} material={fm.inner} />
      </group>
      <sprite ref={glow} material={glowMat} position={[0, nozzle.y - 0.6, 0]} />
      <pointLight ref={light} color="#ff9b4a" distance={90} decay={2} position={[0, nozzle.y - 3, 0]} />
    </group>
  );
}

const HOOP_R = 3.8; // just clears the body and fins, the size itself means nothing

/**
 * The prediction, drawn as a hoop the model hangs where it thinks the rocket will be one
 * second later. If the rocket ends the second inside the hoop's tolerance it flashes green.
 */
function Hoops({ ep, scale }: { ep: Episode; scale: number }) {
  const pending = useRef<THREE.Mesh>(null);
  const done = useRef<THREE.Mesh>(null);
  // these write depth, so the cinematic camera's focus blur leaves them sharp, and they
  // draw after the smoke so it can't hide them
  const pm = useMemo(
    () => new THREE.MeshBasicMaterial({ color: new THREE.Color(PALETTE.hoop).multiplyScalar(2.2), transparent: true, toneMapped: false }),
    [],
  );
  const dm = useMemo(
    () => new THREE.MeshBasicMaterial({ color: new THREE.Color(PALETTE.hit), transparent: true, toneMapped: false }),
    [],
  );
  const hit = useMemo(() => new THREE.Color(PALETTE.hit).multiplyScalar(2.5), []);
  const miss = useMemo(() => new THREE.Color(PALETTE.miss).multiplyScalar(2.5), []);
  const dt = interval(ep);
  // ring height on the body: where the hoop sits when the rocket is exactly at the predicted altitude
  const onBody = ROCKET_H * 0.3;

  useFrame(() => {
    const t = clock.time;
    const p = pending.current;
    const d = done.current;
    if (!p || !d) return;
    p.visible = d.visible = false;
    if (t > ep.duration) return;
    const i = turnIndexAt(ep, t);
    const cur = i >= 0 ? ep.turns[i] : null;
    if (cur?.prediction) {
      const at = sampleAt(ep, Math.min(cur.t + dt, ep.duration));
      p.visible = true;
      p.position.set(at.x, Math.max(0, cur.prediction.alt_m) + onBody * scale, 0);
      p.scale.setScalar(scale);
      // appears quickly, brighter the more sure the model is
      const fadeIn = Math.min(1, (t - cur.t) / 0.15);
      pm.opacity = (0.25 + 0.7 * cur.prediction.confidence) * fadeIn;
    }
    const prev = i >= 1 ? ep.turns[i - 1] : null;
    const since = cur ? t - cur.t : 1;
    if (prev?.prediction && prev.hit !== null && since < 0.9) {
      const at = sampleAt(ep, prev.t + dt);
      d.visible = true;
      d.position.set(at.x, Math.max(0, prev.prediction.alt_m) + onBody * scale, 0);
      d.scale.setScalar(scale * (1 + since * 0.5));
      dm.color.copy(prev.hit ? hit : miss);
      dm.opacity = 1 - since / 0.9;
    }
  });

  return (
    <>
      <mesh ref={pending} material={pm} renderOrder={10} rotation-x={Math.PI / 2} visible={false}>
        <torusGeometry args={[HOOP_R, 0.07, 10, 96]} />
      </mesh>
      <mesh ref={done} material={dm} renderOrder={10} rotation-x={Math.PI / 2} visible={false}>
        <torusGeometry args={[HOOP_R, 0.1, 10, 96]} />
      </mesh>
    </>
  );
}

/** The path flown over the last few seconds, fading out behind the rocket. */
function Trail({ ep, color }: { ep: Episode; color: string }) {
  const SECONDS = 8;
  const line = useMemo(() => {
    const geom = new LineGeometry();
    geom.setPositions([0, 0, 0, 0, 0, 0]);
    const mat = new LineMaterial({ linewidth: 2, vertexColors: true, transparent: true, depthWrite: false });
    const l = new Line2(geom, mat);
    l.frustumCulled = false;
    return l;
  }, []);
  const { size } = useThree();
  const head = useMemo(() => new THREE.Color(color), [color]);
  const tail = useMemo(() => new THREE.Color(PALETTE.mid), []);

  useFrame(() => {
    const t = Math.min(clock.time, ep.duration);
    (line.material as LineMaterial).resolution.set(size.width, size.height);
    const pos: number[] = [];
    const col: number[] = [];
    const c = new THREE.Color();
    const t0 = Math.max(0, t - SECONDS);
    const n = 60;
    for (let k = 0; k <= n; k++) {
      const tk = t0 + ((t - t0) * k) / n;
      const s = sampleAt(ep, tk);
      pos.push(s.x, s.z + 1, 0);
      c.copy(tail).lerp(head, k / n);
      col.push(c.r, c.g, c.b);
    }
    const g = line.geometry as LineGeometry;
    g.setPositions(pos);
    g.setColors(col);
    line.visible = t > 0.2;
  });

  return <primitive object={line} />;
}

/** Wind as faint streaks drifting sideways (medium and hard tiers). */
function Wind({ ep }: { ep: Episode }) {
  const tier = ep.header.config.tier as Record<string, unknown>;
  const windy = Number(tier.wind_sigma ?? 0) > 0 || Number(tier.wind_mean_max ?? 0) > 0;
  const N = 260;
  const BOX = { x: 140, y: 80, z: 90 };
  const base = useMemo(() => {
    const r = rng(ep.header.seed);
    return [...Array(N)].map(() => [r() * BOX.x, r() * BOX.y - BOX.y / 2, r() * BOX.z - BOX.z / 2 - 10]);
  }, [ep]);
  const geom = useMemo(() => {
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.BufferAttribute(new Float32Array(N * 6), 3));
    return g;
  }, []);
  useFrame(() => {
    const s = sampleAt(ep, clock.time);
    const off = driftAt(ep, clock.time);
    const len = 1 + Math.abs(s.wind) * 3;
    const dir = Math.sign(s.wind) || 1;
    const arr = geom.getAttribute("position") as THREE.BufferAttribute;
    for (let k = 0; k < N; k++) {
      const [bx, by, bz] = base[k];
      const x = ((((bx + off - s.x) % BOX.x) + BOX.x) % BOX.x) + s.x - BOX.x / 2;
      const y = Math.max(0.5, s.z + by);
      arr.setXYZ(k * 2, x, y, bz);
      arr.setXYZ(k * 2 + 1, x - dir * len, y, bz);
    }
    arr.needsUpdate = true;
  });

  if (!windy) return null;
  return (
    <lineSegments geometry={geom} frustumCulled={false}>
      <lineBasicMaterial color="#c9d6f0" transparent opacity={0.22} depthWrite={false} />
    </lineSegments>
  );
}

/** What happens when it meets the ground: a puff for a landing, a fireball and a burst for a crash. */
function Impact({ ep }: { ep: Episode }) {
  const outcome = ep.result?.outcome;
  const crash = outcome === "crash";
  const touches = outcome === "success" || crash;
  const N = crash ? 500 : 200;
  const t0 = ep.result?.touchdown?.t ?? ep.duration;
  const x0 = ep.steps[ep.steps.length - 1].x;
  const dust = useParticles(N, crash ? "#8a7560" : "#b9a58c");
  const fire = useRef<THREE.Sprite>(null);
  const fireMat = useMemo(
    () =>
      new THREE.SpriteMaterial({
        map: softDot(),
        color: new THREE.Color("#ff8a3d").multiplyScalar(6),
        blending: THREE.AdditiveBlending,
        depthWrite: false,
        toneMapped: false,
      }),
    [],
  );
  const dirs = useMemo(() => {
    const r = rng(ep.header.seed + 7);
    return [...Array(N)].map(() => ({ ang: r() * Math.PI * 2, sp: (crash ? 8 : 3) + r() * (crash ? 18 : 7), up: r() * (crash ? 9 : 2), size: 2 + r() * 4 }));
  }, [ep, N, crash]);

  useFrame(() => {
    const age = clock.time - t0;
    const live = touches && age > 0 && age < 4;
    dust.points.visible = live;
    if (fire.current) fire.current.visible = false;
    if (!live) return;
    for (let i = 0; i < N; i++) {
      const d = dirs[i];
      const k = 1 - Math.exp(-age * 1.5);
      dust.pos[i * 3] = x0 + Math.cos(d.ang) * d.sp * k;
      dust.pos[i * 3 + 1] = 0.4 + d.up * k * (1.3 - k);
      dust.pos[i * 3 + 2] = Math.sin(d.ang) * d.sp * k;
      dust.size[i] = d.size * (1 + 2 * k);
      dust.alpha[i] = (crash ? 0.45 : 0.16) * (1 - age / 4); // a soft landing shouldn't hide the rocket
    }
    dust.update();
    if (fire.current) {
      const f = crash && age > 0 && age < 0.9;
      fire.current.visible = f;
      if (f) {
        fire.current.position.set(x0, 4, 0);
        fire.current.scale.setScalar(10 + 30 * age);
        fireMat.opacity = 1 - age / 0.9;
      }
    }
  });
  if (!touches) return null;
  return (
    <>
      <primitive object={dust.points} />
      <sprite ref={fire} material={fireMat} visible={false} />
    </>
  );
}
