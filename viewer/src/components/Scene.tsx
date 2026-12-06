// Everything inside the 3D canvas for one episode. Reads the shared clock every frame.

import { Environment, Lightformer, OrbitControls } from "@react-three/drei";
import { useFrame, useThree } from "@react-three/fiber";
import { Bloom, EffectComposer, ToneMapping, Vignette } from "@react-three/postprocessing";
import { ToneMappingMode } from "postprocessing";
import { useEffect, useMemo, useRef } from "react";
import * as THREE from "three";
import { Line2 } from "three/examples/jsm/lines/Line2.js";
import { LineGeometry } from "three/examples/jsm/lines/LineGeometry.js";
import { LineMaterial } from "three/examples/jsm/lines/LineMaterial.js";
import { clock } from "../lib/clock";
import { type Episode, bounds, interval, sampleAt, turnIndexAt } from "../lib/replay";
import { groundTexture, padTexture, softDot } from "../lib/textures";
import { NOZZLE_Y, ROCKET_H, RocketBody, useRocketMaterials } from "./Rocket";

// "none" leaves the camera alone, for the launch film which moves it itself
export type CameraMode = "chase" | "side" | "pad" | "orbit" | "none";

const DEG = Math.PI / 180;
// low sun just above the horizon, behind and to the left
const SUN_DIR = new THREE.Vector3(-0.75, 0.09, -0.65).normalize();
// the light on the rocket comes from the camera's side, so we see it lit rather than as a
// silhouette; the sunset behind still gives it a warm rim
const KEY_DIR = new THREE.Vector3(-0.55, 0.42, 0.72).normalize();
export const PALETTE = {
  zenith: "#060a16",
  mid: "#17213d",
  horizon: "#c98457",
  below: "#2a2320",
  fog: "#3b302c",
  hoop: "#59d0ff",
  hit: "#3ddc84",
  miss: "#ff5a5a",
};

// small deterministic random so effects look the same on every replay
function rng(seed: number) {
  let s = seed >>> 0;
  return () => {
    s = (s * 1664525 + 1013904223) >>> 0;
    return s / 4294967296;
  };
}

export function Scene({ ep, camera }: { ep: Episode; camera: CameraMode }) {
  // seen from far away the real 16 m rocket is a speck, so the side view draws it bigger
  const scale = useMemo(() => (camera === "side" ? Math.max(1, (bounds(ep).maxZ + 40) / 120) : 1), [ep, camera]);
  return (
    <>
      <SkyDome />
      <fog attach="fog" args={[PALETTE.fog, 250, 7000]} />
      <Lights ep={ep} />
      <Ground padRadius={ep.padRadius} />
      <Motes />
      {(camera === "side" || camera === "orbit") && <Trail ep={ep} />}
      <Flight ep={ep} scale={scale} />
      <Hoops ep={ep} scale={scale} />
      <Wind ep={ep} />
      <GroundDust ep={ep} />
      <Impact ep={ep} />
      {camera !== "none" && <CameraRig ep={ep} mode={camera} />}
      <EffectComposer multisampling={4}>
        <Bloom mipmapBlur luminanceThreshold={1} luminanceSmoothing={0.25} intensity={0.85} radius={0.72} />
        <ToneMapping mode={ToneMappingMode.ACES_FILMIC} />
        <Vignette offset={0.3} darkness={0.55} />
      </EffectComposer>
    </>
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

function Lights({ ep }: { ep: Episode }) {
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
        castShadow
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

function Ground({ padRadius }: { padRadius: number }) {
  const ground = useMemo(() => {
    const t = groundTexture();
    t.repeat.set(140, 140);
    return t;
  }, []);
  const pad = useMemo(padTexture, []);
  const lights = useMemo(() => [...Array(12)].map((_, i) => (i / 12) * Math.PI * 2), []);
  // the texture's yellow ring sits at 92% of its radius; line it up with the pad edge
  const padMesh = padRadius / 0.92;
  return (
    <group>
      <mesh rotation-x={-Math.PI / 2} receiveShadow>
        <planeGeometry args={[30000, 30000]} />
        <meshStandardMaterial map={ground} color="#9a8a78" roughness={1} />
      </mesh>
      {/* concrete apron */}
      <mesh rotation-x={-Math.PI / 2} position-y={0.02} receiveShadow>
        <circleGeometry args={[padMesh * 3.2, 64]} />
        <meshStandardMaterial color="#4d4a46" roughness={0.95} />
      </mesh>
      <mesh rotation-x={-Math.PI / 2} position-y={0.04} receiveShadow>
        <circleGeometry args={[padMesh, 96]} />
        <meshStandardMaterial map={pad} roughness={0.85} />
      </mesh>
      {/* edge lights, bright enough to bloom */}
      {lights.map((a) => (
        <mesh key={a} position={[Math.cos(a) * (padMesh + 1.6), 0.25, Math.sin(a) * (padMesh + 1.6)]}>
          <sphereGeometry args={[0.22, 12, 8]} />
          <meshBasicMaterial color={new THREE.Color("#ffb347").multiplyScalar(6)} toneMapped={false} />
        </mesh>
      ))}
    </group>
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
function Motes() {
  const p = useParticles(1400, "#9fb2d6");
  useMemo(() => {
    const r = rng(3);
    for (let i = 0; i < 1400; i++) {
      p.pos[i * 3] = (r() - 0.5) * 700;
      p.pos[i * 3 + 1] = 5 + r() * 2300;
      p.pos[i * 3 + 2] = -260 + r() * 300;
      p.alpha[i] = 0.12 + r() * 0.25;
      p.size[i] = 0.4 + r() * 0.8;
    }
    p.update();
  }, [p]);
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

function Flight({ ep, scale }: { ep: Episode; scale: number }) {
  const rocket = useRef<THREE.Group>(null);
  const plume = useRef<THREE.Group>(null);
  const light = useRef<THREE.PointLight>(null);
  const glow = useRef<THREE.Sprite>(null);
  const mats = useRocketMaterials();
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

  useFrame((state) => {
    const t = clock.time;
    const s = sampleAt(ep, t);
    const g = rocket.current;
    if (!g) return;
    g.position.set(s.x, s.z, 0);
    g.scale.setScalar(scale);
    // three.js turns counter clockwise for positive z, the sim leans right for positive theta
    g.rotation.z = -s.theta;

    const on = s.throttle > 0.001 && t <= ep.duration && s.fuel > 0.01;
    const power = on ? s.throttle : 0;
    const time = state.clock.elapsedTime;
    const flicker = 1 + 0.06 * Math.sin(time * 41) + 0.04 * Math.sin(time * 67);
    if (plume.current) {
      plume.current.visible = on;
      plume.current.rotation.z = -s.gimbal_deg * DEG;
      const len = (4 + 16 * power) * flicker;
      plume.current.children[0].scale.set(1 + 0.4 * power, len, 1 + 0.4 * power);
      plume.current.children[1].scale.set(1, len * 0.45, 1);
    }
    for (const m of [fm.outer, fm.inner]) {
      m.uniforms.uTime.value = time;
      m.uniforms.uPower.value = 0.35 + 0.65 * power;
    }
    mats.bell.emissiveIntensity = power * 1.6;
    if (light.current) light.current.intensity = power * 900 * flicker;
    if (glow.current) {
      glow.current.visible = on;
      glow.current.scale.setScalar((2.2 + 3 * power) * flicker);
    }
  });

  return (
    <group ref={rocket}>
      <RocketBody mats={mats} />
      <group ref={plume} position={[0, NOZZLE_Y, 0]}>
        <mesh geometry={cones.outer} material={fm.outer} />
        <mesh geometry={cones.inner} material={fm.inner} />
      </group>
      <sprite ref={glow} material={glowMat} position={[0, NOZZLE_Y - 0.6, 0]} />
      <pointLight ref={light} color="#ff9b4a" distance={90} decay={2} position={[0, NOZZLE_Y - 3, 0]} />
    </group>
  );
}

/**
 * The prediction, drawn as a hoop the model hangs where it thinks the rocket will be one
 * second later. If the rocket ends the second inside the hoop's tolerance it flashes green.
 */
function Hoops({ ep, scale }: { ep: Episode; scale: number }) {
  const pending = useRef<THREE.Mesh>(null);
  const done = useRef<THREE.Mesh>(null);
  const pm = useMemo(
    () => new THREE.MeshBasicMaterial({ color: new THREE.Color(PALETTE.hoop).multiplyScalar(2.2), transparent: true, toneMapped: false, depthWrite: false }),
    [],
  );
  const dm = useMemo(
    () => new THREE.MeshBasicMaterial({ color: new THREE.Color(PALETTE.hit), transparent: true, toneMapped: false, depthWrite: false }),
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
      <mesh ref={pending} material={pm} rotation-x={Math.PI / 2} visible={false}>
        <torusGeometry args={[3.0, 0.07, 10, 96]} />
      </mesh>
      <mesh ref={done} material={dm} rotation-x={Math.PI / 2} visible={false}>
        <torusGeometry args={[3.0, 0.1, 10, 96]} />
      </mesh>
    </>
  );
}

/** The path flown over the last few seconds, fading out behind the rocket. */
function Trail({ ep }: { ep: Episode }) {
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
  const head = useMemo(() => new THREE.Color("#a9c2ec"), []);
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
      pos.push(s.x, s.z + NOZZLE_Y, 0);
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
  // how far a speck carried by the wind has moved by each step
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
    const s = sampleAt(ep, clock.time);
    let i = 0;
    while (i < ep.steps.length - 1 && ep.steps[i + 1].t <= clock.time) i++;
    const off = drift[i];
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

/** Dust kicked up off the ground while the engine fires low over it. */
function GroundDust({ ep }: { ep: Episode }) {
  const N = 380;
  const LIFE = 2.2;
  const p = useParticles(N, "#b9a58c");
  const seeds = useMemo(() => {
    const r = rng(ep.header.seed + 1);
    return [...Array(N)].map(() => ({ phase: r(), ang: r() * Math.PI * 2, speed: 0.5 + r(), lift: r(), size: 2 + r() * 4 }));
  }, [ep]);
  useFrame(() => {
    const t = clock.time;
    for (let k = 0; k < N; k++) {
      const q = seeds[k];
      const age = (((t / LIFE + q.phase) % 1) + 1) % 1 * LIFE;
      const born = t - age;
      p.alpha[k] = 0;
      if (born < 0 || born > ep.duration) continue;
      const s = sampleAt(ep, born);
      const height = s.z;
      if (s.throttle < 0.05 || height > 30) continue;
      const strength = s.throttle * (1 - height / 30);
      const v = (10 + 14 * q.speed) * strength;
      const k1 = 1 - Math.exp(-age * 1.4);
      p.pos[k * 3] = s.x + Math.cos(q.ang) * v * k1;
      p.pos[k * 3 + 1] = 0.6 + q.lift * 4 * k1;
      p.pos[k * 3 + 2] = Math.sin(q.ang) * v * k1;
      p.size[k] = q.size * (1 + 2.5 * k1);
      p.alpha[k] = 0.35 * strength * (1 - age / LIFE);
    }
    p.update();
  });
  return <primitive object={p.points} />;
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
    for (let i = 0; i < N; i++) {
      const d = dirs[i];
      dust.alpha[i] = 0;
      if (!live) continue;
      const k = 1 - Math.exp(-age * 1.5);
      dust.pos[i * 3] = x0 + Math.cos(d.ang) * d.sp * k;
      dust.pos[i * 3 + 1] = 0.4 + d.up * k * (1.3 - k);
      dust.pos[i * 3 + 2] = Math.sin(d.ang) * d.sp * k;
      dust.size[i] = d.size * (1 + 2 * k);
      dust.alpha[i] = 0.45 * (1 - age / 4);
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

function CameraRig({ ep, mode }: { ep: Episode; mode: CameraMode }) {
  const { camera, size } = useThree();
  const look = useRef(new THREE.Vector3());
  const controls = useRef<React.ComponentRef<typeof OrbitControls>>(null);
  const lastRocket = useRef(new THREE.Vector3());
  const box = useMemo(() => bounds(ep), [ep]);
  const crashT = ep.result?.outcome === "crash" ? (ep.result.touchdown?.t ?? ep.duration) : null;

  // jump instead of gliding when the mode or episode changes, or when scrubbing
  const snap = useRef(true);
  const lastT = useRef(0);
  useEffect(() => {
    snap.current = true;
  }, [mode, ep]);

  useFrame((_, delta) => {
    const cam = camera as THREE.PerspectiveCamera;
    const s = sampleAt(ep, clock.time);
    if (Math.abs(clock.time - lastT.current) > 0.5) snap.current = true;
    lastT.current = clock.time;
    const rocket = new THREE.Vector3(s.x, s.z + ROCKET_H * 0.45, 0);
    const k = snap.current ? 1 : 1 - Math.exp(-delta * 3);

    if (mode === "orbit") {
      const c = controls.current;
      if (c) {
        const move = rocket.clone().sub(lastRocket.current);
        if (snap.current) {
          cam.position.copy(rocket).add(new THREE.Vector3(35, 8, 55));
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
    let fov = 38;
    if (mode === "chase") {
      // a little below and to the side, so the sky is behind the rocket high up and the
      // pad comes into view near the ground
      want.set(s.x + 22, Math.max(3, s.z + 4), 58);
      look.current.lerp(rocket, k);
    } else if (mode === "side") {
      // whole flight in frame, like the GIFs
      // generous margins so the rocket stays clear of the telemetry tile and captions
      const w = (box.maxX - box.minX + 60) * 1.5;
      const h = (box.maxZ + 60) * 1.45;
      const aspect = size.width / size.height;
      fov = 40;
      const half = (fov * DEG) / 2;
      const dist = Math.max(h / 2 / Math.tan(half), w / 2 / Math.tan(half) / aspect) * 1.05;
      const cx = (box.minX + box.maxX) / 2;
      want.set(cx, h * 0.4, dist);
      look.current.set(cx, h * 0.4, 0);
    } else {
      // from beside the pad, zooming like a tracking camera
      want.set(ep.padRadius * 3, 1.8, 30);
      look.current.lerp(rocket, k);
      const dist = want.distanceTo(rocket);
      fov = Math.min(50, Math.max(4, 2 * Math.atan(18 / dist) / DEG));
    }
    if (snap.current || mode === "side") cam.position.copy(want);
    else cam.position.lerp(want, k);

    if (crashT !== null) {
      const age = clock.time - crashT;
      if (age > 0 && age < 0.7) {
        const amp = 1.2 * (1 - age / 0.7);
        cam.position.x += (Math.random() - 0.5) * amp;
        cam.position.y += (Math.random() - 0.5) * amp;
      }
    }
    if (Math.abs(cam.fov - fov) > 0.01) {
      cam.fov = snap.current ? fov : cam.fov + (fov - cam.fov) * k;
      cam.updateProjectionMatrix();
    }
    cam.lookAt(look.current);
    snap.current = false;
  });

  return mode === "orbit" ? <OrbitControls ref={controls} makeDefault enableDamping={false} /> : null;
}
