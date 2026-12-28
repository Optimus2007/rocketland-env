// The rocket: a small glTF lander, or a version built in code when the model can't load.
// Origin is the bottom of the legs, which is the point the sim calls z. Both are 16.2 m
// tall, so switching between them changes how it looks and not where it is.

import { useGLTF } from "@react-three/drei";
import { useFrame } from "@react-three/fiber";
import { Component, type ReactNode, type RefObject, Suspense, useEffect, useMemo, useRef } from "react";
import * as THREE from "three";

const BODY_R = 0.9;
const FOOT_Y = 0;
const SKIRT_Y = 1.3; // bottom of the body
const BODY_TOP = 12.6;
const NOSE_TOP = 16.2;
export const ROCKET_H = NOSE_TOP;
const BELL_Y = SKIRT_Y - 0.75;

export interface Nozzle {
  y: number; // height of the bell's exit above the feet
  r: number; // its radius
}
export const CODE_NOZZLE: Nozzle = { y: BELL_Y, r: 0.58 };
export const MODEL_NOZZLE: Nozzle = { y: 1.0, r: 1.0 }; // measured from rocket.glb
const MODEL = "models/rocket.glb";

const PAINT = new THREE.Color("#e9e7e1");
const SOOT = new THREE.Color("#3b342d");

/** See-through and tinted, and always losing to the selected rocket where they overlap. */
function makeGhost(m: THREE.MeshStandardMaterial, color: string) {
  m.transparent = true;
  m.opacity = 0.42;
  m.color.lerp(new THREE.Color(color), 0.6);
  if (m.emissiveIntensity === 1) m.emissive.set(color).multiplyScalar(0.12);
  m.polygonOffset = true;
  m.polygonOffsetFactor = 1;
  m.polygonOffsetUnits = 4;
}

/** Body outline as (radius, height) pairs, bottom to top. */
function bodyProfile(): THREE.Vector2[] {
  const p: THREE.Vector2[] = [];
  p.push(new THREE.Vector2(0.0, SKIRT_Y));
  p.push(new THREE.Vector2(BODY_R * 0.98, SKIRT_Y));
  p.push(new THREE.Vector2(BODY_R, SKIRT_Y + 0.15));
  p.push(new THREE.Vector2(BODY_R, BODY_TOP));
  // rounded ogive nose
  const n = 18;
  for (let i = 1; i <= n; i++) {
    const k = i / n;
    const y = BODY_TOP + (NOSE_TOP - BODY_TOP) * k;
    const r = BODY_R * Math.sqrt(1 - k * k * 0.98) * (1 - 0.25 * k * k);
    p.push(new THREE.Vector2(Math.max(0.001, r), y));
  }
  return p;
}

function bodyGeometry() {
  const g = new THREE.LatheGeometry(bodyProfile(), 64);
  // soot creeping up from the engine, as on a flown booster
  const pos = g.getAttribute("position");
  const colors = new Float32Array(pos.count * 3);
  const c = new THREE.Color();
  for (let i = 0; i < pos.count; i++) {
    const y = pos.getY(i);
    const ang = Math.atan2(pos.getZ(i), pos.getX(i));
    const streak = 0.5 + 0.5 * Math.sin(ang * 7) * Math.sin(ang * 3 + 1.3);
    const reach = SKIRT_Y + 2.2 + 2.6 * streak;
    const k = THREE.MathUtils.smoothstep(y, SKIRT_Y, reach);
    c.copy(SOOT).lerp(PAINT, k);
    colors.set([c.r, c.g, c.b], i * 3);
  }
  g.setAttribute("color", new THREE.BufferAttribute(colors, 3));
  return g;
}

function bellGeometry() {
  const p = [
    new THREE.Vector2(0.28, SKIRT_Y + 0.05),
    new THREE.Vector2(0.32, SKIRT_Y - 0.2),
    new THREE.Vector2(0.45, SKIRT_Y - 0.5),
    new THREE.Vector2(0.58, BELL_Y),
  ];
  return new THREE.LatheGeometry(p, 32);
}

/** A strut between two points, as a thin cylinder. */
function Strut({ a, b, r, material }: { a: THREE.Vector3; b: THREE.Vector3; r: number; material: THREE.Material }) {
  const { pos, quat, len } = useMemo(() => {
    const d = new THREE.Vector3().subVectors(b, a);
    const q = new THREE.Quaternion().setFromUnitVectors(new THREE.Vector3(0, 1, 0), d.clone().normalize());
    return { pos: a.clone().addScaledVector(d, 0.5), quat: q, len: d.length() };
  }, [a, b]);
  return (
    <mesh position={pos} quaternion={quat} material={material} castShadow>
      <cylinderGeometry args={[r, r * 0.8, len, 10]} />
    </mesh>
  );
}

interface RocketMaterials {
  body: THREE.MeshStandardMaterial;
  band: THREE.MeshStandardMaterial;
  metal: THREE.MeshStandardMaterial;
  bell: THREE.MeshStandardMaterial;
}

function useRocketMaterials(ghost: string | null): RocketMaterials {
  return useMemo(() => {
    const m = {
      body: new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.38, metalness: 0.05, envMapIntensity: 1.1 }),
      band: new THREE.MeshStandardMaterial({ color: "#16181c", roughness: 0.55, metalness: 0.2 }),
      metal: new THREE.MeshStandardMaterial({ color: "#6d7178", roughness: 0.35, metalness: 0.85 }),
      // the bell glows when the engine runs (emissive set per frame)
      bell: new THREE.MeshStandardMaterial({
        color: "#2b2d31",
        roughness: 0.45,
        metalness: 0.8,
        emissive: new THREE.Color("#ff7a2a"),
        emissiveIntensity: 0,
        side: THREE.DoubleSide,
      }),
    };
    if (ghost) for (const x of Object.values(m)) makeGhost(x, ghost);
    return m;
  }, [ghost]);
}

// legs are fixed geometry, so work out the points once
const LEGS = [0, 1, 2, 3].map((i) => {
  const a = (i * Math.PI) / 2 + Math.PI / 4;
  const dir = new THREE.Vector3(Math.cos(a), 0, Math.sin(a));
  const top = dir.clone().multiplyScalar(BODY_R * 0.95).setY(SKIRT_Y + 3.0);
  const foot = dir.clone().multiplyScalar(BODY_R + 2.6).setY(FOOT_Y + 0.25);
  const brace = dir.clone().multiplyScalar(BODY_R * 0.95).setY(SKIRT_Y + 0.4);
  const mid = top.clone().lerp(foot, 0.62);
  return { a, top, foot, brace, mid, pad: foot.clone().setY(FOOT_Y + 0.1) };
});

/** Drawn while the model loads, and kept if it never does. */
function CodeRocket({ power, ghost }: BodyProps) {
  const mats = useRocketMaterials(ghost);
  useFrame(() => {
    mats.bell.emissiveIntensity = power.current * 1.6;
  });
  const body = useMemo(bodyGeometry, []);
  const bell = useMemo(bellGeometry, []);
  const fins = [0, 1, 2, 3].map((i) => (i * Math.PI) / 2);

  return (
    <group>
      <mesh geometry={body} material={mats.body} castShadow />
      {/* interstage band and a thin stripe */}
      <mesh position={[0, BODY_TOP - 2.2, 0]} material={mats.band} castShadow>
        <cylinderGeometry args={[BODY_R * 1.012, BODY_R * 1.012, 2.0, 64, 1, true]} />
      </mesh>
      <mesh position={[0, SKIRT_Y + 3.9, 0]} material={mats.band}>
        <cylinderGeometry args={[BODY_R * 1.006, BODY_R * 1.006, 0.18, 64, 1, true]} />
      </mesh>
      <mesh geometry={bell} material={mats.bell} />

      {/* landing legs: a strut from the lower body out and down to a foot pad */}
      {LEGS.map((l) => (
        <group key={l.a}>
          <Strut a={l.top} b={l.foot} r={0.13} material={mats.metal} />
          <Strut a={l.brace} b={l.mid} r={0.07} material={mats.metal} />
          <mesh position={l.pad} material={mats.metal} castShadow>
            <cylinderGeometry args={[0.42, 0.5, 0.2, 16]} />
          </mesh>
        </group>
      ))}

      {/* grid fins near the top */}
      {fins.map((a) => (
        <group key={a} rotation={[0, a, 0]} position={[0, BODY_TOP - 0.7, 0]}>
          {/* a lattice: frame plus a few bars, so it reads as a grid fin and not a block */}
          {[-0.4, 0.4].map((dy) => (
            <mesh key={dy} position={[BODY_R + 0.45, dy, 0]} material={mats.metal}>
              <boxGeometry args={[0.85, 0.06, 0.06]} />
            </mesh>
          ))}
          {[0.08, 0.36, 0.64, 0.86].map((dx) => (
            <mesh key={dx} position={[BODY_R + dx, 0, 0]} material={mats.metal}>
              <boxGeometry args={[0.05, 0.86, 0.06]} />
            </mesh>
          ))}
          {[-0.2, 0, 0.2].map((dy) => (
            <mesh key={`h${dy}`} position={[BODY_R + 0.45, dy, 0]} material={mats.metal}>
              <boxGeometry args={[0.85, 0.03, 0.04]} />
            </mesh>
          ))}
        </group>
      ))}
    </group>
  );
}

interface BodyProps {
  /** engine power this frame, 0 to 1 */
  power: RefObject<number>;
  /** pilot colour when this rocket is a ghost, null for the solid one */
  ghost: string | null;
}

function ModelRocket({ power, ghost, onReady }: BodyProps & { onReady: () => void }) {
  const { scene } = useGLTF(MODEL, false, true); // meshopt, whose decoder is in the bundle
  const hot = useRef<THREE.MeshBasicMaterial>(null);
  const body = useMemo(() => {
    const copy = scene.clone(true);
    copy.traverse((o) => {
      const mesh = o as THREE.Mesh;
      if (!mesh.isMesh) return;
      const m = (mesh.material as THREE.MeshStandardMaterial).clone();
      // the paint is dark for a dusk scene, so lift it and let the sky reflect in it
      m.color.setScalar(1.9);
      m.metalness = 0.5;
      m.envMapIntensity = 1.6;
      if (ghost) makeGhost(m, ghost);
      mesh.material = m;
      mesh.castShadow = !ghost;
    });
    return copy;
  }, [scene, ghost]);
  useEffect(onReady, [onReady]);
  useFrame(() => {
    hot.current?.color.set("#ff8a3a").multiplyScalar(power.current * 5);
  });
  return (
    <group>
      <primitive object={body} />
      {/* the inside of the bell, lit when the engine runs */}
      <mesh position-y={MODEL_NOZZLE.y + 0.06} rotation-x={Math.PI / 2}>
        <circleGeometry args={[MODEL_NOZZLE.r * 0.88, 24]} />
        <meshBasicMaterial ref={hot} color="black" blending={THREE.AdditiveBlending} transparent depthWrite={false} />
      </mesh>
    </group>
  );
}

class Fallback extends Component<{ to: ReactNode; children: ReactNode }, { failed: boolean }> {
  state = { failed: false };
  static getDerivedStateFromError() {
    return { failed: true };
  }
  componentDidCatch(e: unknown) {
    console.warn("rocket model didn't load, using the built in one", e);
  }
  render() {
    return this.state.failed ? this.props.to : this.props.children;
  }
}

export function RocketBody({ onReady, ...body }: BodyProps & { onReady: () => void }) {
  const code = <CodeRocket {...body} />;
  return (
    <Fallback to={code}>
      <Suspense fallback={code}>
        <ModelRocket {...body} onReady={onReady} />
      </Suspense>
    </Fallback>
  );
}
