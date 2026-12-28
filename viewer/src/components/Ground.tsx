// Desert floor, concrete apron, painted pad and the burn mark the engine leaves on it.

import { useFrame } from "@react-three/fiber";
import { useEffect, useMemo, useState } from "react";
import * as THREE from "three";
import { clock } from "../lib/clock";
import type { Episode } from "../lib/replay";
import { RING, groundTexture, padMarkings, slabTexture } from "../lib/textures";
import { MAX_SCORCH, scorchMarks } from "../lib/track";

const loader = new THREE.TextureLoader();
const cache = new Map<string, Promise<THREE.Texture | null>>();

/** A photo texture once it has loaded, null before that or if it can't be loaded. */
function usePhoto(file: string | null, color: boolean): THREE.Texture | null {
  const [tex, setTex] = useState<THREE.Texture | null>(null);
  useEffect(() => {
    if (!file) return setTex(null);
    let live = true;
    if (!cache.has(file))
      cache.set(
        file,
        loader.loadAsync(`textures/${file}`).then(
          (t) => {
            t.wrapS = t.wrapT = THREE.RepeatWrapping;
            t.anisotropy = 8;
            if (color) t.colorSpace = THREE.SRGBColorSpace;
            return t;
          },
          () => null,
        ),
      );
    cache.get(file)?.then((t) => live && setTex(t));
    return () => {
      live = false;
    };
  }, [file, color]);
  return tex;
}

const SIZE = 30000;
const TILE = 24; // m, close to the real size of the aerial photo

/**
 * The same photo laid down at three sizes. Close up you see stones, from a few hundred
 * metres the middle size, from high up the largest, so the ground always has detail that
 * grows as the rocket comes down.
 */
function terrainMaterial(color: THREE.Texture, normal: THREE.Texture | null) {
  const map = color.clone();
  map.repeat.set(SIZE / TILE, SIZE / TILE);
  const normalMap = normal?.clone() ?? null;
  normalMap?.repeat.set(SIZE / TILE, SIZE / TILE);
  const m = new THREE.MeshStandardMaterial({ map, normalMap, color: "#d8c4ae", roughness: 1 });
  m.onBeforeCompile = (s) => {
    s.fragmentShader = s.fragmentShader.replace(
      "#include <map_fragment>",
      /* glsl */ `
      vec2 g = vMapUv;
      vec3 mean = textureLod(map, vec2(0.5), 10.0).rgb;
      float far = length(vViewPosition);
      vec3 near1 = texture2D(map, g).rgb / mean;
      vec3 mid1 = texture2D(map, mat2(0.8, 0.6, -0.6, 0.8) * g / 5.3).rgb / mean;
      vec3 big1 = texture2D(map, mat2(0.28, 0.96, -0.96, 0.28) * g / 31.0).rgb / mean;
      vec3 land = mean * mix(near1, vec3(1.0), smoothstep(60.0, 500.0, far));
      land *= mix(vec3(1.0), mid1, 0.75);
      land *= mix(vec3(1.0), big1, 0.8);
      land = mix(vec3(dot(land, vec3(0.3, 0.6, 0.1))), land, 0.6); // the photo is redder than this desert
      diffuseColor.rgb *= land;`,
    );
  };
  return m;
}

export function Ground({ ep, nozzleY, normals }: { ep: Episode; nozzleY: number; normals: boolean }) {
  const color = usePhoto("ground_color.webp", true);
  const normal = usePhoto(normals ? "ground_normal.webp" : null, false);
  const concrete = usePhoto("concrete_color.webp", true);
  const concreteN = usePhoto(normals ? "concrete_normal.webp" : null, false);

  const land = useMemo(() => {
    if (color) return terrainMaterial(color, normal);
    const map = groundTexture();
    map.repeat.set(140, 140);
    return new THREE.MeshStandardMaterial({ map, color: "#9a8a78", roughness: 1 });
  }, [color, normal]);

  // the marking's yellow ring is the landing limit, so size the pad to put it there
  const pad = ep.padRadius / RING;
  const apron = pad * 3.2;
  const slabs = useMemo(() => {
    const map = slabTexture(concrete);
    map.repeat.set((apron * 2) / 5, (apron * 2) / 5);
    const normalMap = concreteN?.clone() ?? null;
    normalMap?.repeat.copy(map.repeat);
    return new THREE.MeshStandardMaterial({ map, normalMap, color: new THREE.Color("#fff4e6").multiplyScalar(1.3), roughness: 0.9 });
  }, [concrete, concreteN, apron]);
  const deck = useMemo(() => {
    // a lighter pour with the same slab size
    const m = slabs.clone();
    m.color.multiplyScalar(1.7);
    for (const k of ["map", "normalMap"] as const) {
      const t = slabs[k]?.clone() ?? null;
      t?.repeat.set((pad * 2) / 5, (pad * 2) / 5);
      m[k] = t;
    }
    return m;
  }, [slabs, pad]);
  const paint = useMemo(() => padMarkings(normals ? 2048 : 1024), [normals]);
  const lights = useMemo(() => [...Array(12)].map((_, i) => (i / 12) * Math.PI * 2), []);
  const lamp = useMemo(() => new THREE.Color("#ffb347").multiplyScalar(6), []);

  return (
    <group>
      <mesh rotation-x={-Math.PI / 2} receiveShadow material={land}>
        <planeGeometry args={[SIZE, SIZE]} />
      </mesh>
      <mesh rotation-x={-Math.PI / 2} position-y={0.02} receiveShadow material={slabs}>
        <circleGeometry args={[apron, 64]} />
      </mesh>
      <mesh rotation-x={-Math.PI / 2} position-y={0.04} receiveShadow material={deck}>
        <circleGeometry args={[pad, 96]} />
      </mesh>
      <mesh rotation-x={-Math.PI / 2} position-y={0.05} receiveShadow renderOrder={1}>
        <circleGeometry args={[pad, 96]} />
        <meshStandardMaterial map={paint} transparent roughness={0.8} depthWrite={false} polygonOffset polygonOffsetFactor={-2} polygonOffsetUnits={-2} />
      </mesh>
      <ScorchMark ep={ep} nozzleY={nozzleY} />
      {/* edge lights, bright enough to bloom */}
      {lights.map((a) => (
        <mesh key={a} position={[Math.cos(a) * (pad + 1.6), 0.25, Math.sin(a) * (pad + 1.6)]}>
          <sphereGeometry args={[0.22, 12, 8]} />
          <meshBasicMaterial color={lamp} toneMapped={false} />
        </mesh>
      ))}
    </group>
  );
}

/** Soot that builds up under the exhaust, from the burn worked out in lib/track.ts. */
function ScorchMark({ ep, nozzleY }: { ep: Episode; nozzleY: number }) {
  const mark = useMemo(() => {
    const marks = scorchMarks(ep, nozzleY);
    if (marks.length === 0) return null;
    const pos = [...Array(MAX_SCORCH)].map((_, i) => {
      const m = marks[i];
      return m ? new THREE.Vector4(m.x, m.radius, m.t0, m.t1) : new THREE.Vector4(0, 1, 1e9, 2e9);
    });
    const heat = [...Array(MAX_SCORCH)].map((_, i) => marks[i]?.heat ?? 0);
    const x0 = Math.min(...marks.map((m) => m.x - m.radius * 3));
    const x1 = Math.max(...marks.map((m) => m.x + m.radius * 3));
    const depth = 6 * Math.max(...marks.map((m) => m.radius));
    const mat = new THREE.ShaderMaterial({
      transparent: true,
      depthWrite: false,
      polygonOffset: true,
      polygonOffsetFactor: -4,
      polygonOffsetUnits: -4,
      uniforms: { uT: { value: 0 }, uMark: { value: pos }, uHeat: { value: heat } },
      vertexShader: /* glsl */ `
        varying vec2 vP;
        void main() {
          vec4 w = modelMatrix * vec4(position, 1.0);
          vP = w.xz;
          gl_Position = projectionMatrix * viewMatrix * w;
        }`,
      fragmentShader: /* glsl */ `
        uniform float uT;
        uniform vec4 uMark[${MAX_SCORCH}];
        uniform float uHeat[${MAX_SCORCH}];
        varying vec2 vP;
        float hash(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }
        float noise(vec2 p) {
          vec2 i = floor(p), f = fract(p), u = f * f * (3.0 - 2.0 * f);
          return mix(mix(hash(i), hash(i + vec2(1, 0)), u.x), mix(hash(i + vec2(0, 1)), hash(i + vec2(1, 1)), u.x), u.y);
        }
        void main() {
          float burn = 0.0;
          for (int i = 0; i < ${MAX_SCORCH}; i++) {
            vec4 m = uMark[i];
            vec2 d = vP - vec2(m.x, 0.0);
            float r = length(d) / m.y;
            // streaks thrown outwards
            float ray = noise(vec2(atan(d.y, d.x) * 5.0, float(i))) * 0.5 + 0.75;
            burn += uHeat[i] * clamp((uT - m.z) / (m.w - m.z), 0.0, 1.0) * exp(-r * r / (ray * ray));
          }
          burn *= 0.75 + 0.5 * noise(vP * 1.7);
          gl_FragColor = vec4(vec3(0.012, 0.010, 0.009), 0.9 * (1.0 - exp(-burn * 3.2)));
          #include <colorspace_fragment>
        }`,
    });
    return { mat, x: (x0 + x1) / 2, w: x1 - x0, depth };
  }, [ep, nozzleY]);

  useFrame(() => {
    if (mark) mark.mat.uniforms.uT.value = clock.time;
  });
  if (!mark) return null;
  return (
    <mesh rotation-x={-Math.PI / 2} position={[mark.x, 0.07, 0]} material={mark.mat} renderOrder={2}>
      <planeGeometry args={[mark.w, mark.depth]} />
    </mesh>
  );
}
