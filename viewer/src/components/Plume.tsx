// Exhaust smoke and ground dust. Each is one instanced draw call, and the vertex shader
// works out every puff by itself: it finds when the puff was born, looks up the logged
// state at that moment in a texture, and moves it on from there. Nothing runs per
// particle on the CPU, and the picture depends only on the replay time.

import { useFrame } from "@react-three/fiber";
import { useEffect, useMemo } from "react";
import * as THREE from "three";
import { clock } from "../lib/clock";
import type { Episode } from "../lib/replay";
import { puffTexture } from "../lib/textures";
import { DUST_HEIGHT, TRACK_DT, driftAt, packTrack } from "../lib/track";
import { KEY_DIR } from "./palette";

const VERTEX = /* glsl */ `
  attribute vec4 aRand;
  uniform sampler2D uPose, uMotion;
  uniform float uT, uLife, uDur, uDrift, uSize, uNozzle;
  varying vec2 vUv;
  varying vec2 vLight;
  varying float vAlpha, vHeat, vY;

  const float DT = ${TRACK_DT.toFixed(3)};

  float hash(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }

  // positions blend between steps; the throttle is held for the step, as in the log
  void track(float t, out vec4 pose, out vec4 motion) {
    float f = t / DT;
    int i = int(floor(f));
    int w = textureSize(uPose, 0).x;
    ivec2 a = ivec2(i % w, i / w);
    ivec2 b = ivec2((i + 1) % w, (i + 1) / w);
    float k = fract(f);
    vec4 p0 = texelFetch(uPose, a, 0);
    pose = mix(p0, texelFetch(uPose, b, 0), k);
    pose.w = p0.w;
    motion = mix(texelFetch(uMotion, a, 0), texelFetch(uMotion, b, 0), k);
  }

  void main() {
    vUv = uv; vLight = position.xy * 2.0; vAlpha = 0.0; vHeat = 0.0; vY = 0.0;
    gl_Position = vec4(2.0, 2.0, 2.0, 1.0); // off screen unless the puff is alive

    float turns = uT / uLife + aRand.x;
    float age = fract(turns) * uLife;
    float birth = uT - age;
    if (birth < 0.0 || birth > uDur) return;
    float life = floor(turns);
    float r1 = hash(vec2(aRand.y, life));
    float r2 = hash(vec2(aRand.z, life + 3.7));
    float r3 = hash(vec2(aRand.w, life + 9.1));
    float r4 = hash(vec2(aRand.y + 0.31, life + 5.3));

    vec4 pose, motion;
    track(birth, pose, motion);
    float power = pose.w;
    if (power <= 0.0) return; // engine off: no smoke, no dust

    // the same frame the flame uses: nozzle turned by the lean plus the gimbal
    float lean = pose.z;
    float aim = lean + motion.x;
    vec2 dir = vec2(-sin(aim), -cos(aim));
    vec2 nozzle = pose.xy + uNozzle * vec2(sin(lean), cos(lean)) * uSize;
    float ang = r2 * 6.2831853;
    float drag = 1.0 - exp(-age * 2.0);
    float fade = 1.0 - age / uLife;
    vec3 p;
    float size;

  #ifdef DUST
    float height = pose.y;
    float near = clamp(1.0 - height / ${DUST_HEIGHT.toFixed(1)}, 0.0, 1.0);
    float strength = power * pow(near, 1.5);
    if (r1 > strength * 2.2 || dir.y > -0.35) return;
    // a ring thrown outwards from the spot the exhaust is pointing at
    float x0 = nozzle.x + dir.x / -dir.y * nozzle.y;
    float speed = (9.0 + 15.0 * r3) * (0.45 + 0.9 * strength);
    float r = 2.6 + 0.12 * height + speed * drag;
    p = vec3(x0 + cos(ang) * r, 0.35 + (0.4 + 2.2 * r4 * strength) * (1.0 - exp(-age * 1.1)), sin(ang) * r);
    size = (1.6 + 5.5 * (1.0 - exp(-age * 1.2))) * (0.7 + 0.7 * r4);
    vAlpha = (0.08 + 0.26 * strength) * smoothstep(0.0, 0.12, age) * fade * fade;
    vHeat = exp(-age * 9.0) * strength * 0.5;
  #else
    if (r1 > power * 1.15) return; // fewer puffs at low throttle
    float flame = 4.0 + 16.0 * power;
    vec3 v = vec3(motion.zw * 0.35 + dir * (16.0 + 26.0 * power) * uSize, 0.0);
    v += vec3(cos(ang), 0.35 * (r4 - 0.5), sin(ang)) * (1.5 + 3.5 * r3) * uSize;
    p = vec3(nozzle + dir * flame * (0.45 + 0.35 * r4) * uSize, 0.0) + v * drag * 0.5;
    p.y += 0.7 * age;
    size = (1.3 + 7.5 * (1.0 - exp(-age * 0.75))) * (0.65 + 0.7 * r3) * uSize;
    // smoke that reaches the ground spreads along it
    float under = max(0.0, 0.8 - p.y);
    p.y += under;
    p.xz += vec2(cos(ang), sin(ang)) * under * 0.7;
    vAlpha = (0.05 + 0.15 * power) * smoothstep(0.0, 0.25, age) * pow(fade, 1.6);
    vHeat = exp(-age * 5.0) * power;
  #endif

    p.x += uDrift - motion.y; // carried by the logged wind since birth

    // face the camera, each puff turned by its own angle
    float spin = ang + (r3 - 0.5) * age * 0.6;
    vec2 q = mat2(cos(spin), sin(spin), -sin(spin), cos(spin)) * position.xy * size;
    vec3 right = vec3(viewMatrix[0][0], viewMatrix[1][0], viewMatrix[2][0]);
    vec3 up = vec3(viewMatrix[0][1], viewMatrix[1][1], viewMatrix[2][1]);
    vec3 world = p + right * q.x + up * q.y;
    vLight = q / size * 2.0;
    vY = world.y;
    vec4 mv = viewMatrix * vec4(world, 1.0);
    vAlpha *= smoothstep(3.0, 14.0, -mv.z); // don't fill the lens
    gl_Position = projectionMatrix * mv;
  }`;

const FRAGMENT = /* glsl */ `
  uniform sampler2D uMap;
  uniform vec3 uLit, uShade, uGlow, uSun;
  varying vec2 vUv;
  varying vec2 vLight;
  varying float vAlpha, vHeat, vY;
  void main() {
    // thins out where it meets the ground, so there's no hard line
    float a = texture2D(uMap, vUv).a * vAlpha * smoothstep(0.0, 1.2, vY);
    if (a < 0.003) discard;
    vec3 n = vec3(vLight, sqrt(max(0.0, 1.0 - dot(vLight, vLight))));
    float light = 0.5 + 0.5 * dot(normalize(n), uSun);
    gl_FragColor = vec4(mix(uShade, uLit, light) + uGlow * vHeat, a);
    #include <colorspace_fragment>
  }`;

function floatTexture(data: Float32Array, w: number, h: number) {
  const t = new THREE.DataTexture(data as Float32Array<ArrayBuffer>, w, h, THREE.RGBAFormat, THREE.FloatType);
  t.needsUpdate = true;
  return t;
}

interface PlumeProps {
  ep: Episode;
  kind: "smoke" | "dust";
  count: number;
  /** drawn size of the rocket (the side view enlarges it) */
  scale?: number;
  nozzleY: number;
}

export function Plume({ ep, kind, count, scale = 1, nozzleY }: PlumeProps) {
  const mesh = useMemo(() => {
    const quad = new THREE.PlaneGeometry(1, 1);
    const g = new THREE.InstancedBufferGeometry();
    g.index = quad.index;
    g.setAttribute("position", quad.getAttribute("position"));
    g.setAttribute("uv", quad.getAttribute("uv"));
    const rand = new Float32Array(count * 4);
    let s = kind === "dust" ? 91 : 17;
    for (let i = 0; i < rand.length; i++) {
      s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
      rand[i] = s / 4294967296;
    }
    for (let i = 0; i < count; i++) rand[i * 4] = (i + rand[i * 4]) / count; // even emission
    g.setAttribute("aRand", new THREE.InstancedBufferAttribute(rand, 4));
    g.instanceCount = count;
    const tr = packTrack(ep);
    const dust = kind === "dust";
    const mat = new THREE.ShaderMaterial({
      defines: dust ? { DUST: "" } : {},
      transparent: true,
      depthWrite: false,
      vertexShader: VERTEX,
      fragmentShader: FRAGMENT,
      uniforms: {
        uPose: { value: floatTexture(tr.pose, tr.width, tr.height) },
        uMotion: { value: floatTexture(tr.motion, tr.width, tr.height) },
        uMap: { value: puffTexture() },
        uT: { value: 0 },
        uLife: { value: dust ? 2.4 : 4.5 },
        uDur: { value: ep.duration },
        uDrift: { value: 0 },
        uSize: { value: 1 },
        uNozzle: { value: 1 },
        uLit: { value: new THREE.Color(dust ? "#d9b48c" : "#d8cdc6") },
        uShade: { value: new THREE.Color(dust ? "#6d543f" : "#575a6b") },
        uGlow: { value: new THREE.Color("#ff7a2a").multiplyScalar(2) },
        uSun: { value: new THREE.Vector3() },
      },
    });
    const m = new THREE.Mesh(g, mat);
    m.frustumCulled = false;
    m.renderOrder = 5;
    return m;
  }, [ep, kind, count]);

  useEffect(
    () => () => {
      const u = (mesh.material as THREE.ShaderMaterial).uniforms;
      for (const k of ["uPose", "uMotion", "uMap"]) u[k].value.dispose();
      mesh.geometry.dispose();
      (mesh.material as THREE.ShaderMaterial).dispose();
    },
    [mesh],
  );

  useFrame(({ camera }) => {
    const u = (mesh.material as THREE.ShaderMaterial).uniforms;
    u.uT.value = clock.time;
    u.uDrift.value = driftAt(ep, clock.time);
    u.uSize.value = scale;
    u.uNozzle.value = nozzleY;
    u.uSun.value.copy(KEY_DIR).transformDirection(camera.matrixWorldInverse);
  });

  return <primitive object={mesh} />;
}
