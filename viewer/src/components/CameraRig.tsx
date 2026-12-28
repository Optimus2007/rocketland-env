// All camera modes. The camera reads the logged state and moves around it.

import { OrbitControls } from "@react-three/drei";
import { useFrame, useThree } from "@react-three/fiber";
import { useEffect, useRef } from "react";
import * as THREE from "three";
import { clock } from "../lib/clock";
import { type Bounds, type Episode, sampleAt } from "../lib/replay";
import { shotAt } from "../lib/shots";
import { ROCKET_H } from "./Rocket";

export type CameraMode = "chase" | "side" | "pad" | "orbit" | "cinematic";

const DEG = Math.PI / 180;

export function CameraRig({ ep, mode, box }: { ep: Episode; mode: CameraMode; box: Bounds }) {
  const { camera, size } = useThree();
  const look = useRef(new THREE.Vector3());
  const controls = useRef<React.ComponentRef<typeof OrbitControls>>(null);
  const lastRocket = useRef(new THREE.Vector3());
  const crashT = ep.result?.outcome === "crash" ? (ep.result.touchdown?.t ?? ep.duration) : null;

  // jump instead of gliding when the mode or episode changes, or when scrubbing
  const snap = useRef(true);
  const lastT = useRef(0);
  useEffect(() => {
    snap.current = true;
  }, [mode, ep]);

  // the camera jolts when the rocket hits the ground hard
  const shake = (cam: THREE.Camera) => {
    if (crashT === null) return;
    const age = clock.time - crashT;
    if (age <= 0 || age >= 0.7) return;
    const amp = 1.2 * (1 - age / 0.7);
    cam.position.x += (Math.random() - 0.5) * amp;
    cam.position.y += (Math.random() - 0.5) * amp;
  };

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

    if (mode === "cinematic") {
      // no easing here: the shot list already says where to be at this exact moment
      const shot = shotAt(ep, clock.time);
      cam.position.set(...shot.position);
      look.current.set(...shot.look);
      shake(cam);
      if (Math.abs(cam.fov - shot.fov) > 0.001) {
        cam.fov = shot.fov;
        cam.updateProjectionMatrix();
      }
      cam.lookAt(look.current);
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

    shake(cam);
    if (Math.abs(cam.fov - fov) > 0.01) {
      cam.fov = snap.current ? fov : cam.fov + (fov - cam.fov) * k;
      cam.updateProjectionMatrix();
    }
    cam.lookAt(look.current);
    snap.current = false;
  });

  return mode === "orbit" ? <OrbitControls ref={controls} makeDefault enableDamping={false} /> : null;
}
