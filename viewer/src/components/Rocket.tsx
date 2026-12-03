// The rocket, built from primitives so there are no model files to load.
// Origin is the bottom of the legs, which is the point the sim calls z.

import { useMemo } from "react";
import * as THREE from "three";

export const BODY_H = 11;
export const BODY_R = 0.85;
const NOSE_H = 3;
const LEG_Y = 1.1; // body starts this high above the feet

interface Props {
  /** one material for every part, used for the see-through prediction ghost */
  material?: THREE.Material;
  castShadow?: boolean;
}

export function RocketBody({ material, castShadow = true }: Props) {
  const mats = useMemo(() => {
    if (material) return { body: material, band: material, leg: material, nose: material };
    return {
      body: new THREE.MeshStandardMaterial({ color: "#eceae4", roughness: 0.45, metalness: 0.15 }),
      band: new THREE.MeshStandardMaterial({ color: "#26272b", roughness: 0.6 }),
      leg: new THREE.MeshStandardMaterial({ color: "#3a3c42", roughness: 0.5, metalness: 0.4 }),
      nose: new THREE.MeshStandardMaterial({ color: "#d9d6cf", roughness: 0.4, metalness: 0.1 }),
    };
  }, [material]);

  const shadow = castShadow && !material;
  const legs = [0, 1, 2, 3].map((i) => (i * Math.PI) / 2 + Math.PI / 4);

  return (
    <group>
      {/* main body */}
      <mesh position={[0, LEG_Y + BODY_H / 2, 0]} material={mats.body} castShadow={shadow}>
        <cylinderGeometry args={[BODY_R, BODY_R, BODY_H, 24]} />
      </mesh>
      {/* interstage band and engine section */}
      <mesh position={[0, LEG_Y + BODY_H * 0.72, 0]} material={mats.band} castShadow={shadow}>
        <cylinderGeometry args={[BODY_R * 1.01, BODY_R * 1.01, 1.0, 24]} />
      </mesh>
      <mesh position={[0, LEG_Y + 0.45, 0]} material={mats.band} castShadow={shadow}>
        <cylinderGeometry args={[BODY_R * 1.01, BODY_R * 1.08, 0.9, 24]} />
      </mesh>
      {/* nose */}
      <mesh position={[0, LEG_Y + BODY_H + NOSE_H / 2, 0]} material={mats.nose} castShadow={shadow}>
        <coneGeometry args={[BODY_R, NOSE_H, 24]} />
      </mesh>
      {/* engine bell */}
      <mesh position={[0, LEG_Y - 0.35, 0]} material={mats.leg}>
        <cylinderGeometry args={[0.35, 0.6, 0.7, 16, 1, true]} />
      </mesh>
      {/* four landing legs */}
      {legs.map((a) => (
        <group key={a} rotation={[0, a, 0]}>
          {/* strut from the body (x = BODY_R, y = 3.2) down to the foot (x = BODY_R + 2.05, y = 0.1) */}
          <mesh
            position={[BODY_R + 1.02, 1.65, 0]}
            rotation={[0, 0, Math.atan2(2.05, 3.1)]}
            material={mats.leg}
            castShadow={shadow}
          >
            <boxGeometry args={[0.2, 3.72, 0.2]} />
          </mesh>
          <mesh position={[BODY_R + 2.05, 0.06, 0]} material={mats.leg} castShadow={shadow}>
            <boxGeometry args={[0.7, 0.12, 0.5]} />
          </mesh>
        </group>
      ))}
      {/* grid fins near the top */}
      {legs.map((a) => (
        <mesh
          key={`fin${a}`}
          position={[Math.cos(a) * (BODY_R + 0.35), LEG_Y + BODY_H * 0.9, Math.sin(-a) * (BODY_R + 0.35)]}
          rotation={[0, a, 0]}
          material={mats.band}
        >
          <boxGeometry args={[0.7, 0.8, 0.08]} />
        </mesh>
      ))}
    </group>
  );
}

export const NOZZLE_Y = LEG_Y - 0.7;
