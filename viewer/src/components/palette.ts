import * as THREE from "three";

// low sun just above the horizon, behind and to the left
export const SUN_DIR = new THREE.Vector3(-0.75, 0.09, -0.65).normalize();
// the light on the rocket comes from the camera's side, so we see it lit rather than as a
// silhouette; the sunset behind still gives it a warm rim
export const KEY_DIR = new THREE.Vector3(-0.55, 0.42, 0.72).normalize();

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
