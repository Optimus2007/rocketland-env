// Normal or low quality. Phones start on low; a choice made with the button is remembered.

export type Quality = "normal" | "low";

const KEY = "rocketland-quality";

export function isPhone(): boolean {
  const small = Math.min(screen.width, screen.height) <= 820;
  return small && matchMedia("(pointer: coarse)").matches;
}

export function initialQuality(): Quality {
  try {
    const saved = localStorage.getItem(KEY);
    if (saved === "normal" || saved === "low") return saved;
  } catch {
    // storage can be blocked, which is fine
  }
  return isPhone() ? "low" : "normal";
}

export function saveQuality(q: Quality) {
  try {
    localStorage.setItem(KEY, q);
  } catch {
    // not remembered, still applied
  }
}

export const SETTINGS = {
  normal: { smoke: 700, dust: 600, motes: 1400, dpr: [1, 2] as [number, number], msaa: 4, shadows: true, bloom: true, normals: true },
  low: { smoke: 220, dust: 200, motes: 400, dpr: [1, 1.25] as [number, number], msaa: 0, shadows: false, bloom: false, normals: false },
};
