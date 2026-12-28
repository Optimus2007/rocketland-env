// Textures drawn in code with a 2D canvas: particles, pad markings and the plain ground
// that shows until the photo textures arrive (or if they never do).

import * as THREE from "three";

function canvas(size: number) {
  const c = document.createElement("canvas");
  c.width = c.height = size;
  return [c, c.getContext("2d")!] as const;
}

// small seeded random so textures look the same on every load
function rng(seed: number) {
  let s = seed >>> 0;
  return () => {
    s = (s * 1664525 + 1013904223) >>> 0;
    return s / 4294967296;
  };
}

/** Soft round dot for particles (dust, wind), white so the material colour tints it. */
export function softDot(): THREE.Texture {
  const [c, g] = canvas(64);
  const grad = g.createRadialGradient(32, 32, 0, 32, 32, 32);
  grad.addColorStop(0, "rgba(255,255,255,1)");
  grad.addColorStop(0.35, "rgba(255,255,255,0.55)");
  grad.addColorStop(1, "rgba(255,255,255,0)");
  g.fillStyle = grad;
  g.fillRect(0, 0, 64, 64);
  const t = new THREE.CanvasTexture(c);
  t.colorSpace = THREE.SRGBColorSpace;
  return t;
}

/** Tileable grain for the desert floor: blotches at a few sizes. */
export function groundTexture(): THREE.Texture {
  const size = 512;
  const [c, g] = canvas(size);
  g.fillStyle = "#6f6355";
  g.fillRect(0, 0, size, size);
  const r = rng(11);
  const blot = (n: number, rad: number, alpha: number, light: boolean) => {
    for (let i = 0; i < n; i++) {
      const x = r() * size;
      const y = r() * size;
      const rr = rad * (0.4 + r());
      const shade = light ? 255 : 0;
      // draw wrapped copies so the texture tiles without seams
      for (const dx of [-size, 0, size])
        for (const dy of [-size, 0, size]) {
          const grad = g.createRadialGradient(x + dx, y + dy, 0, x + dx, y + dy, rr);
          grad.addColorStop(0, `rgba(${shade},${shade},${shade},${alpha * r()})`);
          grad.addColorStop(1, `rgba(${shade},${shade},${shade},0)`);
          g.fillStyle = grad;
          g.fillRect(x + dx - rr, y + dy - rr, rr * 2, rr * 2);
        }
    }
  };
  blot(40, 90, 0.18, false);
  blot(40, 70, 0.12, true);
  blot(400, 10, 0.25, false);
  blot(300, 8, 0.2, true);
  // fine speckle
  const img = g.getImageData(0, 0, size, size);
  for (let i = 0; i < img.data.length; i += 4) {
    const n = (r() - 0.5) * 7;
    img.data[i] += n;
    img.data[i + 1] += n;
    img.data[i + 2] += n;
  }
  g.putImageData(img, 0, 0);
  const t = new THREE.CanvasTexture(c);
  t.wrapS = t.wrapT = THREE.RepeatWrapping;
  t.colorSpace = THREE.SRGBColorSpace;
  t.anisotropy = 8;
  return t;
}

/** A lumpy smoke puff, so particles don't look like round dots. Only alpha varies. */
export function puffTexture(): THREE.Texture {
  const size = 128;
  const [c, g] = canvas(size);
  const r = rng(23);
  const m = size / 2;
  for (let i = 0; i < 70; i++) {
    const a = r() * Math.PI * 2;
    const d = Math.sqrt(r()) * size * 0.27;
    const x = m + Math.cos(a) * d;
    const y = m + Math.sin(a) * d;
    const rad = Math.min(size * (0.08 + r() * 0.16), m - d - 1);
    const grad = g.createRadialGradient(x, y, 0, x, y, rad);
    grad.addColorStop(0, "rgba(255,255,255,0.2)");
    grad.addColorStop(1, "rgba(255,255,255,0)");
    g.fillStyle = grad;
    g.fillRect(0, 0, size, size);
  }
  const t = new THREE.CanvasTexture(c);
  t.colorSpace = THREE.SRGBColorSpace;
  return t;
}

/** One concrete slab with a joint around it; tiles into the apron. Uses the photo if it's there. */
export function slabTexture(photo: THREE.Texture | null): THREE.Texture {
  const size = 512;
  const [c, g] = canvas(size);
  g.fillStyle = "#45423e";
  g.fillRect(0, 0, size, size);
  if (photo?.image) g.drawImage(photo.image as CanvasImageSource, 0, 0, size, size);
  g.strokeStyle = "rgba(18,16,14,0.7)";
  g.lineWidth = 5;
  g.strokeRect(0, 0, size, size);
  const t = new THREE.CanvasTexture(c);
  t.wrapS = t.wrapT = THREE.RepeatWrapping;
  t.colorSpace = THREE.SRGBColorSpace;
  t.anisotropy = 8;
  return t;
}

/** Where the yellow ring's centre line sits, as a fraction of the marking's radius. */
export const RING = 0.92;

/**
 * Painted pad markings on a clear background. The yellow ring is the landing limit, so its
 * place matters: Ground scales this texture until the ring is exactly on it.
 */
export function padMarkings(size: number): THREE.Texture {
  const [c, g] = canvas(size);
  const m = size / 2;
  const u = size / 1024;
  const white = "rgba(236,234,226,0.9)";
  const ring = (rad: number, w: number, color: string, dash: number[] = []) => {
    g.strokeStyle = color;
    g.lineWidth = w * u;
    g.setLineDash(dash.map((d) => d * u));
    g.beginPath();
    g.arc(m, m, rad * m, 0, Math.PI * 2);
    g.stroke();
    g.setLineDash([]);
  };
  // hazard blocks outside the limit
  for (let i = 0; i < 48; i++) {
    const a = (i / 48) * Math.PI * 2;
    g.fillStyle = i % 2 ? "rgba(24,22,20,0.85)" : "#d9a32f";
    g.beginPath();
    g.arc(m, m, m * 0.995, a, a + Math.PI / 24);
    g.arc(m, m, m * 0.955, a + Math.PI / 24, a, true);
    g.fill();
  }
  ring(RING, 20, "#f0b93a");
  ring(0.56, 7, white, [46, 26]);
  ring(0.3, 9, white);
  // centre lines, broken where the H goes
  g.fillStyle = white;
  for (let i = 0; i < 4; i++) {
    g.save();
    g.translate(m, m);
    g.rotate((i * Math.PI) / 2);
    g.fillRect(-4 * u, 0.33 * m, 8 * u, 0.2 * m);
    // arrow heads pointing in
    g.beginPath();
    g.moveTo(0, 0.62 * m);
    g.lineTo(-0.055 * m, 0.72 * m);
    g.lineTo(0.055 * m, 0.72 * m);
    g.fill();
    g.restore();
  }
  const w = 0.055 * m;
  const h = 0.32 * m;
  const dx = 0.1 * m;
  g.fillRect(m - dx - w / 2, m - h / 2, w, h);
  g.fillRect(m + dx - w / 2, m - h / 2, w, h);
  g.fillRect(m - dx, m - w / 2, dx * 2, w);
  g.font = `700 ${0.085 * m}px system-ui, sans-serif`;
  g.textAlign = "center";
  g.textBaseline = "middle";
  g.fillText("RL 01", m + 0.42 * m, m + 0.66 * m);
  // worn paint: rub small holes in it
  const r = rng(5);
  g.globalCompositeOperation = "destination-out";
  for (let i = 0; i < 2600; i++) {
    g.fillStyle = `rgba(0,0,0,${0.35 * r()})`;
    g.beginPath();
    g.arc(r() * size, r() * size, (0.5 + r() * 3.5) * u, 0, Math.PI * 2);
    g.fill();
  }
  const t = new THREE.CanvasTexture(c);
  t.colorSpace = THREE.SRGBColorSpace;
  t.anisotropy = 8;
  return t;
}

/** Numbered disc in a pilot's colour, floated over each rocket in ghost mode. */
export function badgeTexture(n: number, color: string): THREE.Texture {
  const [c, g] = canvas(64);
  g.fillStyle = color;
  g.beginPath();
  g.arc(32, 32, 29, 0, Math.PI * 2);
  g.fill();
  g.fillStyle = "#10131a";
  g.font = "700 40px system-ui, sans-serif";
  g.textAlign = "center";
  g.textBaseline = "middle";
  g.fillText(String(n), 32, 35);
  const t = new THREE.CanvasTexture(c);
  t.colorSpace = THREE.SRGBColorSpace;
  return t;
}
