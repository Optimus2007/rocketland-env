// Textures drawn in code with a 2D canvas, so the site loads no image files.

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

/** Concrete landing pad seen from above: ring, H, scorch mark and panel joints. */
export function padTexture(): THREE.Texture {
  const size = 1024;
  const [c, g] = canvas(size);
  const m = size / 2;
  const r = rng(5);
  g.fillStyle = "#8a8780";
  g.fillRect(0, 0, size, size);
  // concrete panels
  g.strokeStyle = "rgba(40,38,35,0.35)";
  g.lineWidth = 3;
  for (let i = 0; i <= 8; i++) {
    g.beginPath();
    g.moveTo((i * size) / 8, 0);
    g.lineTo((i * size) / 8, size);
    g.moveTo(0, (i * size) / 8);
    g.lineTo(size, (i * size) / 8);
    g.stroke();
  }
  // stains
  for (let i = 0; i < 300; i++) {
    const x = r() * size;
    const y = r() * size;
    const rr = 4 + r() * 30;
    g.fillStyle = `rgba(30,28,25,${0.04 * r()})`;
    g.beginPath();
    g.arc(x, y, rr, 0, Math.PI * 2);
    g.fill();
  }
  // scorch in the middle from earlier landings
  const scorch = g.createRadialGradient(m, m, 0, m, m, size * 0.33);
  scorch.addColorStop(0, "rgba(25,22,20,0.75)");
  scorch.addColorStop(0.6, "rgba(25,22,20,0.25)");
  scorch.addColorStop(1, "rgba(25,22,20,0)");
  g.fillStyle = scorch;
  g.fillRect(0, 0, size, size);
  // yellow ring
  g.strokeStyle = "#e9b53b";
  g.lineWidth = size * 0.03;
  g.beginPath();
  g.arc(m, m, size * 0.46, 0, Math.PI * 2);
  g.stroke();
  // white H
  g.fillStyle = "rgba(240,240,236,0.92)";
  const w = size * 0.06;
  const h = size * 0.36;
  g.fillRect(m - size * 0.14 - w / 2, m - h / 2, w, h);
  g.fillRect(m + size * 0.14 - w / 2, m - h / 2, w, h);
  g.fillRect(m - size * 0.14, m - w / 2, size * 0.28, w);
  const t = new THREE.CanvasTexture(c);
  t.colorSpace = THREE.SRGBColorSpace;
  t.anisotropy = 8;
  return t;
}
