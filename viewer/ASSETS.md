# Assets

Everything here is CC0 (public domain dedication), so it's free to use commercially and
needs no credit. The sources are listed anyway.

| File | Size | Source | Author | License |
|---|---|---|---|---|
| `public/models/rocket.glb` | 91 KB | [Mini rocket](https://opengameart.org/content/mini-rocket), OpenGameArt | David W CG, who notes the textures are their own or from ambientCG (CC0) | CC0 |
| `public/textures/ground_color.webp`, `ground_normal.webp` | 397 KB | [Aerial Ground Rock](https://polyhaven.com/a/aerial_ground_rock), Poly Haven | Rob Tuytel | [CC0](https://polyhaven.com/license) |
| `public/textures/concrete_color.webp`, `concrete_normal.webp` | 96 KB | [Concrete Floor Worn 001](https://polyhaven.com/a/concrete_floor_worn_001), Poly Haven | Dimitrios Savva, Rico Cilliers | [CC0](https://polyhaven.com/license) |

Total: about 0.6 MB.

## What was changed

* **rocket.glb**: turned nose up, feet moved to y = 0 and scaled to 16.2 m, the height of the
  rocket built in code. That puts the engine bell's exit at y = 1.00 m, which is
  `MODEL_NOZZLE` in `src/components/Rocket.tsx`. Geometry is packed with meshopt and the
  textures are WebP.
* **textures**: the 1K JPG downloads, converted to WebP.

Smoke, dust, pad markings, sky and the fallback rocket are made in code.
