# Asset Credits & Attribution

This project uses the following third-party assets (when placed into `assets/raw/` and processed via `npm run assets`), along with procedural placeholder geometry by default.

## Active Default Assets
- **Car Model (current status: procedural placeholder):** Clean white wedge coupe placeholder with black glass canopy, dark lower trim, emissive red rear light bar, and 4 independent wheels. No external `.glb` is currently bundled in `assets/raw/`.
- **Environment Lighting (current status: procedural):** Three.js `RoomEnvironment` PMREM studio reflections.
- **Surfaces & Track:** Procedural HTML5 canvas roughness/albedo/bump maps generated at runtime in `viewer/src/textures.ts`.

## Planned External Assets (for `assets/raw/`)
- **Tesla Roadster 2.0** — by Michael (`@gmmichaelonearth`)
  - License: **CC Attribution (CC BY)**
  - Expected source path: `assets/raw/car.glb`
  - Note: Attribution must remain visible in the viewer corner whenever this model is used.
- **Free Low Poly Vehicles Pack** — by `rgsdev`
  - License: **CC0 (Public Domain)**
  - Optional background/comparison fleet meshes.
- **Moon Lab HDR** — via Poly Haven
  - License: **CC0 (Public Domain)**
  - Optional HDRI environment map for enhanced clearcoat reflections.

## Processing Pipeline
Run `npm run assets` at the repository root to normalize `assets/raw/car.glb` to metres, Y-up, +Z-forward, center-of-mass origin, separated wheel nodes, and LODs (~60k, ~12k, ~2k triangles) exported into `viewer/public/models/`.
