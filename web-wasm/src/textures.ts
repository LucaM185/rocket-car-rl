import * as THREE from "three";

/** Seeded deterministic PRNG for procedural textures. */
function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Smooth 2D value noise tiled seamlessly over [0, period). */
function createTileableNoise(size: number, grid: number, seed: number): Float32Array {
  const rng = mulberry32(seed);
  const lattice = new Float32Array(grid * grid);
  for (let i = 0; i < lattice.length; i++) lattice[i] = rng();

  const out = new Float32Array(size * size);
  const sample = (gx: number, gy: number) => {
    const x = ((gx % grid) + grid) % grid;
    const y = ((gy % grid) + grid) % grid;
    return lattice[y * grid + x];
  };

  for (let y = 0; y < size; y++) {
    const v = (y / size) * grid;
    const y0 = Math.floor(v);
    const ty = v - y0;
    const sy = ty * ty * (3 - 2 * ty);
    for (let x = 0; x < size; x++) {
      const u = (x / size) * grid;
      const x0 = Math.floor(u);
      const tx = u - x0;
      const sx = tx * tx * (3 - 2 * tx);
      const n00 = sample(x0, y0);
      const n10 = sample(x0 + 1, y0);
      const n01 = sample(x0, y0 + 1);
      const n11 = sample(x0 + 1, y0 + 1);
      const nx0 = n00 + (n10 - n00) * sx;
      const nx1 = n01 + (n11 - n01) * sx;
      out[y * size + x] = nx0 + (nx1 - nx0) * sy;
    }
  }
  return out;
}

export interface SlabTextures {
  map: THREE.CanvasTexture;
  roughnessMap: THREE.CanvasTexture;
  bumpMap: THREE.CanvasTexture;
}

let cachedSlabTex: SlabTextures | null = null;
let cachedTrackTex: { map: THREE.CanvasTexture; roughnessMap: THREE.CanvasTexture } | null = null;
let cachedPoolTex: THREE.CanvasTexture | null = null;
let cachedGlowTex: THREE.CanvasTexture | null = null;
let cachedShadowTex: THREE.CanvasTexture | null = null;

/** Matte dark slate-blue concrete/composite slab with multi-octave roughness variation (no obvious tiling). */
export function createSlateSlabTextures(): SlabTextures {
  if (cachedSlabTex) return cachedSlabTex;
  const size = 256;
  const n1 = createTileableNoise(size, 6, 101);
  const n2 = createTileableNoise(size, 16, 202);
  const n3 = createTileableNoise(size, 42, 303);
  const rng = mulberry32(404);

  const albedoCanvas = document.createElement("canvas");
  albedoCanvas.width = size;
  albedoCanvas.height = size;
  const aCtx = albedoCanvas.getContext("2d")!;
  const aImg = aCtx.createImageData(size, size);

  const roughCanvas = document.createElement("canvas");
  roughCanvas.width = size;
  roughCanvas.height = size;
  const rCtx = roughCanvas.getContext("2d")!;
  const rImg = rCtx.createImageData(size, size);

  const bumpCanvas = document.createElement("canvas");
  bumpCanvas.width = size;
  bumpCanvas.height = size;
  const bCtx = bumpCanvas.getContext("2d")!;
  const bImg = bCtx.createImageData(size, size);

  for (let i = 0; i < size * size; i++) {
    const fbm = n1[i] * 0.56 + n2[i] * 0.28 + n3[i] * 0.16;
    const micro = (rng() - 0.5) * 0.04;
    const h = Math.max(0, Math.min(1, fbm + micro));

    // Matte dark slate-blue base (#1d2635 -> #2c384b range)
    const idx = i * 4;
    aImg.data[idx] = Math.round(25 + h * 19);
    aImg.data[idx + 1] = Math.round(33 + h * 23);
    aImg.data[idx + 2] = Math.round(47 + h * 29);
    aImg.data[idx + 3] = 255;

    // Roughness variation (0.68 to 0.95 — subtle broad sheen patches, never mirror-like)
    const rough = Math.round((0.68 + (1 - h) * 0.27) * 255);
    rImg.data[idx] = rough;
    rImg.data[idx + 1] = rough;
    rImg.data[idx + 2] = rough;
    rImg.data[idx + 3] = 255;

    const bump = Math.round(h * 255);
    bImg.data[idx] = bump;
    bImg.data[idx + 1] = bump;
    bImg.data[idx + 2] = bump;
    bImg.data[idx + 3] = 255;
  }

  aCtx.putImageData(aImg, 0, 0);
  rCtx.putImageData(rImg, 0, 0);
  bCtx.putImageData(bImg, 0, 0);

  // Subtle scuff streaks (very faint, breaks up uniformity)
  aCtx.strokeStyle = "rgba(180, 198, 224, 0.025)";
  aCtx.lineWidth = 2;
  for (let i = 0; i < 18; i++) {
    const x = rng() * size;
    const y = rng() * size;
    const len = 40 + rng() * 140;
    const ang = rng() * Math.PI * 2;
    aCtx.beginPath();
    aCtx.moveTo(x, y);
    aCtx.lineTo(x + Math.cos(ang) * len, y + Math.sin(ang) * len);
    aCtx.stroke();
  }

  const configure = (canvas: HTMLCanvasElement, isColor: boolean) => {
    const tex = new THREE.CanvasTexture(canvas);
    tex.wrapS = THREE.RepeatWrapping;
    tex.wrapT = THREE.RepeatWrapping;
    tex.anisotropy = 8;
    if (isColor) tex.colorSpace = THREE.SRGBColorSpace;
    tex.needsUpdate = true;
    return tex;
  };

  cachedSlabTex = {
    map: configure(albedoCanvas, true),
    roughnessMap: configure(roughCanvas, false),
    bumpMap: configure(bumpCanvas, false),
  };
  return cachedSlabTex;
}

/** Pale grey curved track ribbon with crisp dashed center line & faint longitudinal wear. */
export function createCurvedTrackTextures(): { map: THREE.CanvasTexture; roughnessMap: THREE.CanvasTexture } {
  if (cachedTrackTex) return cachedTrackTex;
  const w = 256;
  const h = 256;
  const n1 = createTileableNoise(w, 12, 505);
  const rng = mulberry32(606);

  const canvas = document.createElement("canvas");
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext("2d")!;
  const img = ctx.createImageData(w, h);

  const rCanvas = document.createElement("canvas");
  rCanvas.width = w;
  rCanvas.height = h;
  const rCtx = rCanvas.getContext("2d")!;
  const rImg = rCtx.createImageData(w, h);

  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const i = y * w + x;
      const u = x / w;
      const edgeDist = Math.min(u, 1 - u);
      const wear = Math.exp(-Math.pow((u - 0.32) / 0.11, 2)) + Math.exp(-Math.pow((u - 0.68) / 0.11, 2));
      const base = 138 + n1[i] * 24 - wear * 12 + (rng() - 0.5) * 6;
      const edgeDark = edgeDist < 0.05 ? 0.72 + (edgeDist / 0.05) * 0.28 : 1.0;

      const idx = i * 4;
      img.data[idx] = Math.round(base * 0.96 * edgeDark);
      img.data[idx + 1] = Math.round(base * 0.99 * edgeDark);
      img.data[idx + 2] = Math.round(base * 1.04 * edgeDark);
      img.data[idx + 3] = 255;

      const rough = Math.round((0.72 + (1 - n1[i]) * 0.2 - wear * 0.08) * 255);
      rImg.data[idx] = rough;
      rImg.data[idx + 1] = rough;
      rImg.data[idx + 2] = rough;
      rImg.data[idx + 3] = 255;
    }
  }
  ctx.putImageData(img, 0, 0);
  rCtx.putImageData(rImg, 0, 0);

  // Subtle pale shoulder lines
  ctx.fillStyle = "rgba(225, 232, 242, 0.55)";
  ctx.fillRect(Math.round(w * 0.055), 0, 5, h);
  ctx.fillRect(Math.round(w * 0.945) - 5, 0, 5, h);

  // Faint crimson edge trim inset
  ctx.fillStyle = "rgba(255, 48, 60, 0.38)";
  ctx.fillRect(0, 0, 8, h);
  ctx.fillRect(w - 8, 0, 8, h);

  // Crisp dashed center line along V (track length)
  ctx.fillStyle = "rgba(242, 246, 252, 0.85)";
  const dashCount = 4;
  const step = h / dashCount;
  for (let d = 0; d < dashCount; d++) {
    ctx.fillRect(Math.round(w * 0.5) - 6, Math.round(d * step + step * 0.16), 12, Math.round(step * 0.54));
  }

  const map = new THREE.CanvasTexture(canvas);
  map.wrapS = THREE.ClampToEdgeWrapping;
  map.wrapT = THREE.RepeatWrapping;
  map.colorSpace = THREE.SRGBColorSpace;
  map.anisotropy = 8;

  const roughnessMap = new THREE.CanvasTexture(rCanvas);
  roughnessMap.wrapS = THREE.ClampToEdgeWrapping;
  roughnessMap.wrapT = THREE.RepeatWrapping;
  roughnessMap.anisotropy = 8;

  cachedTrackTex = { map, roughnessMap };
  return cachedTrackTex;
}

/** Soft radial elongated light pool texture for low-angle corner fixtures on slabs. */
export function createCornerPoolTexture(): THREE.CanvasTexture {
  if (cachedPoolTex) return cachedPoolTex;
  const size = 256;
  const canvas = document.createElement("canvas");
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext("2d")!;

  ctx.clearRect(0, 0, size, size);
  const grad = ctx.createRadialGradient(14, 14, 2, 22, 22, size * 0.94);
  grad.addColorStop(0.0, "rgba(255, 255, 255, 0.72)");
  grad.addColorStop(0.12, "rgba(235, 242, 255, 0.42)");
  grad.addColorStop(0.32, "rgba(198, 214, 238, 0.18)");
  grad.addColorStop(0.62, "rgba(165, 186, 218, 0.05)");
  grad.addColorStop(1.0, "rgba(140, 165, 200, 0.0)");
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, size, size);

  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.needsUpdate = true;
  cachedPoolTex = tex;
  return tex;
}

/** Soft circular glow sprite for particles, nozzle glow, and goal core. */
export function createSoftGlowTexture(): THREE.CanvasTexture {
  if (cachedGlowTex) return cachedGlowTex;
  const size = 128;
  const canvas = document.createElement("canvas");
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext("2d")!;
  const g = ctx.createRadialGradient(size / 2, size / 2, 0, size / 2, size / 2, size / 2);
  g.addColorStop(0.0, "rgba(255,255,255,1)");
  g.addColorStop(0.22, "rgba(235,244,255,0.85)");
  g.addColorStop(0.55, "rgba(180,210,255,0.22)");
  g.addColorStop(1.0, "rgba(140,180,255,0.0)");
  ctx.fillStyle = g;
  ctx.fillRect(0, 0, size, size);
  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  cachedGlowTex = tex;
  return tex;
}

/** Soft dark contact shadow ellipse texture placed under car on suction surface. */
export function createContactShadowTexture(): THREE.CanvasTexture {
  if (cachedShadowTex) return cachedShadowTex;
  const size = 256;
  const canvas = document.createElement("canvas");
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext("2d")!;
  ctx.clearRect(0, 0, size, size);
  ctx.save();
  ctx.translate(size / 2, size / 2);
  ctx.scale(0.62, 1.0);
  const g = ctx.createRadialGradient(0, 0, 12, 0, 0, size * 0.48);
  g.addColorStop(0.0, "rgba(0, 0, 0, 0.88)");
  g.addColorStop(0.55, "rgba(0, 0, 0, 0.56)");
  g.addColorStop(0.82, "rgba(0, 0, 0, 0.18)");
  g.addColorStop(1.0, "rgba(0, 0, 0, 0.0)");
  ctx.fillStyle = g;
  ctx.beginPath();
  ctx.arc(0, 0, size * 0.48, 0, Math.PI * 2);
  ctx.fill();
  ctx.restore();
  cachedShadowTex = new THREE.CanvasTexture(canvas);
  return cachedShadowTex;
}
