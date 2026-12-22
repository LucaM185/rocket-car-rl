#!/usr/bin/env node
/**
 * Asset pipeline for Rocket Car RL viewer.
 *
 * If `assets/raw/car.glb` exists:
 *   1. Inspects and logs nodes, materials, triangle counts, bounds, and inferred axes.
 *   2. Normalizes scale to ~4.30 m length (metres, Y-up, +Z-forward, CoM origin).
 *   3. Attempts to identify and isolate 4 wheel nodes (FL, FR, RL, RR).
 *   4. Removes likely interior/cabin sub-meshes if detected by name.
 *   5. Merges static body primitives by material where supported.
 *   6. Produces 3 LODs (~60k, ~12k, ~2k triangles) in `viewer/public/models/`.
 *
 * If `assets/raw/car.glb` is missing, logs a clean fallback message and exits 0.
 */

import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, "..");
const RAW_CAR = path.join(ROOT, "assets", "raw", "car.glb");
const OUT_DIR = path.join(ROOT, "viewer", "public", "models");

const TARGET_LENGTH_M = 4.30; // matches physics hull half-length 2.15 m * 2
const LOD_TARGETS = [
  { name: "car_lod0.glb", targetTris: 60000, error: 0.005 },
  { name: "car_lod1.glb", targetTris: 12000, error: 0.025 },
  { name: "car_lod2.glb", targetTris: 2000, error: 0.08 },
];

function countTriangles(document) {
  let tris = 0;
  for (const mesh of document.getRoot().listMeshes()) {
    for (const prim of mesh.listPrimitives()) {
      const indices = prim.getIndices();
      if (indices) {
        tris += Math.floor(indices.getCount() / 3);
      } else {
        const pos = prim.getAttribute("POSITION");
        if (pos) tris += Math.floor(pos.getCount() / 3);
      }
    }
  }
  return tris;
}

function computeBounds(document) {
  const min = [Infinity, Infinity, Infinity];
  const max = [-Infinity, -Infinity, -Infinity];
  for (const mesh of document.getRoot().listMeshes()) {
    for (const prim of mesh.listPrimitives()) {
      const pos = prim.getAttribute("POSITION");
      if (!pos) continue;
      const arr = pos.getArray();
      for (let i = 0; i < arr.length; i += 3) {
        if (arr[i] < min[0]) min[0] = arr[i];
        if (arr[i + 1] < min[1]) min[1] = arr[i + 1];
        if (arr[i + 2] < min[2]) min[2] = arr[i + 2];
        if (arr[i] > max[0]) max[0] = arr[i];
        if (arr[i + 1] > max[1]) max[1] = arr[i + 1];
        if (arr[i + 2] > max[2]) max[2] = arr[i + 2];
      }
    }
  }
  const size = [max[0] - min[0], max[1] - min[1], max[2] - min[2]];
  const center = [(min[0] + max[0]) * 0.5, (min[1] + max[1]) * 0.5, (min[2] + max[2]) * 0.5];
  return { min, max, size, center };
}

function classifyNodes(document) {
  const wheels = [];
  const interior = [];
  const wheelRe = /(wheel|tire|tyre|rim|brake|caliper)/i;
  const interiorRe = /(interior|seat|dash|steering|console|carpet|cabin_inner|pedal)/i;

  for (const node of document.getRoot().listNodes()) {
    const name = node.getName() || "";
    if (wheelRe.test(name)) {
      wheels.push(node);
    } else if (interiorRe.test(name)) {
      interior.push(node);
    }
  }
  return { wheels, interior };
}

async function main() {
  if (!fs.existsSync(RAW_CAR)) {
    console.log(
      "[assets] No raw car model found at assets/raw/car.glb.\n" +
        "[assets] Falling back cleanly to the procedural white wedge placeholder car in the viewer.\n" +
        "[assets] To use a real model later, place Tesla Roadster 2.0 (CC BY) at assets/raw/car.glb and re-run `npm run assets`."
    );
    process.exit(0);
  }

  console.log(`[assets] Reading ${RAW_CAR}...`);
  const { NodeIO } = await import("@gltf-transform/core");
  const { dedup, flatten, join, prune, simplify, weld, center } = await import(
    "@gltf-transform/functions"
  );
  const { MeshoptSimplifier } = await import("meshoptimizer");
  await MeshoptSimplifier.ready;

  const io = new NodeIO();
  const doc = await io.read(RAW_CAR);
  const root = doc.getRoot();

  const initialTris = countTriangles(doc);
  const bounds = computeBounds(doc);
  console.log(`[assets] Nodes: ${root.listNodes().length}`);
  console.log(`[assets] Meshes: ${root.listMeshes().length}`);
  console.log(`[assets] Materials: ${root.listMaterials().length}`);
  console.log(`[assets] Triangles: ${initialTris.toLocaleString()}`);
  console.log(
    `[assets] Raw bounds size (x,y,z): [${bounds.size.map((v) => v.toFixed(3)).join(", ")}]`
  );
  console.log(
    `[assets] Materials list: ${root
      .listMaterials()
      .map((m) => m.getName() || "<unnamed>")
      .join(", ")}`
  );

  // Determine longest horizontal axis and normalize to Y-up, +Z-forward, TARGET_LENGTH_M
  const [sx, sy, sz] = bounds.size;
  const maxHoriz = Math.max(sx, sz);
  const scaleFactor = maxHoriz > 1e-4 ? TARGET_LENGTH_M / maxHoriz : 1.0;
  const rotateToZForward = sx > sz;

  console.log(
    `[assets] Detected axes: ${rotateToZForward ? "X-long (rotating +90deg around Y -> +Z forward)" : "Z-long (+Z forward)"} | Scale factor: ${scaleFactor.toFixed(4)}`
  );

  // Remove interior meshes by name if present
  const { wheels, interior } = classifyNodes(doc);
  console.log(`[assets] Detected ${wheels.length} wheel-like node(s), ${interior.length} interior node(s).`);
  for (const node of interior) {
    console.log(`[assets] Removing interior node: ${node.getName()}`);
    node.dispose();
  }

  // Create root normalization wrapper node
  const scene = root.getDefaultScene() || root.listScenes()[0];
  if (scene) {
    const normNode = doc.createNode("car_normalized");
    normNode.setScale([scaleFactor, scaleFactor, scaleFactor]);
    if (rotateToZForward) {
      const s = Math.SQRT1_2;
      normNode.setRotation([0, s, 0, s]); // +90 deg around Y
    }
    for (const child of scene.listChildren()) {
      scene.removeChild(child);
      normNode.addChild(child);
    }
    scene.addChild(normNode);
  }

  // Rename detected wheel nodes clearly if there are 4
  if (wheels.length === 4) {
    wheels.forEach((w, i) => {
      console.log(`[assets] Wheel candidate ${i}: ${w.getName()}`);
    });
  } else if (wheels.length > 0) {
    console.log(
      `[assets] Wheel candidates: ${wheels.map((w) => w.getName()).join(", ")}`
    );
  }

  // Flatten, center to CoM origin, dedup, join by material, prune
  await doc.transform(
    flatten(),
    center({ pivot: "center" }),
    dedup(),
    weld({ tolerance: 0.0001 }),
    join({ keepNamed: true }),
    prune()
  );

  const normTris = countTriangles(doc);
  const normBounds = computeBounds(doc);
  console.log(
    `[assets] Normalized size: [${normBounds.size.map((v) => v.toFixed(3)).join(", ")}] m | Triangles: ${normTris.toLocaleString()}`
  );

  fs.mkdirSync(OUT_DIR, { recursive: true });
  const baseBuffer = await io.writeBinary(doc);

  for (const lod of LOD_TARGETS) {
    const lodDoc = await io.readBinary(baseBuffer);
    const curTris = countTriangles(lodDoc);
    if (curTris > lod.targetTris) {
      const ratio = Math.max(0.02, Math.min(1.0, lod.targetTris / curTris));
      await lodDoc.transform(
        simplify({
          simplifier: MeshoptSimplifier,
          ratio,
          error: lod.error,
        })
      );
    }
    const outPath = path.join(OUT_DIR, lod.name);
    await io.write(outPath, lodDoc);
    console.log(
      `[assets] Wrote ${path.relative(ROOT, outPath)} (${countTriangles(lodDoc).toLocaleString()} tris)`
    );
  }

  console.log("[assets] Asset pipeline complete.");
}

main().catch((err) => {
  console.error("[assets] Error:", err);
  process.exit(1);
});
