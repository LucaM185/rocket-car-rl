import fs from "node:fs";
import path from "node:path";
import { performance } from "node:perf_hooks";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const rootDir = path.resolve(__dirname, "..");
const enginePath = path.join(rootDir, "public", "wasm", "engine.js");
const mapsPath = path.join(rootDir, "public", "maps.json");
const modelPath = path.join(rootDir, "public", "models", "omni_v7.bin");

function loadWorld(mod, mapObj) {
  const world = mapObj?.world ?? mapObj ?? {};
  const boxes = world.boxes ?? [];
  const arcs = world.arcs ?? [];

  const boxBuf = new Float32Array(boxes.length * 16);
  for (let i = 0; i < boxes.length; i++) {
    const b = boxes[i];
    const base = i * 16;
    if (Array.isArray(b)) {
      for (let k = 0; k < 16; k++) boxBuf[base + k] = b[k] ?? 0;
    } else {
      const c = b.center ?? [0, -0.5, 0];
      const h = b.half ?? b.half_extents ?? [20, 0.5, 20];
      const r = b.rot ?? [1, 0, 0, 0, 1, 0, 0, 0, 1];
      boxBuf[base + 0] = c[0]; boxBuf[base + 1] = c[1]; boxBuf[base + 2] = c[2];
      boxBuf[base + 3] = h[0]; boxBuf[base + 4] = h[1]; boxBuf[base + 5] = h[2];
      for (let k = 0; k < 9; k++) boxBuf[base + 6 + k] = r[k];
      boxBuf[base + 15] = b.flags ?? 0;
    }
  }

  const arcBuf = new Float32Array(arcs.length * 18);
  for (let i = 0; i < arcs.length; i++) {
    const a = arcs[i];
    const base = i * 18;
    if (Array.isArray(a)) {
      for (let k = 0; k < 18; k++) arcBuf[base + k] = a[k] ?? 0;
    } else {
      const c = a.center ?? [0, 0, 0];
      const r = a.rot ?? [1, 0, 0, 0, 1, 0, 0, 0, 1];
      const p = a.params;
      arcBuf[base + 0] = c[0]; arcBuf[base + 1] = c[1]; arcBuf[base + 2] = c[2];
      for (let k = 0; k < 9; k++) arcBuf[base + 3 + k] = r[k];
      if (Array.isArray(p) && p.length >= 5) {
        arcBuf[base + 12] = p[0];
        arcBuf[base + 13] = p[1];
        arcBuf[base + 14] = p[2];
        arcBuf[base + 15] = p[3];
        arcBuf[base + 16] = p[4];
      } else {
        arcBuf[base + 12] = a.radius ?? 10;
        arcBuf[base + 13] = a.half_w ?? (a.width ?? 8) * 0.5;
        arcBuf[base + 14] = a.half_t ?? (a.thickness ?? 0.4) * 0.5;
        arcBuf[base + 15] = a.theta_center ?? 0.5 * ((a.theta_min ?? 0) + (a.theta_max ?? 1));
        arcBuf[base + 16] = a.theta_half ?? 0.5 * Math.abs((a.theta_max ?? 1) - (a.theta_min ?? 0));
      }
      arcBuf[base + 17] = a.flags ?? 0;
    }
  }

  const bPtr = boxBuf.length ? mod._malloc(boxBuf.byteLength) : 0;
  const aPtr = arcBuf.length ? mod._malloc(arcBuf.byteLength) : 0;
  if (bPtr) mod.HEAPF32.set(boxBuf, bPtr >> 2);
  if (aPtr) mod.HEAPF32.set(arcBuf, aPtr >> 2);
  mod._sim_set_world(bPtr, boxes.length, aPtr, arcs.length);
  if (bPtr) mod._free(bPtr);
  if (aPtr) mod._free(aPtr);
  return { nBoxes: boxes.length, nArcs: arcs.length };
}

function getAllFinite(arr) {
  for (let i = 0; i < arr.length; i++) {
    if (!Number.isFinite(arr[i])) return false;
  }
  return true;
}

function runSanityChecks(mod) {
  console.log("=== Sanity Checks ===");

  // 1. Free fall check (empty world, 15 policy steps = 0.5 s)
  mod._sim_set_world(0, 0, 0, 0);
  mod._sim_set_spawn(0, 5.0, 0, 0, 0);
  mod._sim_set_goal(0, 5.0, 100.0, 2.5);
  mod._sim_init(1, 42);
  const zeroAct = mod._malloc(9 * 4);
  mod.HEAPF32.fill(0, zeroAct >> 2, (zeroAct >> 2) + 9);

  const steps = 15; // 0.5 s at 30 Hz
  for (let s = 0; s < steps; s++) mod._sim_step(zeroAct);
  const posPtr = mod._sim_get_pos() >> 2;
  const yAfter = mod.HEAPF32[posPtr + 1];
  const drop = 5.0 - yAfter;
  const t = steps / 30.0;
  const expectedDrop = 0.5 * 9.81 * t * t;
  const finiteFF = getAllFinite(mod.HEAPF32.subarray(posPtr, posPtr + 3));
  console.log(
    `Free fall (${t.toFixed(2)}s): drop=${drop.toFixed(4)}m (ideal=${expectedDrop.toFixed(4)}m w/o drag, err=${Math.abs(drop - expectedDrop).toFixed(4)}m), finite=${finiteFF}`
  );
  if (!finiteFF || Math.abs(drop - expectedDrop) > 0.15) {
    throw new Error(`Free fall sanity check failed: drop=${drop}, expected=${expectedDrop}`);
  }

  // 2. Resting contact check (flat platform top at y = 0, 60 steps = 2 s)
  loadWorld(mod, {
    boxes: [{ center: [0, -0.5, 20], half: [20, 0.5, 45], rot: [1, 0, 0, 0, 1, 0, 0, 0, 1], flags: 0 }],
    arcs: [],
  });
  mod._sim_set_spawn(0, 0.72, 0, 0, 0);
  mod._sim_set_goal(0, 0.72, 30, 2.5);
  mod._sim_init(1, 42);
  for (let s = 0; s < 60; s++) mod._sim_step(zeroAct);
  const rPosPtr = mod._sim_get_pos() >> 2;
  const rQuatPtr = mod._sim_get_quat() >> 2;
  const rVelPtr = mod._sim_get_vel() >> 2;
  const rWC = mod._sim_get_wheel_contact() >> 2;
  const ry = mod.HEAPF32[rPosPtr + 1];
  const rvy = mod.HEAPF32[rVelPtr + 1];
  const wcSum =
    mod.HEAPF32[rWC] + mod.HEAPF32[rWC + 1] + mod.HEAPF32[rWC + 2] + mod.HEAPF32[rWC + 3];
  const finiteRest =
    getAllFinite(mod.HEAPF32.subarray(rPosPtr, rPosPtr + 3)) &&
    getAllFinite(mod.HEAPF32.subarray(rQuatPtr, rQuatPtr + 4));
  console.log(
    `Resting contact (2.0s): y=${ry.toFixed(4)}m, vy=${rvy.toFixed(5)}m/s, wheels_in_contact=${wcSum}/4, finite=${finiteRest}`
  );
  if (!finiteRest || ry < 0.3 || ry > 1.2 || wcSum < 4) {
    throw new Error(`Resting contact check failed: y=${ry}, wc=${wcSum}`);
  }
  mod._free(zeroAct);
}

async function main() {
  const { default: createEngine } = await import(enginePath);
  const mod = await createEngine();

  runSanityChecks(mod);

  // Load benchmark map
  let mapObj = {
    boxes: [
      { center: [0, -0.5, 20], half: [20, 0.5, 45], rot: [1, 0, 0, 0, 1, 0, 0, 0, 1], flags: 0 },
      { center: [0, 8.5, 25], half: [12, 0.5, 15], rot: [1, 0, 0, 0, 1, 0, 0, 0, 1], flags: 0 },
      { center: [0, 2.0, 40], half: [8, 2.0, 0.15], rot: [1, 0, 0, 0, 1, 0, 0, 0, 1], flags: 0 },
    ],
    arcs: [
      {
        center: [0, 12.0, 50.0],
        radius: 12.0,
        width: 8.0,
        thickness: 0.4,
        theta_min: Math.PI,
        theta_max: 1.5 * Math.PI,
        rot: [1, 0, 0, 0, 1, 0, 0, 0, 1],
        flags: 0,
      },
    ],
  };
  let mapLabel = "fallback standard_arena";
  if (fs.existsSync(mapsPath)) {
    const rawMaps = JSON.parse(fs.readFileSync(mapsPath, "utf8"));
    const list = Array.isArray(rawMaps) ? rawMaps : rawMaps.maps ?? Object.values(rawMaps);
    if (list.length > 0 && list[0] && (list[0].world || list[0].boxes || list[0].arcs)) {
      mapObj = list[0];
      mapLabel = mapObj.label ?? mapObj.id ?? mapObj.name ?? "maps[0]";
    }
  }
  const { nBoxes, nArcs } = loadWorld(mod, mapObj);
  console.log(`\nLoaded map "${mapLabel}": ${nBoxes} boxes, ${nArcs} arcs`);

  // Load model if available
  let hasModel = false;
  if (fs.existsSync(modelPath)) {
    const buf = fs.readFileSync(modelPath);
    const mPtr = mod._malloc(buf.byteLength);
    mod.HEAPU8.set(new Uint8Array(buf.buffer, buf.byteOffset, buf.byteLength), mPtr);
    const ok = mod._nn_load_model(mPtr, buf.byteLength);
    mod._free(mPtr);
    hasModel = ok === 1;
    console.log(`Loaded model ${path.basename(modelPath)}: ${buf.byteLength} bytes, ok=${ok}`);
  } else {
    console.log(`Model not found at ${modelPath} — benchmarking physics+lidar only.`);
  }

  const STEPS = 200;
  for (const N of [1, 15, 50]) {
    const sp = mapObj.spawnPos ?? mapObj.spawn ?? [0, 0.72, 0];
    const gl = mapObj.goal ?? [0, 0.72, 30];
    const gr = mapObj.goalRadius ?? mapObj.goal_radius ?? 2.5;
    mod._sim_set_spawn(sp[0], sp[1], sp[2], mapObj.spawnPosNoise ?? 0.5, mapObj.spawnYawNoise ?? 0.1);
    mod._sim_set_goal(gl[0], gl[1], gl[2], gr);
    mod._sim_init(N, 123);
    const actPtr = mod._sim_get_actions();

    // Warmup
    for (let s = 0; s < 5; s++) {
      if (hasModel) mod._nn_act_batch(actPtr);
      mod._sim_step(0);
    }

    let physMs = 0;
    let nnMs = 0;
    for (let s = 0; s < STEPS; s++) {
      if (hasModel) {
        const t0 = performance.now();
        mod._nn_act_batch(actPtr);
        nnMs += performance.now() - t0;
      }
      const t1 = performance.now();
      mod._sim_step(0);
      physMs += performance.now() - t1;
    }

    const posPtr = mod._sim_get_pos() >> 2;
    const finitePos = getAllFinite(mod.HEAPF32.subarray(posPtr, posPtr + N * 3));
    const finiteAct = getAllFinite(mod.HEAPF32.subarray(actPtr >> 2, (actPtr >> 2) + N * 9));
    const pTick = physMs / STEPS;
    const nTick = nnMs / STEPS;
    console.log(
      `N=${String(N).padStart(2)} | physics+lidar: ${pTick.toFixed(3)} ms/tick | INT8 NN: ${nTick.toFixed(3)} ms/tick | total: ${(pTick + nTick).toFixed(3)} ms/tick | finite(pos=${finitePos}, act=${finiteAct})`
    );
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
