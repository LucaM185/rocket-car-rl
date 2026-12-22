import type { CarState, LoadedReplay, ReplayHeader, ReplayManifestEntry } from "./types";

export async function loadManifest(): Promise<ReplayManifestEntry[]> {
  const res = await fetch("replays/manifest.json");
  if (!res.ok) {
    throw new Error(`Failed to load replay manifest: ${res.status}`);
  }
  const json = (await res.json()) as { replays: ReplayManifestEntry[] };
  return json.replays;
}

export async function loadReplay(id: string, jsonUrl: string): Promise<LoadedReplay> {
  const headerRes = await fetch(jsonUrl);
  if (!headerRes.ok) {
    throw new Error(`Failed to load replay header ${jsonUrl}: ${headerRes.status}`);
  }
  const header = (await headerRes.json()) as ReplayHeader;
  const baseDir = jsonUrl.substring(0, jsonUrl.lastIndexOf("/") + 1);
  const binUrl = `${baseDir}${header.bin_file}`;
  const binRes = await fetch(binUrl);
  if (!binRes.ok) {
    throw new Error(`Failed to load replay binary ${binUrl}: ${binRes.status}`);
  }
  const buf = await binRes.arrayBuffer();
  const data = new Float32Array(buf);
  const expected = header.num_frames * header.num_cars * header.floats_per_car;
  if (data.length < expected) {
    console.warn(`Replay ${id} binary shorter than expected: ${data.length} < ${expected}`);
  }
  return { id, header, data };
}

/** Smoothly interpolate quaternion (w,x,y,z) via shortest-arc normalized lerp. */
function nlerpQuat(
  a0: number,
  a1: number,
  a2: number,
  a3: number,
  b0: number,
  b1: number,
  b2: number,
  b3: number,
  t: number,
  out: [number, number, number, number]
): void {
  let dot = a0 * b0 + a1 * b1 + a2 * b2 + a3 * b3;
  let s = 1;
  if (dot < 0) {
    s = -1;
    dot = -dot;
  }
  const w = a0 + (b0 * s - a0) * t;
  const x = a1 + (b1 * s - a1) * t;
  const y = a2 + (b2 * s - a2) * t;
  const z = a3 + (b3 * s - a3) * t;
  const inv = 1 / (Math.hypot(w, x, y, z) || 1);
  out[0] = w * inv;
  out[1] = x * inv;
  out[2] = y * inv;
  out[3] = z * inv;
}

export function createEmptyCarState(): CarState {
  return {
    pos: [0, 0, 0],
    quat: [1, 0, 0, 0],
    wheelSpin: [0, 0, 0, 0],
    wheelSteer: [0, 0],
    thrusters: [0, 0, 0, 0, 0, 0],
    suctionStrength: 0,
    suctionNormal: [0, 1, 0],
    flags: 1,
    alive: true,
    success: false,
    wheelContact: [false, false, false, false],
    speed: 0,
    reward: 0,
    vel: [0, 0, 0],
  };
}

export function sampleCarState(
  replay: LoadedReplay,
  frameFloat: number,
  carIdx: number,
  out: CarState
): void {
  const { num_frames, num_cars, floats_per_car, fps } = replay.header;
  if (num_frames === 0 || carIdx >= num_cars) return;

  const clamped = Math.max(0, Math.min(num_frames - 1, frameFloat));
  const f0 = Math.floor(clamped);
  const f1 = Math.min(num_frames - 1, f0 + 1);
  const t = clamped - f0;

  const strideFrame = num_cars * floats_per_car;
  const o0 = f0 * strideFrame + carIdx * floats_per_car;
  const o1 = f1 * strideFrame + carIdx * floats_per_car;
  const d = replay.data;

  // Position
  out.pos[0] = d[o0] + (d[o1] - d[o0]) * t;
  out.pos[1] = d[o0 + 1] + (d[o1 + 1] - d[o0 + 1]) * t;
  out.pos[2] = d[o0 + 2] + (d[o1 + 2] - d[o0 + 2]) * t;

  // Detect respawn jump (>3m in one frame) and avoid smearing across reset
  const jumpDist = Math.hypot(d[o1] - d[o0], d[o1 + 1] - d[o0 + 1], d[o1 + 2] - d[o0 + 2]);
  const alpha = jumpDist > 3.0 ? 0 : t;
  if (alpha === 0) {
    out.pos[0] = d[o0];
    out.pos[1] = d[o0 + 1];
    out.pos[2] = d[o0 + 2];
  }

  // Quaternion (w, x, y, z)
  nlerpQuat(
    d[o0 + 3],
    d[o0 + 4],
    d[o0 + 5],
    d[o0 + 6],
    d[o1 + 3],
    d[o1 + 4],
    d[o1 + 5],
    d[o1 + 6],
    alpha,
    out.quat
  );

  // Wheels
  for (let i = 0; i < 4; i++) {
    out.wheelSpin[i] = d[o0 + 7 + i] + (d[o1 + 7 + i] - d[o0 + 7 + i]) * alpha;
  }
  out.wheelSteer[0] = d[o0 + 11] + (d[o1 + 11] - d[o0 + 11]) * alpha;
  out.wheelSteer[1] = d[o0 + 12] + (d[o1 + 12] - d[o0 + 12]) * alpha;

  // Thrusters
  for (let i = 0; i < 6; i++) {
    out.thrusters[i] = d[o0 + 13 + i] + (d[o1 + 13 + i] - d[o0 + 13 + i]) * alpha;
  }

  // Suction
  out.suctionStrength = d[o0 + 19] + (d[o1 + 19] - d[o0 + 19]) * alpha;
  const nx = d[o0 + 20] + (d[o1 + 20] - d[o0 + 20]) * alpha;
  const ny = d[o0 + 21] + (d[o1 + 21] - d[o0 + 21]) * alpha;
  const nz = d[o0 + 22] + (d[o1 + 22] - d[o0 + 22]) * alpha;
  const nLen = Math.hypot(nx, ny, nz) || 1;
  out.suctionNormal[0] = nx / nLen;
  out.suctionNormal[1] = ny / nLen;
  out.suctionNormal[2] = nz / nLen;

  // Flags
  const flags = Math.round(d[o0 + 23]);
  out.flags = flags;
  out.alive = (flags & 1) !== 0;
  out.success = (flags & 2) !== 0;
  out.wheelContact[0] = (flags & 4) !== 0;
  out.wheelContact[1] = (flags & 8) !== 0;
  out.wheelContact[2] = (flags & 16) !== 0;
  out.wheelContact[3] = (flags & 32) !== 0;

  out.speed = d[o0 + 24] + (d[o1 + 24] - d[o0 + 24]) * alpha;
  out.reward = d[o0 + 25] + (d[o1 + 25] - d[o0 + 25]) * alpha;

  // Velocity (exact from debug_car0 when available, otherwise finite diff)
  const dbg = carIdx === 0 ? replay.header.debug_car0[f0] : undefined;
  if (dbg) {
    out.vel[0] = dbg.vel[0];
    out.vel[1] = dbg.vel[1];
    out.vel[2] = dbg.vel[2];
  } else if (f1 > f0 && jumpDist <= 3.0) {
    const dt = (f1 - f0) / (fps || 30);
    out.vel[0] = (d[o1] - d[o0]) / dt;
    out.vel[1] = (d[o1 + 1] - d[o0 + 1]) / dt;
    out.vel[2] = (d[o1 + 2] - d[o0 + 2]) / dt;
  } else if (f0 > 0) {
    const om = (f0 - 1) * strideFrame + carIdx * floats_per_car;
    const dt = 1 / (fps || 30);
    out.vel[0] = (d[o0] - d[om]) / dt;
    out.vel[1] = (d[o0 + 1] - d[om + 1]) / dt;
    out.vel[2] = (d[o0 + 2] - d[om + 2]) / dt;
  } else {
    out.vel[0] = 0;
    out.vel[1] = 0;
    out.vel[2] = 0;
  }
}
