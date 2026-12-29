import type { ActiveCarCount, CarState, MapSpec, MapsManifest, ModelSpec } from "./types";

const MAX_CARS = 15;
const BOX_STRIDE = 16;
const ARC_STRIDE = 18;
const JUMP_GUARD_SQ = 36.0; // 6 m respawn/teleport threshold
const FIXED_DT_MS = 1000 / 30;

interface WasmEngine {
  HEAPF32: Float32Array;
  HEAPU8: Uint8Array;
  HEAP32: Int32Array;
  _malloc(bytes: number): number;
  _free(ptr: number): void;
  _sim_init(numCars: number, seed: number): void;
  _sim_set_world(boxesPtr: number, nBoxes: number, arcsPtr: number, nArcs: number): void;
  _sim_set_spawn(x: number, y: number, z: number, posNoise: number, yawNoise: number): void;
  _sim_set_goal(x: number, y: number, z: number, radius: number): void;
  _sim_set_car_goal(carIdx: number, x: number, y: number, z: number): void;
  _sim_reset(seed: number): void;
  _sim_step(actionsPtr: number): void;
  _sim_step_ai(): void;
  _sim_get_num_cars(): number;
  _nn_load_model(dataPtr: number, byteLen: number): number;
  _nn_reset_hidden(): void;
  _nn_reset_hidden_car(carIdx: number): void;
  _nn_act_batch(outActionsPtr: number): void;
  _nn_is_loaded(): number;
  _sim_get_pos(): number;
  _sim_get_quat(): number;
  _sim_get_vel(): number;
  _sim_get_angvel(): number;
  _sim_get_wheel_spin(): number;
  _sim_get_wheel_steer(): number;
  _sim_get_wheel_contact(): number;
  _sim_get_thruster_level(): number;
  _sim_get_suction_strength(): number;
  _sim_get_suction_normal(): number;
  _sim_get_hull_collision(): number;
  _sim_get_goal(): number;
}

type WasmFactory = (opts: { locateFile: (path: string) => string; wasmBinary?: ArrayBuffer }) => Promise<WasmEngine>;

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
    vel: [0, 0, 0],
  };
}

/**
 * Clean zero-allocation-per-frame TypeScript bridge over the Emscripten ES6 WASM engine.
 */
export class WasmBridge {
  private engine: WasmEngine | null = null;
  private manifest: MapsManifest | null = null;
  private readonly modelsCache = new Map<string, Uint8Array>();

  private activeMap: MapSpec | null = null;
  private activeCount: ActiveCarCount = 1;
  private activeModelId: string | null = null;
  private activeGoal: [number, number, number] = [0, 0.72, 12];
  private seed = 42;
  private lastTickDurationMs = 0;
  private lastTickTimeMs = 0;
  private tickCount = 0;

  // Persistent WASM heap buffers for the active world (allocated only on map load / car count change)
  private boxesPtr = 0;
  private arcsPtr = 0;
  private boxesFloatCount = 0;
  private arcsFloatCount = 0;

  // Preallocated JS snapshot buffers for smooth 30 Hz -> 60/120 Hz interpolation (zero per-frame allocs)
  private readonly prevPos = new Float32Array(MAX_CARS * 3);
  private readonly curPos = new Float32Array(MAX_CARS * 3);
  private readonly prevQuat = new Float32Array(MAX_CARS * 4);
  private readonly curQuat = new Float32Array(MAX_CARS * 4);
  private readonly prevWheelSpin = new Float32Array(MAX_CARS * 4);
  private readonly curWheelSpin = new Float32Array(MAX_CARS * 4);
  private readonly prevWheelSteer = new Float32Array(MAX_CARS * 2);
  private readonly curWheelSteer = new Float32Array(MAX_CARS * 2);
  private readonly curVel = new Float32Array(MAX_CARS * 3);
  private readonly curThrusters = new Float32Array(MAX_CARS * 6);
  private readonly curSuctionStrength = new Float32Array(MAX_CARS);
  private readonly curSuctionNormal = new Float32Array(MAX_CARS * 3);
  private readonly curWheelContact = new Float32Array(MAX_CARS * 4);

  public async init(initialMapId?: string, initialCount: ActiveCarCount = 1): Promise<MapSpec> {
    this.activeCount = initialCount;

    // Fetch maps.json, WASM glue + binary, and the default model all in parallel (1 network RTT!)
    const preloadDefaultModel = !initialMapId || initialMapId === "level15_omni_proc";
    const modUrl = new URL("./wasm/engine.js", window.location.href).href;

    const [mapsRes, wasmBinaryBuf, importedMod, defaultModelBuf] = await Promise.all([
      fetch("./maps.json"),
      fetch("./wasm/engine.wasm").then((r) => {
        if (!r.ok) throw new Error(`Failed to load engine.wasm (HTTP ${r.status})`);
        return r.arrayBuffer();
      }),
      import(/* @vite-ignore */ modUrl) as Promise<{ default: WasmFactory }>,
      preloadDefaultModel
        ? fetch("./models/omni_v7.bin").then((r) => (r.ok ? r.arrayBuffer() : null))
        : Promise.resolve(null),
    ]);

    if (!mapsRes.ok) {
      throw new Error(`Failed to load maps.json (HTTP ${mapsRes.status})`);
    }
    if (defaultModelBuf) {
      this.modelsCache.set("omni_v7", new Uint8Array(defaultModelBuf));
    }

    const [manifest, wasmMod] = await Promise.all([
      mapsRes.json() as Promise<MapsManifest>,
      importedMod.default({
        wasmBinary: wasmBinaryBuf,
        locateFile: (p: string) => `./wasm/${p}`,
      }),
    ]);

    this.manifest = manifest;
    this.engine = wasmMod;

    if (!this.manifest.maps.length) {
      throw new Error("maps.json contains no maps");
    }

    const chosen =
      (initialMapId ? this.manifest.maps.find((m) => m.id === initialMapId) : undefined) ??
      this.manifest.maps[0];

    await this.setMap(chosen.id);
    return chosen;
  }

  public getMaps(): MapSpec[] {
    return this.manifest?.maps ?? [];
  }

  public getModels(): ModelSpec[] {
    return this.manifest?.models ?? [];
  }

  public getActiveMap(): MapSpec | null {
    return this.activeMap;
  }

  public getActiveGoal(): [number, number, number] {
    return this.activeGoal;
  }

  public getCarCount(): ActiveCarCount {
    return this.activeCount;
  }

  public getModelId(): string | null {
    return this.activeModelId;
  }

  public getLastTickMs(): number {
    return this.lastTickDurationMs;
  }

  public getTickCount(): number {
    return this.tickCount;
  }

  private async ensureModelBytes(modelId: string): Promise<Uint8Array> {
    const cached = this.modelsCache.get(modelId);
    if (cached) return cached;

    const spec = this.manifest?.models.find((m) => m.id === modelId);
    if (!spec) {
      throw new Error(`Unknown model id: ${modelId}`);
    }
    const res = await fetch(spec.file);
    if (!res.ok) {
      throw new Error(`Failed to load model ${spec.id} from ${spec.file} (HTTP ${res.status})`);
    }
    const bytes = new Uint8Array(await res.arrayBuffer());
    this.modelsCache.set(modelId, bytes);
    return bytes;
  }

  private uploadModel(modelId: string, bytes: Uint8Array): void {
    const eng = this.engine!;
    const ptr = eng._malloc(bytes.byteLength);
    if (!ptr) {
      throw new Error(`WASM malloc failed for model ${modelId} (${bytes.byteLength} bytes)`);
    }
    try {
      eng.HEAPU8.set(bytes, ptr);
      const ok = eng._nn_load_model(ptr, bytes.byteLength);
      if (!ok) {
        throw new Error(`WASM _nn_load_model rejected ${modelId}`);
      }
      this.activeModelId = modelId;
    } finally {
      eng._free(ptr);
    }
  }

  private freeWorldBuffers(): void {
    if (!this.engine) return;
    if (this.boxesPtr) {
      this.engine._free(this.boxesPtr);
      this.boxesPtr = 0;
    }
    if (this.arcsPtr) {
      this.engine._free(this.arcsPtr);
      this.arcsPtr = 0;
    }
    this.boxesFloatCount = 0;
    this.arcsFloatCount = 0;
  }

  private uploadWorld(map: MapSpec): void {
    const eng = this.engine!;
    this.freeWorldBuffers();

    const boxes = map.world.boxes;
    const arcs = map.world.arcs;

    this.boxesFloatCount = boxes.length * BOX_STRIDE;
    this.arcsFloatCount = arcs.length * ARC_STRIDE;

    if (this.boxesFloatCount > 0) {
      this.boxesPtr = eng._malloc(this.boxesFloatCount * 4);
      const heap = eng.HEAPF32;
      const base = this.boxesPtr >> 2;
      for (let i = 0; i < boxes.length; i++) {
        const b = boxes[i];
        const o = base + i * BOX_STRIDE;
        heap[o] = b.center[0];
        heap[o + 1] = b.center[1];
        heap[o + 2] = b.center[2];
        heap[o + 3] = b.half[0];
        heap[o + 4] = b.half[1];
        heap[o + 5] = b.half[2];
        for (let k = 0; k < 9; k++) heap[o + 6 + k] = b.rot[k];
        heap[o + 15] = b.flags;
      }
    }

    if (this.arcsFloatCount > 0) {
      this.arcsPtr = eng._malloc(this.arcsFloatCount * 4);
      const heap = eng.HEAPF32;
      const base = this.arcsPtr >> 2;
      for (let i = 0; i < arcs.length; i++) {
        const a = arcs[i];
        const o = base + i * ARC_STRIDE;
        heap[o] = a.center[0];
        heap[o + 1] = a.center[1];
        heap[o + 2] = a.center[2];
        for (let k = 0; k < 9; k++) heap[o + 3 + k] = a.rot[k];
        heap[o + 12] = a.params[0];
        heap[o + 13] = a.params[1];
        heap[o + 14] = a.params[2];
        heap[o + 15] = a.params[3];
        heap[o + 16] = a.params[4];
        heap[o + 17] = a.flags;
      }
    }

    eng._sim_set_world(this.boxesPtr, boxes.length, this.arcsPtr, arcs.length);
  }

  private applySpawnAndGoal(map: MapSpec, goal: [number, number, number]): void {
    const eng = this.engine!;
    const sp = map.spawnPos;
    eng._sim_set_spawn(sp[0], sp[1], sp[2], map.spawnPosNoise ?? 0.8, map.spawnYawNoise ?? 0.25);
    eng._sim_set_goal(goal[0], goal[1], goal[2], map.goalRadius ?? map.world.goal_radius ?? 3.0);
  }

  private rebuildEngineState(map: MapSpec, count: ActiveCarCount, modelBytes: Uint8Array, goal: [number, number, number]): void {
    const eng = this.engine!;
    this.freeWorldBuffers();
    eng._sim_init(count, this.seed);
    this.uploadModel(map.defaultModel, modelBytes);
    this.uploadWorld(map);
    this.applySpawnAndGoal(map, goal);
    eng._sim_reset(this.seed);
    // Re-apply goal across all cars in case reset randomized or cleared per-car goal
    for (let i = 0; i < count; i++) {
      eng._sim_set_car_goal(i, goal[0], goal[1], goal[2]);
    }
    eng._nn_reset_hidden();

    this.captureCurrentFromWasm(count);
    this.copyCurToPrev(count);
    this.lastTickTimeMs = performance.now();
  }

  public async setMap(mapId: string): Promise<MapSpec> {
    if (!this.engine || !this.manifest) {
      throw new Error("WasmBridge not initialized");
    }
    const map = this.manifest.maps.find((m) => m.id === mapId);
    if (!map) {
      throw new Error(`Unknown map id: ${mapId}`);
    }

    const needInit = this.engine._sim_get_num_cars() !== this.activeCount;
    const modelBytes = await this.ensureModelBytes(map.defaultModel);
    const goal: [number, number, number] = [map.goal[0], map.goal[1], map.goal[2]];

    this.activeMap = map;
    this.activeGoal = goal;
    this.seed = (this.seed + 137) | 0;

    if (needInit) {
      this.rebuildEngineState(map, this.activeCount, modelBytes, goal);
    } else {
      if (this.activeModelId !== map.defaultModel) {
        this.uploadModel(map.defaultModel, modelBytes);
      }
      this.uploadWorld(map);
      this.applySpawnAndGoal(map, goal);
      this.engine._sim_reset(this.seed);
      for (let i = 0; i < this.activeCount; i++) {
        this.engine._sim_set_car_goal(i, goal[0], goal[1], goal[2]);
      }
      this.engine._nn_reset_hidden();

      this.captureCurrentFromWasm(this.activeCount);
      this.copyCurToPrev(this.activeCount);
      this.lastTickTimeMs = performance.now();
    }

    return map;
  }

  public async setCarCount(count: ActiveCarCount): Promise<void> {
    if (!this.engine || !this.activeMap) return;
    if (this.activeCount === count) return;
    this.activeCount = count;
    const modelBytes = await this.ensureModelBytes(this.activeMap.defaultModel);
    this.seed = (this.seed + 31) | 0;
    this.rebuildEngineState(this.activeMap, count, modelBytes, this.activeGoal);
  }

  public setGoal(x: number, y: number, z: number): void {
    this.activeGoal = [x, y, z];
    if (!this.engine || !this.activeMap) return;
    const rad = this.activeMap.goalRadius ?? this.activeMap.world.goal_radius ?? 3.0;
    this.engine._sim_set_goal(x, y, z, rad);
    for (let i = 0; i < this.activeCount; i++) {
      this.engine._sim_set_car_goal(i, x, y, z);
    }
  }

  public resetCars(): void {
    if (!this.engine || !this.activeMap) return;
    this.seed = (this.seed + 17) | 0;
    this.engine._sim_reset(this.seed);
    for (let i = 0; i < this.activeCount; i++) {
      this.engine._sim_set_car_goal(i, this.activeGoal[0], this.activeGoal[1], this.activeGoal[2]);
    }
    this.engine._nn_reset_hidden();
    this.captureCurrentFromWasm(this.activeCount);
    this.copyCurToPrev(this.activeCount);
    this.lastTickTimeMs = performance.now();
  }

  public tick(): void {
    const eng = this.engine;
    if (!eng) return;

    const n = this.activeCount;
    this.copyCurToPrev(n);

    const t0 = performance.now();
    eng._sim_step_ai();
    const t1 = performance.now();

    this.lastTickDurationMs = t1 - t0;
    this.lastTickTimeMs = t0;
    this.tickCount++;

    this.captureCurrentFromWasm(n);
  }

  private copyCurToPrev(n: number): void {
    this.prevPos.set(this.curPos.subarray(0, n * 3), 0);
    this.prevQuat.set(this.curQuat.subarray(0, n * 4), 0);
    this.prevWheelSpin.set(this.curWheelSpin.subarray(0, n * 4), 0);
    this.prevWheelSteer.set(this.curWheelSteer.subarray(0, n * 2), 0);
  }

  private captureCurrentFromWasm(n: number): void {
    const eng = this.engine!;
    // Always grab fresh HEAPF32 in case ALLOW_MEMORY_GROWTH detached the prior view
    const heap = eng.HEAPF32;

    const posIdx = eng._sim_get_pos() >> 2;
    const quatIdx = eng._sim_get_quat() >> 2;
    const velIdx = eng._sim_get_vel() >> 2;
    const spinIdx = eng._sim_get_wheel_spin() >> 2;
    const steerIdx = eng._sim_get_wheel_steer() >> 2;
    const contactIdx = eng._sim_get_wheel_contact() >> 2;
    const thrIdx = eng._sim_get_thruster_level() >> 2;
    const sucStrIdx = eng._sim_get_suction_strength() >> 2;
    const sucNormIdx = eng._sim_get_suction_normal() >> 2;

    this.curPos.set(heap.subarray(posIdx, posIdx + n * 3), 0);
    this.curQuat.set(heap.subarray(quatIdx, quatIdx + n * 4), 0);
    this.curVel.set(heap.subarray(velIdx, velIdx + n * 3), 0);
    this.curWheelSpin.set(heap.subarray(spinIdx, spinIdx + n * 4), 0);
    this.curWheelSteer.set(heap.subarray(steerIdx, steerIdx + n * 2), 0);
    this.curWheelContact.set(heap.subarray(contactIdx, contactIdx + n * 4), 0);
    this.curThrusters.set(heap.subarray(thrIdx, thrIdx + n * 6), 0);
    this.curSuctionStrength.set(heap.subarray(sucStrIdx, sucStrIdx + n), 0);
    this.curSuctionNormal.set(heap.subarray(sucNormIdx, sucNormIdx + n * 3), 0);
  }

  /**
   * Smoothly interpolates 30 Hz physics snapshots to 60/120 Hz display refresh.
   * Zero allocations per frame.
   */
  public sampleInterpolatedCars(outStates: CarState[], count: number, nowMs: number): void {
    const n = Math.min(count, this.activeCount, outStates.length);
    const rawAlpha = (nowMs - this.lastTickTimeMs) / FIXED_DT_MS;
    const alpha = rawAlpha <= 0 ? 0 : rawAlpha >= 1 ? 1 : rawAlpha;

    for (let i = 0; i < n; i++) {
      const s = outStates[i];
      const i3 = i * 3;
      const i4 = i * 4;
      const i2 = i * 2;
      const i6 = i * 6;

      const px0 = this.prevPos[i3];
      const py0 = this.prevPos[i3 + 1];
      const pz0 = this.prevPos[i3 + 2];
      const px1 = this.curPos[i3];
      const py1 = this.curPos[i3 + 1];
      const pz1 = this.curPos[i3 + 2];

      const dx = px1 - px0;
      const dy = py1 - py0;
      const dz = pz1 - pz0;
      const dSq = dx * dx + dy * dy + dz * dz;
      const t = dSq < JUMP_GUARD_SQ ? alpha : 1.0;

      s.pos[0] = px0 + dx * t;
      s.pos[1] = py0 + dy * t;
      s.pos[2] = pz0 + dz * t;

      // Shortest-arc quaternion nlerp (w, x, y, z)
      const a0 = this.prevQuat[i4];
      const a1 = this.prevQuat[i4 + 1];
      const a2 = this.prevQuat[i4 + 2];
      const a3 = this.prevQuat[i4 + 3];
      const b0 = this.curQuat[i4];
      const b1 = this.curQuat[i4 + 1];
      const b2 = this.curQuat[i4 + 2];
      const b3 = this.curQuat[i4 + 3];
      const dot = a0 * b0 + a1 * b1 + a2 * b2 + a3 * b3;
      const sign = dot < 0 ? -1 : 1;
      const qw = a0 + (b0 * sign - a0) * t;
      const qx = a1 + (b1 * sign - a1) * t;
      const qy = a2 + (b2 * sign - a2) * t;
      const qz = a3 + (b3 * sign - a3) * t;
      const invLen = 1 / (Math.hypot(qw, qx, qy, qz) || 1);
      s.quat[0] = qw * invLen;
      s.quat[1] = qx * invLen;
      s.quat[2] = qy * invLen;
      s.quat[3] = qz * invLen;

      // Wheels
      for (let w = 0; w < 4; w++) {
        const s0 = this.prevWheelSpin[i4 + w];
        s.wheelSpin[w] = s0 + (this.curWheelSpin[i4 + w] - s0) * t;
        s.wheelContact[w] = this.curWheelContact[i4 + w] > 0.5;
      }
      s.wheelSteer[0] = this.prevWheelSteer[i2] + (this.curWheelSteer[i2] - this.prevWheelSteer[i2]) * t;
      s.wheelSteer[1] = this.prevWheelSteer[i2 + 1] + (this.curWheelSteer[i2 + 1] - this.prevWheelSteer[i2 + 1]) * t;

      // Thrusters
      for (let k = 0; k < 6; k++) {
        s.thrusters[k] = this.curThrusters[i6 + k];
      }

      // Suction
      s.suctionStrength = this.curSuctionStrength[i];
      s.suctionNormal[0] = this.curSuctionNormal[i3];
      s.suctionNormal[1] = this.curSuctionNormal[i3 + 1];
      s.suctionNormal[2] = this.curSuctionNormal[i3 + 2];

      // Velocity & speed
      const vx = this.curVel[i3];
      const vy = this.curVel[i3 + 1];
      const vz = this.curVel[i3 + 2];
      s.vel[0] = vx;
      s.vel[1] = vy;
      s.vel[2] = vz;
      s.speed = Math.hypot(vx, vy, vz);
    }
  }
}
