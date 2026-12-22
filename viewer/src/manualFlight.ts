import { VIEWER_CONFIG } from "./config";
import type { CarState, DebugFrame, WorldData } from "./types";

export interface WeightBoundInfo {
  low: number;
  high: number;
  default: number;
  description: string;
}

export interface ServerCatalog {
  levels: Record<string, { name: string; objective: string; weights: Record<string, WeightBoundInfo> }>;
  checkpoints: { path: string; label: string; run: string; name: string }[];
}

export interface TrainHistoryEntry {
  update: number;
  steps: number;
  elapsed_s?: number;
  sps: number;
  train_sr: number;
  eval_sr: number | null;
  mean_return: number;
  pg_loss?: number;
  vf_loss?: number;
  entropy?: number;
  kl?: number;
  difficulty?: number;
  reward_terms?: Record<string, number>;
}

export interface TrainStatusPacket {
  state: "idle" | "training" | "paused" | "done" | "error";
  level: string;
  run_dir?: string;
  update?: number;
  num_updates?: number;
  steps?: number;
  target_steps?: number;
  sps?: number;
  mean_return?: number;
  eval_sr?: number | null;
  train_sr?: number;
  best_eval_sr?: number;
  difficulty?: number;
  kl?: number;
  entropy?: number;
  pg_loss?: number;
  vf_loss?: number;
  error?: string;
  reward_terms?: Record<string, number>;
  history: TrainHistoryEntry[];
  catalog?: ServerCatalog;
}

export interface LiveInitPacket {
  mode: "ai" | "manual";
  level: string;
  num_cars: number;
  world: WorldData;
  obs_ray_dirs: [number, number, number][];
  obs_ray_max_dist: number;
  thruster_pos: [number, number, number][];
  thruster_dir: [number, number, number][];
  wheel_mounts: [number, number, number][];
  bounds?: [number, number, number, number, number, number];
  catalog?: ServerCatalog;
}

export interface ManualFlightSnapshot {
  car: CarState;
  cars: CarState[];
  debug: DebugFrame;
  goal?: [number, number, number];
}

/**
 * Manual Flight mode client:
 *   - Connects via WebSocket to `ws://127.0.0.1:8765`
 *   - Maps keyboard + Gamepad API to 9 continuous actions:
 *       W/S throttle/brake, A/D steer, Space rear boost, Shift front retro,
 *       Q/E left/right thrusters, Z/X underbody front/rear, F suction, R reset, C ceiling test
 *   - Receives live car state + telemetry frames from the Python physics server
 */
export class ManualFlightClient {
  private ws: WebSocket | null = null;
  private keys = new Set<string>();
  private suctionToggle = false;
  private pendingReset = false;
  private pendingCeiling = false;
  private latestSnapshot: ManualFlightSnapshot | null = null;
  private sendTimer: number | null = null;
  private reconnectTimer: number | null = null;
  private wantConnected = false;
  private lastUrl: string = VIEWER_CONFIG.manualFlightWsUrl;

  public status: "disconnected" | "connecting" | "connected" | "error" = "disconnected";
  public statusMessage = "Idle";
  public mode: "ai" | "manual" = "manual";
  public levelName = "";
  private onStatus?: () => void;
  private onInit?: (pkt: LiveInitPacket) => void;
  private onTrainStatus?: (pkt: TrainStatusPacket) => void;
  private onCatalog?: (cat: ServerCatalog) => void;

  constructor(
    onStatus?: () => void,
    onInit?: (pkt: LiveInitPacket) => void,
    onTrainStatus?: (pkt: TrainStatusPacket) => void,
    onCatalog?: (cat: ServerCatalog) => void
  ) {
    this.onStatus = onStatus;
    this.onInit = onInit;
    this.onTrainStatus = onTrainStatus;
    this.onCatalog = onCatalog;
    window.addEventListener("keydown", this.handleKeyDown);
    window.addEventListener("keyup", this.handleKeyUp);
    document.addEventListener("visibilitychange", () => {
      if (!document.hidden && this.wantConnected && (!this.ws || this.ws.readyState >= WebSocket.CLOSING)) {
        this.connect(this.lastUrl);
      }
    });
  }

  private handleKeyDown = (e: KeyboardEvent) => {
    const code = e.code;
    if (this.status === "connected" && ["Space", "ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight"].includes(code)) {
      e.preventDefault();
    }
    if (code === "KeyF" && !e.repeat) this.suctionToggle = !this.suctionToggle;
    if (code === "KeyR" && !e.repeat) this.pendingReset = true;
    if (code === "KeyC" && !e.repeat) this.pendingCeiling = true;
    this.keys.add(code);
  };

  private handleKeyUp = (e: KeyboardEvent) => {
    this.keys.delete(e.code);
  };

  public connect(url: string = VIEWER_CONFIG.manualFlightWsUrl): void {
    this.lastUrl = url;
    this.wantConnected = true;
    this.clearReconnect();
    this.closeSocketOnly();
    this.status = "connecting";
    this.statusMessage = `Connecting to ${url}…`;
    this.onStatus?.();

    try {
      const ws = new WebSocket(url);
      this.ws = ws;

      ws.onopen = () => {
        this.status = "connected";
        this.statusMessage = `Live (${url})`;
        this.onStatus?.();
        this.sendTimer = window.setInterval(() => this.sendInput(), 33);
      };

      ws.onmessage = (ev) => {
        try {
          const msg = JSON.parse(String(ev.data)) as {
            type?: string;
            mode?: "ai" | "manual";
            level?: string;
            num_cars?: number;
            bounds?: [number, number, number, number, number, number];
            catalog?: ServerCatalog;
            world?: WorldData;
            obs_ray_dirs?: [number, number, number][];
            obs_ray_max_dist?: number;
            thruster_pos?: [number, number, number][];
            thruster_dir?: [number, number, number][];
            wheel_mounts?: [number, number, number][];
            pos?: [number, number, number];
            quat?: [number, number, number, number];
            vel?: [number, number, number];
            angvel?: [number, number, number];
            wheel_spin?: [number, number, number, number];
            wheel_steer?: [number, number];
            wheel_contact?: boolean[];
            hull_collision?: number[];
            thruster_level?: [number, number, number, number, number, number];
            suction_strength?: number;
            suction_normal?: [number, number, number];
            rays?: number[];
            lidar?: number[];
            peri_lidar?: number[];
            action?: number[];
            goal?: [number, number, number];
            reward?: number;
            terms?: Record<string, number>;
          };
          if (msg.type === "train_status") {
            const pkt = msg as unknown as TrainStatusPacket;
            if (pkt.catalog) this.onCatalog?.(pkt.catalog);
            this.onTrainStatus?.(pkt);
            return;
          }
          if (msg.type === "catalog" && msg.catalog) {
            this.onCatalog?.(msg.catalog);
            return;
          }
          if (msg.type === "init" && msg.world) {
            this.mode = msg.mode === "ai" ? "ai" : "manual";
            this.levelName = msg.level ?? "live";
            this.statusMessage =
              this.mode === "ai"
                ? `AI Live (${this.levelName})`
                : `Manual Live (${this.levelName})`;
            if (msg.catalog) this.onCatalog?.(msg.catalog);
            this.onInit?.({
              mode: this.mode,
              level: this.levelName,
              num_cars: msg.num_cars ?? 1,
              world: msg.world,
              obs_ray_dirs: msg.obs_ray_dirs ?? [],
              obs_ray_max_dist: msg.obs_ray_max_dist ?? 40,
              thruster_pos: msg.thruster_pos ?? VIEWER_CONFIG.car.defaultThrusterPos,
              thruster_dir: msg.thruster_dir ?? VIEWER_CONFIG.car.defaultThrusterDir,
              wheel_mounts: msg.wheel_mounts ?? VIEWER_CONFIG.car.defaultWheelMounts,
              bounds: (msg as { bounds?: [number, number, number, number, number, number] }).bounds,
              catalog: msg.catalog,
            });
            this.onStatus?.();
            return;
          }
          if (msg.pos && msg.quat) {
            const vel = msg.vel ?? [0, 0, 0];
            const car0: CarState = {
              pos: msg.pos,
              quat: msg.quat,
              wheelSpin: msg.wheel_spin ?? [0, 0, 0, 0],
              wheelSteer: msg.wheel_steer ?? [0, 0],
              thrusters: msg.thruster_level ?? [0, 0, 0, 0, 0, 0],
              suctionStrength: msg.suction_strength ?? 0,
              suctionNormal: msg.suction_normal ?? [0, 1, 0],
              flags: 1,
              alive: true,
              success: false,
              wheelContact: [
                Boolean(msg.wheel_contact?.[0]),
                Boolean(msg.wheel_contact?.[1]),
                Boolean(msg.wheel_contact?.[2]),
                Boolean(msg.wheel_contact?.[3]),
              ],
              speed: Math.hypot(vel[0], vel[1], vel[2]),
              reward: msg.reward ?? 0,
              vel,
            };
            const ext = msg as {
              num_cars?: number;
              cars_pos?: number[];
              cars_quat?: number[];
              cars_wspin?: number[];
              cars_wsteer?: number[];
              cars_wc?: number[];
              cars_thr?: number[];
              cars_suc?: number[];
              cars_snorm?: number[];
            };
            const cars: CarState[] = [];
            const nc = ext.num_cars ?? 1;
            if (ext.cars_pos && ext.cars_quat && ext.cars_pos.length >= nc * 3) {
              for (let i = 0; i < nc; i++) {
                if (i === 0) {
                  cars.push(car0);
                  continue;
                }
                const p3 = i * 3;
                const q4 = i * 4;
                const w2 = i * 2;
                const t6 = i * 6;
                cars.push({
                  pos: [ext.cars_pos[p3], ext.cars_pos[p3 + 1], ext.cars_pos[p3 + 2]],
                  quat: [ext.cars_quat[q4], ext.cars_quat[q4 + 1], ext.cars_quat[q4 + 2], ext.cars_quat[q4 + 3]],
                  wheelSpin: ext.cars_wspin
                    ? [ext.cars_wspin[q4], ext.cars_wspin[q4 + 1], ext.cars_wspin[q4 + 2], ext.cars_wspin[q4 + 3]]
                    : [0, 0, 0, 0],
                  wheelSteer: ext.cars_wsteer ? [ext.cars_wsteer[w2], ext.cars_wsteer[w2 + 1]] : [0, 0],
                  thrusters: ext.cars_thr
                    ? [
                        ext.cars_thr[t6],
                        ext.cars_thr[t6 + 1],
                        ext.cars_thr[t6 + 2],
                        ext.cars_thr[t6 + 3],
                        ext.cars_thr[t6 + 4],
                        ext.cars_thr[t6 + 5],
                      ]
                    : [0, 0, 0, 0, 0, 0],
                  suctionStrength: ext.cars_suc ? ext.cars_suc[i] : 0,
                  suctionNormal: ext.cars_snorm
                    ? [ext.cars_snorm[p3], ext.cars_snorm[p3 + 1], ext.cars_snorm[p3 + 2]]
                    : [0, 1, 0],
                  flags: 1,
                  alive: true,
                  success: false,
                  wheelContact: ext.cars_wc
                    ? [
                        Boolean(ext.cars_wc[q4]),
                        Boolean(ext.cars_wc[q4 + 1]),
                        Boolean(ext.cars_wc[q4 + 2]),
                        Boolean(ext.cars_wc[q4 + 3]),
                      ]
                    : [false, false, false, false],
                  speed: 0,
                  reward: 0,
                  vel: [0, 0, 0],
                });
              }
            } else {
              cars.push(car0);
            }
            this.latestSnapshot = {
              car: car0,
              cars,
              debug: {
                vel,
                angvel: msg.angvel ?? [0, 0, 0],
                rays: msg.rays ?? new Array(16).fill(1),
                lidar: msg.lidar,
                peri_lidar: msg.peri_lidar,
                hull_collision: msg.hull_collision ?? [0, 0, 0, 0, 0, 0, 0],
                action: msg.action ?? this.computeAction(),
                rew: msg.reward ?? 0,
                terms: msg.terms ?? {},
              },
              goal: msg.goal,
            };
          }
        } catch {
          // Ignore malformed packets
        }
      };

      ws.onerror = () => {
        this.status = "error";
        this.statusMessage = `Unable to reach ${url}`;
        this.onStatus?.();
      };

      ws.onclose = () => {
        if (this.ws !== ws) return;
        this.ws = null;
        this.clearTimer();
        if (this.wantConnected) {
          this.status = "connecting";
          this.statusMessage = "Reconnecting…";
          this.onStatus?.();
          this.scheduleReconnect();
        } else if (this.status === "connected" || this.status === "connecting") {
          this.status = "disconnected";
          this.statusMessage = "Disconnected";
          this.onStatus?.();
        }
      };
    } catch {
      this.status = "error";
      this.statusMessage = `WebSocket error (${url})`;
      this.onStatus?.();
    }
  }

  private closeSocketOnly(): void {
    this.clearTimer();
    if (this.ws) {
      const old = this.ws;
      this.ws = null;
      try {
        old.close();
      } catch {
        // noop
      }
    }
  }

  private clearReconnect(): void {
    if (this.reconnectTimer !== null) {
      window.clearTimeout(this.reconnectTimer);
      this.reconnectTimer = null;
    }
  }

  private scheduleReconnect(): void {
    if (this.reconnectTimer !== null || !this.wantConnected) return;
    this.reconnectTimer = window.setTimeout(() => {
      this.reconnectTimer = null;
      if (this.wantConnected && (!this.ws || this.ws.readyState >= WebSocket.CLOSING)) {
        this.connect(this.lastUrl);
      }
    }, 1000);
  }

  public disconnect(): void {
    this.wantConnected = false;
    this.clearReconnect();
    this.closeSocketOnly();
    this.status = "disconnected";
    this.statusMessage = "Idle";
    this.onStatus?.();
  }

  private clearTimer(): void {
    if (this.sendTimer !== null) {
      window.clearInterval(this.sendTimer);
      this.sendTimer = null;
    }
  }

  public computeAction(): number[] {
    let throttle = (this.keys.has("KeyW") || this.keys.has("ArrowUp") ? 1 : 0) -
      (this.keys.has("KeyS") || this.keys.has("ArrowDown") ? 1 : 0);
    let steer = (this.keys.has("KeyA") || this.keys.has("ArrowLeft") ? 1 : 0) -
      (this.keys.has("KeyD") || this.keys.has("ArrowRight") ? 1 : 0);
    let rearBoost = this.keys.has("Space") ? 1 : 0;
    let frontRetro = this.keys.has("ShiftLeft") || this.keys.has("ShiftRight") ? 1 : 0;
    const leftThr = this.keys.has("KeyQ") ? 1 : 0;
    const rightThr = this.keys.has("KeyE") ? 1 : 0;
    const underFront = this.keys.has("KeyZ") ? 1 : 0;
    const underRear = this.keys.has("KeyX") ? 1 : 0;
    let suction = this.suctionToggle ? 1 : 0;

    // Optional Gamepad API blend
    const gp = navigator.getGamepads?.()[0];
    if (gp) {
      if (Math.abs(gp.axes[0]) > 0.08) steer = -gp.axes[0];
      const rt = gp.buttons[7]?.value ?? 0;
      const lt = gp.buttons[6]?.value ?? 0;
      if (rt > 0.05 || lt > 0.05) throttle = rt - lt;
      if (gp.buttons[0]?.pressed) rearBoost = 1;
      if (gp.buttons[1]?.pressed) frontRetro = 1;
      if (gp.buttons[2]?.pressed) suction = 1;
    }

    return [throttle, steer, rearBoost, frontRetro, leftThr, rightThr, underFront, underRear, suction];
  }

  private sendInput(): void {
    if (!this.ws || this.ws.readyState !== WebSocket.OPEN) return;
    const payload = {
      type: "control",
      action: this.computeAction(),
      reset: this.pendingReset,
      ceiling_test: this.pendingCeiling,
    };
    this.pendingReset = false;
    this.pendingCeiling = false;
    this.ws.send(JSON.stringify(payload));
  }

  public sendSetPole(x: number, y: number, z: number): void {
    if (!this.ws || this.ws.readyState !== WebSocket.OPEN) return;
    this.ws.send(JSON.stringify({ type: "set_pole", pos: [x, y, z] }));
  }

  public sendRandomPole(): void {
    if (!this.ws || this.ws.readyState !== WebSocket.OPEN) return;
    this.ws.send(JSON.stringify({ type: "random_pole" }));
  }

  public sendReset(): void {
    if (!this.ws || this.ws.readyState !== WebSocket.OPEN) return;
    this.ws.send(JSON.stringify({ type: "reset" }));
  }

  public sendCommand(payload: Record<string, unknown>): void {
    if (!this.ws || this.ws.readyState !== WebSocket.OPEN) return;
    this.ws.send(JSON.stringify(payload));
  }

  public getSnapshot(): ManualFlightSnapshot | null {
    return this.latestSnapshot;
  }

  public dispose(): void {
    this.disconnect();
    window.removeEventListener("keydown", this.handleKeyDown);
    window.removeEventListener("keyup", this.handleKeyUp);
  }
}
