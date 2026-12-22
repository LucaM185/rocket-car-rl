import { VIEWER_CONFIG } from "./config";
import type { CarState, DebugFrame, WorldData } from "./types";

export interface LiveInitPacket {
  mode: "ai" | "manual";
  level: string;
  world: WorldData;
  obs_ray_dirs: [number, number, number][];
  obs_ray_max_dist: number;
  thruster_pos: [number, number, number][];
  thruster_dir: [number, number, number][];
  wheel_mounts: [number, number, number][];
}

export interface ManualFlightSnapshot {
  car: CarState;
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

  public status: "disconnected" | "connecting" | "connected" | "error" = "disconnected";
  public statusMessage = "Idle";
  public mode: "ai" | "manual" = "manual";
  public levelName = "";
  private onStatus?: () => void;
  private onInit?: (pkt: LiveInitPacket) => void;

  constructor(onStatus?: () => void, onInit?: (pkt: LiveInitPacket) => void) {
    this.onStatus = onStatus;
    this.onInit = onInit;
    window.addEventListener("keydown", this.handleKeyDown);
    window.addEventListener("keyup", this.handleKeyUp);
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
    this.disconnect();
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
          if (msg.type === "init" && msg.world) {
            this.mode = msg.mode === "ai" ? "ai" : "manual";
            this.levelName = msg.level ?? "live";
            this.statusMessage =
              this.mode === "ai"
                ? `AI Live (${this.levelName})`
                : `Manual Live (${this.levelName})`;
            this.onInit?.({
              mode: this.mode,
              level: this.levelName,
              world: msg.world,
              obs_ray_dirs: msg.obs_ray_dirs ?? [],
              obs_ray_max_dist: msg.obs_ray_max_dist ?? 40,
              thruster_pos: msg.thruster_pos ?? VIEWER_CONFIG.car.defaultThrusterPos,
              thruster_dir: msg.thruster_dir ?? VIEWER_CONFIG.car.defaultThrusterDir,
              wheel_mounts: msg.wheel_mounts ?? VIEWER_CONFIG.car.defaultWheelMounts,
            });
            this.onStatus?.();
            return;
          }
          if (msg.pos && msg.quat) {
            const vel = msg.vel ?? [0, 0, 0];
            this.latestSnapshot = {
              car: {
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
              },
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
        if (this.status === "connected" || this.status === "connecting") {
          this.status = "disconnected";
          this.statusMessage = "Disconnected";
          this.onStatus?.();
        }
        this.clearTimer();
      };
    } catch {
      this.status = "error";
      this.statusMessage = `WebSocket error (${url})`;
      this.onStatus?.();
    }
  }

  public disconnect(): void {
    this.clearTimer();
    if (this.ws) {
      try {
        this.ws.close();
      } catch {
        // noop
      }
      this.ws = null;
    }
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

  public getSnapshot(): ManualFlightSnapshot | null {
    return this.latestSnapshot;
  }

  public dispose(): void {
    this.disconnect();
    window.removeEventListener("keydown", this.handleKeyDown);
    window.removeEventListener("keyup", this.handleKeyUp);
  }
}
