export interface WorldBox {
  center: [number, number, number];
  half: [number, number, number];
  rot: number[]; // row-major 3x3 (9 floats)
  flags: number;
}

export interface WorldArc {
  center: [number, number, number];
  rot: number[]; // row-major 3x3 (9 floats)
  params: [number, number, number, number, number]; // [radius, half_w, half_t, theta_center, theta_half]
  flags: number;
}

export interface WorldData {
  boxes: WorldBox[];
  arcs: WorldArc[];
  goal: [number, number, number];
  goal_radius: number;
}

export interface DebugFrame {
  vel: [number, number, number];
  angvel: [number, number, number];
  rays: number[]; // 16 normalized distances [0..1]
  lidar?: number[]; // 16x16=256 forward long-range fovea depth grid [0..1]
  peri_lidar?: number[]; // 48x12=576 360-deg peripheral depth grid [0..1]
  hull_collision?: number[]; // 7 flags: [front, back, left, right, top, bottom, any_hull]
  action: number[]; // 9 continuous actions
  rew: number;
  cumRew?: number;
  selectedCar?: number;
  terms: Record<string, number>;
  cumTerms?: Record<string, number>;
}

export interface ReplayHeader {
  version: number;
  bin_file: string;
  fps: number;
  num_frames: number;
  num_cars: number;
  floats_per_car: number;
  level_name: string;
  caption: string;
  training_time_s: number;
  obs_ray_dirs: [number, number, number][];
  obs_ray_max_dist: number;
  thruster_pos: [number, number, number][];
  thruster_dir: [number, number, number][];
  wheel_mounts: [number, number, number][];
  world: WorldData;
  debug_car0: DebugFrame[];
}

export interface ReplayManifestEntry {
  id: string;
  label: string;
  file: string;
}

export interface LoadedReplay {
  id: string;
  header: ReplayHeader;
  data: Float32Array; // [num_frames * num_cars * floats_per_car]
}

export interface CarState {
  pos: [number, number, number];
  quat: [number, number, number, number]; // w, x, y, z
  wheelSpin: [number, number, number, number];
  wheelSteer: [number, number];
  thrusters: [number, number, number, number, number, number];
  suctionStrength: number;
  suctionNormal: [number, number, number];
  flags: number;
  alive: boolean;
  success: boolean;
  wheelContact: [boolean, boolean, boolean, boolean];
  speed: number;
  reward: number;
  cumReward?: number;
  vel: [number, number, number]; // world velocity (estimated or from debug_car0)
}

export type CameraMode = "orbit" | "follow" | "cinematic";
export type CarCountMode = "1" | "5" | "10" | "30" | "50" | "all";
