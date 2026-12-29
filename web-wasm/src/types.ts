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
  vel: [number, number, number];
}

export interface ModelSpec {
  id: string;
  label: string;
  file: string;
}

export interface MapSpec {
  id: string;
  label: string;
  defaultModel: string;
  spawnPos: [number, number, number];
  spawnPosNoise: number;
  spawnYawNoise: number;
  goal: [number, number, number];
  goalRadius: number;
  camera: {
    pos: [number, number, number];
    target: [number, number, number];
  };
  bounds: [number, number, number, number, number, number]; // [xLo, xHi, yLo, yHi, zLo, zHi]
  world: WorldData;
}

export interface MapsManifest {
  maps: MapSpec[];
  models: ModelSpec[];
}

export type CameraMode = "orbit" | "follow";
export type ActiveCarCount = 1 | 15;
