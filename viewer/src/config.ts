export const VIEWER_CONFIG = {
  /** Single config value for the car model glTF path. Set to null or a missing file to use the procedural placeholder. */
  carModelPath: null as string | null,

  /** Scene void color (near-black, no horizon, no skybox). */
  voidColor: 0x040507,

  /** Physics-matched car dimensions (metres, +X left, +Y up, +Z forward). */
  car: {
    halfWidth: 0.96,
    bottomY: -0.35,
    topY: 0.72,
    halfLength: 2.15,
    wheelRadius: 0.34,
    wheelWidth: 0.27,
    defaultWheelMounts: [
      [0.88, -0.1, 1.35],
      [-0.88, -0.1, 1.35],
      [0.88, -0.1, -1.35],
      [-0.88, -0.1, -1.35],
    ] as [number, number, number][],
    defaultThrusterPos: [
      [0.0, 0.0, -2.15],
      [0.0, 0.0, 2.15],
      [0.96, 0.22, 0.0],
      [-0.96, 0.22, 0.0],
      [0.0, -0.35, 1.4],
      [0.0, -0.35, -1.4],
    ] as [number, number, number][],
    defaultThrusterDir: [
      [0.0, 0.0, 1.0],
      [0.0, 0.0, -1.0],
      [-1.0, 0.0, 0.0],
      [1.0, 0.0, 0.0],
      [0.0, 1.0, 0.0],
      [0.0, 1.0, 0.0],
    ] as [number, number, number][],
  },

  /** LOD distance thresholds (metres from active camera). */
  lod: {
    highMaxDist: 16,
    medMaxDist: 42,
  },

  /** Bloom & tone mapping tuned so white clearcoat paint NEVER blooms. */
  post: {
    exposure: 0.96,
    bloomThreshold: 1.85,
    bloomStrength: 0.32,
    bloomRadius: 0.36,
  },

  /** Default WebSocket endpoint for Manual Flight mode. */
  manualFlightWsUrl: "ws://127.0.0.1:8765",

  /** Subtle attribution text shown in corner. */
  attribution:
    "Car: Placeholder wedge · Tesla Roadster 2.0 by Michael (@gmmichaelonearth) CC BY when loaded",
} as const;
