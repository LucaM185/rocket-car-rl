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
    /** Physical nozzle bank layout: 4 back, 2 front, 4 lateral (FL, FR, RL, RR), 4 bottom (none on roof). */
    thrusterNozzles: [
      // 4 back (group 0: rear boost, exhaust -Z)
      { pos: [-0.56, -0.02, -2.14], exhaustDir: [0.0, 0.0, -1.0], group: 0, radius: 0.72, length: 1.45, exterior: true },
      { pos: [-0.20, -0.02, -2.15], exhaustDir: [0.0, 0.0, -1.0], group: 0, radius: 0.78, length: 1.65, exterior: true },
      { pos: [0.20, -0.02, -2.15], exhaustDir: [0.0, 0.0, -1.0], group: 0, radius: 0.78, length: 1.65, exterior: true },
      { pos: [0.56, -0.02, -2.14], exhaustDir: [0.0, 0.0, -1.0], group: 0, radius: 0.72, length: 1.45, exterior: true },
      // 2 front (group 1: retro, exhaust +Z)
      { pos: [-0.46, -0.08, 2.10], exhaustDir: [0.0, 0.0, 1.0], group: 1, radius: 0.56, length: 1.05, exterior: true },
      { pos: [0.46, -0.08, 2.10], exhaustDir: [0.0, 0.0, 1.0], group: 1, radius: 0.56, length: 1.05, exterior: true },
      // 4 lateral (FL, RL push -X / exhaust +X; FR, RR push +X / exhaust -X) — positioned clear of wheel arches
      { pos: [0.96, 0.02, 1.78], exhaustDir: [1.0, 0.0, 0.0], group: 2, radius: 0.62, length: 1.35, exterior: true },  // FL
      { pos: [0.96, 0.02, -1.78], exhaustDir: [1.0, 0.0, 0.0], group: 2, radius: 0.62, length: 1.35, exterior: true }, // RL
      { pos: [-0.96, 0.02, 1.78], exhaustDir: [-1.0, 0.0, 0.0], group: 3, radius: 0.62, length: 1.35, exterior: true }, // FR
      { pos: [-0.96, 0.02, -1.78], exhaustDir: [-1.0, 0.0, 0.0], group: 3, radius: 0.62, length: 1.35, exterior: true }, // RR
      // 4 bottom (groups 4 front pair & 5 rear pair: vertical lift/pitch, exhaust -Y, none on roof)
      { pos: [0.68, -0.35, 1.35], exhaustDir: [0.0, -1.0, 0.0], group: 4, radius: 0.62, length: 1.25, exterior: true },
      { pos: [-0.68, -0.35, 1.35], exhaustDir: [0.0, -1.0, 0.0], group: 4, radius: 0.62, length: 1.25, exterior: true },
      { pos: [0.68, -0.35, -1.35], exhaustDir: [0.0, -1.0, 0.0], group: 5, radius: 0.62, length: 1.25, exterior: true },
      { pos: [-0.68, -0.35, -1.35], exhaustDir: [0.0, -1.0, 0.0], group: 5, radius: 0.62, length: 1.25, exterior: true },
    ] as ReadonlyArray<{
      pos: [number, number, number];
      exhaustDir: [number, number, number];
      group: number;
      boostShare?: number;
      radius: number;
      length: number;
      exterior: boolean;
    }>,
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
