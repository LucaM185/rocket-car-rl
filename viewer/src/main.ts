import "./style.css";
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { RoomEnvironment } from "three/examples/jsm/environments/RoomEnvironment.js";
import { EffectComposer } from "three/examples/jsm/postprocessing/EffectComposer.js";
import { OutputPass } from "three/examples/jsm/postprocessing/OutputPass.js";
import { RenderPass } from "three/examples/jsm/postprocessing/RenderPass.js";
import { UnrealBloomPass } from "three/examples/jsm/postprocessing/UnrealBloomPass.js";

import { CarFleetRenderer } from "./carModel";
import { VIEWER_CONFIG } from "./config";
import { DebuggerOverlay, drawLidarCanvases, formatTelemetryHTML, type DebugOverlayState } from "./debugger";
import { SuctionRenderer } from "./effects/suction";
import { ThrusterRenderer } from "./effects/thrusters";
import { ManualFlightClient, type LiveInitPacket, type ServerCatalog } from "./manualFlight";
import { createEmptyCarState, loadManifest, loadReplay, sampleCarState } from "./replay";
import type {
  CameraMode,
  CarCountMode,
  CarState,
  LoadedReplay,
  ReplayManifestEntry,
} from "./types";
import { buildWorldVisuals, type WorldVisuals } from "./world";

declare global {
  interface Window {
    __viewerReady?: boolean;
    __setCamera?: (pos: [number, number, number], target: [number, number, number]) => void;
    __setFrame?: (frame: number) => void;
    __renderOnce?: () => void;
    __viewerError?: string;
  }
}

class RocketCarViewer {
  private readonly container: HTMLElement;
  private readonly hudRoot: HTMLElement;

  private readonly renderer: THREE.WebGLRenderer;
  private readonly scene: THREE.Scene;
  private readonly camera: THREE.PerspectiveCamera;
  private readonly controls: OrbitControls;
  private readonly composer: EffectComposer;
  private readonly bloomPass: UnrealBloomPass;

  private manifest: ReplayManifestEntry[] = [];
  private replay: LoadedReplay | null = null;
  private worldVisuals: WorldVisuals | null = null;
  private carFleet: CarFleetRenderer | null = null;
  private thrusters: ThrusterRenderer | null = null;
  private suction: SuctionRenderer | null = null;
  private debuggerOverlay: DebuggerOverlay | null = null;

  private carStates: CarState[] = [];
  private cameraMode: CameraMode = "orbit";
  private carCountMode: CarCountMode = "all";
  private playing = true;
  private playbackSpeed = 1.0;
  private frameFloat = 0;
  private simClock = 0;
  private lastPerfTime = performance.now();
  private lastTelemetryTime = 0;
  private exportActive = false;

  private debugOpts: DebugOverlayState = {
    enabled: false,
    rays: true,
    contacts: true,
    suction: true,
    velocity: true,
    goal: true,
  };

  private manualFlightMode = false;
  private manualFlight: ManualFlightClient;
  private elTrainUiBtn!: HTMLButtonElement;
  private cameraFramedLevel: string | null = null;
  private movePoleMode = false;
  private glassWalls = true;
  private showRewardLabels = false;
  private selectedCarIdx = 0;
  private lastVisibleCount = 0;
  private rewardLabelsLayer!: HTMLDivElement;
  private rewardLabelEls: HTMLDivElement[] = [];
  private elTelemetryTitle!: HTMLElement;
  private liveGoal: [number, number, number] = [0, 0.72, 18];
  private liveBounds: [number, number, number, number, number, number] = [-250, 250, -10, 40, -250, 250];
  private liveNumCars = 1;
  private readonly raycaster = new THREE.Raycaster();
  private readonly pointerNdc = new THREE.Vector2();
  private readonly floorPlane = new THREE.Plane(new THREE.Vector3(0, 1, 0), 0);
  private readonly tmpHit = new THREE.Vector3();
  private readonly hoverRing: THREE.Mesh;

  // UI refs
  private elReplaySelect!: HTMLSelectElement;
  private elLiveLevelSelect!: HTMLSelectElement;
  private elLiveCkptSelect!: HTMLSelectElement;
  private elLiveLoadBtn!: HTMLButtonElement;
  private liveCatalog: ServerCatalog | null = null;
  private elCaption!: HTMLElement;
  private elTrainTime!: HTMLElement;
  private elPlayBtn!: HTMLButtonElement;
  private elScrub!: HTMLInputElement;
  private elFrameReadout!: HTMLElement;
  private elTelemetryPanel!: HTMLElement;
  private elTelemetryBody!: HTMLElement;
  private elFlightBtn!: HTMLButtonElement;
  private elFlightStatus!: HTMLElement;

  private readonly tmpVec = new THREE.Vector3();
  private readonly tmpCarPos = new THREE.Vector3();
  private readonly tmpCarQuat = new THREE.Quaternion();
  private readonly tmpFollowTarget = new THREE.Vector3();
  private readonly tmpFollowCam = new THREE.Vector3();
  private readonly query = new URLSearchParams(window.location.search);

  constructor() {
    this.container = document.getElementById("canvas-wrap")!;
    this.hudRoot = document.getElementById("hud-root")!;

    if (this.query.get("hud") === "0") {
      document.body.classList.add("hide-hud");
    }

    // Renderer (optimized: cap DPR at 1.25, no preserveDrawingBuffer overhead, 1024 shadow map)
    this.renderer = new THREE.WebGLRenderer({
      antialias: true,
      powerPreference: "high-performance",
      preserveDrawingBuffer: false,
    });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 1.25));
    this.renderer.setSize(window.innerWidth, window.innerHeight);
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = VIEWER_CONFIG.post.exposure;
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    this.container.appendChild(this.renderer.domElement);

    // Scene (pitch-dark void, no skybox, no horizon)
    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(VIEWER_CONFIG.voidColor);

    // Subtle studio reflections via RoomEnvironment for clearcoat car paint
    const pmrem = new THREE.PMREMGenerator(this.renderer);
    const roomEnv = new RoomEnvironment();
    this.scene.environment = pmrem.fromScene(roomEnv, 0.04).texture;
    // Keep env reflections subtle so matte dark slabs stay dark, void stays pitch black, and white paint never blooms
    this.scene.environmentIntensity = 0.28;
    roomEnv.dispose();
    pmrem.dispose();

    // Base lighting (kept restrained so corner light pools dominate and white clearcoat never blows out)
    const hemi = new THREE.HemisphereLight(0xaec2e6, 0x0a0d14, 0.22);
    this.scene.add(hemi);

    const keyDir = new THREE.DirectionalLight(0xeef3ff, 0.78);
    keyDir.position.set(16, 26, -12);
    keyDir.castShadow = true;
    keyDir.shadow.mapSize.set(1024, 1024);
    keyDir.shadow.camera.near = 2;
    keyDir.shadow.camera.far = 110;
    const sc = 40;
    keyDir.shadow.camera.left = -sc;
    keyDir.shadow.camera.right = sc;
    keyDir.shadow.camera.top = sc;
    keyDir.shadow.camera.bottom = -sc;
    keyDir.shadow.bias = -0.0005;
    keyDir.shadow.normalBias = 0.04;
    this.scene.add(keyDir);

    const rimDir = new THREE.DirectionalLight(0x88a8dc, 0.36);
    rimDir.position.set(-18, 10, 48);
    this.scene.add(rimDir);

    // Camera + OrbitControls (zoom-to-cursor + snappy damping + screen-space pan so it never swings dumbly around origin)
    this.camera = new THREE.PerspectiveCamera(48, window.innerWidth / window.innerHeight, 0.1, 800);
    this.camera.position.set(-22, 16, -24);
    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.14;
    this.controls.screenSpacePanning = true;
    this.controls.zoomToCursor = true;
    this.controls.minDistance = 2.0;
    this.controls.maxDistance = 420.0;
    this.controls.target.set(0, 1.0, 14);
    // Never fight the user: dragging immediately yields follow/cinematic back to free orbit!
    this.controls.addEventListener("start", () => {
      if (this.cameraMode !== "orbit") {
        this.cameraMode = "orbit";
        this.hudRoot.querySelectorAll("#cam-group button").forEach((b) => b.classList.remove("active"));
        this.hudRoot.querySelector('#cam-group button[data-cam="orbit"]')?.classList.add("active");
      }
    });
    this.controls.update();

    // Post-processing: half-resolution bloom + OutputPass (skips expensive full-screen SMAA pass)
    const size = new THREE.Vector2(Math.max(1, Math.floor(window.innerWidth * 0.5)), Math.max(1, Math.floor(window.innerHeight * 0.5)));
    this.composer = new EffectComposer(this.renderer);
    this.composer.addPass(new RenderPass(this.scene, this.camera));
    this.bloomPass = new UnrealBloomPass(
      size,
      VIEWER_CONFIG.post.bloomStrength,
      VIEWER_CONFIG.post.bloomRadius,
      VIEWER_CONFIG.post.bloomThreshold
    );
    this.composer.addPass(this.bloomPass);
    this.composer.addPass(new OutputPass());

    this.manualFlight = new ManualFlightClient(
      () => this.updateFlightUI(),
      (pkt) => this.handleLiveInit(pkt),
      undefined,
      (cat) => this.updateLiveCatalog(cat)
    );

    this.applyQueryDefaults();
    this.buildHUD();

    // Cursor placement preview ring for placing the pole on floors or the floating island
    const hrGeo = new THREE.RingGeometry(0.75, 1.05, 32);
    hrGeo.rotateX(-Math.PI / 2);
    const hrMat = new THREE.MeshBasicMaterial({
      color: new THREE.Color(0.55, 2.1, 3.0),
      transparent: true,
      opacity: 0.78,
      side: THREE.DoubleSide,
      toneMapped: false,
      depthWrite: false,
    });
    this.hoverRing = new THREE.Mesh(hrGeo, hrMat);
    this.hoverRing.visible = false;
    this.scene.add(this.hoverRing);

    window.addEventListener("resize", this.onResize);
    window.addEventListener("keydown", this.onHotkey);

    // Expose deterministic hooks for visual verification
    window.__setCamera = (pos, target) => {
      this.cameraMode = "orbit";
      this.camera.position.set(pos[0], pos[1], pos[2]);
      this.controls.target.set(target[0], target[1], target[2]);
      this.controls.update();
      this.renderFrame();
    };
    window.__setFrame = (frame: number) => {
      if (!this.replay) return;
      this.frameFloat = Math.max(0, Math.min(this.replay.header.num_frames - 1, frame));
      this.simClock = this.frameFloat / (this.replay.header.fps || 30) + 1.25;
      this.syncFrameUI();
      this.renderFrame();
    };
    window.__renderOnce = () => this.renderFrame();

    void this.init();
  }

  private applyQueryDefaults(): void {
    const dbg = this.query.get("debug");
    if (dbg === "1") this.debugOpts.enabled = true;
    const cars = this.query.get("cars");
    if (cars === "1" || cars === "5" || cars === "10" || cars === "30" || cars === "50" || cars === "all") {
      this.carCountMode = cars;
    }
    const play = this.query.get("play");
    if (play === "0") this.playing = false;
  }

  private buildHUD(): void {
    this.hudRoot.innerHTML = `
      <div class="hud-panel hud-top-left" style="max-width:340px;">
        <div class="hud-title-row">
          <div class="hud-brand"><span class="hud-dot"></span>ROCKET CAR RL</div>
          <span style="font-size:10px;color:#8b9ab0;">3D PLAYGROUND</span>
        </div>
        <select id="replay-select"></select>
        <div id="live-switcher" style="display:flex;flex-direction:column;gap:4px;margin-top:6px;padding-top:6px;border-top:1px solid rgba(148,163,184,0.16);">
          <div style="display:flex;gap:4px;align-items:center;">
            <select id="live-level-select" title="Switch live environment" style="flex:1;min-width:0;"></select>
            <button id="live-load-btn" style="padding:4px 9px;white-space:nowrap;">Load</button>
          </div>
          <select id="live-ckpt-select" title="Choose trained model or Manual Flight" style="width:100%;"></select>
        </div>
        <div class="hud-caption">
          <span id="replay-caption">Loading…</span>
          <b id="train-time"></b>
        </div>
      </div>

      <div class="hud-top-right">
        <div class="hud-panel" style="display:flex;flex-direction:column;gap:6px;align-items:flex-end;max-width:520px;">
          <div class="btn-group" id="cam-group">
            <button data-cam="orbit" class="active">Orbit</button>
            <button data-cam="follow">Follow</button>
            <button data-cam="cinematic">Cinematic</button>
          </div>
          <div class="btn-group" id="cars-group">
            <button data-cars="1">1</button>
            <button data-cars="5">5</button>
            <button data-cars="10">10</button>
            <button data-cars="30">30</button>
            <button data-cars="50">50</button>
            <button data-cars="all" class="active">All</button>
            <button id="rewards-toggle" title="Toggle floating reward numbers above cars">Rewards</button>
            <button id="debug-toggle">Debug</button>
          </div>
          <div class="btn-group" style="flex-wrap:wrap;justify-content:flex-end;">
            <button id="flight-btn">Live / Manual</button>
            <button id="move-pole-btn">Move Pole</button>
            <button id="rand-pole-btn">Random Pole</button>
            <button id="reset-car-btn" title="Reset car(s) to start (R)">Reset Car</button>
            <button id="glass-walls-btn" class="active" title="Toggle transparent ceiling & outer side walls">Glass Walls</button>
            <button id="train-ui-btn" title="Open dedicated Training Studio in a new tab">Train UI ↗</button>
            <button id="runs-ui-btn" title="Open Runs & Gemma Explorer in a new tab">Runs ↗</button>
            <button id="png-btn">PNG</button>
            <button id="webm-btn">1080p60 WebM</button>
          </div>
          <div class="flight-status hidden" id="flight-status"></div>
        </div>

        <div class="hud-panel hud-telemetry" id="telemetry-panel">
          <div class="tel-header">
            <span id="telemetry-title">Telemetry (Car 0)</span>
          </div>
          <div class="overlay-toggles" id="overlay-toggles">
            <button data-ov="rays" class="active">Rays</button>
            <button data-ov="contacts" class="active">Wheels</button>
            <button data-ov="suction" class="active">Suction</button>
            <button data-ov="velocity" class="active">Vel</button>
            <button data-ov="goal" class="active">Goal</button>
          </div>
          <div id="telemetry-body"></div>
        </div>
      </div>

      <div class="hud-panel hud-bottom">
        <button id="play-btn">Pause</button>
        <div class="scrub-wrap">
          <input id="scrub" type="range" min="0" max="100" step="0.1" value="0" />
          <span class="frame-readout" id="frame-readout">0 / 0</span>
        </div>
        <div class="btn-group" id="speed-group">
          <button data-speed="0.1">0.1x</button>
          <button data-speed="0.25">0.25x</button>
          <button data-speed="0.5">0.5x</button>
          <button data-speed="1" class="active">1x</button>
        </div>
      </div>

      <div class="hud-credits">${VIEWER_CONFIG.attribution}</div>
    `;

    this.elReplaySelect = this.hudRoot.querySelector("#replay-select")!;
    this.elLiveLevelSelect = this.hudRoot.querySelector("#live-level-select")!;
    this.elLiveCkptSelect = this.hudRoot.querySelector("#live-ckpt-select")!;
    this.elLiveLoadBtn = this.hudRoot.querySelector("#live-load-btn")!;
    this.elCaption = this.hudRoot.querySelector("#replay-caption")!;
    this.elTrainTime = this.hudRoot.querySelector("#train-time")!;
    this.elPlayBtn = this.hudRoot.querySelector("#play-btn")!;
    this.elScrub = this.hudRoot.querySelector("#scrub")!;
    this.elFrameReadout = this.hudRoot.querySelector("#frame-readout")!;
    this.elTelemetryPanel = this.hudRoot.querySelector("#telemetry-panel")!;
    this.elTelemetryTitle = this.hudRoot.querySelector("#telemetry-title")!;
    this.elTelemetryBody = this.hudRoot.querySelector("#telemetry-body")!;
    this.rewardLabelsLayer = document.createElement("div");
    this.rewardLabelsLayer.className = "reward-labels-layer hidden";
    this.container.appendChild(this.rewardLabelsLayer);
    this.elFlightBtn = this.hudRoot.querySelector("#flight-btn")!;
    this.elFlightStatus = this.hudRoot.querySelector("#flight-status")!;
    this.elTrainUiBtn = this.hudRoot.querySelector("#train-ui-btn")!;

    this.elReplaySelect.addEventListener("change", () => {
      const entry = this.manifest.find((m) => m.id === this.elReplaySelect.value);
      if (entry) void this.loadAndActivateReplay(entry);
    });

    const loadSelectedLiveEnv = () => {
      const level = this.elLiveLevelSelect.value;
      const ckpt = this.elLiveCkptSelect.value;
      if (!level) return;
      if (!this.manualFlightMode) {
        this.toggleManualFlight();
      }
      this.manualFlight.sendCommand({
        type: "start_sim",
        level,
        checkpoint: ckpt || "",
        num_cars: ckpt ? 50 : 1,
      });
    };
    this.elLiveLevelSelect.addEventListener("change", () => {
      this.selectBestCheckpointForLevel(this.elLiveLevelSelect.value);
      loadSelectedLiveEnv();
    });
    this.elLiveLoadBtn.addEventListener("click", loadSelectedLiveEnv);
    this.elLiveCkptSelect.addEventListener("change", loadSelectedLiveEnv);

    this.elPlayBtn.addEventListener("click", () => {
      this.playing = !this.playing;
      this.elPlayBtn.textContent = this.playing ? "Pause" : "Play";
    });

    this.elScrub.addEventListener("input", () => {
      this.frameFloat = parseFloat(this.elScrub.value);
      this.syncFrameUI();
    });

    this.hudRoot.querySelectorAll<HTMLButtonElement>("#cam-group button").forEach((btn) => {
      btn.addEventListener("click", () => {
        this.cameraMode = btn.dataset.cam as CameraMode;
        this.hudRoot.querySelectorAll("#cam-group button").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
      });
    });

    this.hudRoot.querySelectorAll<HTMLButtonElement>("#cars-group button[data-cars]").forEach((btn) => {
      btn.addEventListener("click", () => {
        this.carCountMode = btn.dataset.cars as CarCountMode;
        this.hudRoot.querySelectorAll("#cars-group button[data-cars]").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
      });
    });

    const rewBtn = this.hudRoot.querySelector<HTMLButtonElement>("#rewards-toggle")!;
    rewBtn.addEventListener("click", () => {
      this.showRewardLabels = !this.showRewardLabels;
      rewBtn.classList.toggle("active", this.showRewardLabels);
      this.rewardLabelsLayer.classList.toggle("hidden", !this.showRewardLabels);
    });

    const dbgBtn = this.hudRoot.querySelector<HTMLButtonElement>("#debug-toggle")!;
    const refreshDebugPanel = () => {
      dbgBtn.classList.toggle("active", this.debugOpts.enabled);
      this.elTelemetryPanel.classList.toggle("hidden", !this.debugOpts.enabled);
    };
    dbgBtn.addEventListener("click", () => {
      this.debugOpts.enabled = !this.debugOpts.enabled;
      refreshDebugPanel();
    });
    refreshDebugPanel();

    this.hudRoot.querySelectorAll<HTMLButtonElement>("#overlay-toggles button").forEach((btn) => {
      btn.addEventListener("click", () => {
        const key = btn.dataset.ov as keyof Omit<DebugOverlayState, "enabled">;
        this.debugOpts[key] = !this.debugOpts[key];
        btn.classList.toggle("active", this.debugOpts[key]);
      });
    });

    this.hudRoot.querySelectorAll<HTMLButtonElement>("#speed-group button").forEach((btn) => {
      btn.addEventListener("click", () => {
        this.playbackSpeed = parseFloat(btn.dataset.speed || "1");
        this.hudRoot.querySelectorAll("#speed-group button").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
      });
    });

    this.elFlightBtn.addEventListener("click", () => this.toggleManualFlight());
    const movePoleBtn = this.hudRoot.querySelector<HTMLButtonElement>("#move-pole-btn")!;
    movePoleBtn.addEventListener("click", () => {
      // Auto-connect to the live server so moving the pole actually controls the AI car
      if (!this.manualFlightMode) {
        this.toggleManualFlight();
      }
      this.movePoleMode = !this.movePoleMode;
      movePoleBtn.classList.toggle("active", this.movePoleMode);
      this.renderer.domElement.style.cursor = this.movePoleMode ? "crosshair" : "";
    });
    this.hudRoot.querySelector("#rand-pole-btn")!.addEventListener("click", () => {
      if (!this.manualFlightMode) {
        this.toggleManualFlight();
      }
      if (this.manualFlightMode) {
        this.manualFlight.sendRandomPole();
      }
    });
    this.hudRoot.querySelector("#reset-car-btn")!.addEventListener("click", () => {
      if (!this.manualFlightMode) {
        this.toggleManualFlight();
      }
      if (this.manualFlightMode) {
        this.manualFlight.sendReset();
      }
    });
    const glassBtn = this.hudRoot.querySelector<HTMLButtonElement>("#glass-walls-btn")!;
    glassBtn.addEventListener("click", () => {
      this.glassWalls = !this.glassWalls;
      glassBtn.classList.toggle("active", this.glassWalls);
      this.worldVisuals?.setEnclosureTransparent(this.glassWalls);
    });
    this.elTrainUiBtn.addEventListener("click", () => {
      window.open("./train.html", "_blank", "noopener");
    });
    this.hudRoot.querySelector("#runs-ui-btn")?.addEventListener("click", () => {
      window.open("./runs.html", "_blank", "noopener");
    });
    let downX = 0;
    let downY = 0;
    const pickSurface = (clientX: number, clientY: number): THREE.Vector3 | null => {
      const rect = this.renderer.domElement.getBoundingClientRect();
      this.pointerNdc.x = ((clientX - rect.left) / rect.width) * 2 - 1;
      this.pointerNdc.y = -((clientY - rect.top) / rect.height) * 2 + 1;
      this.raycaster.setFromCamera(this.pointerNdc, this.camera);
      // Raycast real slab/island meshes first so hovering/clicking the floating island lands ON TOP!
      if (this.worldVisuals && this.worldVisuals.surfaceMeshes.length > 0) {
        const hits = this.raycaster.intersectObjects(this.worldVisuals.surfaceMeshes, false);
        if (hits.length > 0) {
          // Prefer upward-facing top surfaces
          const topHit = hits.find((h) => h.face && h.face.normal.clone().transformDirection(h.object.matrixWorld).y > 0.5) ?? hits[0];
          return this.tmpHit.copy(topHit.point);
        }
      }
      if (this.raycaster.ray.intersectPlane(this.floorPlane, this.tmpHit)) {
        return this.tmpHit;
      }
      return null;
    };
    this.renderer.domElement.addEventListener("pointermove", (e) => {
      if (!this.movePoleMode && !e.shiftKey) {
        this.hoverRing.visible = false;
        return;
      }
      const hit = pickSurface(e.clientX, e.clientY);
      if (hit) {
        const [xLo, xHi, , , zLo, zHi] = this.liveBounds;
        this.hoverRing.visible = true;
        this.hoverRing.position.set(
          Math.max(xLo, Math.min(xHi, hit.x)),
          hit.y + 0.06,
          Math.max(zLo, Math.min(zHi, hit.z))
        );
      } else {
        this.hoverRing.visible = false;
      }
    });
    this.renderer.domElement.addEventListener("pointerdown", (e) => {
      downX = e.clientX;
      downY = e.clientY;
    });
    const pickCarAtPointer = (clientX: number, clientY: number): number => {
      const count = this.lastVisibleCount;
      if (count <= 0) return -1;
      const rect = this.renderer.domElement.getBoundingClientRect();
      this.pointerNdc.x = ((clientX - rect.left) / rect.width) * 2 - 1;
      this.pointerNdc.y = -((clientY - rect.top) / rect.height) * 2 + 1;
      this.raycaster.setFromCamera(this.pointerNdc, this.camera);
      const ray = this.raycaster.ray;
      let bestIdx = -1;
      let bestDist = Infinity;
      for (let i = 0; i < count; i++) {
        const c = this.carStates[i];
        if (!c) continue;
        this.tmpCarPos.set(c.pos[0], c.pos[1] + 0.35, c.pos[2]);
        const dSq = ray.distanceSqToPoint(this.tmpCarPos);
        if (dSq <= 2.3 * 2.3) {
          const camDist = this.camera.position.distanceTo(this.tmpCarPos);
          if (camDist < bestDist) {
            bestDist = camDist;
            bestIdx = i;
          }
        }
      }
      return bestIdx;
    };

    this.renderer.domElement.addEventListener("pointerup", (e) => {
      if (e.button !== 0) return;
      // Ignore camera orbit drags
      if (Math.hypot(e.clientX - downX, e.clientY - downY) > 6) return;

      // 1. Clicking directly on a car selects & tracks it (unless Shift-clicking to force pole placement)
      if (!e.shiftKey) {
        const hitCar = pickCarAtPointer(e.clientX, e.clientY);
        if (hitCar >= 0) {
          this.selectTrackedCar(hitCar, true);
          return;
        }
      }

      if (!this.movePoleMode && !e.shiftKey) return;
      if (!this.manualFlightMode) {
        this.toggleManualFlight();
      }
      const hit = pickSurface(e.clientX, e.clientY);
      if (hit) {
        const [xLo, xHi, yLo, yHi, zLo, zHi] = this.liveBounds;
        const px = Math.max(xLo, Math.min(xHi, hit.x));
        const py = Math.max(Math.max(0.72, yLo), Math.min(yHi, hit.y + 0.72));
        const pz = Math.max(zLo, Math.min(zHi, hit.z));
        this.liveGoal = [px, py, pz];
        this.worldVisuals?.setGoalPosition(px, py, pz);
        if (this.manualFlightMode) {
          this.manualFlight.sendSetPole(px, py, pz);
        }
      }
    });
    this.hudRoot.querySelector("#png-btn")!.addEventListener("click", () => this.exportPNG());
    this.hudRoot.querySelector("#webm-btn")!.addEventListener("click", () => void this.exportWebM());
  }

  private toggleManualFlight(): void {
    this.manualFlightMode = !this.manualFlightMode;
    if (this.manualFlightMode) {
      this.elFlightBtn.classList.add("flight-on");
      this.elFlightStatus.classList.remove("hidden");
      this.debugOpts.enabled = true;
      this.elTelemetryPanel.classList.remove("hidden");
      this.hudRoot.querySelector("#debug-toggle")?.classList.add("active");
      this.manualFlight.connect();
    } else {
      this.elFlightBtn.classList.remove("flight-on");
      this.elFlightStatus.classList.add("hidden");
      this.manualFlight.disconnect();
    }
    this.updateFlightUI();
  }

  private handleLiveInit(pkt: LiveInitPacket): void {
    // Rebuild the 3D scene from the live server's actual level geometry!
    if (this.worldVisuals) {
      this.scene.remove(this.worldVisuals.group);
      this.worldVisuals.dispose();
    }
    if (this.carFleet) {
      this.scene.remove(this.carFleet.group);
      this.carFleet.dispose();
    }
    if (this.thrusters) {
      this.scene.remove(this.thrusters.group);
      this.thrusters.dispose();
    }
    if (this.suction) {
      this.scene.remove(this.suction.group);
      this.suction.dispose();
    }
    if (this.debuggerOverlay) {
      this.scene.remove(this.debuggerOverlay.group);
      this.debuggerOverlay.dispose();
    }

    this.worldVisuals = buildWorldVisuals(pkt.world);
    this.worldVisuals.setEnclosureTransparent(this.glassWalls);
    this.scene.add(this.worldVisuals.group);
    this.liveGoal = [...pkt.world.goal] as [number, number, number];
    this.liveNumCars = Math.max(1, pkt.num_cars || 1);
    if (pkt.bounds && pkt.bounds.length === 6) {
      this.liveBounds = pkt.bounds;
    } else {
      this.liveBounds = [-250, 250, -10, 40, -250, 250];
    }

    this.carStates = Array.from({ length: this.liveNumCars }, () => createEmptyCarState());
    this.carFleet = new CarFleetRenderer(this.liveNumCars, pkt.wheel_mounts);
    this.thrusters = new ThrusterRenderer(this.liveNumCars, pkt.thruster_pos, pkt.thruster_dir);
    this.suction = new SuctionRenderer(this.liveNumCars);
    this.debuggerOverlay = new DebuggerOverlay(pkt.obs_ray_dirs, pkt.obs_ray_max_dist, pkt.wheel_mounts);
    this.scene.add(this.carFleet.group, this.thrusters.group, this.suction.group, this.debuggerOverlay.group);

    if (pkt.catalog) {
      this.updateLiveCatalog(pkt.catalog, pkt.level, pkt.checkpoint);
    } else if (this.elLiveLevelSelect && pkt.level) {
      this.elLiveLevelSelect.value = pkt.level;
    }

    this.elCaption.textContent =
      pkt.mode === "ai"
        ? `LIVE AI (${this.liveNumCars} cars): ${pkt.level} — Click anywhere to move pole`
        : `LIVE MANUAL: ${pkt.level}`;
    this.elTrainTime.textContent = pkt.mode === "ai" ? `Live policy · ${this.liveNumCars} cars` : "Keyboard / Gamepad";

    // Auto-enable Move Pole when connected to an AI pole-chase server
    if (pkt.mode === "ai") {
      this.movePoleMode = true;
      const moveBtn = this.hudRoot.querySelector<HTMLButtonElement>("#move-pole-btn");
      moveBtn?.classList.add("active");
      this.renderer.domElement.style.cursor = "crosshair";
    }

    // Only re-frame the camera when switching to a genuinely NEW level (never yank on reconnects/checkpoints/train broadcasts!)
    if (this.cameraFramedLevel !== pkt.level) {
      this.cameraFramedLevel = pkt.level;
      this.cameraMode = "orbit";
      let cx = 0, cy = 2.0, cz = 12.0;
      let spanZ = 60.0;
      if (pkt.world.boxes && pkt.world.boxes.length > 0) {
        let zLo = Infinity, zHi = -Infinity, yLo = Infinity, yHi = -Infinity, xLo = Infinity, xHi = -Infinity;
        for (const b of pkt.world.boxes) {
          zLo = Math.min(zLo, b.center[2] - b.half[2]);
          zHi = Math.max(zHi, b.center[2] + b.half[2]);
          yLo = Math.min(yLo, b.center[1] - b.half[1]);
          yHi = Math.max(yHi, b.center[1] + b.half[1]);
          xLo = Math.min(xLo, b.center[0] - b.half[0]);
          xHi = Math.max(xHi, b.center[0] + b.half[0]);
        }
        cx = 0.5 * (xLo + xHi);
        cy = 0.5 * (yLo + yHi);
        cz = 0.5 * (zLo + zHi);
        spanZ = Math.max(30.0, zHi - zLo);
      }
      if (pkt.level === "level10_gauntlet") {
        this.camera.position.set(cx - spanZ * 0.42, cy + spanZ * 0.34, cz - spanZ * 0.36);
        this.controls.target.set(cx, cy + 1.0, cz);
      } else if (pkt.level === "level11_vision_holes") {
        this.camera.position.set(-28, 22, -16);
        this.controls.target.set(0, 4.0, 52);
      } else {
        this.camera.position.set(-34, 26, -34);
        this.controls.target.set(0, 2.5, 2);
      }
      this.controls.update();
    }
    this.updateFlightUI();
  }

  private updateLiveCatalog(cat: ServerCatalog, activeLevel?: string, activeCheckpoint?: string): void {
    this.liveCatalog = cat;
    const curLvl = activeLevel || this.elLiveLevelSelect.value || this.manualFlight.levelName || "level15_omni_proc";
    const levelNames = Object.keys(cat.levels || {});
    if (levelNames.length > 0) {
      this.elLiveLevelSelect.innerHTML = levelNames
        .map((name) => `<option value="${name}">${name}</option>`)
        .join("");
      if (levelNames.includes(curLvl)) {
        this.elLiveLevelSelect.value = curLvl;
      }
    }
    const prevCkpt = activeCheckpoint !== undefined ? activeCheckpoint : this.elLiveCkptSelect.value;
    const ckpts = cat.checkpoints || [];
    this.elLiveCkptSelect.innerHTML = [
      `<option value="auto">Auto (Latest Model)</option>`,
      `<option value="">Manual Flight (Keyboard / Gamepad)</option>`,
      ...ckpts.map((c) => `<option value="${c.path}">${c.label}</option>`),
    ].join("");
    if (prevCkpt && (prevCkpt === "auto" || ckpts.some((c) => c.path === prevCkpt))) {
      this.elLiveCkptSelect.value = prevCkpt;
    } else {
      this.selectBestCheckpointForLevel(this.elLiveLevelSelect.value);
    }
  }

  private selectBestCheckpointForLevel(levelName: string): void {
    if (!this.liveCatalog) return;
    const ckpts = this.liveCatalog.checkpoints || [];
    // Checkpoints are sorted newest-first: pick latest matching best.pt, or overall latest model!
    const match =
      ckpts.find((c) => c.run.startsWith(levelName) && c.name === "best.pt") ||
      ckpts.find((c) => c.run.startsWith(levelName)) ||
      ckpts[0];
    if (match) {
      this.elLiveCkptSelect.value = match.path;
    }
  }

  private updateFlightUI(): void {
    if (!this.manualFlightMode) return;
    if (this.manualFlight.mode === "ai") {
      this.elFlightStatus.textContent = `${this.manualFlight.statusMessage} · Click or Shift+Click to move pole · R reset`;
    } else {
      this.elFlightStatus.textContent = `${this.manualFlight.statusMessage} · WASD/Space/Shift/Q/E/Z/X/F/R/C`;
    }
  }

  private async init(): Promise<void> {
    try {
      this.manifest = await loadManifest();
      this.elReplaySelect.innerHTML = this.manifest
        .map((m) => `<option value="${m.id}">${m.label}</option>`)
        .join("");

      const reqReplay = this.query.get("replay");
      const initial = this.manifest.find((m) => m.id === reqReplay) ?? this.manifest[0];
      if (!initial) throw new Error("No replays listed in manifest.json");
      this.elReplaySelect.value = initial.id;
      await this.loadAndActivateReplay(initial);

      const qFrame = this.query.get("frame");
      if (qFrame !== null && !Number.isNaN(parseFloat(qFrame))) {
        this.frameFloat = Math.max(0, Math.min(this.replay!.header.num_frames - 1, parseFloat(qFrame)));
        this.simClock = this.frameFloat / (this.replay!.header.fps || 30) + 1.25;
      }

      const qCam = this.query.get("cam");
      const qTarget = this.query.get("target");
      if (qCam && qTarget) {
        const cp = qCam.split(",").map(Number);
        const tp = qTarget.split(",").map(Number);
        if (cp.length === 3 && tp.length === 3 && cp.every(Number.isFinite) && tp.every(Number.isFinite)) {
          this.camera.position.set(cp[0], cp[1], cp[2]);
          this.controls.target.set(tp[0], tp[1], tp[2]);
          this.controls.update();
        }
      }

      this.syncFrameUI();
      this.elPlayBtn.textContent = this.playing ? "Pause" : "Play";
      if (this.query.get("live") === "1" && !this.manualFlightMode) {
        this.toggleManualFlight();
        const qCkpt = this.query.get("checkpoint");
        if (qCkpt) {
          const qLvl = this.query.get("level") || undefined;
          window.setTimeout(() => {
            this.manualFlight.sendCommand({
              type: "start_sim",
              checkpoint: qCkpt,
              level: qLvl,
              num_cars: 50,
            });
          }, 350);
        }
      }
      this.renderFrame();
      window.__viewerReady = true;
      this.animate();
    } catch (err) {
      console.error("[viewer] Init error:", err);
      window.__viewerError = String(err);
      this.elCaption.textContent = `Error: ${err instanceof Error ? err.message : String(err)}`;
    }
  }

  private async loadAndActivateReplay(entry: ReplayManifestEntry): Promise<void> {
    const replay = await loadReplay(entry.id, entry.file);
    this.replay = replay;
    this.frameFloat = 0;

    // Clean up previous scene objects
    if (this.worldVisuals) {
      this.scene.remove(this.worldVisuals.group);
      this.worldVisuals.dispose();
    }
    if (this.carFleet) {
      this.scene.remove(this.carFleet.group);
      this.carFleet.dispose();
    }
    if (this.thrusters) {
      this.scene.remove(this.thrusters.group);
      this.thrusters.dispose();
    }
    if (this.suction) {
      this.scene.remove(this.suction.group);
      this.suction.dispose();
    }
    if (this.debuggerOverlay) {
      this.scene.remove(this.debuggerOverlay.group);
      this.debuggerOverlay.dispose();
    }

    const h = replay.header;
    this.worldVisuals = buildWorldVisuals(h.world);
    this.worldVisuals.setEnclosureTransparent(this.glassWalls);
    this.scene.add(this.worldVisuals.group);

    this.carStates = Array.from({ length: Math.max(1, h.num_cars) }, () => createEmptyCarState());
    this.carFleet = new CarFleetRenderer(h.num_cars, h.wheel_mounts);
    this.thrusters = new ThrusterRenderer(h.num_cars, h.thruster_pos, h.thruster_dir);
    this.suction = new SuctionRenderer(h.num_cars);
    this.debuggerOverlay = new DebuggerOverlay(h.obs_ray_dirs, h.obs_ray_max_dist, h.wheel_mounts);

    this.scene.add(this.carFleet.group);
    this.scene.add(this.thrusters.group);
    this.scene.add(this.suction.group);
    this.scene.add(this.debuggerOverlay.group);

    this.elCaption.textContent = h.caption || entry.label;
    this.elTrainTime.textContent = `Training time: ${h.training_time_s.toFixed(1)}s`;
    this.elScrub.max = String(Math.max(0, h.num_frames - 1));
    this.elScrub.value = "0";
    this.syncFrameUI();

    // Frame camera nicely for the chosen replay
    if (entry.id === "demo_ceiling") {
      this.camera.position.set(5.5, 5.2, 16.5);
      this.controls.target.set(0, 7.1, 22.0);
    } else if (entry.id === "demo_closeup") {
      this.camera.position.set(-4.2, 1.85, 0.2);
      this.controls.target.set(0, 0.55, 4.8);
    } else if (entry.id === "demo_curved") {
      this.camera.position.set(16.5, 8.5, 48.0);
      this.controls.target.set(0, 4.5, 57.5);
    } else {
      this.camera.position.set(-23.0, 15.5, -26.0);
      this.controls.target.set(0, 0.8, 12.0);
    }
    this.controls.update();
  }

  private getActiveCarCount(totalOverride?: number): number {
    const total = totalOverride ?? (this.replay ? this.replay.header.num_cars : 0);
    if (this.carCountMode === "all") return total;
    const n = parseInt(this.carCountMode, 10);
    return Number.isFinite(n) && n > 0 ? Math.min(n, total) : total;
  }

  private selectTrackedCar(idx: number, followCam: boolean = true): void {
    this.selectedCarIdx = Math.max(0, idx);
    if (this.manualFlightMode) {
      this.manualFlight.sendSelectCar(this.selectedCarIdx);
    }
    if (!this.debugOpts.enabled) {
      this.debugOpts.enabled = true;
      this.hudRoot.querySelector("#debug-toggle")?.classList.add("active");
      this.elTelemetryPanel.classList.remove("hidden");
    }
    if (followCam) {
      this.cameraMode = "follow";
      this.hudRoot.querySelectorAll("#cam-group button").forEach((b) => b.classList.remove("active"));
      this.hudRoot.querySelector('#cam-group button[data-cam="follow"]')?.classList.add("active");
    }
    this.elTelemetryTitle.textContent = `Telemetry (Car #${this.selectedCarIdx} · Tracked)`;
  }

  private updateRewardLabels(count: number): void {
    if (!this.showRewardLabels) return;
    while (this.rewardLabelEls.length < count) {
      const el = document.createElement("div");
      el.className = "rew-badge";
      const ci = this.rewardLabelEls.length;
      el.addEventListener("click", (ev) => {
        ev.stopPropagation();
        this.selectTrackedCar(ci, true);
      });
      this.rewardLabelsLayer.appendChild(el);
      this.rewardLabelEls.push(el);
    }
    const w = this.renderer.domElement.clientWidth;
    const h = this.renderer.domElement.clientHeight;
    for (let i = 0; i < this.rewardLabelEls.length; i++) {
      const el = this.rewardLabelEls[i];
      if (i >= count || !this.carStates[i]) {
        el.style.display = "none";
        continue;
      }
      const c = this.carStates[i];
      this.tmpVec.set(c.pos[0], c.pos[1] + 1.55, c.pos[2]).project(this.camera);
      if (this.tmpVec.z < -1 || this.tmpVec.z > 1) {
        el.style.display = "none";
        continue;
      }
      const sx = (this.tmpVec.x * 0.5 + 0.5) * w;
      const sy = (-this.tmpVec.y * 0.5 + 0.5) * h;
      if (sx < -40 || sx > w + 40 || sy < -30 || sy > h + 30) {
        el.style.display = "none";
        continue;
      }
      const val = c.cumReward !== undefined ? c.cumReward : c.reward;
      const tick = c.reward;
      const isSel = i === this.selectedCarIdx;
      el.style.display = "block";
      el.style.transform = `translate3d(${sx.toFixed(0)}px, ${sy.toFixed(0)}px, 0) translate(-50%, -100%)`;
      el.className = `rew-badge ${tick > 0.05 ? "pos" : tick < -0.05 ? "neg" : "neu"}${isSel ? " sel" : ""}`;
      el.textContent = `#${i} ${val >= 0 ? "+" : ""}${val.toFixed(1)} (${tick >= 0 ? "+" : ""}${tick.toFixed(2)})`;
    }
  }

  private syncFrameUI(): void {
    if (!this.replay) return;
    const total = Math.max(0, this.replay.header.num_frames - 1);
    this.elScrub.value = String(this.frameFloat);
    this.elFrameReadout.textContent = `${Math.floor(this.frameFloat)} / ${total}`;
  }

  private onHotkey = (e: KeyboardEvent) => {
    if (this.manualFlightMode) return;
    if (e.code === "Space") {
      e.preventDefault();
      this.playing = !this.playing;
      this.elPlayBtn.textContent = this.playing ? "Pause" : "Play";
    } else if (e.code === "KeyH") {
      document.body.classList.toggle("hide-hud");
    }
  };

  private onResize = () => {
    const w = window.innerWidth;
    const h = window.innerHeight;
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(w, h);
    this.composer.setSize(w, h);
    this.bloomPass.resolution.set(Math.max(1, Math.floor(w * 0.5)), Math.max(1, Math.floor(h * 0.5)));
  };

  private updateCamera(focusCar: CarState | null, time: number): void {
    if (this.cameraMode === "orbit" || !focusCar) {
      this.controls.update();
      return;
    }

    this.tmpCarPos.set(focusCar.pos[0], focusCar.pos[1], focusCar.pos[2]);
    this.tmpCarQuat.set(focusCar.quat[1], focusCar.quat[2], focusCar.quat[3], focusCar.quat[0]).normalize();

    if (this.cameraMode === "follow") {
      const offset = this.tmpVec.set(0, 2.2, -7.2).applyQuaternion(this.tmpCarQuat);
      this.tmpFollowCam.copy(this.tmpCarPos).add(offset);
      this.camera.position.lerp(this.tmpFollowCam, 0.12);
      this.tmpFollowTarget.copy(this.tmpCarPos).add(new THREE.Vector3(0, 0.35, 0));
      this.controls.target.lerp(this.tmpFollowTarget, 0.18);
      this.controls.update();
    } else if (this.cameraMode === "cinematic") {
      const angle = time * 0.28 + 0.6;
      const dist = 10.5;
      this.tmpFollowCam.set(
        this.tmpCarPos.x + Math.sin(angle) * dist,
        this.tmpCarPos.y + 3.4 + Math.sin(time * 0.45) * 1.2,
        this.tmpCarPos.z + Math.cos(angle) * dist
      );
      this.camera.position.lerp(this.tmpFollowCam, 0.06);
      this.controls.target.lerp(this.tmpCarPos, 0.12);
      this.controls.update();
    }
  }

  private renderFrame(): void {
    if (!this.replay || !this.carFleet || !this.thrusters || !this.suction || !this.worldVisuals) return;

    this.worldVisuals.update(this.simClock);

    let count = 0;
    let dbgFrame = undefined;

    if (this.manualFlightMode) {
      const peek = this.manualFlight.getSnapshot();
      if (peek) {
        const liveMax = peek.cars.length > 0 ? peek.cars.length : 1;
        const limit = this.getActiveCarCount(liveMax);
        count = Math.min(limit, this.carStates.length);
        const snap = this.manualFlight.sampleInterpolatedCars(this.carStates, count, performance.now()) ?? peek;
        dbgFrame = snap.debug;
        if (snap.goal) {
          this.liveGoal = snap.goal;
          this.worldVisuals.setGoalPosition(snap.goal[0], snap.goal[1], snap.goal[2]);
        }
      } else {
        sampleCarState(this.replay, this.frameFloat, 0, this.carStates[0]);
        dbgFrame = this.replay.header.debug_car0[Math.floor(this.frameFloat)];
        count = 1;
      }
    } else {
      count = this.getActiveCarCount();
      for (let i = 0; i < count; i++) {
        sampleCarState(this.replay, this.frameFloat, i, this.carStates[i]);
      }
      dbgFrame = this.replay.header.debug_car0[Math.floor(this.frameFloat)];
    }

    this.lastVisibleCount = count;
    if (this.selectedCarIdx >= count && count > 0) {
      this.selectedCarIdx = 0;
    }
    const focusCar = count > 0 ? (this.carStates[this.selectedCarIdx] ?? this.carStates[0]) : null;
    this.updateCamera(focusCar, this.simClock);

    this.carFleet.update(this.carStates, count, this.camera.position);
    this.thrusters.update(this.carStates, count, this.simClock);
    this.suction.update(this.carStates, count, this.simClock);
    this.updateRewardLabels(count);

    if (this.debuggerOverlay) {
      const activeGoal = this.manualFlightMode ? this.liveGoal : this.replay.header.world.goal;
      this.debuggerOverlay.update(focusCar, dbgFrame, activeGoal, this.debugOpts);
    }

    if (this.debugOpts.enabled && focusCar) {
      const nowMs = performance.now();
      // Throttle telemetry DOM updates to ~10 Hz (eliminates 50k DOM mutations/sec lag!)
      if (nowMs - this.lastTelemetryTime >= 100) {
        this.lastTelemetryTime = nowMs;
        this.elTelemetryTitle.textContent = `Telemetry (Car #${this.selectedCarIdx})`;
        this.elTelemetryBody.innerHTML = formatTelemetryHTML(focusCar, dbgFrame);
        drawLidarCanvases(this.elTelemetryBody, dbgFrame);
      }
    }

    this.composer.render();
  }

  private animate = (): void => {
    requestAnimationFrame(this.animate);
    if (this.exportActive || document.hidden) return;

    const now = performance.now();
    const dt = Math.min(0.1, (now - this.lastPerfTime) * 0.001);
    this.lastPerfTime = now;

    if (this.manualFlightMode) {
      this.simClock += dt;
    } else if (this.playing && this.replay) {
      this.simClock += dt * this.playbackSpeed;
      const fps = this.replay.header.fps || 30;
      this.frameFloat += dt * fps * this.playbackSpeed;
      const maxF = Math.max(0, this.replay.header.num_frames - 1);
      if (this.frameFloat > maxF) this.frameFloat = 0;
      this.syncFrameUI();
    }

    this.renderFrame();
  };

  private exportPNG(): void {
    this.renderFrame();
    const url = this.renderer.domElement.toDataURL("image/png");
    const a = document.createElement("a");
    a.href = url;
    a.download = `rocket_car_${this.replay?.id ?? "frame"}_${Math.floor(this.frameFloat)}.png`;
    a.click();
  }

  private async exportWebM(): Promise<void> {
    if (!this.replay || this.exportActive) return;
    const btn = this.hudRoot.querySelector<HTMLButtonElement>("#webm-btn")!;
    const origText = btn.textContent;
    this.exportActive = true;
    btn.disabled = true;
    btn.textContent = "Recording…";

    const origW = window.innerWidth;
    const origH = window.innerHeight;
    const origPR = this.renderer.getPixelRatio();

    try {
      // Resize to 1920x1080 @ 1x for crisp 1080p60 capture
      this.renderer.setPixelRatio(1);
      this.renderer.setSize(1920, 1080, false);
      this.camera.aspect = 1920 / 1080;
      this.camera.updateProjectionMatrix();
      this.composer.setSize(1920, 1080);

      const stream = this.renderer.domElement.captureStream(60);
      const mime = MediaRecorder.isTypeSupported("video/webm;codecs=vp9")
        ? "video/webm;codecs=vp9"
        : "video/webm";
      const recorder = new MediaRecorder(stream, { mimeType: mime, videoBitsPerSecond: 14_000_000 });
      const chunks: Blob[] = [];
      recorder.ondataavailable = (ev) => {
        if (ev.data.size > 0) chunks.push(ev.data);
      };
      const donePromise = new Promise<Blob>((resolve) => {
        recorder.onstop = () => resolve(new Blob(chunks, { type: "video/webm" }));
      });
      recorder.start();

      const fps = this.replay.header.fps || 30;
      const totalOutFrames = Math.ceil((this.replay.header.num_frames / fps) * 60);
      for (let f = 0; f < totalOutFrames; f++) {
        this.frameFloat = Math.min(this.replay.header.num_frames - 1, (f / 60) * fps);
        this.simClock = f / 60;
        this.renderFrame();
        btn.textContent = `Rec ${Math.round((f / totalOutFrames) * 100)}%`;
        await new Promise((r) => setTimeout(r, 16));
      }

      recorder.stop();
      const blob = await donePromise;
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = `rocket_car_${this.replay.id}_1080p60.webm`;
      a.click();
      setTimeout(() => URL.revokeObjectURL(url), 5000);
    } finally {
      this.renderer.setPixelRatio(origPR);
      this.renderer.setSize(origW, origH, true);
      this.camera.aspect = origW / origH;
      this.camera.updateProjectionMatrix();
      this.composer.setSize(origW, origH);
      btn.disabled = false;
      btn.textContent = origText;
      this.exportActive = false;
      this.lastPerfTime = performance.now();
    }
  }
}

new RocketCarViewer();
