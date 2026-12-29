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
import { SuctionRenderer } from "./effects/suction";
import { ThrusterRenderer } from "./effects/thrusters";
import type { ActiveCarCount, CameraMode, CarState, MapSpec } from "./types";
import { createEmptyCarState, WasmBridge } from "./wasmBridge";
import { buildWorldVisuals, type WorldVisuals } from "./world";

const FIXED_DT = 1 / 30;
const MAX_CARS = 15;
const TAP_MAX_MOVE_PX = 8;
const TAP_MAX_DURATION_MS = 350;

interface WasmDebugApi {
  setMap: (mapId: string) => Promise<void>;
  setCarCount: (count: ActiveCarCount) => Promise<void>;
  setFollowMode: (follow: boolean) => void;
  setGoal: (x: number, y: number, z: number) => void;
  resetCars: () => void;
  getStats: () => {
    mapId: string | null;
    modelId: string | null;
    carCount: ActiveCarCount;
    cameraMode: CameraMode;
    lastTickMs: number;
    tickCount: number;
    goal: [number, number, number];
    car0Pos: [number, number, number];
    car0Speed: number;
  };
}

declare global {
  interface Window {
    __wasmReady?: boolean;
    __wasmError?: string;
    __wasmApp?: WasmDebugApi;
  }
}

class RoadsterWasmApp {
  private readonly container: HTMLElement;
  private readonly elMapSelect: HTMLSelectElement;
  private readonly elCamToggle: HTMLButtonElement;
  private readonly elCountToggle: HTMLButtonElement;
  private readonly elResetBtn: HTMLButtonElement;
  private readonly elHint: HTMLElement;
  private readonly elLoadingOverlay: HTMLElement;
  private readonly elLoadingText: HTMLElement;

  private readonly renderer: THREE.WebGLRenderer;
  private readonly scene: THREE.Scene;
  private readonly camera: THREE.PerspectiveCamera;
  private readonly controls: OrbitControls;
  private readonly composer: EffectComposer;
  private readonly bloomPass: UnrealBloomPass;

  private readonly bridge = new WasmBridge();
  private worldVisuals: WorldVisuals | null = null;
  private carFleet: CarFleetRenderer | null = null;
  private thrusters: ThrusterRenderer | null = null;
  private suction: SuctionRenderer | null = null;

  private readonly carStates: CarState[] = Array.from({ length: MAX_CARS }, () => createEmptyCarState());
  private cameraMode: CameraMode = "orbit";
  private ready = false;
  private switching = false;
  private simClock = 0;
  private accumulator = 0;
  private lastPerfTime = performance.now();
  private hintFaded = false;

  // Pointer & tap raycasting
  private readonly raycaster = new THREE.Raycaster();
  private readonly pointerNdc = new THREE.Vector2();
  private readonly floorPlane = new THREE.Plane(new THREE.Vector3(0, 1, 0), 0);
  private readonly tmpHit = new THREE.Vector3();
  private readonly hoverRing: THREE.Mesh;
  private readonly activePointers = new Set<number>();
  private pointerDownX = 0;
  private pointerDownY = 0;
  private pointerDownTime = 0;
  private hadMultiTouch = false;

  // Reusable camera scratch vectors (zero per-frame allocations)
  private readonly tmpCarPos = new THREE.Vector3();
  private readonly tmpCarQuat = new THREE.Quaternion();
  private readonly tmpOffset = new THREE.Vector3();
  private readonly tmpFollowCam = new THREE.Vector3();
  private readonly tmpFollowTarget = new THREE.Vector3();

  constructor() {
    this.container = document.getElementById("canvas-wrap")!;
    this.elMapSelect = document.getElementById("map-select") as HTMLSelectElement;
    this.elCamToggle = document.getElementById("cam-toggle") as HTMLButtonElement;
    this.elCountToggle = document.getElementById("count-toggle") as HTMLButtonElement;
    this.elResetBtn = document.getElementById("reset-btn") as HTMLButtonElement;
    this.elHint = document.getElementById("hud-hint")!;
    this.elLoadingOverlay = document.getElementById("loading-overlay")!;
    this.elLoadingText = document.getElementById("loading-text")!;

    // Kick off WASM + maps.json + default model fetches immediately so downloads overlap with WebGL setup
    const q = new URLSearchParams(window.location.search);
    const reqMap = q.get("map") ?? undefined;
    const reqCount: ActiveCarCount = q.get("cars") === "1" ? 1 : 15;
    const initPromise = this.bridge.init(reqMap, reqCount);

    // Renderer
    this.renderer = new THREE.WebGLRenderer({
      antialias: true,
      powerPreference: "high-performance",
      preserveDrawingBuffer: false,
    });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 1.5));
    this.renderer.setSize(window.innerWidth, window.innerHeight);
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = VIEWER_CONFIG.post.exposure;
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    this.container.appendChild(this.renderer.domElement);

    // Dark void scene
    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(VIEWER_CONFIG.voidColor);

    // Restrained studio reflections for clearcoat paint
    const pmrem = new THREE.PMREMGenerator(this.renderer);
    const roomEnv = new RoomEnvironment();
    this.scene.environment = pmrem.fromScene(roomEnv, 0.04).texture;
    this.scene.environmentIntensity = 0.28;
    roomEnv.dispose();
    pmrem.dispose();

    // Base lighting (kept restrained so corner light pools dominate and white paint never blooms)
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

    // Camera + OrbitControls
    this.camera = new THREE.PerspectiveCamera(48, window.innerWidth / window.innerHeight, 0.1, 800);
    this.camera.position.set(-34, 26, -34);

    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.14;
    this.controls.screenSpacePanning = true;
    this.controls.zoomToCursor = true;
    this.controls.minDistance = 2.0;
    this.controls.maxDistance = 300.0;
    this.controls.touches = {
      ONE: THREE.TOUCH.ROTATE,
      TWO: THREE.TOUCH.DOLLY_PAN,
    };
    this.controls.target.set(0, 2.5, 2);
    // Immediately yield Follow -> Orbit whenever the user touches or drags the view
    this.controls.addEventListener("start", () => {
      if (this.cameraMode !== "orbit") {
        this.setCameraMode("orbit");
      }
    });
    this.controls.update();

    // Post-processing: half-resolution subtle bloom (only HDR emissive parts bloom)
    const halfSize = new THREE.Vector2(
      Math.max(1, Math.floor(window.innerWidth * 0.5)),
      Math.max(1, Math.floor(window.innerHeight * 0.5))
    );
    this.composer = new EffectComposer(this.renderer);
    this.composer.addPass(new RenderPass(this.scene, this.camera));
    this.bloomPass = new UnrealBloomPass(
      halfSize,
      VIEWER_CONFIG.post.bloomStrength,
      VIEWER_CONFIG.post.bloomRadius,
      VIEWER_CONFIG.post.bloomThreshold
    );
    this.composer.addPass(this.bloomPass);
    this.composer.addPass(new OutputPass());

    // Desktop hover preview ring
    const hrGeo = new THREE.RingGeometry(0.75, 1.05, 32);
    hrGeo.rotateX(-Math.PI / 2);
    const hrMat = new THREE.MeshBasicMaterial({
      color: new THREE.Color(0.55, 2.1, 3.0),
      transparent: true,
      opacity: 0.72,
      side: THREE.DoubleSide,
      toneMapped: false,
      depthWrite: false,
    });
    this.hoverRing = new THREE.Mesh(hrGeo, hrMat);
    this.hoverRing.visible = false;
    this.scene.add(this.hoverRing);

    this.bindUI();
    this.bindPointerEvents();
    window.addEventListener("resize", this.onResize);
    window.addEventListener("keydown", this.onKeyDown);

    // Expose deterministic debug/test API
    window.__wasmApp = {
      setMap: async (mapId: string) => {
        await this.switchMap(mapId);
      },
      setCarCount: async (count: ActiveCarCount) => {
        await this.switchCarCount(count);
      },
      setFollowMode: (follow: boolean) => {
        this.setCameraMode(follow ? "follow" : "orbit");
      },
      setGoal: (x: number, y: number, z: number) => {
        this.applyGoal(x, y, z, true);
      },
      resetCars: () => {
        this.bridge.resetCars();
        this.bridge.sampleInterpolatedCars(this.carStates, this.bridge.getCarCount(), performance.now());
      },
      getStats: () => {
        const c0 = this.carStates[0];
        return {
          mapId: this.bridge.getActiveMap()?.id ?? null,
          modelId: this.bridge.getModelId(),
          carCount: this.bridge.getCarCount(),
          cameraMode: this.cameraMode,
          lastTickMs: this.bridge.getLastTickMs(),
          tickCount: this.bridge.getTickCount(),
          goal: [...this.bridge.getActiveGoal()] as [number, number, number],
          car0Pos: [c0.pos[0], c0.pos[1], c0.pos[2]],
          car0Speed: c0.speed,
        };
      },
    };

    void this.init(initPromise, reqCount);
  }

  private async init(initPromise: Promise<MapSpec>, reqCount: ActiveCarCount): Promise<void> {
    try {
      const initialMap = await initPromise;

      // Populate map selector
      this.elMapSelect.innerHTML = this.bridge
        .getMaps()
        .map((m) => `<option value="${m.id}">${m.label}</option>`)
        .join("");
      this.elMapSelect.value = initialMap.id;
      this.elMapSelect.disabled = false;

      this.rebuildWorld(initialMap);
      this.rebuildFleet(reqCount);
      this.syncToggleUI();

      // Advance one initial sample so frame 0 renders crisp car poses
      this.bridge.sampleInterpolatedCars(this.carStates, reqCount, performance.now());
      this.renderFrame();

      this.ready = true;
      window.__wasmReady = true;
      this.elLoadingOverlay.classList.add("hidden");
      this.lastPerfTime = performance.now();
      requestAnimationFrame(this.animate);
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      console.error("[web-wasm] Init error:", err);
      window.__wasmError = msg;
      this.elLoadingText.textContent = `Error: ${msg}`;
      this.elLoadingText.classList.add("error");
    }
  }

  private bindUI(): void {
    this.elMapSelect.addEventListener("change", () => {
      void this.switchMap(this.elMapSelect.value);
    });

    this.elCamToggle.addEventListener("click", () => {
      this.setCameraMode(this.cameraMode === "follow" ? "orbit" : "follow");
    });

    this.elCountToggle.addEventListener("click", () => {
      const next: ActiveCarCount = this.bridge.getCarCount() === 1 ? 15 : 1;
      void this.switchCarCount(next);
    });

    this.elResetBtn.addEventListener("click", () => {
      this.bridge.resetCars();
      this.bridge.sampleInterpolatedCars(this.carStates, this.bridge.getCarCount(), performance.now());
    });
  }

  private syncToggleUI(): void {
    const isFollow = this.cameraMode === "follow";
    this.elCamToggle.textContent = isFollow ? "Follow" : "Orbit";
    this.elCamToggle.classList.toggle("active", isFollow);
    this.elCamToggle.setAttribute("aria-pressed", String(isFollow));

    const count = this.bridge.getCarCount();
    this.elCountToggle.textContent = count === 15 ? "15 cars" : "1 car";
    this.elCountToggle.classList.toggle("active", count === 15);
    this.elCountToggle.setAttribute("aria-pressed", String(count === 15));
  }

  private setCameraMode(mode: CameraMode): void {
    this.cameraMode = mode;
    if (mode === "follow" && this.carStates.length > 0) {
      this.applyFollowCamera(true);
    }
    this.syncToggleUI();
  }

  private async switchMap(mapId: string): Promise<void> {
    if (this.switching) return;
    this.switching = true;
    this.elMapSelect.disabled = true;
    try {
      const map = await this.bridge.setMap(mapId);
      this.elMapSelect.value = map.id;
      this.rebuildWorld(map);
      this.setCameraMode("orbit");
      this.accumulator = 0;
      this.bridge.sampleInterpolatedCars(this.carStates, this.bridge.getCarCount(), performance.now());
      this.renderFrame();
    } catch (err) {
      console.error("[web-wasm] Map switch failed:", err);
      window.__wasmError = err instanceof Error ? err.message : String(err);
    } finally {
      this.elMapSelect.disabled = false;
      this.switching = false;
    }
  }

  private async switchCarCount(count: ActiveCarCount): Promise<void> {
    if (this.switching) return;
    this.switching = true;
    this.elCountToggle.disabled = true;
    try {
      await this.bridge.setCarCount(count);
      this.rebuildFleet(count);
      this.syncToggleUI();
      this.accumulator = 0;
      this.bridge.sampleInterpolatedCars(this.carStates, count, performance.now());
      this.renderFrame();
    } catch (err) {
      console.error("[web-wasm] Car count switch failed:", err);
      window.__wasmError = err instanceof Error ? err.message : String(err);
    } finally {
      this.elCountToggle.disabled = false;
      this.switching = false;
    }
  }

  private rebuildWorld(map: MapSpec): void {
    if (this.worldVisuals) {
      this.scene.remove(this.worldVisuals.group);
      this.worldVisuals.dispose();
    }
    this.worldVisuals = buildWorldVisuals(map.world);
    this.worldVisuals.setEnclosureTransparent(map.id === "level11_vision_holes");
    this.worldVisuals.setGoalPosition(map.goal[0], map.goal[1], map.goal[2]);
    this.scene.add(this.worldVisuals.group);

    this.camera.position.set(map.camera.pos[0], map.camera.pos[1], map.camera.pos[2]);
    this.controls.target.set(map.camera.target[0], map.camera.target[1], map.camera.target[2]);
    this.controls.update();
  }

  private rebuildFleet(count: ActiveCarCount): void {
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

    this.carFleet = new CarFleetRenderer(count, VIEWER_CONFIG.car.defaultWheelMounts);
    this.thrusters = new ThrusterRenderer(count);
    this.suction = new SuctionRenderer(count);

    this.scene.add(this.carFleet.group);
    this.scene.add(this.thrusters.group);
    this.scene.add(this.suction.group);
  }

  private pickSurface(clientX: number, clientY: number): THREE.Vector3 | null {
    const rect = this.renderer.domElement.getBoundingClientRect();
    this.pointerNdc.x = ((clientX - rect.left) / rect.width) * 2 - 1;
    this.pointerNdc.y = -((clientY - rect.top) / rect.height) * 2 + 1;
    this.raycaster.setFromCamera(this.pointerNdc, this.camera);

    if (this.worldVisuals && this.worldVisuals.surfaceMeshes.length > 0) {
      const hits = this.raycaster.intersectObjects(this.worldVisuals.surfaceMeshes, false);
      if (hits.length > 0) {
        this.tmpHit.copy(hits[0].point);
        return this.tmpHit;
      }
    }

    if (this.raycaster.ray.intersectPlane(this.floorPlane, this.tmpHit)) {
      return this.tmpHit;
    }
    return null;
  }

  private applyGoal(x: number, y: number, z: number, pulse: boolean): void {
    const map = this.bridge.getActiveMap();
    let gx = x;
    let gy = y;
    let gz = z;
    if (map?.bounds) {
      const [xLo, xHi, yLo, yHi, zLo, zHi] = map.bounds;
      gx = Math.max(xLo, Math.min(xHi, gx));
      gy = Math.max(Math.max(0.72, yLo), Math.min(yHi, gy));
      gz = Math.max(zLo, Math.min(zHi, gz));
    }
    this.bridge.setGoal(gx, gy, gz);
    this.worldVisuals?.setGoalPosition(gx, gy, gz);
    if (pulse) {
      this.worldVisuals?.triggerClickPulse(gx, Math.max(0, gy - 0.72), gz, this.simClock);
    }
  }

  private bindPointerEvents(): void {
    const dom = this.renderer.domElement;

    dom.addEventListener("pointerdown", (e) => {
      this.activePointers.add(e.pointerId);
      if (this.activePointers.size > 1) {
        this.hadMultiTouch = true;
        return;
      }
      if (e.pointerType === "mouse" && e.button !== 0) return;
      this.hadMultiTouch = false;
      this.pointerDownX = e.clientX;
      this.pointerDownY = e.clientY;
      this.pointerDownTime = e.timeStamp;
    });

    dom.addEventListener("pointermove", (e) => {
      if (e.pointerType !== "mouse" || !this.ready) {
        this.hoverRing.visible = false;
        return;
      }
      const hit = this.pickSurface(e.clientX, e.clientY);
      const map = this.bridge.getActiveMap();
      if (hit && map) {
        const [xLo, xHi, , , zLo, zHi] = map.bounds;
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

    dom.addEventListener("pointerleave", () => {
      this.hoverRing.visible = false;
    });

    const handlePointerEnd = (e: PointerEvent, allowTap: boolean) => {
      this.activePointers.delete(e.pointerId);
      if (!allowTap || !this.ready || this.hadMultiTouch) return;
      if (e.pointerType === "mouse" && e.button !== 0) return;

      const dist = Math.hypot(e.clientX - this.pointerDownX, e.clientY - this.pointerDownY);
      const elapsed = e.timeStamp - this.pointerDownTime;
      if (dist >= TAP_MAX_MOVE_PX || elapsed >= TAP_MAX_DURATION_MS) return;

      const hit = this.pickSurface(e.clientX, e.clientY);
      if (hit) {
        this.applyGoal(hit.x, hit.y + 0.72, hit.z, true);
        if (!this.hintFaded) {
          this.hintFaded = true;
          this.elHint.classList.add("faded");
        }
      }
    };

    dom.addEventListener("pointerup", (e) => handlePointerEnd(e, true));
    dom.addEventListener("pointercancel", (e) => handlePointerEnd(e, false));
  }

  private onKeyDown = (e: KeyboardEvent): void => {
    if (!this.ready) return;
    if (e.code === "KeyR") {
      this.bridge.resetCars();
      this.bridge.sampleInterpolatedCars(this.carStates, this.bridge.getCarCount(), performance.now());
    } else if (e.code === "KeyF") {
      this.setCameraMode(this.cameraMode === "follow" ? "orbit" : "follow");
    }
  };

  private onResize = (): void => {
    const w = window.innerWidth;
    const h = window.innerHeight;
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(w, h);
    this.composer.setSize(w, h);
    this.bloomPass.resolution.set(Math.max(1, Math.floor(w * 0.5)), Math.max(1, Math.floor(h * 0.5)));
  };

  private applyFollowCamera(snap: boolean): void {
    const focusCar = this.carStates[0];
    this.tmpCarPos.set(focusCar.pos[0], focusCar.pos[1], focusCar.pos[2]);
    this.tmpCarQuat.set(focusCar.quat[1], focusCar.quat[2], focusCar.quat[3], focusCar.quat[0]).normalize();

    // Project car forward (+Z) onto XZ plane so flips/pitches never push the camera underground.
    this.tmpOffset.set(0, 0, 1).applyQuaternion(this.tmpCarQuat);
    this.tmpOffset.y = 0;
    if (this.tmpOffset.lengthSq() < 1e-4) {
      this.tmpOffset.set(0, 0, 1);
    } else {
      this.tmpOffset.normalize();
    }

    this.tmpFollowCam.set(
      this.tmpCarPos.x - this.tmpOffset.x * 8.5,
      Math.max(1.5, this.tmpCarPos.y + 3.2),
      this.tmpCarPos.z - this.tmpOffset.z * 8.5
    );
    this.tmpFollowTarget.set(this.tmpCarPos.x, this.tmpCarPos.y + 0.35, this.tmpCarPos.z);

    if (snap) {
      this.camera.position.copy(this.tmpFollowCam);
      this.controls.target.copy(this.tmpFollowTarget);
    } else {
      this.camera.position.lerp(this.tmpFollowCam, 0.14);
      this.controls.target.lerp(this.tmpFollowTarget, 0.18);
    }
    this.controls.update();
  }

  private updateCamera(): void {
    if (this.cameraMode !== "follow") {
      this.controls.update();
      return;
    }
    this.applyFollowCamera(false);
  }

  private renderFrame(): void {
    if (!this.worldVisuals || !this.carFleet || !this.thrusters || !this.suction) return;
    const count = this.bridge.getCarCount();
    this.worldVisuals.update(this.simClock);
    this.updateCamera();
    this.carFleet.update(this.carStates, count, this.camera.position);
    this.thrusters.update(this.carStates, count, this.simClock);
    this.suction.update(this.carStates, count, this.simClock);
    this.composer.render();
  }

  private animate = (): void => {
    requestAnimationFrame(this.animate);
    if (!this.ready || document.hidden) {
      this.lastPerfTime = performance.now();
      return;
    }

    const now = performance.now();
    const dt = Math.min(0.1, Math.max(0, (now - this.lastPerfTime) * 0.001));
    this.lastPerfTime = now;
    this.simClock += dt;
    this.accumulator += dt;

    // Fixed 30 Hz physics/AI stepping (max 2 catch-up steps per frame to avoid spiral-of-death)
    let steps = 0;
    while (this.accumulator >= FIXED_DT && steps < 2) {
      this.bridge.tick();
      this.accumulator -= FIXED_DT;
      steps++;
    }
    if (this.accumulator >= FIXED_DT) {
      this.accumulator = FIXED_DT * 0.5;
    }

    this.bridge.sampleInterpolatedCars(this.carStates, this.bridge.getCarCount(), now);
    this.renderFrame();
  };
}

new RoadsterWasmApp();
