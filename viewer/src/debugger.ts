import * as THREE from "three";
import { VIEWER_CONFIG } from "./config";
import type { CarState, DebugFrame } from "./types";

export interface DebugOverlayState {
  enabled: boolean;
  rays: boolean;
  contacts: boolean;
  suction: boolean;
  velocity: boolean;
  goal: boolean;
}

/**
 * 3D Debugger Overlay for the focus car (car 0):
 *  - 16 observation rays colored green (far) -> amber (mid) -> red (close)
 *  - 4 wheel contact indicators (glowing emerald sphere when touching surface, dim slate when airborne)
 *  - Suction force normal arrow (cyan pointing toward surface)
 *  - Velocity vector arrow (amber)
 *  - Goal vector arrow (soft sky blue)
 */
export class DebuggerOverlay {
  public readonly group = new THREE.Group();

  private readonly rayGeo: THREE.BufferGeometry;
  private readonly rayMat: THREE.LineBasicMaterial;
  private readonly rayLines: THREE.LineSegments;
  private readonly rayPositions: Float32Array;
  private readonly rayColors: Float32Array;

  private readonly wheelIndicators: THREE.Mesh[] = [];
  private readonly wheelMatOn: THREE.MeshBasicMaterial;
  private readonly wheelMatOff: THREE.MeshBasicMaterial;

  private readonly suctionArrow: THREE.ArrowHelper;
  private readonly velocityArrow: THREE.ArrowHelper;
  private readonly goalArrow: THREE.ArrowHelper;

  private readonly tmpQuat = new THREE.Quaternion();
  private readonly tmpOrigin = new THREE.Vector3();
  private readonly tmpDir = new THREE.Vector3();
  private readonly tmpColor = new THREE.Color();
  private readonly tmpGoal = new THREE.Vector3();
  private readonly wheelMounts: [number, number, number][];
  private readonly rayDirs: [number, number, number][];
  private readonly rayMaxDist: number;

  constructor(
    rayDirs: [number, number, number][],
    rayMaxDist: number,
    wheelMounts?: [number, number, number][]
  ) {
    this.rayDirs = rayDirs;
    this.rayMaxDist = rayMaxDist || 40;
    this.wheelMounts = wheelMounts ?? VIEWER_CONFIG.car.defaultWheelMounts;

    const numRays = Math.max(16, rayDirs.length);
    this.rayPositions = new Float32Array(numRays * 2 * 3);
    this.rayColors = new Float32Array(numRays * 2 * 3);
    this.rayGeo = new THREE.BufferGeometry();
    this.rayGeo.setAttribute("position", new THREE.BufferAttribute(this.rayPositions, 3));
    this.rayGeo.setAttribute("color", new THREE.BufferAttribute(this.rayColors, 3));
    this.rayMat = new THREE.LineBasicMaterial({
      vertexColors: true,
      transparent: true,
      opacity: 0.72,
      depthWrite: false,
    });
    this.rayLines = new THREE.LineSegments(this.rayGeo, this.rayMat);
    this.rayLines.frustumCulled = false;
    this.group.add(this.rayLines);

    // 4 wheel contact indicators
    this.wheelMatOn = new THREE.MeshBasicMaterial({
      color: new THREE.Color(0.3, 2.2, 0.95),
      toneMapped: false,
    });
    this.wheelMatOff = new THREE.MeshBasicMaterial({
      color: 0x3f4857,
      transparent: true,
      opacity: 0.5,
    });
    const wGeo = new THREE.SphereGeometry(0.11, 12, 12);
    for (let i = 0; i < 4; i++) {
      const m = new THREE.Mesh(wGeo, this.wheelMatOff);
      this.wheelIndicators.push(m);
      this.group.add(m);
    }

    this.suctionArrow = new THREE.ArrowHelper(new THREE.Vector3(0, -1, 0), new THREE.Vector3(), 1.8, 0x38d8ff, 0.36, 0.22);
    this.velocityArrow = new THREE.ArrowHelper(new THREE.Vector3(0, 0, 1), new THREE.Vector3(), 2.0, 0xffaa33, 0.38, 0.22);
    this.goalArrow = new THREE.ArrowHelper(new THREE.Vector3(0, 0, 1), new THREE.Vector3(), 2.8, 0x6ea8ff, 0.42, 0.24);
    this.group.add(this.suctionArrow, this.velocityArrow, this.goalArrow);
  }

  public update(
    car: CarState | null,
    dbg: DebugFrame | undefined,
    goalPos: [number, number, number],
    opts: DebugOverlayState
  ): void {
    this.group.visible = opts.enabled && car !== null;
    if (!opts.enabled || !car) return;

    this.tmpOrigin.set(car.pos[0], car.pos[1], car.pos[2]);
    this.tmpQuat.set(car.quat[1], car.quat[2], car.quat[3], car.quat[0]).normalize();

    // 16 observation rays
    this.rayLines.visible = opts.rays && this.rayDirs.length > 0;
    if (this.rayLines.visible) {
      const rays = dbg?.rays;
      const n = Math.min(this.rayDirs.length, 16);
      for (let i = 0; i < n; i++) {
        const rd = this.rayDirs[i];
        const normDist = rays && i < rays.length ? Math.max(0.01, Math.min(1, rays[i])) : 1.0;
        const len = Math.min(normDist * this.rayMaxDist, 14.0); // cap visual clutter at 14m while coloring by true normalized dist
        this.tmpDir.set(rd[0], rd[1], rd[2]).applyQuaternion(this.tmpQuat).normalize();

        const p = i * 6;
        this.rayPositions[p] = this.tmpOrigin.x;
        this.rayPositions[p + 1] = this.tmpOrigin.y;
        this.rayPositions[p + 2] = this.tmpOrigin.z;
        this.rayPositions[p + 3] = this.tmpOrigin.x + this.tmpDir.x * len;
        this.rayPositions[p + 4] = this.tmpOrigin.y + this.tmpDir.y * len;
        this.rayPositions[p + 5] = this.tmpOrigin.z + this.tmpDir.z * len;

        // Color red (close) -> amber (mid) -> emerald/cyan (far)
        const hue = Math.max(0, Math.min(0.45, normDist * 0.48));
        this.tmpColor.setHSL(hue, 0.9, 0.56);
        this.rayColors[p] = this.tmpColor.r;
        this.rayColors[p + 1] = this.tmpColor.g;
        this.rayColors[p + 2] = this.tmpColor.b;
        this.rayColors[p + 3] = this.tmpColor.r * 0.65;
        this.rayColors[p + 4] = this.tmpColor.g * 0.65;
        this.rayColors[p + 5] = this.tmpColor.b * 0.65;
      }
      this.rayGeo.attributes.position.needsUpdate = true;
      this.rayGeo.attributes.color.needsUpdate = true;
      this.rayGeo.setDrawRange(0, n * 2);
    }

    // 4 wheel contact indicators
    for (let i = 0; i < 4; i++) {
      const m = this.wheelIndicators[i];
      m.visible = opts.contacts;
      if (!opts.contacts) continue;
      const mount = this.wheelMounts[i] || VIEWER_CONFIG.car.defaultWheelMounts[i];
      this.tmpDir.set(mount[0], mount[1] - 0.36, mount[2]).applyQuaternion(this.tmpQuat).add(this.tmpOrigin);
      m.position.copy(this.tmpDir);
      m.material = car.wheelContact[i] ? this.wheelMatOn : this.wheelMatOff;
    }

    // Suction force arrow (pulls car INTO surface -> direction is -suction_normal)
    this.suctionArrow.visible = opts.suction && car.suctionStrength > 0.02;
    if (this.suctionArrow.visible) {
      this.tmpDir
        .set(-car.suctionNormal[0], -car.suctionNormal[1], -car.suctionNormal[2])
        .normalize();
      this.suctionArrow.position.copy(this.tmpOrigin);
      this.suctionArrow.setDirection(this.tmpDir);
      this.suctionArrow.setLength(0.9 + car.suctionStrength * 1.4, 0.3, 0.18);
    }

    // Velocity vector
    const vx = dbg ? dbg.vel[0] : car.vel[0];
    const vy = dbg ? dbg.vel[1] : car.vel[1];
    const vz = dbg ? dbg.vel[2] : car.vel[2];
    const spd = Math.hypot(vx, vy, vz);
    this.velocityArrow.visible = opts.velocity && spd > 0.4;
    if (this.velocityArrow.visible) {
      this.tmpDir.set(vx / spd, vy / spd, vz / spd);
      this.velocityArrow.position.copy(this.tmpOrigin).add(new THREE.Vector3(0, 0.55, 0));
      this.velocityArrow.setDirection(this.tmpDir);
      this.velocityArrow.setLength(Math.min(5.5, 0.8 + spd * 0.16), 0.34, 0.2);
    }

    // Goal vector
    this.tmpGoal.set(goalPos[0], goalPos[1], goalPos[2]).sub(this.tmpOrigin);
    const gDist = this.tmpGoal.length();
    this.goalArrow.visible = opts.goal && gDist > 0.5;
    if (this.goalArrow.visible) {
      this.tmpGoal.divideScalar(gDist);
      this.goalArrow.position.copy(this.tmpOrigin).add(new THREE.Vector3(0, 0.85, 0));
      this.goalArrow.setDirection(this.tmpGoal);
      this.goalArrow.setLength(Math.min(4.2, gDist), 0.36, 0.22);
    }
  }

  public dispose(): void {
    this.rayGeo.dispose();
    this.rayMat.dispose();
    this.wheelMatOn.dispose();
    this.wheelMatOff.dispose();
    this.wheelIndicators[0]?.geometry.dispose();
  }
}

export function formatTelemetryHTML(car: CarState, dbg: DebugFrame | undefined): string {
  const thrNames = ["Rear", "Front", "Left", "Right", "UndF", "UndR"];
  const thrBars = car.thrusters
    .map((v, i) => {
      const pct = Math.round(Math.max(0, Math.min(1, v)) * 100);
      return `<div class="thr-row"><span>${thrNames[i]}</span><div class="bar"><i style="width:${pct}%"></i></div><span>${v.toFixed(2)}</span></div>`;
    })
    .join("");

  const wcDots = car.wheelContact
    .map((c, i) => `<span class="wc ${c ? "on" : ""}">${["FL", "FR", "RL", "RR"][i]}</span>`)
    .join("");

  const hc = dbg?.hull_collision ?? [0, 0, 0, 0, 0, 0, 0];
  const hcLabels = ["F", "B", "L", "R", "TOP", "BOT", "HULL"];
  const hcDots = hcLabels
    .map((lbl, i) => `<span class="wc ${hc[i] > 0.5 ? "hit" : ""}">${lbl}</span>`)
    .join("");

  const actStr = dbg ? dbg.action.map((a) => a.toFixed(2)).join(" ") : "—";
  const terms = dbg?.terms ? Object.entries(dbg.terms) : [];
  const cumTerms = dbg?.cumTerms ?? {};
  // Sort categories by largest magnitude (either cumulative or tick) so the biggest drivers are on top
  terms.sort((a, b) => {
    const ma = Math.max(Math.abs(a[1]) * 10, Math.abs(cumTerms[a[0]] ?? 0));
    const mb = Math.max(Math.abs(b[1]) * 10, Math.abs(cumTerms[b[0]] ?? 0));
    return mb - ma;
  });
  const maxAbsCum = Math.max(1.0, ...terms.map(([k]) => Math.abs(cumTerms[k] ?? 0)));
  const maxAbsTick = Math.max(0.25, ...terms.map(([, v]) => Math.abs(v)));
  const colorForVal = (v: number): string => {
    if (v > 0.005) return "#4ade80"; // green
    if (v < -0.005) return "#f87171"; // red
    return "#94a3b8"; // neutral
  };
  const termsHtml =
    terms.length > 0
      ? `<table class="rew-table">
          <thead><tr><th>Category</th><th class="num">Tick</th><th class="num">Total</th></tr></thead>
          <tbody>
            ${terms
              .map(([k, v]) => {
                const cv = cumTerms[k];
                const tCol = colorForVal(v);
                const cCol = cv !== undefined ? colorForVal(cv) : "#94a3b8";
                const barPct = Math.min(100, Math.round(((cv !== undefined ? Math.abs(cv) / maxAbsCum : Math.abs(v) / maxAbsTick) * 100)));
                const barBg = (cv !== undefined ? cv : v) >= 0 ? "rgba(74,222,128,0.22)" : "rgba(248,113,113,0.22)";
                return `<tr style="background:linear-gradient(90deg, ${barBg} ${barPct}%, transparent ${barPct}%);">
                  <td>${k}</td>
                  <td class="num" style="color:${tCol};">${v >= 0 ? "+" : ""}${v.toFixed(2)}</td>
                  <td class="num" style="color:${cCol};font-weight:600;">${cv !== undefined ? `${cv >= 0 ? "+" : ""}${cv.toFixed(1)}` : "—"}</td>
                </tr>`;
              })
              .join("")}
          </tbody>
        </table>`
      : `<div class="term muted"><span>no per-term breakdown</span><span></span></div>`;

  const hasLidar = Boolean(dbg?.lidar && dbg.lidar.length >= 256);
  const hasPeri = Boolean(dbg?.peri_lidar && dbg.peri_lidar.length >= 576);
  const tickCol = colorForVal(car.reward);
  const cumVal = dbg?.cumRew ?? car.cumReward;
  const cumCol = cumVal !== undefined ? colorForVal(cumVal) : "#e2e8f0";

  return `
    <div class="tel-grid">
      <div class="tel-kv"><label>Speed</label><b>${car.speed.toFixed(1)} m/s</b></div>
      <div class="tel-kv"><label>Suction</label><b>${Math.round(car.suctionStrength * 100)}%</b></div>
      <div class="tel-kv"><label>Tick Rew</label><b style="color:${tickCol};">${car.reward >= 0 ? "+" : ""}${car.reward.toFixed(3)}</b></div>
      <div class="tel-kv"><label>Total Rew</label><b style="color:${cumCol};">${cumVal !== undefined ? `${cumVal >= 0 ? "+" : ""}${cumVal.toFixed(1)}` : "—"}</b></div>
    </div>
    <div class="tel-section"><label>Wheel Contact</label><div class="wc-row">${wcDots}</div></div>
    <div class="tel-section"><label>Hull Collision (excl. wheels)</label><div class="wc-row hc-row">${hcDots}</div></div>
    ${hasLidar ? `<div class="tel-section"><label>Fovea Lidar 16×16 (40° +10°↑ 120m)</label><canvas id="cv-fovea" width="16" height="16" style="width:128px;height:128px;image-rendering:pixelated;border-radius:4px;border:1px solid rgba(255,255,255,0.12);background:#0a0e16;"></canvas></div>` : ""}
    ${hasPeri ? `<div class="tel-section"><label>Peripheral 360° 48×12 (~1/3 res, 40m)</label><canvas id="cv-peri" width="48" height="12" style="width:100%;height:54px;image-rendering:pixelated;border-radius:4px;border:1px solid rgba(255,255,255,0.12);background:#0a0e16;"></canvas></div>` : ""}
    <div class="tel-section"><label>Thrusters</label>${thrBars}</div>
    <div class="tel-section"><label>Action [9]</label><code class="act-code">${actStr}</code></div>
    <div class="tel-section"><label>Reward Breakdown</label>${termsHtml}</div>
  `;
}

export function drawLidarCanvases(root: HTMLElement, dbg: DebugFrame | undefined): void {
  const l = dbg?.lidar;
  if (l && l.length >= 256) {
    const cv = root.querySelector<HTMLCanvasElement>("#cv-fovea");
    const ctx = cv?.getContext("2d");
    if (ctx) {
      const img = ctx.createImageData(16, 16);
      const d = img.data;
      for (let i = 0; i < 256; i++) {
        const hit = 1 - Math.max(0, Math.min(1, l[i]));
        const p = i * 4;
        d[p] = Math.round(14 + hit * hit * 210);
        d[p + 1] = Math.round(22 + hit * 215);
        d[p + 2] = Math.round(36 + hit * 219);
        d[p + 3] = 255;
      }
      ctx.putImageData(img, 0, 0);
    }
  }
  const peri = dbg?.peri_lidar;
  if (peri && peri.length >= 576) {
    const cv = root.querySelector<HTMLCanvasElement>("#cv-peri");
    const ctx = cv?.getContext("2d");
    if (ctx) {
      const img = ctx.createImageData(48, 12);
      const d = img.data;
      for (let i = 0; i < 576; i++) {
        const hit = 1 - Math.max(0, Math.min(1, peri[i]));
        const p = i * 4;
        d[p] = Math.round(12 + hit * hit * 185);
        d[p + 1] = Math.round(20 + hit * 195);
        d[p + 2] = Math.round(34 + hit * 220);
        d[p + 3] = 255;
      }
      ctx.putImageData(img, 0, 0);
    }
  }
}
