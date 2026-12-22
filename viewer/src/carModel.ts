import * as THREE from "three";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
import { mergeGeometries } from "three/examples/jsm/utils/BufferGeometryUtils.js";
import { VIEWER_CONFIG } from "./config";
import type { CarState } from "./types";

interface MaterialPart {
  geo: THREE.BufferGeometry;
  mat: THREE.Material;
  castShadow: boolean;
}

function prepGeo(g: THREE.BufferGeometry): THREE.BufferGeometry {
  const out = g.index ? g.toNonIndexed() : g.clone();
  if (!out.getAttribute("normal")) out.computeVertexNormals();
  out.deleteAttribute("uv");
  return out;
}

/**
 * Sleek sculpted white wedge coupe placeholder matching physics hull bounds:
 *   X: [-0.96, +0.96] (+X left), Y: [-0.35, +0.72] (+Y up), Z: [-2.15, +2.15] (+Z forward)
 *
 * Designed for unmistakable silhouette even from orbit distance:
 *   - Pearl white clearcoat body (emissive 0x000000, calibrated so it NEVER blooms)
 *   - Prominent glossy black wrap-around glass canopy (windshield + side glass + fastback rear)
 *   - Dark carbon lower trim (front splitter, side skirts, sculpted rear diffuser, nozzle bezels)
 *   - Bright glowing full-width red rear light bar (HDR > 1.85 so ONLY emissive parts bloom)
 *   - Crisp white front DRL blades
 */
function buildPlaceholderBodyParts(detail: "high" | "med" | "low"): MaterialPart[] {
  const paintGeos: THREE.BufferGeometry[] = [];
  const glassGeos: THREE.BufferGeometry[] = [];
  const trimGeos: THREE.BufferGeometry[] = [];
  const tailGeos: THREE.BufferGeometry[] = [];
  const drlGeos: THREE.BufferGeometry[] = [];

  const bevelSegs = detail === "high" ? 4 : detail === "med" ? 2 : 1;
  const curveSegs = detail === "high" ? 16 : detail === "med" ? 8 : 4;

  // 1. Lower sculpted white body shell — low beltline so black glass canopy sits proudly above!
  // Profile in (x_2d = z_world, y_2d = y_world)
  const bodyProfile = new THREE.Shape();
  bodyProfile.moveTo(2.12, -0.15); // nose lower edge
  bodyProfile.quadraticCurveTo(2.17, 0.02, 1.98, 0.14); // sculpted nose
  bodyProfile.quadraticCurveTo(1.48, 0.28, 0.96, 0.30); // sleek low hood
  bodyProfile.lineTo(-1.35, 0.31); // crisp beltline under canopy
  bodyProfile.quadraticCurveTo(-1.76, 0.33, -2.09, 0.28); // rising rear haunch deck
  bodyProfile.lineTo(-2.12, 0.14); // sharp Kamm tail lip
  bodyProfile.lineTo(-2.06, -0.22); // rear bumper lower
  bodyProfile.lineTo(1.94, -0.22); // sill edge
  bodyProfile.closePath();

  const hullGeo = new THREE.ExtrudeGeometry(bodyProfile, {
    depth: 1.62,
    bevelEnabled: true,
    bevelThickness: 0.11,
    bevelSize: 0.035,
    bevelSegments: bevelSegs,
    curveSegments: curveSegs,
  });
  hullGeo.translate(0, 0, -0.81);
  hullGeo.rotateY(-Math.PI / 2); // shape +x -> +Z forward, depth -> X
  paintGeos.push(prepGeo(hullGeo));

  // Subtle white roof spine arch over the glass canopy (very sleek halo look)
  const roofStrip = new THREE.Shape();
  roofStrip.moveTo(-0.08, 0.67);
  roofStrip.quadraticCurveTo(-0.56, 0.72, -1.04, 0.63);
  roofStrip.lineTo(-1.02, 0.57);
  roofStrip.quadraticCurveTo(-0.56, 0.66, -0.08, 0.62);
  roofStrip.closePath();
  const roofGeo = new THREE.ExtrudeGeometry(roofStrip, {
    depth: 0.96,
    bevelEnabled: true,
    bevelThickness: 0.025,
    bevelSize: 0.015,
    bevelSegments: 2,
    curveSegments: curveSegs,
  });
  roofGeo.translate(0, 0, -0.48);
  roofGeo.rotateY(-Math.PI / 2);
  paintGeos.push(prepGeo(roofGeo));

  // Sculpted front & rear fender haunches
  if (detail !== "low") {
    const fFender = new THREE.CylinderGeometry(0.41, 0.41, 1.90, detail === "high" ? 18 : 10, 1, false, 0, Math.PI);
    fFender.rotateZ(Math.PI / 2);
    fFender.scale(1, 0.54, 1.24);
    fFender.translate(0, 0.09, 1.32);
    paintGeos.push(prepGeo(fFender));

    const rFender = new THREE.CylinderGeometry(0.44, 0.44, 1.94, detail === "high" ? 18 : 10, 1, false, 0, Math.PI);
    rFender.rotateZ(Math.PI / 2);
    rFender.scale(1, 0.58, 1.26);
    rFender.translate(0, 0.12, -1.30);
    paintGeos.push(prepGeo(rFender));

    // Sleek rear ducktail lip spoiler
    const spoiler = new THREE.BoxGeometry(1.76, 0.045, 0.24);
    spoiler.rotateX(-0.18);
    spoiler.translate(0, 0.34, -2.01);
    paintGeos.push(prepGeo(spoiler));
  }

  // 2. Prominent GLOSSY BLACK glass canopy sitting proudly ABOVE the white beltline
  const canopyProfile = new THREE.Shape();
  canopyProfile.moveTo(1.06, 0.28); // base of windshield
  canopyProfile.quadraticCurveTo(0.45, 0.58, -0.05, 0.67); // raked windshield
  canopyProfile.quadraticCurveTo(-0.62, 0.72, -1.16, 0.58); // smooth fastback roof
  canopyProfile.quadraticCurveTo(-1.58, 0.45, -1.86, 0.30); // sloped rear glass hatch
  canopyProfile.lineTo(1.06, 0.28);
  const canopyGeo = new THREE.ExtrudeGeometry(canopyProfile, {
    depth: 1.44,
    bevelEnabled: true,
    bevelThickness: 0.06,
    bevelSize: 0.02,
    bevelSegments: bevelSegs,
    curveSegments: curveSegs,
  });
  canopyGeo.translate(0, 0, -0.72);
  canopyGeo.rotateY(-Math.PI / 2);
  glassGeos.push(prepGeo(canopyGeo));

  // Side tinted window wrap bands (ensures black cockpit reads cleanly from pure side profile!)
  for (const sx of [-1, 1]) {
    const sideGlass = new THREE.BoxGeometry(0.06, 0.20, 2.04);
    sideGlass.translate(sx * 0.78, 0.42, -0.35);
    glassGeos.push(prepGeo(sideGlass));
  }

  // 3. Dark lower trim: undertray, front splitter, side skirts, aggressive rear diffuser, intake ducts
  const undertray = new THREE.BoxGeometry(1.78, 0.13, 4.12);
  undertray.translate(0, -0.275, 0);
  trimGeos.push(prepGeo(undertray));

  const splitter = new THREE.BoxGeometry(1.90, 0.055, 0.42);
  splitter.translate(0, -0.30, 1.98);
  trimGeos.push(prepGeo(splitter));

  const diffuser = new THREE.BoxGeometry(1.82, 0.26, 0.36);
  diffuser.translate(0, -0.18, -2.01);
  trimGeos.push(prepGeo(diffuser));

  // Rear diffuser vertical strakes
  if (detail === "high") {
    for (const fx of [-0.62, -0.36, 0.36, 0.62]) {
      const fin = new THREE.BoxGeometry(0.032, 0.20, 0.26);
      fin.translate(fx, -0.19, -2.14);
      trimGeos.push(prepGeo(fin));
    }
  }

  // Side skirts + side intake slash
  for (const sx of [-1, 1]) {
    const skirt = new THREE.BoxGeometry(0.12, 0.085, 2.26);
    skirt.translate(sx * 0.91, -0.28, 0.0);
    trimGeos.push(prepGeo(skirt));

    const sideDuct = new THREE.BoxGeometry(0.06, 0.16, 0.42);
    sideDuct.translate(sx * 0.92, 0.06, -0.58);
    trimGeos.push(prepGeo(sideDuct));

    // Wheel well dark backing arches so tires sit in deep realistic dark cavities
    for (const wz of [1.35, -1.35]) {
      const well = new THREE.CylinderGeometry(0.39, 0.39, 0.30, 12);
      well.rotateZ(Math.PI / 2);
      well.translate(sx * 0.78, -0.05, wz);
      trimGeos.push(prepGeo(well));
    }
  }

  // Thruster nozzle carbon housings at all 14 positions:
  // 4 back, 2 front, 4 lateral (FL, FR, RL, RR), 4 bottom
  const cylSegs = detail === "high" ? 16 : detail === "med" ? 10 : 8;
  const upAxis = new THREE.Vector3(0, 1, 0);
  for (const n of VIEWER_CONFIG.car.thrusterNozzles) {
    if (!n.exterior) continue;
    const isRear = n.group === 0;
    const isFront = n.group === 1;
    const isBottom = n.group === 4 || n.group === 5;
    const rTip = isRear ? 0.088 : isBottom ? 0.072 : isFront ? 0.056 : 0.048;
    const rBase = rTip * 1.24;
    const len = isRear ? 0.14 : isBottom ? 0.10 : isFront ? 0.10 : 0.11;
    const nozzle = new THREE.CylinderGeometry(rTip, rBase, len, cylSegs);
    const dir = new THREE.Vector3(n.exhaustDir[0], n.exhaustDir[1], n.exhaustDir[2]).normalize();
    const q = new THREE.Quaternion().setFromUnitVectors(upAxis, dir);
    nozzle.applyQuaternion(q);
    nozzle.translate(n.pos[0], n.pos[1], n.pos[2]);
    trimGeos.push(prepGeo(nozzle));
  }

  // Recessed black rear tail fascia band framing the glowing red light bar
  const tailHousing = new THREE.BoxGeometry(1.76, 0.15, 0.14);
  tailHousing.translate(0, 0.21, -2.10);
  trimGeos.push(prepGeo(tailHousing));

  // 4. Bold glowing red full-width rear light bar (HDR > 1.85 so ONLY emissive parts bloom!)
  const tailBar = new THREE.BoxGeometry(1.68, 0.068, 0.075);
  tailBar.translate(0, 0.215, -2.155);
  tailGeos.push(prepGeo(tailBar));

  // Subtle vertical tail-bar corner fangs
  for (const sx of [-1, 1]) {
    const tailTip = new THREE.BoxGeometry(0.07, 0.15, 0.065);
    tailTip.translate(sx * 0.81, 0.18, -2.15);
    tailGeos.push(prepGeo(tailTip));
  }

  // 5. Crisp white front DRL blades
  for (const sx of [-1, 1]) {
    const drl = new THREE.BoxGeometry(0.48, 0.036, 0.055);
    drl.rotateY(sx * 0.24);
    drl.translate(sx * 0.56, 0.085, 2.09);
    drlGeos.push(prepGeo(drl));
  }

  // Materials — white paint calibrated carefully so speculars NEVER trip bloom threshold (1.85)
  const paintMat = new THREE.MeshPhysicalMaterial({
    color: 0xcbd2dc,
    metalness: 0.06,
    roughness: 0.28,
    clearcoat: 0.85,
    clearcoatRoughness: 0.12,
    envMapIntensity: 0.42,
    emissive: 0x000000,
    emissiveIntensity: 0,
  });

  const glassMat = new THREE.MeshPhysicalMaterial({
    color: 0x05080d,
    metalness: 0.14,
    roughness: 0.14,
    clearcoat: 0.65,
    clearcoatRoughness: 0.18,
    envMapIntensity: 0.24,
    emissive: 0x000000,
  });

  const trimMat = new THREE.MeshStandardMaterial({
    color: 0x10141b,
    metalness: 0.22,
    roughness: 0.72,
    emissive: 0x000000,
  });

  const tailBarMat = new THREE.MeshBasicMaterial({
    color: new THREE.Color(4.8, 0.08, 0.16), // crisp crimson bloom
    toneMapped: false,
  });

  const drlMat = new THREE.MeshBasicMaterial({
    color: new THREE.Color(2.4, 2.6, 2.9),
    toneMapped: false,
  });

  return [
    { geo: mergeGeometries(paintGeos, false)!, mat: paintMat, castShadow: true },
    { geo: mergeGeometries(glassGeos, false)!, mat: glassMat, castShadow: true },
    { geo: mergeGeometries(trimGeos, false)!, mat: trimMat, castShadow: true },
    { geo: mergeGeometries(tailGeos, false)!, mat: tailBarMat, castShadow: false },
    { geo: mergeGeometries(drlGeos, false)!, mat: drlMat, castShadow: false },
  ];
}

function buildWheelParts(detail: "high" | "med" | "low"): MaterialPart[] {
  const r = VIEWER_CONFIG.car.wheelRadius;
  const w = VIEWER_CONFIG.car.wheelWidth;
  const radial = detail === "high" ? 24 : detail === "med" ? 14 : 8;

  // Hollow-looking tire barrel (slightly narrower inner sidewall so alloy rim pops clearly on outer face)
  const tire = new THREE.CylinderGeometry(r, r, w, radial);
  tire.rotateZ(Math.PI / 2);

  const rimGeos: THREE.BufferGeometry[] = [];
  // Inner hub barrel slightly proud of tire width so it reads crisply from side/3/4 angles
  const outerRing = new THREE.TorusGeometry(r * 0.64, 0.028, 8, Math.max(12, radial));
  outerRing.rotateY(Math.PI / 2);
  const ringL = outerRing.clone();
  ringL.translate(w * 0.505, 0, 0);
  const ringR = outerRing.clone();
  ringR.translate(-w * 0.505, 0, 0);
  rimGeos.push(prepGeo(ringL), prepGeo(ringR));

  const centerCap = new THREE.CylinderGeometry(r * 0.22, r * 0.22, w * 1.06, 12);
  centerCap.rotateZ(Math.PI / 2);
  rimGeos.push(prepGeo(centerCap));

  const spokeCount = detail === "low" ? 3 : 5;
  for (let i = 0; i < spokeCount; i++) {
    const ang = (i / spokeCount) * Math.PI * 2;
    const spoke = new THREE.BoxGeometry(w * 1.05, r * 1.18, 0.042);
    spoke.rotateX(ang);
    rimGeos.push(prepGeo(spoke));
  }

  const tireMat = new THREE.MeshStandardMaterial({
    color: 0x0e1116,
    roughness: 0.9,
    metalness: 0.05,
  });
  const rimMat = new THREE.MeshStandardMaterial({
    color: 0x7c8799,
    roughness: 0.28,
    metalness: 0.85,
    envMapIntensity: 0.65,
  });

  return [
    { geo: prepGeo(tire), mat: tireMat, castShadow: true },
    { geo: mergeGeometries(rimGeos, false)!, mat: rimMat, castShadow: false },
  ];
}

interface LodLayer {
  bodyMeshes: THREE.InstancedMesh[];
  wheelMeshes: THREE.InstancedMesh[];
}

export class CarFleetRenderer {
  public readonly group = new THREE.Group();
  private readonly maxCars: number;
  private readonly wheelMounts: [number, number, number][];
  private readonly lods: LodLayer[] = [];

  private readonly tmpMat = new THREE.Matrix4();
  private readonly tmpQuat = new THREE.Quaternion();
  private readonly tmpPos = new THREE.Vector3();
  private readonly tmpScale = new THREE.Vector3(1, 1, 1);
  private readonly tmpWheelLocal = new THREE.Matrix4();
  private readonly tmpWheelPos = new THREE.Vector3();
  private readonly tmpWheelQuat = new THREE.Quaternion();
  private readonly tmpSteerQuat = new THREE.Quaternion();
  private readonly tmpSpinQuat = new THREE.Quaternion();
  private readonly axisY = new THREE.Vector3(0, 1, 0);
  private readonly axisX = new THREE.Vector3(1, 0, 0);
  private readonly carDist = new THREE.Vector3();

  private readonly lodCounts = [0, 0, 0];

  constructor(maxCars: number, wheelMounts: [number, number, number][]) {
    this.maxCars = Math.max(1, maxCars);
    this.wheelMounts = wheelMounts;

    const details: ("high" | "med" | "low")[] = ["high", "med", "low"];
    for (const detail of details) {
      const bodyParts = buildPlaceholderBodyParts(detail);
      const wheelParts = buildWheelParts(detail);

      const bodyMeshes = bodyParts.map((part) => {
        const im = new THREE.InstancedMesh(part.geo, part.mat, this.maxCars);
        im.count = 0;
        im.frustumCulled = false;
        im.castShadow = part.castShadow;
        im.receiveShadow = true;
        this.group.add(im);
        return im;
      });

      const wheelMeshes = wheelParts.map((part) => {
        const im = new THREE.InstancedMesh(part.geo, part.mat, this.maxCars * 4);
        im.count = 0;
        im.frustumCulled = false;
        im.castShadow = part.castShadow;
        im.receiveShadow = true;
        this.group.add(im);
        return im;
      });

      this.lods.push({ bodyMeshes, wheelMeshes });
    }

    if (VIEWER_CONFIG.carModelPath) {
      this.tryLoadOptionalModel(VIEWER_CONFIG.carModelPath);
    }
  }

  private tryLoadOptionalModel(url: string): void {
    const loader = new GLTFLoader();
    loader.load(
      url,
      (gltf) => {
        console.log(`[viewer] Loaded optional car model from ${url}`, gltf);
      },
      undefined,
      () => {
        console.info(`[viewer] Optional model ${url} not present; using procedural placeholder car.`);
      }
    );
  }

  public update(states: CarState[], count: number, cameraPos: THREE.Vector3): void {
    this.lodCounts[0] = 0;
    this.lodCounts[1] = 0;
    this.lodCounts[2] = 0;

    const n = Math.min(count, this.maxCars, states.length);
    for (let i = 0; i < n; i++) {
      const s = states[i];
      this.tmpPos.set(s.pos[0], s.pos[1], s.pos[2]);
      this.tmpQuat.set(s.quat[1], s.quat[2], s.quat[3], s.quat[0]).normalize();
      this.tmpMat.compose(this.tmpPos, this.tmpQuat, this.tmpScale);

      const dist = this.carDist.copy(this.tmpPos).distanceTo(cameraPos);
      const lodIdx =
        dist <= VIEWER_CONFIG.lod.highMaxDist
          ? 0
          : dist <= VIEWER_CONFIG.lod.medMaxDist
            ? 1
            : 2;

      const slot = this.lodCounts[lodIdx]++;
      const layer = this.lods[lodIdx];

      for (const bm of layer.bodyMeshes) {
        bm.setMatrixAt(slot, this.tmpMat);
      }

      for (let w = 0; w < 4; w++) {
        const m = this.wheelMounts[w] || VIEWER_CONFIG.car.defaultWheelMounts[w];
        this.tmpWheelPos.set(m[0], m[1], m[2]);
        const steer = w < 2 ? s.wheelSteer[w] : 0;
        this.tmpSteerQuat.setFromAxisAngle(this.axisY, steer);
        this.tmpSpinQuat.setFromAxisAngle(this.axisX, s.wheelSpin[w]);
        this.tmpWheelQuat.copy(this.tmpSteerQuat).multiply(this.tmpSpinQuat);
        this.tmpWheelLocal.compose(this.tmpWheelPos, this.tmpWheelQuat, this.tmpScale);
        this.tmpWheelLocal.premultiply(this.tmpMat);

        const wSlot = slot * 4 + w;
        for (const wm of layer.wheelMeshes) {
          wm.setMatrixAt(wSlot, this.tmpWheelLocal);
        }
      }
    }

    for (let l = 0; l < 3; l++) {
      const layer = this.lods[l];
      const c = this.lodCounts[l];
      for (const bm of layer.bodyMeshes) {
        bm.count = c;
        bm.instanceMatrix.needsUpdate = true;
      }
      for (const wm of layer.wheelMeshes) {
        wm.count = c * 4;
        wm.instanceMatrix.needsUpdate = true;
      }
    }
  }

  public dispose(): void {
    const disposed = new Set<object>();
    for (const layer of this.lods) {
      for (const m of [...layer.bodyMeshes, ...layer.wheelMeshes]) {
        if (!disposed.has(m.geometry)) {
          m.geometry.dispose();
          disposed.add(m.geometry);
        }
        const mat = m.material as THREE.Material;
        if (!disposed.has(mat)) {
          mat.dispose();
          disposed.add(mat);
        }
      }
    }
  }
}
