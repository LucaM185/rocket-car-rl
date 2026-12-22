import * as THREE from "three";
import { createContactShadowTexture } from "../textures";
import type { CarState } from "../types";

/**
 * CRITICAL SIGNATURE EFFECT: GPU-instanced underbody suction particle system for ALL cars.
 *
 * Strictly obeys physical airflow direction:
 *   - Spawns dense bright cool-white specks around the car's outline in the plane defined by `suction_normal`
 *   - Fills the gap between the underbody and the surface along the car's length
 *   - Accelerates sharply INWARD under the body and vanishes into the intake (NEVER blows outward!)
 *   - Works identically on floor (+Y), walls, curved tracks, and ceiling (-Y)
 *   - Paired with:
 *       * Faint inward radial streaks
 *       * Soft dark contact shadow on the surface plane
 *       * Inward contracting ring pulse triggered on first suction contact
 *   - Density, brightness, and inflow speed strictly follow `suction_strength`
 */
export class SuctionRenderer {
  public readonly group = new THREE.Group();
  private readonly maxCars: number;
  private readonly specksPerCar: number;
  private readonly streaksPerCar: number;

  // Per-car data textures/attributes for single-draw-call GPU instancing
  private readonly carCenterArr: Float32Array;
  private readonly carNormalArr: Float32Array;
  private readonly carForwardArr: Float32Array;
  private readonly carStrengthArr: Float32Array;

  private readonly speckMesh: THREE.InstancedMesh;
  private readonly speckMat: THREE.ShaderMaterial;
  private readonly streakMesh: THREE.InstancedMesh;
  private readonly streakMat: THREE.ShaderMaterial;
  private readonly shadowMesh: THREE.InstancedMesh;
  private readonly shadowTex: THREE.CanvasTexture;
  private readonly ringMesh: THREE.InstancedMesh;
  private readonly ringMat: THREE.ShaderMaterial;

  private readonly prevActive: Uint8Array;
  private readonly pulseStartTime: Float32Array;
  private readonly ringProgressArr: Float32Array;

  private readonly tmpFwd = new THREE.Vector3();
  private readonly tmpRight = new THREE.Vector3();
  private readonly tmpNormal = new THREE.Vector3();
  private readonly tmpPos = new THREE.Vector3();
  private readonly tmpQuat = new THREE.Quaternion();
  private readonly tmpCarQuat = new THREE.Quaternion();
  private readonly tmpBasis = new THREE.Matrix4();
  private readonly tmpScale = new THREE.Vector3();
  private readonly tmpMat = new THREE.Matrix4();

  constructor(maxCars: number) {
    this.maxCars = Math.max(1, maxCars);
    // Dense crisp specks for single-car closeups/ceiling; scales gracefully for 50+ cars
    this.specksPerCar = this.maxCars <= 4 ? 860 : 150;
    this.streaksPerCar = this.maxCars <= 4 ? 96 : 22;

    const totalSpecks = this.maxCars * this.specksPerCar;
    const totalStreaks = this.maxCars * this.streaksPerCar;

    this.carCenterArr = new Float32Array(this.maxCars * 3);
    this.carNormalArr = new Float32Array(this.maxCars * 3);
    this.carForwardArr = new Float32Array(this.maxCars * 3);
    this.carStrengthArr = new Float32Array(this.maxCars);

    this.prevActive = new Uint8Array(this.maxCars);
    this.pulseStartTime = new Float32Array(this.maxCars);
    this.pulseStartTime.fill(-100);
    this.ringProgressArr = new Float32Array(this.maxCars);

    // ---- 1. GPU-instanced inward-accelerating bright specks ----
    const speckGeo = new THREE.PlaneGeometry(1, 1);
    const sCenter = new Float32Array(totalSpecks * 3);
    const sNormal = new Float32Array(totalSpecks * 3);
    const sFwd = new Float32Array(totalSpecks * 3);
    const sStrength = new Float32Array(totalSpecks);
    const sSeed = new Float32Array(totalSpecks * 4);

    // Deterministic seeded attributes so every speck is stable & evenly wraps car perimeter
    let seed = 1337;
    const rand = () => {
      seed = (seed * 1664525 + 1013904223) >>> 0;
      return seed / 4294967296;
    };
    for (let i = 0; i < totalSpecks; i++) {
      sSeed[i * 4] = rand(); // phase offset [0..1]
      sSeed[i * 4 + 1] = rand(); // perimeter parameter [0..1]
      sSeed[i * 4 + 2] = rand(); // height inside gap [0..1]
      sSeed[i * 4 + 3] = rand(); // size / speed variation
    }

    speckGeo.setAttribute("aCarCenter", new THREE.InstancedBufferAttribute(sCenter, 3));
    speckGeo.setAttribute("aCarNormal", new THREE.InstancedBufferAttribute(sNormal, 3));
    speckGeo.setAttribute("aCarForward", new THREE.InstancedBufferAttribute(sFwd, 3));
    speckGeo.setAttribute("aStrength", new THREE.InstancedBufferAttribute(sStrength, 1));
    speckGeo.setAttribute("aSeed", new THREE.InstancedBufferAttribute(sSeed, 4));

    this.speckMat = new THREE.ShaderMaterial({
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
      uniforms: {
        uTime: { value: 0 },
      },
      vertexShader: /* glsl */ `
        attribute vec3 aCarCenter;
        attribute vec3 aCarNormal;
        attribute vec3 aCarForward;
        attribute float aStrength;
        attribute vec4 aSeed;

        uniform float uTime;
        varying vec2 vUv;
        varying float vAlpha;
        varying float vPhase;

        void main() {
          vUv = uv;

          // Gate particle density strictly by suction_strength (low strength = fewer particles visible)
          float densityGate = smoothstep(aSeed.w * 0.85, aSeed.w * 0.85 + 0.14, aStrength);
          if (aStrength < 0.03 || densityGate < 0.01) {
            vAlpha = 0.0;
            gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
            return;
          }

          // Orthonormal basis in surface plane defined by suction_normal
          vec3 N = normalize(aCarNormal);
          vec3 F = aCarForward - N * dot(aCarForward, N);
          float fLen = length(F);
          if (fLen < 0.001) {
            F = abs(N.x) < 0.9 ? vec3(1.0, 0.0, 0.0) : vec3(0.0, 0.0, 1.0);
            F = normalize(F - N * dot(F, N));
          } else {
            F /= fLen;
          }
          vec3 R = normalize(cross(N, F));

          // Phase u goes 0 -> 1 strictly INWARD (outer outline -> underbody intake)
          float speed = 1.05 + 1.45 * aStrength + 0.35 * aSeed.w;
          float u = fract(aSeed.x + uTime * speed);
          vPhase = u;

          // Rounded rectangle perimeter around car outline (wider than hull so halo is crisp)
          float ang = aSeed.y * 6.2831853;
          float cx = cos(ang);
          float cz = sin(ang);
          // Superellipse-like rounded car footprint (halfWidth ~1.48m, halfLength ~2.68m)
          vec2 dir2 = normalize(vec2(cx, cz));
          float rx = 1.48 + (aSeed.w - 0.5) * 0.32;
          float rz = 2.62 + (aSeed.w - 0.5) * 0.38;
          vec2 outerPt = vec2(
            sign(cx) * pow(abs(cx), 0.72) * rx,
            sign(cz) * pow(abs(cz), 0.72) * rz
          );

          // ACCELERATE INWARD: radial distance shrinks from 1.0 -> 0.06 with power curve
          float inwardScale = mix(1.0, 0.06, pow(u, 1.65));
          // Slight longitudinal pull into central intake slot
          vec2 p2 = outerPt * inwardScale;

          // Height inside the gap between surface (-0.64*N) and underbody intake (-0.33*N)
          // Particles curl slightly UP toward the underbody intake as they accelerate in!
          float startDepth = mix(0.64, 0.42, aSeed.z);
          float endDepth = mix(0.37, 0.30, aSeed.z);
          float depth = mix(startDepth, endDepth, pow(u, 1.4));

          vec3 worldCenter = aCarCenter - N * depth + R * p2.x + F * p2.y;

          // Billboard quad facing camera
          vec3 camRight = vec3(viewMatrix[0][0], viewMatrix[1][0], viewMatrix[2][0]);
          vec3 camUp = vec3(viewMatrix[0][1], viewMatrix[1][1], viewMatrix[2][1]);
          float pSize = mix(0.065, 0.028, u) * (0.72 + 0.55 * aSeed.w) * (0.7 + 0.5 * aStrength);

          vec3 worldPos = worldCenter + (camRight * position.x + camUp * position.y) * pSize;
          gl_Position = projectionMatrix * viewMatrix * vec4(worldPos, 1.0);

          // Smooth fade-in at outer rim, bright dense peak inside underbody gap, crisp vanish into intake
          float fadeIn = smoothstep(0.0, 0.11, u);
          float fadeOut = smoothstep(1.0, 0.72, u);
          vAlpha = fadeIn * fadeOut * densityGate * (0.72 + 0.92 * aStrength);
        }
      `,
      fragmentShader: /* glsl */ `
        varying vec2 vUv;
        varying float vAlpha;
        varying float vPhase;
        void main() {
          float r = length(vUv - 0.5) * 2.0;
          float core = exp(-r * r * 5.2);
          float alpha = core * vAlpha;
          if (alpha < 0.008) discard;
          // Crisp cool-white speck brightening as it gets sucked into the intake
          vec3 col = mix(vec3(0.75, 0.92, 1.25), vec3(2.2, 2.4, 2.8), smoothstep(0.15, 0.75, vPhase));
          gl_FragColor = vec4(col * alpha, alpha);
        }
      `,
    });

    this.speckMesh = new THREE.InstancedMesh(speckGeo, this.speckMat, totalSpecks);
    this.speckMesh.frustumCulled = false;
    this.speckMesh.renderOrder = 8;
    this.speckMesh.count = 0;

    // ---- 2. Faint inward radial airflow streaks in surface plane ----
    const streakGeo = new THREE.PlaneGeometry(1, 1);
    const stCenter = new Float32Array(totalStreaks * 3);
    const stNormal = new Float32Array(totalStreaks * 3);
    const stFwd = new Float32Array(totalStreaks * 3);
    const stStrength = new Float32Array(totalStreaks);
    const stSeed = new Float32Array(totalStreaks * 4);
    for (let i = 0; i < totalStreaks; i++) {
      stSeed[i * 4] = rand();
      stSeed[i * 4 + 1] = rand();
      stSeed[i * 4 + 2] = rand();
      stSeed[i * 4 + 3] = rand();
    }
    streakGeo.setAttribute("aCarCenter", new THREE.InstancedBufferAttribute(stCenter, 3));
    streakGeo.setAttribute("aCarNormal", new THREE.InstancedBufferAttribute(stNormal, 3));
    streakGeo.setAttribute("aCarForward", new THREE.InstancedBufferAttribute(stFwd, 3));
    streakGeo.setAttribute("aStrength", new THREE.InstancedBufferAttribute(stStrength, 1));
    streakGeo.setAttribute("aSeed", new THREE.InstancedBufferAttribute(stSeed, 4));

    this.streakMat = new THREE.ShaderMaterial({
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
      side: THREE.DoubleSide,
      uniforms: {
        uTime: { value: 0 },
      },
      vertexShader: /* glsl */ `
        attribute vec3 aCarCenter;
        attribute vec3 aCarNormal;
        attribute vec3 aCarForward;
        attribute float aStrength;
        attribute vec4 aSeed;
        uniform float uTime;
        varying vec2 vUv;
        varying float vAlpha;

        void main() {
          vUv = uv;
          if (aStrength < 0.05) {
            vAlpha = 0.0;
            gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
            return;
          }

          vec3 N = normalize(aCarNormal);
          vec3 F = aCarForward - N * dot(aCarForward, N);
          F = length(F) > 0.001 ? normalize(F) : normalize(cross(N, vec3(1.0, 0.0, 0.0)));
          vec3 R = normalize(cross(N, F));

          float speed = 1.25 + 1.5 * aStrength;
          float u = fract(aSeed.x + uTime * speed);

          float ang = aSeed.y * 6.2831853;
          vec2 outer = vec2(
            sign(cos(ang)) * pow(abs(cos(ang)), 0.72) * 1.62,
            sign(sin(ang)) * pow(abs(sin(ang)), 0.72) * 2.75
          );
          vec2 innerDir = normalize(-outer);
          vec2 pos2 = outer * mix(1.0, 0.14, pow(u, 1.6));
          vec2 perp2 = vec2(-innerDir.y, innerDir.x);

          // Elongated along inward vector (position.x = along inward direction, position.y = width)
          float len = (0.32 + 0.38 * aStrength) * mix(0.85, 1.35, u);
          float wid = 0.024 + 0.018 * aSeed.z;
          vec2 local2 = pos2 + innerDir * (position.x * len) + perp2 * (position.y * wid);

          float depth = mix(0.61, 0.38, pow(u, 1.35));
          vec3 worldPos = aCarCenter - N * depth + R * local2.x + F * local2.y;
          gl_Position = projectionMatrix * viewMatrix * vec4(worldPos, 1.0);

          vAlpha = smoothstep(0.0, 0.18, u) * smoothstep(1.0, 0.72, u) * aStrength * 0.56;
        }
      `,
      fragmentShader: /* glsl */ `
        varying vec2 vUv;
        varying float vAlpha;
        void main() {
          // Tail at uv.x=0 (outer), brighter sharp head at uv.x=1 (leading inward toward intake!)
          float along = smoothstep(0.0, 0.88, vUv.x) * smoothstep(1.0, 0.90, vUv.x);
          float across = exp(-pow((vUv.y - 0.5) * 3.2, 2.0));
          float alpha = along * across * vAlpha;
          if (alpha < 0.005) discard;
          gl_FragColor = vec4(vec3(0.92, 1.32, 1.85) * alpha, alpha);
        }
      `,
    });

    this.streakMesh = new THREE.InstancedMesh(streakGeo, this.streakMat, totalStreaks);
    this.streakMesh.frustumCulled = false;
    this.streakMesh.renderOrder = 7;
    this.streakMesh.count = 0;

    // ---- 3. Soft dark contact shadow on the suction surface plane ----
    this.shadowTex = createContactShadowTexture();
    const shadowGeo = new THREE.PlaneGeometry(3.2, 5.2);
    const shadowMat = new THREE.MeshBasicMaterial({
      map: this.shadowTex,
      transparent: true,
      opacity: 0.85,
      depthWrite: false,
      polygonOffset: true,
      polygonOffsetFactor: -1,
      side: THREE.DoubleSide,
    });
    this.shadowMesh = new THREE.InstancedMesh(shadowGeo, shadowMat, this.maxCars);
    this.shadowMesh.frustumCulled = false;
    this.shadowMesh.renderOrder = 2;
    this.shadowMesh.count = 0;

    // ---- 4. Inward contracting ring pulse on first suction contact ----
    const ringGeo = new THREE.PlaneGeometry(5.6, 5.6);
    ringGeo.setAttribute("aProgress", new THREE.InstancedBufferAttribute(this.ringProgressArr, 1));
    this.ringMat = new THREE.ShaderMaterial({
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
      side: THREE.DoubleSide,
      vertexShader: /* glsl */ `
        attribute float aProgress;
        varying vec2 vUv;
        varying float vProg;
        void main() {
          vUv = uv;
          vProg = aProgress;
          gl_Position = projectionMatrix * modelViewMatrix * instanceMatrix * vec4(position, 1.0);
        }
      `,
      fragmentShader: /* glsl */ `
        varying vec2 vUv;
        varying float vProg;
        void main() {
          if (vProg <= 0.0 || vProg >= 1.0) discard;
          vec2 p = (vUv - 0.5) * 2.0;
          // Elliptical car aspect
          float d = length(vec2(p.x * 1.45, p.y));
          // Ring contracts INWARD from 0.92 -> 0.12
          float radius = mix(0.92, 0.12, pow(vProg, 0.72));
          float ring = exp(-pow((d - radius) / 0.055, 2.0));
          float fade = smoothstep(0.0, 0.12, vProg) * smoothstep(1.0, 0.45, vProg);
          float alpha = ring * fade * 0.65;
          gl_FragColor = vec4(vec3(0.8, 1.25, 1.9) * alpha, alpha);
        }
      `,
    });
    this.ringMesh = new THREE.InstancedMesh(ringGeo, this.ringMat, this.maxCars);
    this.ringMesh.frustumCulled = false;
    this.ringMesh.renderOrder = 6;
    this.ringMesh.count = 0;

    this.group.add(this.shadowMesh, this.ringMesh, this.streakMesh, this.speckMesh);
  }

  public update(states: CarState[], count: number, time: number): void {
    this.speckMat.uniforms.uTime.value = time;
    this.streakMat.uniforms.uTime.value = time;

    const nCars = Math.min(count, this.maxCars, states.length);

    const sCenterAttr = this.speckMesh.geometry.getAttribute("aCarCenter") as THREE.BufferAttribute;
    const sNormalAttr = this.speckMesh.geometry.getAttribute("aCarNormal") as THREE.BufferAttribute;
    const sFwdAttr = this.speckMesh.geometry.getAttribute("aCarForward") as THREE.BufferAttribute;
    const sStrAttr = this.speckMesh.geometry.getAttribute("aStrength") as THREE.BufferAttribute;

    const stCenterAttr = this.streakMesh.geometry.getAttribute("aCarCenter") as THREE.BufferAttribute;
    const stNormalAttr = this.streakMesh.geometry.getAttribute("aCarNormal") as THREE.BufferAttribute;
    const stFwdAttr = this.streakMesh.geometry.getAttribute("aCarForward") as THREE.BufferAttribute;
    const stStrAttr = this.streakMesh.geometry.getAttribute("aStrength") as THREE.BufferAttribute;

    const sC = sCenterAttr.array as Float32Array;
    const sN = sNormalAttr.array as Float32Array;
    const sF = sFwdAttr.array as Float32Array;
    const sS = sStrAttr.array as Float32Array;

    const stC = stCenterAttr.array as Float32Array;
    const stN = stNormalAttr.array as Float32Array;
    const stF = stFwdAttr.array as Float32Array;
    const stS = stStrAttr.array as Float32Array;

    let activeCars = 0;
    let ringCount = 0;

    for (let c = 0; c < nCars; c++) {
      const s = states[c];
      const str = Math.max(0, Math.min(1, s.suctionStrength));
      const active = str > 0.04;

      if (active && !this.prevActive[c]) {
        this.pulseStartTime[c] = time;
      }
      this.prevActive[c] = active ? 1 : 0;

      if (!active) continue;

      this.tmpPos.set(s.pos[0], s.pos[1], s.pos[2]);
      this.tmpNormal.set(s.suctionNormal[0], s.suctionNormal[1], s.suctionNormal[2]).normalize();
      this.tmpCarQuat.set(s.quat[1], s.quat[2], s.quat[3], s.quat[0]).normalize();
      this.tmpFwd.set(0, 0, 1).applyQuaternion(this.tmpCarQuat);

      // Project car forward onto surface plane
      const dotFN = this.tmpFwd.dot(this.tmpNormal);
      this.tmpFwd.addScaledVector(this.tmpNormal, -dotFN);
      if (this.tmpFwd.lengthSq() < 1e-4) {
        this.tmpFwd.set(0, 0, 1);
      } else {
        this.tmpFwd.normalize();
      }
      this.tmpRight.crossVectors(this.tmpNormal, this.tmpFwd).normalize();

      this.carCenterArr[activeCars * 3] = this.tmpPos.x;
      this.carCenterArr[activeCars * 3 + 1] = this.tmpPos.y;
      this.carCenterArr[activeCars * 3 + 2] = this.tmpPos.z;
      this.carNormalArr[activeCars * 3] = this.tmpNormal.x;
      this.carNormalArr[activeCars * 3 + 1] = this.tmpNormal.y;
      this.carNormalArr[activeCars * 3 + 2] = this.tmpNormal.z;
      this.carForwardArr[activeCars * 3] = this.tmpFwd.x;
      this.carForwardArr[activeCars * 3 + 1] = this.tmpFwd.y;
      this.carForwardArr[activeCars * 3 + 2] = this.tmpFwd.z;
      this.carStrengthArr[activeCars] = str;

      // Broadcast per-car attributes into speck instanced buffer
      const spBase = activeCars * this.specksPerCar;
      for (let k = 0; k < this.specksPerCar; k++) {
        const idx = spBase + k;
        sC[idx * 3] = this.tmpPos.x;
        sC[idx * 3 + 1] = this.tmpPos.y;
        sC[idx * 3 + 2] = this.tmpPos.z;
        sN[idx * 3] = this.tmpNormal.x;
        sN[idx * 3 + 1] = this.tmpNormal.y;
        sN[idx * 3 + 2] = this.tmpNormal.z;
        sF[idx * 3] = this.tmpFwd.x;
        sF[idx * 3 + 1] = this.tmpFwd.y;
        sF[idx * 3 + 2] = this.tmpFwd.z;
        sS[idx] = str;
      }

      // Broadcast per-car attributes into streak instanced buffer
      const stBase = activeCars * this.streaksPerCar;
      for (let k = 0; k < this.streaksPerCar; k++) {
        const idx = stBase + k;
        stC[idx * 3] = this.tmpPos.x;
        stC[idx * 3 + 1] = this.tmpPos.y;
        stC[idx * 3 + 2] = this.tmpPos.z;
        stN[idx * 3] = this.tmpNormal.x;
        stN[idx * 3 + 1] = this.tmpNormal.y;
        stN[idx * 3 + 2] = this.tmpNormal.z;
        stF[idx * 3] = this.tmpFwd.x;
        stF[idx * 3 + 1] = this.tmpFwd.y;
        stF[idx * 3 + 2] = this.tmpFwd.z;
        stS[idx] = str;
      }

      // Contact shadow oriented flush with surface plane right under the car
      this.tmpBasis.makeBasis(this.tmpRight, this.tmpFwd, this.tmpNormal);
      this.tmpQuat.setFromRotationMatrix(this.tmpBasis);
      const shadowCenter = this.tmpPos.clone().addScaledVector(this.tmpNormal, -0.54);
      this.tmpScale.set(1, 1, 1);
      this.tmpMat.compose(shadowCenter, this.tmpQuat, this.tmpScale);
      this.shadowMesh.setMatrixAt(activeCars, this.tmpMat);

      // Periodic subtle inward pulse ring (also fires immediately on first suction contact)
      const sinceStart = time - this.pulseStartTime[c];
      const pulseDur = 0.85;
      const prog = sinceStart < pulseDur ? sinceStart / pulseDur : ((time * 0.65 + c * 0.37) % 1.0);
      const ringCenter = this.tmpPos.clone().addScaledVector(this.tmpNormal, -0.51);
      this.tmpMat.compose(ringCenter, this.tmpQuat, this.tmpScale);
      this.ringMesh.setMatrixAt(ringCount, this.tmpMat);
      this.ringProgressArr[ringCount] = prog * str;
      ringCount++;

      activeCars++;
    }

    this.speckMesh.count = activeCars * this.specksPerCar;
    this.streakMesh.count = activeCars * this.streaksPerCar;
    this.shadowMesh.count = activeCars;
    this.ringMesh.count = ringCount;

    sCenterAttr.needsUpdate = true;
    sNormalAttr.needsUpdate = true;
    sFwdAttr.needsUpdate = true;
    sStrAttr.needsUpdate = true;

    stCenterAttr.needsUpdate = true;
    stNormalAttr.needsUpdate = true;
    stFwdAttr.needsUpdate = true;
    stStrAttr.needsUpdate = true;

    this.shadowMesh.instanceMatrix.needsUpdate = true;
    this.ringMesh.instanceMatrix.needsUpdate = true;
    (this.ringMesh.geometry.getAttribute("aProgress") as THREE.BufferAttribute).needsUpdate = true;
  }

  public dispose(): void {
    this.speckMesh.geometry.dispose();
    this.speckMat.dispose();
    this.streakMesh.geometry.dispose();
    this.streakMat.dispose();
    this.shadowMesh.geometry.dispose();
    (this.shadowMesh.material as THREE.Material).dispose();
    this.shadowTex.dispose();
    this.ringMesh.geometry.dispose();
    this.ringMat.dispose();
  }
}
