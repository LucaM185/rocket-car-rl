import * as THREE from "three";
import { VIEWER_CONFIG } from "../config";
import type { CarState } from "../types";

/**
 * GPU-instanced white thruster jets at every nozzle (`thruster_pos`, blowing opposite `thruster_dir`):
 *   - Sharp hot white core cone
 *   - Soft expanding outer mist sheath
 *   - Subtle bright nozzle glow disc
 *   - Length/brightness follow recorded `thruster_level`
 *   - Inherits velocity-based tilt & slight stretch
 */
export class ThrusterRenderer {
  public readonly group = new THREE.Group();
  private readonly maxInstances: number;
  private readonly thrusterPos: [number, number, number][];
  private readonly thrusterDir: [number, number, number][];

  private readonly coreMesh: THREE.InstancedMesh;
  private readonly mistMesh: THREE.InstancedMesh;
  private readonly nozzleMesh: THREE.InstancedMesh;
  private readonly coreMat: THREE.ShaderMaterial;
  private readonly mistMat: THREE.ShaderMaterial;
  private readonly nozzleMat: THREE.ShaderMaterial;

  private readonly tmpCarQuat = new THREE.Quaternion();
  private readonly tmpCarPos = new THREE.Vector3();
  private readonly tmpNozzlePos = new THREE.Vector3();
  private readonly tmpExhaustDir = new THREE.Vector3();
  private readonly tmpVel = new THREE.Vector3();
  private readonly tmpJetDir = new THREE.Vector3();
  private readonly tmpQuat = new THREE.Quaternion();
  private readonly tmpScale = new THREE.Vector3();
  private readonly tmpMat = new THREE.Matrix4();
  private readonly upY = new THREE.Vector3(0, 1, 0);

  private readonly coreIntensities: Float32Array;
  private readonly mistIntensities: Float32Array;
  private readonly nozzleIntensities: Float32Array;

  constructor(
    maxCars: number,
    thrusterPos?: [number, number, number][],
    thrusterDir?: [number, number, number][]
  ) {
    this.thrusterPos = thrusterPos ?? VIEWER_CONFIG.car.defaultThrusterPos;
    this.thrusterDir = thrusterDir ?? VIEWER_CONFIG.car.defaultThrusterDir;
    this.maxInstances = Math.max(1, maxCars * this.thrusterPos.length);

    this.coreIntensities = new Float32Array(this.maxInstances);
    this.mistIntensities = new Float32Array(this.maxInstances);
    this.nozzleIntensities = new Float32Array(this.maxInstances);

    // Sharp inner plasma core cone (base r=0.10 tapering smoothly to tip r=0.008)
    const coreGeo = new THREE.CylinderGeometry(0.008, 0.10, 1.0, 16, 10, true);
    coreGeo.translate(0, 0.5, 0);
    coreGeo.setAttribute("aLevel", new THREE.InstancedBufferAttribute(this.coreIntensities, 1));

    // Soft wispy outer mist plume (expands gently then dissipates cleanly)
    const mistGeo = new THREE.CylinderGeometry(0.28, 0.11, 1.0, 16, 10, true);
    mistGeo.translate(0, 0.5, 0);
    mistGeo.setAttribute("aLevel", new THREE.InstancedBufferAttribute(this.mistIntensities, 1));

    const nozzleGeo = new THREE.CircleGeometry(0.16, 16);
    nozzleGeo.rotateX(-Math.PI / 2);
    nozzleGeo.setAttribute("aLevel", new THREE.InstancedBufferAttribute(this.nozzleIntensities, 1));

    this.coreMat = new THREE.ShaderMaterial({
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
      side: THREE.DoubleSide,
      uniforms: {
        uTime: { value: 0 },
      },
      vertexShader: /* glsl */ `
        attribute float aLevel;
        varying vec2 vUv;
        varying float vLevel;
        void main() {
          vUv = uv;
          vLevel = aLevel;
          gl_Position = projectionMatrix * modelViewMatrix * instanceMatrix * vec4(position, 1.0);
        }
      `,
      fragmentShader: /* glsl */ `
        uniform float uTime;
        varying vec2 vUv;
        varying float vLevel;
        void main() {
          float y = vUv.y;
          float flicker = 0.86 + 0.14 * sin(uTime * 55.0 + y * 18.0);
          float mach = 0.85 + 0.28 * pow(max(0.0, sin(y * 18.84)), 4.0) * (1.0 - y);
          float axial = pow(max(0.0, 1.0 - y), 1.65);
          float tipFade = smoothstep(1.0, 0.42, y);
          float alpha = axial * tipFade * vLevel * flicker * mach * 1.15;
          vec3 col = mix(vec3(0.85, 1.35, 2.15), vec3(2.9, 3.05, 3.35), pow(max(0.0, 1.0 - y), 1.5));
          gl_FragColor = vec4(col * alpha, alpha);
        }
      `,
    });

    this.mistMat = new THREE.ShaderMaterial({
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
      side: THREE.DoubleSide,
      uniforms: {
        uTime: { value: 0 },
      },
      vertexShader: /* glsl */ `
        attribute float aLevel;
        varying vec2 vUv;
        varying float vLevel;
        varying vec3 vNormalV;
        varying vec3 vViewPos;
        void main() {
          vUv = uv;
          vLevel = aLevel;
          vec4 mv = modelViewMatrix * instanceMatrix * vec4(position, 1.0);
          vViewPos = -mv.xyz;
          vNormalV = normalize(normalMatrix * mat3(instanceMatrix) * normal);
          gl_Position = projectionMatrix * mv;
        }
      `,
      fragmentShader: /* glsl */ `
        uniform float uTime;
        varying vec2 vUv;
        varying float vLevel;
        varying vec3 vNormalV;
        varying vec3 vViewPos;
        void main() {
          float y = vUv.y;
          float ndv = abs(dot(normalize(vNormalV), normalize(vViewPos)));
          float softEdge = pow(ndv, 1.85);
          float puff = 0.78 + 0.22 * sin(uTime * 38.0 - y * 24.0 + vUv.x * 12.56);
          float axial = smoothstep(0.0, 0.12, y) * pow(max(0.0, 1.0 - y), 2.1);
          float alpha = axial * softEdge * vLevel * puff * 0.58;
          vec3 col = mix(vec3(0.65, 0.88, 1.25), vec3(1.85, 2.05, 2.35), pow(max(0.0, 1.0 - y), 2.2));
          gl_FragColor = vec4(col * alpha, alpha);
        }
      `,
    });

    this.nozzleMat = new THREE.ShaderMaterial({
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
      side: THREE.DoubleSide,
      vertexShader: /* glsl */ `
        attribute float aLevel;
        varying vec2 vUv;
        varying float vLevel;
        void main() {
          vUv = uv;
          vLevel = aLevel;
          gl_Position = projectionMatrix * modelViewMatrix * instanceMatrix * vec4(position, 1.0);
        }
      `,
      fragmentShader: /* glsl */ `
        varying vec2 vUv;
        varying float vLevel;
        void main() {
          float r = length(vUv - 0.5) * 2.0;
          float g = exp(-r * r * 3.8);
          float alpha = g * vLevel * 1.2;
          vec3 col = vec3(2.4, 2.65, 3.1);
          gl_FragColor = vec4(col * alpha, alpha);
        }
      `,
    });

    this.coreMesh = new THREE.InstancedMesh(coreGeo, this.coreMat, this.maxInstances);
    this.mistMesh = new THREE.InstancedMesh(mistGeo, this.mistMat, this.maxInstances);
    this.nozzleMesh = new THREE.InstancedMesh(nozzleGeo, this.nozzleMat, this.maxInstances);

    this.coreMesh.frustumCulled = false;
    this.mistMesh.frustumCulled = false;
    this.nozzleMesh.frustumCulled = false;
    this.coreMesh.renderOrder = 10;
    this.mistMesh.renderOrder = 9;
    this.nozzleMesh.renderOrder = 11;

    this.coreMesh.count = 0;
    this.mistMesh.count = 0;
    this.nozzleMesh.count = 0;

    this.group.add(this.mistMesh, this.coreMesh, this.nozzleMesh);
  }

  public update(states: CarState[], count: number, time: number): void {
    this.coreMat.uniforms.uTime.value = time;
    this.mistMat.uniforms.uTime.value = time;

    let slot = 0;
    const nCars = Math.min(count, states.length);

    for (let c = 0; c < nCars; c++) {
      const s = states[c];
      this.tmpCarPos.set(s.pos[0], s.pos[1], s.pos[2]);
      this.tmpCarQuat.set(s.quat[1], s.quat[2], s.quat[3], s.quat[0]).normalize();
      this.tmpVel.set(s.vel[0], s.vel[1], s.vel[2]);

      for (let t = 0; t < this.thrusterPos.length; t++) {
        const level = s.thrusters[t] || 0;
        if (level < 0.02 || slot >= this.maxInstances) continue;

        const isMainRear = t === 0;
        const p = this.thrusterPos[t];
        const d = this.thrusterDir[t];

        // World nozzle origin
        this.tmpNozzlePos.set(p[0], p[1], p[2]).applyQuaternion(this.tmpCarQuat).add(this.tmpCarPos);

        // Exhaust blows OPPOSITE force direction `thruster_dir`
        this.tmpExhaustDir.set(-d[0], -d[1], -d[2]).applyQuaternion(this.tmpCarQuat).normalize();

        // Inherit car velocity tilt/stretch subtly for realistic fast-moving plume
        const speed = this.tmpVel.length();
        const stretch = Math.min(0.45, speed * 0.012);
        this.tmpJetDir.copy(this.tmpExhaustDir);
        if (speed > 1.0) {
          // Slight lag bend opposite lateral velocity
          const velBias = Math.min(0.18, speed * 0.004);
          this.tmpJetDir.addScaledVector(this.tmpVel, -velBias / speed).normalize();
        }

        const baseLen = isMainRear ? 1.55 : 0.72;
        const baseRad = isMainRear ? 1.05 : 0.56;
        const pulse = 0.92 + 0.08 * Math.sin(time * 47.0 + c * 3.1 + t * 5.7);
        const coreLen = (0.35 + baseLen * level) * (1 + stretch) * pulse;
        const mistLen = coreLen * 1.45;
        const radScale = baseRad * (0.65 + 0.45 * level);

        this.tmpQuat.setFromUnitVectors(this.upY, this.tmpJetDir);

        // Core jet
        this.tmpScale.set(radScale, coreLen, radScale);
        this.tmpMat.compose(this.tmpNozzlePos, this.tmpQuat, this.tmpScale);
        this.coreMesh.setMatrixAt(slot, this.tmpMat);
        this.coreIntensities[slot] = level;

        // Soft mist sheath
        this.tmpScale.set(radScale * 1.45, mistLen, radScale * 1.45);
        this.tmpMat.compose(this.tmpNozzlePos, this.tmpQuat, this.tmpScale);
        this.mistMesh.setMatrixAt(slot, this.tmpMat);
        this.mistIntensities[slot] = level;

        // Nozzle glow disc (aligned with exact exhaust direction)
        this.tmpQuat.setFromUnitVectors(this.upY, this.tmpExhaustDir);
        this.tmpScale.set(radScale * 1.15, 1, radScale * 1.15);
        this.tmpMat.compose(this.tmpNozzlePos, this.tmpQuat, this.tmpScale);
        this.nozzleMesh.setMatrixAt(slot, this.tmpMat);
        this.nozzleIntensities[slot] = level;

        slot++;
      }
    }

    this.coreMesh.count = slot;
    this.mistMesh.count = slot;
    this.nozzleMesh.count = slot;
    this.coreMesh.instanceMatrix.needsUpdate = true;
    this.mistMesh.instanceMatrix.needsUpdate = true;
    this.nozzleMesh.instanceMatrix.needsUpdate = true;
    (this.coreMesh.geometry.getAttribute("aLevel") as THREE.BufferAttribute).needsUpdate = true;
    (this.mistMesh.geometry.getAttribute("aLevel") as THREE.BufferAttribute).needsUpdate = true;
    (this.nozzleMesh.geometry.getAttribute("aLevel") as THREE.BufferAttribute).needsUpdate = true;
  }

  public dispose(): void {
    this.coreMesh.geometry.dispose();
    this.mistMesh.geometry.dispose();
    this.nozzleMesh.geometry.dispose();
    this.coreMat.dispose();
    this.mistMat.dispose();
    this.nozzleMat.dispose();
  }
}
