import * as THREE from "three";
import {
  createCornerPoolTexture,
  createCurvedTrackTextures,
  createSlateSlabTextures,
  createSoftGlowTexture,
} from "./textures";
import type { WorldArc, WorldBox, WorldData } from "./types";

function rowMajorRot3ToMatrix4(rot: number[], center: [number, number, number]): THREE.Matrix4 {
  const m = new THREE.Matrix4();
  m.set(
    rot[0], rot[1], rot[2], center[0],
    rot[3], rot[4], rot[5], center[1],
    rot[6], rot[7], rot[8], center[2],
    0, 0, 0, 1
  );
  return m;
}

export interface WorldVisuals {
  group: THREE.Group;
  goalGroup: THREE.Group;
  surfaceMeshes: THREE.Object3D[];
  setGoalPosition: (x: number, y: number, z: number) => void;
  setEnclosureTransparent: (transparent: boolean) => void;
  triggerClickPulse: (x: number, y: number, z: number, time: number) => void;
  update: (time: number) => void;
  dispose: () => void;
}

/**
 * Builds the dark void arena from world geometry:
 * - Matte dark slate-blue slabs with procedural roughness variation
 * - Glowing red outer edge lines + faint pale inner edge lines on all major faces
 * - Bright white corner fixtures throwing long soft low-angle white light pools across floors AND ceilings
 * - Real low-angle corner point lights capped at 4 per world for crisp 60 fps on mobile & laptop
 * - Pale grey curved track ribbon with dashed center line, red edge lights, and dark steel truss
 * - Thin vertical support posts under elevated platforms/ramps
 * - Soft pulsing glowing target pole + subtle tap confirmation ring pulse
 */
export function buildWorldVisuals(world: WorldData): WorldVisuals {
  const group = new THREE.Group();
  const disposables: Array<{ dispose: () => void }> = [];
  const surfaceMeshes: THREE.Object3D[] = [];
  const enclosureItems: Array<{ mesh: THREE.Mesh; mat: THREE.MeshStandardMaterial; defaultCastShadow: boolean }> = [];

  // Shared cached procedural textures (created once per session, never disposed per map)
  const slabTex = createSlateSlabTextures();
  const trackTex = createCurvedTrackTextures();
  const poolTex = createCornerPoolTexture();
  const glowTex = createSoftGlowTexture();

  const floorSlabMat = new THREE.MeshStandardMaterial({
    color: 0xe4eaf4,
    map: slabTex.map,
    roughnessMap: slabTex.roughnessMap,
    bumpMap: slabTex.bumpMap,
    bumpScale: 0.025,
    roughness: 1.0,
    metalness: 0.08,
  });
  const ceilingSlabMat = new THREE.MeshStandardMaterial({
    color: 0xd4dced,
    map: slabTex.map,
    roughnessMap: slabTex.roughnessMap,
    bumpMap: slabTex.bumpMap,
    bumpScale: 0.025,
    roughness: 1.0,
    metalness: 0.08,
  });
  disposables.push(floorSlabMat, ceilingSlabMat);

  // Shared materials
  const redEdgeMat = new THREE.MeshBasicMaterial({
    color: new THREE.Color(3.4, 0.14, 0.22), // > 1.85 so Bloom catches only thin glowing red trim
    toneMapped: false,
  });
  const paleLineMat = new THREE.MeshBasicMaterial({
    color: 0xc2d0e4,
    transparent: true,
    opacity: 0.44,
    depthWrite: false,
  });
  const fixtureMat = new THREE.MeshBasicMaterial({
    color: new THREE.Color(3.8, 4.0, 4.2), // bright white corner lamp core
    toneMapped: false,
  });
  const fixtureHousingMat = new THREE.MeshStandardMaterial({
    color: 0x161c26,
    metalness: 0.65,
    roughness: 0.4,
  });
  const steelTrussMat = new THREE.MeshStandardMaterial({
    color: 0x262e3a,
    metalness: 0.72,
    roughness: 0.46,
  });
  const postMat = new THREE.MeshStandardMaterial({
    color: 0x1b222d,
    metalness: 0.68,
    roughness: 0.52,
  });
  const redBeaconMat = new THREE.MeshBasicMaterial({
    color: new THREE.Color(4.2, 0.12, 0.20),
    toneMapped: false,
  });

  disposables.push(
    redEdgeMat,
    paleLineMat,
    fixtureMat,
    fixtureHousingMat,
    steelTrussMat,
    postMat,
    redBeaconMat
  );

  let totalPointLights = 0;

  const addBoxEdgesAndFixtures = (
    parent: THREE.Group,
    box: WorldBox,
    isFlatSlab: boolean,
    isCeilingSlab: boolean
  ) => {
    const [hx, hy, hz] = box.half;
    const edgeThick = isFlatSlab ? 0.095 : 0.055;
    const edgeHeight = isFlatSlab ? 0.048 : 0.055;
    const facesY = isFlatSlab ? (isCeilingSlab ? [-hy, hy] : [hy, -hy]) : [hy, -hy];

    const addRectLoop = (y: number, inset: number, thickness: number, height: number, mat: THREE.Material) => {
      const lx = Math.max(0.1, hx - inset);
      const lz = Math.max(0.1, hz - inset);
      const gX = new THREE.BoxGeometry(lx * 2 + thickness, height, thickness);
      const gZ = new THREE.BoxGeometry(thickness, height, lz * 2 - thickness);
      disposables.push(gX, gZ);

      const n = new THREE.Mesh(gX, mat);
      n.position.set(0, y, lz);
      const s = new THREE.Mesh(gX, mat);
      s.position.set(0, y, -lz);
      const e = new THREE.Mesh(gZ, mat);
      e.position.set(lx, y, 0);
      const w = new THREE.Mesh(gZ, mat);
      w.position.set(-lx, y, 0);
      parent.add(n, s, e, w);
    };

    // Thin glowing red outer edges on top and bottom faces
    for (const fy of facesY) {
      const sign = Math.sign(fy) || 1;
      addRectLoop(fy + sign * 0.004, 0.02, edgeThick, edgeHeight, redEdgeMat);

      if (isFlatSlab) {
        addRectLoop(fy + sign * 0.01, 0.72, 0.04, 0.012, paleLineMat);
      }
    }

    // Vertical red corner edge lines on walls & slabs
    const vEdgeGeo = new THREE.BoxGeometry(edgeThick, hy * 2 + 0.02, edgeThick);
    disposables.push(vEdgeGeo);
    for (const sx of [-1, 1]) {
      for (const sz of [-1, 1]) {
        const m = new THREE.Mesh(vEdgeGeo, redEdgeMat);
        m.position.set(sx * hx, 0, sz * hz);
        parent.add(m);
      }
    }

    // Corner white fixtures throwing long soft low-angle light pools across floors AND ceilings
    if (isFlatSlab && Math.min(hx, hz) >= 4.0) {
      const poolFaces: number[] = isCeilingSlab ? [-1, 1] : [1];
      const poolGeo = new THREE.PlaneGeometry(1, 1);
      disposables.push(poolGeo);

      const housingGeo = new THREE.BoxGeometry(0.65, 0.16, 0.65);
      const lampGeo = new THREE.BoxGeometry(0.46, 0.08, 0.46);
      disposables.push(housingGeo, lampGeo);

      const poolLenX = Math.min(hx * 1.18, 17.5);
      const poolLenZ = Math.min(hz * 1.05, 19.5);

      for (const faceSign of poolFaces) {
        const yFace = faceSign * hy;
        for (const sx of [-1, 1]) {
          for (const sz of [-1, 1]) {
            const hxPos = sx * (hx - 0.55);
            const hzPos = sz * (hz - 0.55);
            const housing = new THREE.Mesh(housingGeo, fixtureHousingMat);
            housing.position.set(hxPos, yFace + faceSign * 0.08, hzPos);
            parent.add(housing);

            const lamp = new THREE.Mesh(lampGeo, fixtureMat);
            lamp.position.set(hxPos, yFace + faceSign * 0.15, hzPos);
            parent.add(lamp);

            const pMat = new THREE.MeshBasicMaterial({
              map: poolTex,
              transparent: true,
              opacity: isCeilingSlab && faceSign === -1 ? 0.68 : 0.48,
              blending: THREE.AdditiveBlending,
              depthWrite: false,
              side: THREE.DoubleSide,
            });
            disposables.push(pMat);
            const pool = new THREE.Mesh(poolGeo, pMat);
            pool.scale.set(poolLenX, poolLenZ, 1);
            pool.rotation.x = faceSign > 0 ? -Math.PI / 2 : Math.PI / 2;
            const flipX = sx > 0 ? -1 : 1;
            const flipZ = sz > 0 ? -1 : 1;
            if (flipX < 0) pool.scale.x *= -1;
            if (flipZ < 0 && faceSign > 0) pool.scale.y *= -1;
            if (flipZ > 0 && faceSign < 0) pool.scale.y *= -1;
            pool.position.set(
              sx * (hx - poolLenX * 0.5),
              yFace + faceSign * 0.018,
              sz * (hz - poolLenZ * 0.5)
            );
            parent.add(pool);

            // Real low-angle point light near corners (capped at 4 total per world)
            if ((sx === 1 || sz === -1) && totalPointLights < 4) {
              totalPointLights += 1;
              const pLight = new THREE.PointLight(0xeef4ff, isCeilingSlab ? 18 : 20, 36, 1.5);
              pLight.position.set(
                sx * (hx - 1.4),
                yFace + faceSign * 1.1,
                sz * (hz - 1.4)
              );
              parent.add(pLight);
            }
          }
        }
      }
    }
  };

  // Find lowest floor Y for support posts
  let lowestY = 0;
  for (const b of world.boxes) {
    const top = b.center[1] + b.half[1];
    if (b.half[0] >= 8 && b.half[2] >= 8 && top <= 1.0) {
      lowestY = Math.min(lowestY, top);
    }
  }

  // Build OBBs
  for (const box of world.boxes) {
    const [hx, hy, hz] = box.half;
    const isFlatSlab = hy < Math.min(hx, hz) * 0.45 && Math.min(hx, hz) >= 3.0;
    const isCeilingSlab = isFlatSlab && box.center[1] > 3.5;
    const isCorridorSideWall = hz >= 20.0 && hy >= 2.5 && hx <= 1.5;
    const isEnclosure = isCorridorSideWall || (isCeilingSlab && box.center[1] > 4.5 && hz >= 10.0);

    const bGroup = new THREE.Group();
    bGroup.applyMatrix4(rowMajorRot3ToMatrix4(box.rot, box.center));

    const repeatX = Math.max(1, (hx * 2) / 14);
    const repeatZ = Math.max(1, (hz * 2) / 14);

    // Scale UVs on the geometry directly so all slabs share 1 GPU texture set (no per-box texture clones!)
    const geo = new THREE.BoxGeometry(hx * 2, hy * 2, hz * 2);
    const uvAttr = geo.attributes.uv;
    for (let i = 0; i < uvAttr.count; i++) {
      uvAttr.setXY(i, uvAttr.getX(i) * repeatX, uvAttr.getY(i) * repeatZ);
    }
    uvAttr.needsUpdate = true;
    disposables.push(geo);

    let slabMat: THREE.MeshStandardMaterial;
    if (isEnclosure) {
      slabMat = (isCeilingSlab ? ceilingSlabMat : floorSlabMat).clone();
      disposables.push(slabMat);
    } else {
      slabMat = isCeilingSlab ? ceilingSlabMat : floorSlabMat;
    }

    const mesh = new THREE.Mesh(geo, slabMat);
    mesh.receiveShadow = true;
    const defaultCastShadow = isCeilingSlab || !isFlatSlab;
    mesh.castShadow = defaultCastShadow;
    bGroup.add(mesh);
    if (isEnclosure) {
      enclosureItems.push({ mesh, mat: slabMat, defaultCastShadow });
    }
    if (isFlatSlab && !isEnclosure) {
      surfaceMeshes.push(mesh);
    }

    addBoxEdgesAndFixtures(bGroup, box, isFlatSlab, isCeilingSlab);
    group.add(bGroup);

    // Thin vertical support posts under elevated ceiling slabs / platforms (skip floating islands with flags === 1)
    if (isCeilingSlab && box.flags !== 1) {
      const postHeight = box.center[1] - hy - lowestY;
      if (postHeight > 1.0) {
        const postGeo = new THREE.CylinderGeometry(0.11, 0.13, postHeight, 10);
        const footGeo = new THREE.CylinderGeometry(0.28, 0.34, 0.18, 12);
        disposables.push(postGeo, footGeo);
        for (const sx of [-1, 1]) {
          for (const sz of [-1, 1]) {
            const px = box.center[0] + sx * (hx - 0.85);
            const pz = box.center[2] + sz * (hz - 0.85);
            const post = new THREE.Mesh(postGeo, postMat);
            post.position.set(px, lowestY + postHeight * 0.5, pz);
            post.castShadow = true;
            group.add(post);

            const foot = new THREE.Mesh(footGeo, steelTrussMat);
            foot.position.set(px, lowestY + 0.09, pz);
            group.add(foot);
          }
        }
      }
    }
  }

  // Build cylindrical arc curved tracks
  const buildArc = (arc: WorldArc) => {
    const [radius, halfW, halfT, thCenter, thHalf] = arc.params;
    const thMin = thCenter - thHalf;
    const thMax = thCenter + thHalf;
    const segs = Math.max(24, Math.round((thMax - thMin) * 32));
    const rInner = radius - halfT;
    const rOuter = radius + halfT;

    const aGroup = new THREE.Group();
    aGroup.applyMatrix4(rowMajorRot3ToMatrix4(arc.rot, arc.center));

    const positions: number[] = [];
    const normals: number[] = [];
    const uvs: number[] = [];
    const indices: number[] = [];

    const arcLength = Math.max(1, radius * (thMax - thMin));
    const vRepeat = arcLength / 7.5;

    const addQuad = (
      p0: [number, number, number],
      p1: [number, number, number],
      p2: [number, number, number],
      p3: [number, number, number],
      n: [number, number, number],
      uv0: [number, number],
      uv1: [number, number],
      uv2: [number, number],
      uv3: [number, number]
    ) => {
      const base = positions.length / 3;
      positions.push(...p0, ...p1, ...p2, ...p3);
      normals.push(...n, ...n, ...n, ...n);
      uvs.push(...uv0, ...uv1, ...uv2, ...uv3);
      indices.push(base, base + 1, base + 2, base, base + 2, base + 3);
    };

    const ribbonGeo = new THREE.BufferGeometry();
    const sidePositions: number[] = [];
    const sideNormals: number[] = [];
    const sideIndices: number[] = [];
    const addSideQuad = (
      p0: [number, number, number],
      p1: [number, number, number],
      p2: [number, number, number],
      p3: [number, number, number],
      n: [number, number, number]
    ) => {
      const base = sidePositions.length / 3;
      sidePositions.push(...p0, ...p1, ...p2, ...p3);
      sideNormals.push(...n, ...n, ...n, ...n);
      sideIndices.push(base, base + 1, base + 2, base, base + 2, base + 3);
    };

    for (let i = 0; i < segs; i++) {
      const f0 = i / segs;
      const f1 = (i + 1) / segs;
      const t0 = thMin + (thMax - thMin) * f0;
      const t1 = thMin + (thMax - thMin) * f1;
      const c0 = Math.cos(t0), s0 = Math.sin(t0);
      const c1 = Math.cos(t1), s1 = Math.sin(t1);
      const cm = Math.cos((t0 + t1) * 0.5), sm = Math.sin((t0 + t1) * 0.5);

      addQuad(
        [-halfW, rInner * c0, rInner * s0],
        [halfW, rInner * c0, rInner * s0],
        [halfW, rInner * c1, rInner * s1],
        [-halfW, rInner * c1, rInner * s1],
        [0, -cm, -sm],
        [0, f0 * vRepeat],
        [1, f0 * vRepeat],
        [1, f1 * vRepeat],
        [0, f1 * vRepeat]
      );

      addSideQuad(
        [halfW, rOuter * c0, rOuter * s0],
        [-halfW, rOuter * c0, rOuter * s0],
        [-halfW, rOuter * c1, rOuter * s1],
        [halfW, rOuter * c1, rOuter * s1],
        [0, cm, sm]
      );
      addSideQuad(
        [halfW, rInner * c0, rInner * s0],
        [halfW, rOuter * c0, rOuter * s0],
        [halfW, rOuter * c1, rOuter * s1],
        [halfW, rInner * c1, rInner * s1],
        [1, 0, 0]
      );
      addSideQuad(
        [-halfW, rOuter * c0, rOuter * s0],
        [-halfW, rInner * c0, rInner * s0],
        [-halfW, rInner * c1, rInner * s1],
        [-halfW, rOuter * c1, rOuter * s1],
        [-1, 0, 0]
      );
    }

    ribbonGeo.setAttribute("position", new THREE.Float32BufferAttribute(positions, 3));
    ribbonGeo.setAttribute("normal", new THREE.Float32BufferAttribute(normals, 3));
    ribbonGeo.setAttribute("uv", new THREE.Float32BufferAttribute(uvs, 2));
    ribbonGeo.setIndex(indices);

    const ribbonMat = new THREE.MeshStandardMaterial({
      map: trackTex.map,
      roughnessMap: trackTex.roughnessMap,
      roughness: 1.0,
      metalness: 0.08,
      side: THREE.DoubleSide,
    });
    const ribbonMesh = new THREE.Mesh(ribbonGeo, ribbonMat);
    ribbonMesh.receiveShadow = true;
    ribbonMesh.castShadow = true;
    aGroup.add(ribbonMesh);
    surfaceMeshes.push(ribbonMesh);
    disposables.push(ribbonGeo, ribbonMat);

    const sideGeo = new THREE.BufferGeometry();
    sideGeo.setAttribute("position", new THREE.Float32BufferAttribute(sidePositions, 3));
    sideGeo.setAttribute("normal", new THREE.Float32BufferAttribute(sideNormals, 3));
    sideGeo.setIndex(sideIndices);
    const sideMat = new THREE.MeshStandardMaterial({
      color: 0x2a3342,
      roughness: 0.62,
      metalness: 0.45,
      side: THREE.DoubleSide,
    });
    const sideMesh = new THREE.Mesh(sideGeo, sideMat);
    sideMesh.castShadow = true;
    sideMesh.receiveShadow = true;
    aGroup.add(sideMesh);
    disposables.push(sideGeo, sideMat);

    // Continuous thin glowing red edge lines
    const edgeLinePtsL: THREE.Vector3[] = [];
    const edgeLinePtsR: THREE.Vector3[] = [];
    for (let i = 0; i <= segs; i++) {
      const f = i / segs;
      const th = thMin + (thMax - thMin) * f;
      const c = Math.cos(th), s = Math.sin(th);
      edgeLinePtsL.push(new THREE.Vector3(halfW + 0.02, rInner * c, rInner * s));
      edgeLinePtsR.push(new THREE.Vector3(-(halfW + 0.02), rInner * c, rInner * s));
    }
    const edgeTubeL = new THREE.TubeGeometry(new THREE.CatmullRomCurve3(edgeLinePtsL), segs, 0.032, 6, false);
    const edgeTubeR = new THREE.TubeGeometry(new THREE.CatmullRomCurve3(edgeLinePtsR), segs, 0.032, 6, false);
    aGroup.add(new THREE.Mesh(edgeTubeL, redEdgeMat), new THREE.Mesh(edgeTubeR, redEdgeMat));
    disposables.push(edgeTubeL, edgeTubeR);

    // Tangential red marker pods
    const lightPodGeo = new THREE.BoxGeometry(0.095, 0.068, 0.54);
    disposables.push(lightPodGeo);
    const podCount = Math.max(8, Math.round(arcLength / 1.9));
    const localZ = new THREE.Vector3(0, 0, 1);
    const tangent = new THREE.Vector3();
    for (let i = 0; i <= podCount; i++) {
      const f = i / podCount;
      const th = thMin + (thMax - thMin) * f;
      const c = Math.cos(th), s = Math.sin(th);
      tangent.set(0, -s, c).normalize();
      for (const side of [-1, 1]) {
        const pod = new THREE.Mesh(lightPodGeo, redBeaconMat);
        pod.position.set(side * (halfW + 0.065), (rInner - 0.01) * c, (rInner - 0.01) * s);
        pod.quaternion.setFromUnitVectors(localZ, tangent);
        aGroup.add(pod);
      }
    }

    // Dark steel truss along outside of curved track
    const trussDepth = 1.25;
    const rTruss = rOuter + trussDepth;
    const bayCount = Math.max(8, Math.round(arcLength / 2.2));
    const addBeam = (a: THREE.Vector3, b: THREE.Vector3, rad: number) => {
      const dir = new THREE.Vector3().subVectors(b, a);
      const len = dir.length();
      if (len < 1e-3) return;
      const geo = new THREE.CylinderGeometry(rad, rad, len, 6);
      const mesh = new THREE.Mesh(geo, steelTrussMat);
      mesh.position.addVectors(a, b).multiplyScalar(0.5);
      mesh.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), dir.normalize());
      aGroup.add(mesh);
      disposables.push(geo);
    };

    const trussXs = [-halfW * 0.88, 0, halfW * 0.88];
    const outerPts: THREE.Vector3[][] = [];
    const innerPts: THREE.Vector3[][] = [];

    for (let i = 0; i <= bayCount; i++) {
      const f = i / bayCount;
      const th = thMin + (thMax - thMin) * f;
      const c = Math.cos(th), s = Math.sin(th);
      outerPts.push(trussXs.map((x) => new THREE.Vector3(x, rTruss * c, rTruss * s)));
      innerPts.push(trussXs.map((x) => new THREE.Vector3(x, (rOuter + 0.05) * c, (rOuter + 0.05) * s)));

      for (let j = 0; j < trussXs.length; j++) {
        addBeam(innerPts[i][j], outerPts[i][j], 0.065);
      }
      addBeam(outerPts[i][0], outerPts[i][2], 0.075);
      addBeam(innerPts[i][0], innerPts[i][2], 0.055);
    }

    for (let i = 0; i < bayCount; i++) {
      for (let j = 0; j < trussXs.length; j++) {
        addBeam(outerPts[i][j], outerPts[i + 1][j], 0.085);
        const from = i % 2 === 0 ? innerPts[i][j] : outerPts[i][j];
        const to = i % 2 === 0 ? outerPts[i + 1][j] : innerPts[i + 1][j];
        addBeam(from, to, 0.048);
      }
      addBeam(outerPts[i][0], outerPts[i + 1][1], 0.042);
      addBeam(outerPts[i][2], outerPts[i + 1][1], 0.042);
    }

    const postXs = [-halfW * 0.88, halfW * 0.88];
    const mat4 = rowMajorRot3ToMatrix4(arc.rot, arc.center);
    for (let i = 1; i <= bayCount; i += Math.max(2, Math.floor(bayCount / 4))) {
      for (let j = 0; j < postXs.length; j++) {
        const localPt = outerPts[i][j === 0 ? 0 : 2].clone();
        const worldPt = localPt.applyMatrix4(mat4);
        const h = worldPt.y - lowestY;
        if (h > 0.8) {
          const pGeo = new THREE.CylinderGeometry(0.09, 0.11, h, 8);
          const pMesh = new THREE.Mesh(pGeo, postMat);
          pMesh.position.set(worldPt.x, lowestY + h * 0.5, worldPt.z);
          group.add(pMesh);
          disposables.push(pGeo);
        }
      }
    }

    group.add(aGroup);
  };

  for (const arc of world.arcs) {
    buildArc(arc);
  }

  // Soft glowing goal marker (pulsing halo/ring + core + pole shaft)
  const goalGroup = new THREE.Group();
  goalGroup.position.set(world.goal[0], world.goal[1], world.goal[2]);
  const gRad = world.goal_radius || 2.5;

  const coreGeo = new THREE.SphereGeometry(gRad * 0.24, 24, 24);
  const coreMat = new THREE.MeshBasicMaterial({
    color: new THREE.Color(1.4, 2.5, 3.2),
    transparent: true,
    opacity: 0.92,
    toneMapped: false,
  });
  const coreMesh = new THREE.Mesh(coreGeo, coreMat);
  goalGroup.add(coreMesh);

  const haloMat = new THREE.SpriteMaterial({
    map: glowTex,
    color: new THREE.Color(0.65, 1.35, 2.0),
    transparent: true,
    opacity: 0.72,
    blending: THREE.AdditiveBlending,
    depthWrite: false,
  });
  const halo = new THREE.Sprite(haloMat);
  halo.scale.set(gRad * 3.1, gRad * 3.1, 1);
  goalGroup.add(halo);

  const ringGeo = new THREE.TorusGeometry(gRad * 0.78, 0.055, 14, 64);
  const ringMat = new THREE.MeshBasicMaterial({
    color: new THREE.Color(0.7, 2.1, 2.8),
    transparent: true,
    opacity: 0.85,
    toneMapped: false,
  });
  const ringOuter = new THREE.Mesh(ringGeo, ringMat);
  ringOuter.rotation.x = Math.PI / 2;
  goalGroup.add(ringOuter);

  const ringVert = new THREE.Mesh(ringGeo, ringMat);
  ringVert.scale.setScalar(0.84);
  goalGroup.add(ringVert);

  const beaconGeo = new THREE.CylinderGeometry(gRad * 0.05, gRad * 0.42, 10, 24, 1, true);
  const beaconMat = new THREE.MeshBasicMaterial({
    color: new THREE.Color(0.35, 0.85, 1.25),
    transparent: true,
    opacity: 0.14,
    blending: THREE.AdditiveBlending,
    depthWrite: false,
    side: THREE.DoubleSide,
  });
  const beacon = new THREE.Mesh(beaconGeo, beaconMat);
  beacon.position.y = 4.5;
  goalGroup.add(beacon);

  const poleShaftGeo = new THREE.CylinderGeometry(0.11, 0.14, 7.5, 16);
  const poleShaftMat = new THREE.MeshBasicMaterial({
    color: new THREE.Color(1.2, 2.4, 3.2),
    transparent: true,
    opacity: 0.9,
    toneMapped: false,
  });
  const poleShaft = new THREE.Mesh(poleShaftGeo, poleShaftMat);
  poleShaft.position.y = 3.0;
  goalGroup.add(poleShaft);

  const poleCapGeo = new THREE.SphereGeometry(0.28, 16, 16);
  const poleCapMat = new THREE.MeshBasicMaterial({
    color: new THREE.Color(2.4, 3.0, 3.8),
    toneMapped: false,
  });
  const poleCap = new THREE.Mesh(poleCapGeo, poleCapMat);
  poleCap.position.y = 6.8;
  goalGroup.add(poleCap);

  // Brief expanding pulse ring when user taps/clicks to move target
  const pulseGeo = new THREE.RingGeometry(0.6, 0.88, 40);
  pulseGeo.rotateX(-Math.PI / 2);
  const pulseMat = new THREE.MeshBasicMaterial({
    color: new THREE.Color(0.9, 2.4, 3.6),
    transparent: true,
    opacity: 0,
    side: THREE.DoubleSide,
    blending: THREE.AdditiveBlending,
    depthWrite: false,
    toneMapped: false,
  });
  const pulseRing = new THREE.Mesh(pulseGeo, pulseMat);
  pulseRing.visible = false;
  group.add(pulseRing);
  let pulseStart = -100;

  disposables.push(
    coreGeo,
    coreMat,
    haloMat,
    ringGeo,
    ringMat,
    beaconGeo,
    beaconMat,
    poleShaftGeo,
    poleShaftMat,
    poleCapGeo,
    poleCapMat,
    pulseGeo,
    pulseMat
  );
  group.add(goalGroup);

  const setGoalPosition = (x: number, y: number, z: number) => {
    goalGroup.position.set(x, y, z);
  };

  const triggerClickPulse = (x: number, y: number, z: number, time: number) => {
    pulseRing.position.set(x, y + 0.08, z);
    pulseRing.visible = true;
    pulseRing.scale.setScalar(0.8);
    pulseMat.opacity = 0.92;
    pulseStart = time;
  };

  const setEnclosureTransparent = (transparent: boolean) => {
    for (const item of enclosureItems) {
      item.mat.transparent = transparent;
      item.mat.opacity = transparent ? 0.08 : 1.0;
      item.mat.depthWrite = !transparent;
      item.mat.needsUpdate = true;
      item.mesh.castShadow = transparent ? false : item.defaultCastShadow;
    }
  };

  const update = (time: number) => {
    const pulse = 1 + Math.sin(time * 2.8) * 0.08;
    const pulseSlow = 1 + Math.sin(time * 1.9 + 1.0) * 0.12;
    ringOuter.scale.setScalar(pulse);
    ringVert.rotation.y = time * 0.75;
    ringVert.scale.setScalar(0.78 * pulseSlow);
    halo.scale.set(gRad * 2.9 * pulseSlow, gRad * 2.9 * pulseSlow, 1);
    haloMat.opacity = 0.56 + Math.sin(time * 2.8) * 0.16;
    coreMesh.scale.setScalar(0.92 + Math.sin(time * 3.4) * 0.1);

    if (pulseRing.visible) {
      const p = (time - pulseStart) / 0.55;
      if (p >= 1 || p < 0) {
        pulseRing.visible = false;
      } else {
        const eased = 1 - Math.pow(1 - p, 2.5);
        pulseRing.scale.setScalar(0.8 + eased * 4.2);
        pulseMat.opacity = (1 - p) * 0.9;
      }
    }
  };

  const dispose = () => {
    for (const d of disposables) d.dispose();
  };

  return { group, goalGroup, surfaceMeshes, setGoalPosition, setEnclosureTransparent, triggerClickPulse, update, dispose };
}
