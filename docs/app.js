import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { LiveWildfireEngine } from "./physics_live.js";

const WORLD_SIZE = 160;
const ELEV_SCALE = 0.032;

const STATE = {
  data: null,
  mode: "replay", // "replay" | "lab"
  strategyKey: "closed_loop", // "closed_loop" | "static_plan" | "baseline"
  showWmOverlay: true,
  showWindOverlay: true,
  labTool: "ignite", // "ignite" | "firebreak" | "orbit"
  liveEngine: null,
  liveFrame: null,
  liveSurpriseHist: [0.25],
  frameIdx: 0,
  playing: true,
  speed: 1.0,
  accumSec: 0,
  camMode: "overview",
  camLerp: 0,
  camTargetPos: new THREE.Vector3(115, 78, 128),
  camTargetLook: new THREE.Vector3(-8, 10, 8),
};

// DOM refs
const canvas = document.getElementById("viewport");
const loadingOverlay = document.getElementById("loadingOverlay");
const topBar = document.getElementById("topBar");
const rightDock = document.getElementById("rightDock");
const bottomDock = document.getElementById("bottomDock");
const legendBar = document.getElementById("legendBar");
const labDock = document.getElementById("labDock");
const strategyGroup = document.getElementById("strategyGroup");
const btnShowHud = document.getElementById("btnShowHud");
const btnCinema = document.getElementById("btnCinema");
const btnPlay = document.getElementById("btnPlay");
const speedSelect = document.getElementById("speedSelect");
const timeSlider = document.getElementById("timeSlider");
const timeReadout = document.getElementById("timeReadout");
const goesCanvas = document.getElementById("goesCanvas");
const wmCanvas = document.getElementById("wmCanvas");
const surpriseCanvas = document.getElementById("surpriseCanvas");

// Three.js Scene setup
const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, powerPreference: "high-performance" });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.setSize(window.innerWidth, window.innerHeight);
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.08;

const scene = new THREE.Scene();
const skyBaseColor = new THREE.Color(0x0c131d);
const skyFireColor = new THREE.Color(0x231214);
scene.background = skyBaseColor.clone();
scene.fog = new THREE.FogExp2(0x131b26, 0.0023);

const camera = new THREE.PerspectiveCamera(46, window.innerWidth / window.innerHeight, 0.5, 900);
camera.position.set(115, 78, 128);

const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.dampingFactor = 0.06;
controls.maxPolarAngle = Math.PI * 0.48;
controls.minDistance = 24;
controls.maxDistance = 320;
controls.target.set(-8, 10, 8);

// Lights
const hemiLight = new THREE.HemisphereLight(0xcbd5e1, 0x26211c, 0.85);
scene.add(hemiLight);

const sunLight = new THREE.DirectionalLight(0xfff1d6, 1.55);
sunLight.position.set(95, 130, 75);
sunLight.castShadow = true;
sunLight.shadow.mapSize.set(2048, 2048);
sunLight.shadow.camera.near = 20;
sunLight.shadow.camera.far = 360;
const d = 110;
sunLight.shadow.camera.left = -d;
sunLight.shadow.camera.right = d;
sunLight.shadow.camera.top = d;
sunLight.shadow.camera.bottom = -d;
scene.add(sunLight);

const fireGlowLight = new THREE.PointLight(0xff6b1a, 4.5, 95, 1.6);
fireGlowLight.position.set(20, 28, -20);
scene.add(fireGlowLight);

// Scene Meshes
let terrainMesh = null;
let terrainColorAttr = null;
let trunkMesh = null;
let crownLowerMesh = null;
let crownUpperMesh = null;
let houseBodyMesh = null;
let houseRoofMesh = null;
let flameOuterMesh = null;
let flameInnerMesh = null;
let emberMesh = null;
let smokeMesh = null;
let wmHologramMesh = null;
let windStreamMesh = null;
let dustMesh = null;
let cursorRingMesh = null;
let bulldozerGroups = [];
let bulldozerTargets = [];
let satelliteGroup = null;

// Wind streamline & dust particle state
const WIND_COUNT = 84;
const windSeeds = Array.from({ length: WIND_COUNT }, (_, i) => ({
  x: ((i * 53) % 150) - 75,
  z: ((i * 89) % 150) - 75,
  yOff: 16 + (i % 7) * 3.5,
  len: 0.7 + (i % 4) * 0.25,
}));
const dustParticles = [];

const raycaster = new THREE.Raycaster();
const pointerNDC = new THREE.Vector2();
let isPointerPainting = false;

const dummy = new THREE.Object3D();
const tmpColor = new THREE.Color();

function gridToWorld(r, c, n) {
  const step = WORLD_SIZE / (n - 1);
  return { x: c * step - WORLD_SIZE * 0.5, z: r * step - WORLD_SIZE * 0.5 };
}

function worldToGrid(x, z, n) {
  const step = WORLD_SIZE / (n - 1);
  const c = Math.round((x + WORLD_SIZE * 0.5) / step);
  const r = Math.round((z + WORLD_SIZE * 0.5) / step);
  return {
    r: Math.min(n - 1, Math.max(0, r)),
    c: Math.min(n - 1, Math.max(0, c)),
  };
}

function getElevWorld(r, c) {
  const n = STATE.data.meta.size;
  const ri = Math.min(n - 1, Math.max(0, Math.round(r)));
  const ci = Math.min(n - 1, Math.max(0, Math.round(c)));
  return STATE.data.terrain.elevation_m[ri * n + ci] * ELEV_SCALE;
}

function createTrackedBulldozer(accentHex = 0xf59e0b) {
  const grp = new THREE.Group();
  const trackMat = new THREE.MeshStandardMaterial({ color: 0x1e293b, roughness: 0.85, metalness: 0.25 });
  const bodyMat = new THREE.MeshStandardMaterial({ color: accentHex, roughness: 0.42, metalness: 0.35 });
  const cabMat = new THREE.MeshStandardMaterial({ color: 0x0f172a, roughness: 0.2, metalness: 0.6 });
  const bladeMat = new THREE.MeshStandardMaterial({ color: 0xd97706, roughness: 0.45, metalness: 0.5 });
  const beaconMat = new THREE.MeshStandardMaterial({ color: 0x38bdf8, emissive: 0x38bdf8, emissiveIntensity: 2.2 });

  const trackGeo = new THREE.BoxGeometry(3.8, 0.75, 0.8);
  const tL = new THREE.Mesh(trackGeo, trackMat);
  tL.position.set(0, 0.38, -1.05);
  tL.castShadow = true;
  const tR = new THREE.Mesh(trackGeo, trackMat);
  tR.position.set(0, 0.38, 1.05);
  tR.castShadow = true;
  grp.add(tL, tR);

  const hull = new THREE.Mesh(new THREE.BoxGeometry(3.0, 1.1, 1.75), bodyMat);
  hull.position.set(-0.1, 1.15, 0);
  hull.castShadow = true;
  const cab = new THREE.Mesh(new THREE.BoxGeometry(1.4, 1.05, 1.45), cabMat);
  cab.position.set(-0.35, 2.1, 0);
  cab.castShadow = true;
  const roof = new THREE.Mesh(new THREE.BoxGeometry(1.55, 0.16, 1.6), bodyMat);
  roof.position.set(-0.35, 2.68, 0);
  const beacon = new THREE.Mesh(new THREE.CylinderGeometry(0.16, 0.18, 0.24, 10), beaconMat);
  beacon.position.set(-0.35, 2.86, 0);
  grp.add(hull, cab, roof, beacon);

  const bladePivot = new THREE.Group();
  bladePivot.position.set(1.5, 0.85, 0);
  const armL = new THREE.Mesh(new THREE.BoxGeometry(1.25, 0.22, 0.22), bodyMat);
  armL.position.set(0.55, -0.1, -0.95);
  const armR = armL.clone();
  armR.position.z = 0.95;
  const blade = new THREE.Mesh(new THREE.BoxGeometry(0.32, 1.35, 3.2), bladeMat);
  blade.position.set(1.2, -0.15, 0);
  blade.castShadow = true;
  bladePivot.add(armL, armR, blade);
  grp.add(bladePivot);
  grp.userData.bladePivot = bladePivot;
  return grp;
}

function createLeoSatellite() {
  const sat = new THREE.Group();
  const goldMat = new THREE.MeshStandardMaterial({ color: 0xfbbf24, metalness: 0.75, roughness: 0.3 });
  const panelMat = new THREE.MeshStandardMaterial({ color: 0x1d4ed8, emissive: 0x0ea5e9, emissiveIntensity: 0.35, metalness: 0.5 });
  const body = new THREE.Mesh(new THREE.BoxGeometry(3.2, 2.2, 2.4), goldMat);
  const wingL = new THREE.Mesh(new THREE.BoxGeometry(0.18, 2.2, 7.5), panelMat);
  wingL.position.set(0, 0, -5.2);
  const wingR = wingL.clone();
  wingR.position.set(0, 0, 5.2);
  sat.add(body, wingL, wingR);

  const coneGeo = new THREE.ConeGeometry(28, 72, 24, 1, true);
  coneGeo.translate(0, -36, 0);
  const coneMat = new THREE.MeshBasicMaterial({ color: 0x38bdf8, transparent: true, opacity: 0.08, side: THREE.DoubleSide, depthWrite: false });
  sat.add(new THREE.Mesh(coneGeo, coneMat));
  sat.position.set(18, 76, -12);
  scene.add(sat);
  satelliteGroup = sat;
}

function buildWorldMeshes(data) {
  const n = data.meta.size;
  const elev = data.terrain.elevation_m;

  // Terrain
  const geo = new THREE.PlaneGeometry(WORLD_SIZE, WORLD_SIZE, n - 1, n - 1);
  geo.rotateX(-Math.PI / 2);
  const pos = geo.attributes.position;
  for (let i = 0; i < pos.count; i++) pos.setY(i, elev[i] * ELEV_SCALE);
  geo.setAttribute("color", new THREE.BufferAttribute(new Float32Array(pos.count * 3), 3));
  geo.computeVertexNormals();
  terrainColorAttr = geo.attributes.color;
  terrainMesh = new THREE.Mesh(geo, new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.92, metalness: 0.03 }));
  terrainMesh.receiveShadow = true;
  scene.add(terrainMesh);

  // Pine Trees
  const treeCount = data.terrain.forest_cells.length;
  const trunkGeo = new THREE.CylinderGeometry(0.18, 0.28, 1.3, 6);
  trunkGeo.translate(0, 0.65, 0);
  trunkMesh = new THREE.InstancedMesh(trunkGeo, new THREE.MeshStandardMaterial({ color: 0xffffff, roughness: 0.9 }), treeCount);
  trunkMesh.castShadow = true;

  const c1Geo = new THREE.ConeGeometry(1.15, 2.2, 7);
  c1Geo.translate(0, 2.0, 0);
  const c2Geo = new THREE.ConeGeometry(0.85, 1.8, 7);
  c2Geo.translate(0, 3.1, 0);
  const canopyMat = new THREE.MeshStandardMaterial({ color: 0xffffff, roughness: 0.8 });
  crownLowerMesh = new THREE.InstancedMesh(c1Geo, canopyMat, treeCount);
  crownUpperMesh = new THREE.InstancedMesh(c2Geo, canopyMat, treeCount);
  crownLowerMesh.castShadow = true;
  crownUpperMesh.castShadow = true;
  scene.add(trunkMesh, crownLowerMesh, crownUpperMesh);

  // WUI Houses
  const houseCount = data.terrain.wui_cells.length;
  const bodyGeo = new THREE.BoxGeometry(1.4, 1.0, 1.4);
  bodyGeo.translate(0, 0.5, 0);
  const roofGeo = new THREE.ConeGeometry(1.15, 0.8, 4);
  roofGeo.rotateY(Math.PI / 4);
  roofGeo.translate(0, 1.35, 0);
  houseBodyMesh = new THREE.InstancedMesh(bodyGeo, new THREE.MeshStandardMaterial({ color: 0xffffff, roughness: 0.7 }), houseCount);
  houseRoofMesh = new THREE.InstancedMesh(roofGeo, new THREE.MeshStandardMaterial({ color: 0xffffff, roughness: 0.65 }), houseCount);
  houseBodyMesh.castShadow = true;
  houseRoofMesh.castShadow = true;
  scene.add(houseBodyMesh, houseRoofMesh);

  // Flames
  const flamePool = 1400;
  const fOuterGeo = new THREE.ConeGeometry(1.05, 3.8, 6);
  fOuterGeo.translate(0, 1.9, 0);
  const fInnerGeo = new THREE.ConeGeometry(0.55, 2.6, 5);
  fInnerGeo.translate(0, 1.3, 0);
  flameOuterMesh = new THREE.InstancedMesh(fOuterGeo, new THREE.MeshBasicMaterial({ color: 0xff5a1f, transparent: true, opacity: 0.88 }), flamePool);
  flameInnerMesh = new THREE.InstancedMesh(fInnerGeo, new THREE.MeshBasicMaterial({ color: 0xfef08a, transparent: true, opacity: 0.95 }), flamePool);
  flameOuterMesh.count = 0;
  flameInnerMesh.count = 0;
  scene.add(flameOuterMesh, flameInnerMesh);

  // Embers & Smoke
  emberMesh = new THREE.InstancedMesh(new THREE.SphereGeometry(0.42, 6, 6), new THREE.MeshBasicMaterial({ color: 0xfde047 }), 80);
  emberMesh.count = 0;
  scene.add(emberMesh);

  smokeMesh = new THREE.InstancedMesh(
    new THREE.IcosahedronGeometry(2.2, 1),
    new THREE.MeshStandardMaterial({ color: 0x94a3b8, transparent: true, opacity: 0.34, roughness: 1.0, depthWrite: false }),
    140
  );
  smokeMesh.count = 0;
  scene.add(smokeMesh);

  // World Model +30m Hologram Markers
  wmHologramMesh = new THREE.InstancedMesh(
    new THREE.CylinderGeometry(0.75, 0.75, 4.5, 8),
    new THREE.MeshBasicMaterial({ color: 0x22d3ee, transparent: true, opacity: 0.55, depthWrite: false }),
    60
  );
  wmHologramMesh.count = 0;
  scene.add(wmHologramMesh);

  // 3D Wind Streamlines
  const streamGeo = new THREE.BoxGeometry(5.5, 0.14, 0.28);
  windStreamMesh = new THREE.InstancedMesh(
    streamGeo,
    new THREE.MeshBasicMaterial({ color: 0xffffff, transparent: true, opacity: 0.42, depthWrite: false }),
    WIND_COUNT
  );
  scene.add(windStreamMesh);

  // Bulldozer Dust
  dustMesh = new THREE.InstancedMesh(
    new THREE.DodecahedronGeometry(0.65, 0),
    new THREE.MeshBasicMaterial({ color: 0xd6be86, transparent: true, opacity: 0.45, depthWrite: false }),
    60
  );
  dustMesh.count = 0;
  scene.add(dustMesh);

  // 3 Bulldozers (Alpha, Bravo, Charlie)
  const accents = [0xf59e0b, 0xf59e0b, 0x22d3ee]; // Charlie highlighted cyan-amber
  for (let i = 0; i < 3; i++) {
    const b = createTrackedBulldozer(accents[i]);
    b.visible = false;
    scene.add(b);
    bulldozerGroups.push(b);
    bulldozerTargets.push({ x: 0, y: 0, z: 0, rotY: 0, active: false });
  }

  // Live Lab 3D Terrain Cursor Ring
  cursorRingMesh = new THREE.Mesh(
    new THREE.RingGeometry(2.2, 3.2, 24),
    new THREE.MeshBasicMaterial({ color: 0xef4444, side: THREE.DoubleSide, transparent: true, opacity: 0.85 })
  );
  cursorRingMesh.rotation.x = -Math.PI / 2;
  cursorRingMesh.visible = false;
  scene.add(cursorRingMesh);

  createLeoSatellite();
}

function getCurrentFrame() {
  if (STATE.mode === "lab") return STATE.liveFrame;
  return STATE.data.scenarios[STATE.strategyKey].frames[STATE.frameIdx];
}

function applyFrame(frame, animTimeSec) {
  if (!frame || !STATE.data) return;
  const n = STATE.data.meta.size;
  const stateStr = frame.state;
  const elev = STATE.data.terrain.elevation_m;

  let sumX = 0;
  let sumZ = 0;
  let actCount = 0;
  for (let r = 0; r < n; r++) {
    for (let c = 0; c < n; c++) {
      const idx = r * n + c;
      const st = stateStr.charCodeAt(idx) - 48;
      const eNorm = Math.min(1, Math.max(0, (elev[idx] - 20) / 850));
      if (st === 5) tmpColor.setRGB(0.84, 0.75, 0.52);
      else if (st === 2) {
        tmpColor.setRGB(1.0, 0.38, 0.06);
        const p = gridToWorld(r, c, n);
        sumX += p.x;
        sumZ += p.z;
        actCount++;
      } else if (st === 1) tmpColor.setRGB(0.86, 0.52, 0.12);
      else if (st === 3) tmpColor.setRGB(0.32, 0.15, 0.10);
      else if (st === 4) tmpColor.setRGB(0.14, 0.13, 0.13);
      else tmpColor.setRGB(0.18 + 0.12 * eNorm, 0.34 + 0.14 * eNorm, 0.16 + 0.08 * eNorm);
      terrainColorAttr.setXYZ(idx, tmpColor.r, tmpColor.g, tmpColor.b);
    }
  }
  terrainColorAttr.needsUpdate = true;

  if (actCount > 0) {
    fireGlowLight.position.set(sumX / actCount, 26, sumZ / actCount);
    fireGlowLight.intensity = 4.2 + 1.4 * Math.sin(animTimeSec * 9.0);
  }
  const fireRatio = Math.min(1.0, actCount / 180.0);
  scene.background.lerpColors(skyBaseColor, skyFireColor, fireRatio * 0.8);
  scene.fog.color.copy(scene.background);

  // Trees
  const forest = STATE.data.terrain.forest_cells;
  for (let i = 0; i < forest.length; i++) {
    const [r, c, sc] = forest[i];
    const st = stateStr.charCodeAt(r * n + c) - 48;
    const { x, z } = gridToWorld(r, c, n);
    const y = elev[r * n + c] * ELEV_SCALE;
    const jx = ((r * 37 + c * 13) % 7 - 3) * 0.18;
    const jz = ((r * 19 + c * 41) % 7 - 3) * 0.18;
    dummy.position.set(x + jx, y, z + jz);
    dummy.rotation.set(0, (i * 1.1) % (Math.PI * 2), 0);

    if (st === 5) {
      dummy.scale.set(0, 0, 0);
      dummy.updateMatrix();
      trunkMesh.setMatrixAt(i, dummy.matrix);
      crownLowerMesh.setMatrixAt(i, dummy.matrix);
      crownUpperMesh.setMatrixAt(i, dummy.matrix);
    } else if (st === 3 || st === 4) {
      dummy.scale.set(sc * 0.85, sc * 0.65, sc * 0.85);
      dummy.updateMatrix();
      trunkMesh.setMatrixAt(i, dummy.matrix);
      trunkMesh.setColorAt(i, tmpColor.setHex(0x1f1d1d));
      dummy.scale.set(0, 0, 0);
      dummy.updateMatrix();
      crownLowerMesh.setMatrixAt(i, dummy.matrix);
      crownUpperMesh.setMatrixAt(i, dummy.matrix);
    } else {
      dummy.scale.set(sc, sc, sc);
      dummy.updateMatrix();
      trunkMesh.setMatrixAt(i, dummy.matrix);
      trunkMesh.setColorAt(i, tmpColor.setHex(0x5c4033));
      crownLowerMesh.setMatrixAt(i, dummy.matrix);
      crownUpperMesh.setMatrixAt(i, dummy.matrix);
      if (st === 2) tmpColor.setHex(0xff5500);
      else if (st === 1) tmpColor.setHex(0xd97706);
      else {
        const tint = (i % 5) * 0.03;
        tmpColor.setRGB(0.14 + tint, 0.42 + tint, 0.21);
      }
      crownLowerMesh.setColorAt(i, tmpColor);
      crownUpperMesh.setColorAt(i, tmpColor);
    }
  }
  trunkMesh.instanceMatrix.needsUpdate = true;
  if (trunkMesh.instanceColor) trunkMesh.instanceColor.needsUpdate = true;
  crownLowerMesh.instanceMatrix.needsUpdate = true;
  crownUpperMesh.instanceMatrix.needsUpdate = true;
  if (crownLowerMesh.instanceColor) crownLowerMesh.instanceColor.needsUpdate = true;
  if (crownUpperMesh.instanceColor) crownUpperMesh.instanceColor.needsUpdate = true;

  // Houses
  const wui = STATE.data.terrain.wui_cells;
  for (let i = 0; i < wui.length; i++) {
    const [r, c] = wui[i];
    const st = stateStr.charCodeAt(r * n + c) - 48;
    const { x, z } = gridToWorld(r, c, n);
    const y = elev[r * n + c] * ELEV_SCALE;
    dummy.position.set(x, y, z);
    dummy.rotation.set(0, ((r + c) % 4) * (Math.PI / 4), 0);
    dummy.scale.set(1, 1, 1);
    dummy.updateMatrix();
    houseBodyMesh.setMatrixAt(i, dummy.matrix);
    houseRoofMesh.setMatrixAt(i, dummy.matrix);
    if (st === 2 || st === 3 || st === 4) {
      houseBodyMesh.setColorAt(i, tmpColor.setHex(0x27272a));
      houseRoofMesh.setColorAt(i, tmpColor.setHex(0x18181b));
    } else {
      houseBodyMesh.setColorAt(i, tmpColor.setHex(0xe2e8f0));
      houseRoofMesh.setColorAt(i, tmpColor.setHex(0x3b82f6));
    }
  }
  houseBodyMesh.instanceMatrix.needsUpdate = true;
  houseRoofMesh.instanceMatrix.needsUpdate = true;
  if (houseBodyMesh.instanceColor) houseBodyMesh.instanceColor.needsUpdate = true;
  if (houseRoofMesh.instanceColor) houseRoofMesh.instanceColor.needsUpdate = true;

  // Flames
  let fIdx = 0;
  for (let r = 0; r < n && fIdx < 1400; r++) {
    for (let c = 0; c < n && fIdx < 1400; c++) {
      if (stateStr.charCodeAt(r * n + c) !== 50) continue;
      const { x, z } = gridToWorld(r, c, n);
      const y = elev[r * n + c] * ELEV_SCALE;
      const flicker = 0.85 + 0.45 * Math.sin(animTimeSec * 12.0 + r * 1.7 + c * 2.3);
      dummy.position.set(x, y + 0.1, z);
      dummy.rotation.set(0, animTimeSec * 2.5 + r, 0);
      dummy.scale.set(1.0, flicker, 1.0);
      dummy.updateMatrix();
      flameOuterMesh.setMatrixAt(fIdx, dummy.matrix);
      flameInnerMesh.setMatrixAt(fIdx, dummy.matrix);
      fIdx++;
    }
  }
  flameOuterMesh.count = fIdx;
  flameInnerMesh.count = fIdx;
  flameOuterMesh.instanceMatrix.needsUpdate = true;
  flameInnerMesh.instanceMatrix.needsUpdate = true;

  // Embers & Smoke
  const embers = frame.embers || [];
  for (let i = 0; i < embers.length && i < 80; i++) {
    const [er, ec, ez] = embers[i];
    const { x, z } = gridToWorld(er, ec, n);
    dummy.position.set(x, ez * ELEV_SCALE, z);
    dummy.rotation.set(0, 0, 0);
    dummy.scale.setScalar(1.0);
    dummy.updateMatrix();
    emberMesh.setMatrixAt(i, dummy.matrix);
  }
  emberMesh.count = Math.min(embers.length, 80);
  emberMesh.instanceMatrix.needsUpdate = true;

  const smoke = frame.smoke || [];
  for (let i = 0; i < smoke.length && i < 140; i++) {
    const [sr, sc, sz, age] = smoke[i];
    const { x, z } = gridToWorld(sr, sc, n);
    dummy.position.set(x, sz * ELEV_SCALE, z);
    dummy.rotation.set(age * 0.2, age * 0.3, 0);
    dummy.scale.setScalar(0.8 + age * 0.14);
    dummy.updateMatrix();
    smokeMesh.setMatrixAt(i, dummy.matrix);
  }
  smokeMesh.count = Math.min(smoke.length, 140);
  smokeMesh.instanceMatrix.needsUpdate = true;

  // World Model +30m Hologram Front
  const wmFront = frame.wm_front || [];
  if (STATE.showWmOverlay) {
    for (let i = 0; i < wmFront.length && i < 60; i++) {
      const [wr, wc] = wmFront[i];
      const { x, z } = gridToWorld(wr, wc, n);
      const y = elev[wr * n + wc] * ELEV_SCALE;
      dummy.position.set(x, y + 2.4, z);
      dummy.rotation.set(0, animTimeSec + i * 0.2, 0);
      dummy.scale.set(1, 0.8 + 0.25 * Math.sin(animTimeSec * 4.0 + i), 1);
      dummy.updateMatrix();
      wmHologramMesh.setMatrixAt(i, dummy.matrix);
    }
    wmHologramMesh.count = Math.min(wmFront.length, 60);
    wmHologramMesh.instanceMatrix.needsUpdate = true;
  } else {
    wmHologramMesh.count = 0;
  }

  // Bulldozer smooth targets + dust
  const dozers = frame.bulldozers || [];
  for (let i = 0; i < bulldozerGroups.length; i++) {
    const grp = bulldozerGroups[i];
    const tgt = bulldozerTargets[i];
    if (i < dozers.length) {
      const dz = dozers[i];
      const { x, z } = gridToWorld(dz.r, dz.c, n);
      const y = getElevWorld(dz.r, dz.c);
      if (!tgt.active) {
        grp.position.set(x, y, z);
        grp.rotation.y = -dz.heading;
      }
      tgt.x = x;
      tgt.y = y;
      tgt.z = z;
      tgt.rotY = -dz.heading;
      tgt.active = true;
      grp.visible = true;

      if (!dz.completed && !dz.retreated && dustParticles.length < 60) {
        dustParticles.push({ x: x + (Math.random() - 0.5) * 2, y: y + 0.6, z: z + (Math.random() - 0.5) * 2, age: 0 });
      }
    } else {
      tgt.active = false;
      grp.visible = false;
    }
  }

  updateHud(frame);
}

function drawGridHeatmap(canvasEl, arr, gridDim, colorMode) {
  const ctx = canvasEl.getContext("2d");
  const cellW = canvasEl.width / gridDim;
  const cellH = canvasEl.height / gridDim;
  for (let r = 0; r < gridDim; r++) {
    for (let c = 0; c < gridDim; c++) {
      const v = Math.min(1, Math.max(0, arr[r * gridDim + c] || 0));
      if (colorMode === "goes") {
        const red = Math.round(25 + 230 * Math.pow(v, 0.7));
        const grn = Math.round(12 + 165 * Math.pow(v, 1.5));
        const blu = Math.round(38 + 60 * Math.sin(v * Math.PI));
        ctx.fillStyle = `rgb(${red},${grn},${blu})`;
      } else {
        const red = Math.round(12 + 30 * v);
        const grn = Math.round(22 + 195 * v);
        const blu = Math.round(36 + 215 * Math.pow(v, 0.7));
        ctx.fillStyle = `rgb(${red},${grn},${blu})`;
      }
      ctx.fillRect(c * cellW, r * cellH, cellW + 0.5, cellH + 0.5);
    }
  }
}

function updateHud(frame) {
  const data = STATE.data;
  const m = frame.metrics;
  const totalMin = data.meta.steps * data.meta.dt_min;

  if (STATE.mode === "replay") {
    timeSlider.value = String(STATE.frameIdx);
    timeReadout.textContent = `t = ${m.time_min.toFixed(1)} / ${totalMin.toFixed(1)} min`;
    const baseM = data.scenarios.baseline.frames[STATE.frameIdx].metrics;
    const staticM = data.scenarios.static_plan.frames[STATE.frameIdx].metrics;
    const diffBase = m.wui_protected_pct - baseM.wui_protected_pct;
    const diffStatic = m.wui_protected_pct - staticM.wui_protected_pct;
    const deltaEl = document.getElementById("mWuiDelta");
    if (STATE.strategyKey === "closed_loop") {
      deltaEl.textContent = `+${diffBase.toFixed(1)}% vs Baseline · +${diffStatic.toFixed(1)}% vs Static`;
      deltaEl.style.color = "#6ee7b7";
    } else if (STATE.strategyKey === "static_plan") {
      deltaEl.textContent = `+${diffBase.toFixed(1)}% vs Baseline (Unprotected vs Spotting)`;
      deltaEl.style.color = "#fcd34d";
    } else {
      deltaEl.textContent = "Baseline (No Bulldozer Intervention)";
      deltaEl.style.color = "#fca5a5";
    }
  } else {
    timeReadout.textContent = `Live t = ${m.time_min.toFixed(1)} min`;
    const deltaEl = document.getElementById("mWuiDelta");
    deltaEl.textContent = "Live Browser Rothermel (1972) + Level-Set";
    deltaEl.style.color = "#38bdf8";
  }

  document.getElementById("mWui").textContent = `${m.wui_protected_pct.toFixed(1)}%`;
  document.getElementById("mWind").textContent = `${m.wind_mph.toFixed(0)} mph`;
  document.getElementById("mRos").textContent = `${m.max_ros_m_min.toFixed(0)} m/min`;
  document.getElementById("mByram").textContent = `${m.max_byram_kw_m.toFixed(0)} kW/m`;
  document.getElementById("mFb").textContent = `${m.firebreak_progress_pct.toFixed(1)}%`;
  document.getElementById("mArea").textContent = `${m.burned_area_km2.toFixed(1)} km² · ${Math.round(m.active_embers)}`;
  document.getElementById("smokeVal").textContent = `${m.smoke_occlusion_pct.toFixed(0)}%`;
  document.getElementById("surpriseVal").textContent = m.surprise_st.toFixed(2);

  drawGridHeatmap(goesCanvas, frame.goes_8x8, 8, "goes");
  drawGridHeatmap(wmCanvas, frame.wm_16x16 || new Array(256).fill(0), 16, "wm");

  // Surprise Sparkline
  const sCtx = surpriseCanvas.getContext("2d");
  const w = surpriseCanvas.width;
  const h = surpriseCanvas.height;
  sCtx.clearRect(0, 0, w, h);
  const yThresh = h - (1.35 / 3.0) * h;
  sCtx.strokeStyle = "rgba(239, 68, 68, 0.65)";
  sCtx.setLineDash([4, 3]);
  sCtx.beginPath();
  sCtx.moveTo(0, yThresh);
  sCtx.lineTo(w, yThresh);
  sCtx.stroke();
  sCtx.setLineDash([]);

  const hist =
    STATE.mode === "replay"
      ? data.scenarios[STATE.strategyKey].frames.slice(0, STATE.frameIdx + 1).map((f) => f.metrics.surprise_st)
      : STATE.liveSurpriseHist;
  sCtx.strokeStyle = "#38bdf8";
  sCtx.lineWidth = 2;
  sCtx.beginPath();
  for (let i = 0; i < hist.length; i++) {
    const px = (i / Math.max(1, hist.length - 1)) * w;
    const py = Math.max(4, h - (hist[i] / 3.0) * h);
    if (i === 0) sCtx.moveTo(px, py);
    else sCtx.lineTo(px, py);
  }
  sCtx.stroke();

  const alertBox = document.getElementById("alertBox");
  const alertTitle = document.getElementById("alertTitle");
  const alertMsg = document.getElementById("alertMsg");
  if (frame.alert) {
    alertBox.className = "alert-box active";
    alertTitle.textContent = frame.alert.title;
    alertMsg.textContent = frame.alert.msg;
  } else {
    alertBox.className = "alert-box standby";
    alertTitle.textContent = STATE.mode === "lab" ? "Live Physics Lab Active" : "System 1 Monitoring (Standby)";
    alertMsg.textContent =
      STATE.mode === "lab"
        ? "Click terrain to ignite or paint firebreaks; adjust wind/moisture sliders on the left."
        : "System 2 (<2 KB downlink) stays asleep while 𝒮ₜ ≤ 1.35.";
  }
}

function setCameraPreset(mode) {
  STATE.camMode = mode;
  document.querySelectorAll(".cam-btn").forEach((b) => b.classList.toggle("active", b.dataset.cam === mode));
  if (mode === "overview") {
    STATE.camTargetPos.set(115, 78, 128);
    STATE.camTargetLook.set(-8, 10, 8);
  } else if (mode === "satellite") {
    STATE.camTargetPos.set(22, 138, 16);
    STATE.camTargetLook.set(0, 8, 0);
  } else if (mode === "wui") {
    STATE.camTargetPos.set(-82, 42, 92);
    STATE.camTargetLook.set(-42, 6, 40);
  } else if (mode === "bulldozer") {
    const activeGrp = bulldozerGroups.find((g) => g.visible);
    if (activeGrp) {
      STATE.camTargetPos.set(activeGrp.position.x + 22, activeGrp.position.y + 18, activeGrp.position.z + 24);
      STATE.camTargetLook.copy(activeGrp.position);
    } else {
      STATE.camTargetPos.set(-20, 44, 55);
      STATE.camTargetLook.set(-10, 8, 15);
    }
  }
  STATE.camLerp = 1.0;
}

function populatePhysicsModal(data) {
  const modalList = document.getElementById("physicsLawsList");
  if (!data.meta.verified_laws || !data.meta.verified_laws.laws) return;
  modalList.innerHTML = data.meta.verified_laws.laws
    .map((law) => {
      const details = Object.entries(law)
        .filter(([k]) => k !== "name" && k !== "passed")
        .map(([k, v]) => `${k}: ${Array.isArray(v) ? v.join(", ") : v}`)
        .join(" | ");
      return `<div class="law-item"><strong>✓ ${law.name}</strong><div>${details}</div></div>`;
    })
    .join("");
}

function setMode(newMode) {
  STATE.mode = newMode;
  document.getElementById("modeReplay").classList.toggle("active", newMode === "replay");
  document.getElementById("modeLab").classList.toggle("active", newMode === "lab");
  strategyGroup.classList.toggle("hidden", newMode === "lab");
  labDock.classList.toggle("hidden", newMode === "replay");
  timeSlider.disabled = newMode === "lab";

  if (newMode === "lab") {
    if (!STATE.liveEngine) {
      STATE.liveEngine = new LiveWildfireEngine(STATE.data);
      syncLabParams();
      STATE.liveFrame = STATE.liveEngine.step(1.5);
    }
    controls.enabled = STATE.labTool === "orbit";
    applyFrame(STATE.liveFrame, performance.now() * 0.001);
  } else {
    controls.enabled = true;
    cursorRingMesh.visible = false;
    applyFrame(getCurrentFrame(), performance.now() * 0.001);
  }
}

function syncLabParams() {
  if (!STATE.liveEngine) return;
  const mph = Number(document.getElementById("slWindMph").value);
  const deg = Number(document.getElementById("slWindDeg").value);
  const moist = Number(document.getElementById("slMoisture").value) / 100.0;
  const spot = document.getElementById("chkSpotting").checked;
  const dirs = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"];
  const dirLbl = dirs[Math.round(deg / 45) % 8];
  document.getElementById("lblWindMph").textContent = `${mph} mph`;
  document.getElementById("lblWindDeg").textContent = `${deg}° (${dirLbl})`;
  document.getElementById("lblMoisture").textContent = `${(moist * 100).toFixed(1)}%`;
  STATE.liveEngine.setParams({ windMph: mph, windDeg: deg, moisture: moist, enableSpotting: spot });
}

function handleLabPointer(e, doClickAction) {
  if (STATE.mode !== "lab" || STATE.labTool === "orbit" || !terrainMesh) return;
  const rect = canvas.getBoundingClientRect();
  pointerNDC.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
  pointerNDC.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;
  raycaster.setFromCamera(pointerNDC, camera);
  const hits = raycaster.intersectObject(terrainMesh);
  if (hits.length > 0) {
    const pt = hits[0].point;
    cursorRingMesh.visible = true;
    cursorRingMesh.position.set(pt.x, pt.y + 0.4, pt.z);
    cursorRingMesh.material.color.setHex(STATE.labTool === "ignite" ? 0xef4444 : 0xd6be86);
    if (doClickAction && STATE.liveEngine) {
      const { r, c } = worldToGrid(pt.x, pt.z, STATE.data.meta.size);
      if (STATE.labTool === "ignite") STATE.liveEngine.igniteAt(r, c, 340);
      else if (STATE.labTool === "firebreak") STATE.liveEngine.paintFirebreak(r, c, 1);
      STATE.liveFrame = STATE.liveEngine.step(0.0);
      applyFrame(STATE.liveFrame, performance.now() * 0.001);
    }
  } else {
    cursorRingMesh.visible = false;
  }
}

// Event bindings
document.getElementById("modeReplay").addEventListener("click", () => setMode("replay"));
document.getElementById("modeLab").addEventListener("click", () => setMode("lab"));

const stratBtns = [
  ["btnClosedLoop", "closed_loop"],
  ["btnStatic", "static_plan"],
  ["btnBaseline", "baseline"],
];
for (const [id, key] of stratBtns) {
  document.getElementById(id).addEventListener("click", () => {
    STATE.strategyKey = key;
    for (const [bid, bkey] of stratBtns) document.getElementById(bid).classList.toggle("active", bkey === key);
    applyFrame(getCurrentFrame(), performance.now() * 0.001);
  });
}

document.getElementById("btnWmOverlay").addEventListener("click", (e) => {
  STATE.showWmOverlay = !STATE.showWmOverlay;
  e.currentTarget.classList.toggle("active", STATE.showWmOverlay);
  applyFrame(getCurrentFrame(), performance.now() * 0.001);
});

document.getElementById("btnWindOverlay").addEventListener("click", (e) => {
  STATE.showWindOverlay = !STATE.showWindOverlay;
  e.currentTarget.classList.toggle("active", STATE.showWindOverlay);
  if (windStreamMesh) windStreamMesh.visible = STATE.showWindOverlay;
});

document.querySelectorAll(".tool-btn").forEach((b) => {
  b.addEventListener("click", () => {
    STATE.labTool = b.dataset.tool;
    document.querySelectorAll(".tool-btn").forEach((x) => x.classList.toggle("active", x === b));
    controls.enabled = STATE.mode === "replay" || STATE.labTool === "orbit";
    if (STATE.labTool === "orbit") cursorRingMesh.visible = false;
  });
});

["slWindMph", "slWindDeg", "slMoisture", "chkSpotting"].forEach((id) => {
  document.getElementById(id).addEventListener("input", syncLabParams);
});

document.getElementById("btnLabClear").addEventListener("click", () => {
  if (!STATE.liveEngine) return;
  STATE.liveEngine.reset(false);
  STATE.liveSurpriseHist = [0.25];
  STATE.liveFrame = STATE.liveEngine.step(0.0);
  applyFrame(STATE.liveFrame, performance.now() * 0.001);
});

document.getElementById("btnLabDefault").addEventListener("click", () => {
  if (!STATE.liveEngine) return;
  STATE.liveEngine.reset(true);
  STATE.liveSurpriseHist = [0.25];
  STATE.liveFrame = STATE.liveEngine.step(1.5);
  applyFrame(STATE.liveFrame, performance.now() * 0.001);
});

canvas.addEventListener("pointerdown", (e) => {
  if (STATE.mode === "lab" && STATE.labTool !== "orbit" && e.button === 0) {
    isPointerPainting = true;
    handleLabPointer(e, true);
  }
});
canvas.addEventListener("pointermove", (e) => handleLabPointer(e, isPointerPainting));
window.addEventListener("pointerup", () => {
  isPointerPainting = false;
});

btnPlay.addEventListener("click", () => {
  STATE.playing = !STATE.playing;
  btnPlay.textContent = STATE.playing ? "⏸ Pause" : "▶ Play";
});
speedSelect.addEventListener("change", (e) => {
  STATE.speed = parseFloat(e.target.value);
});
timeSlider.addEventListener("input", (e) => {
  if (STATE.mode !== "replay") return;
  STATE.playing = false;
  btnPlay.textContent = "▶ Play";
  STATE.frameIdx = parseInt(e.target.value, 10);
  applyFrame(getCurrentFrame(), performance.now() * 0.001);
});
document.querySelectorAll(".cam-btn").forEach((b) => b.addEventListener("click", () => setCameraPreset(b.dataset.cam)));

btnCinema.addEventListener("click", () => {
  [topBar, rightDock, bottomDock, legendBar, labDock, document.getElementById("physicsModal")].forEach((el) => el.classList.add("hidden"));
  btnShowHud.classList.remove("hidden");
});
btnShowHud.addEventListener("click", () => {
  [topBar, rightDock, bottomDock, legendBar].forEach((el) => el.classList.remove("hidden"));
  if (STATE.mode === "lab") labDock.classList.remove("hidden");
  btnShowHud.classList.add("hidden");
});
document.getElementById("physicsBadge").addEventListener("click", () => document.getElementById("physicsModal").classList.toggle("hidden"));
document.getElementById("btnCloseModal").addEventListener("click", () => document.getElementById("physicsModal").classList.add("hidden"));

window.addEventListener("resize", () => {
  camera.aspect = window.innerWidth / window.innerHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(window.innerWidth, window.innerHeight);
});

// Animation Loop
let lastTime = performance.now();
function animate(now) {
  requestAnimationFrame(animate);
  const dt = Math.min(0.1, (now - lastTime) * 0.001);
  lastTime = now;
  const tSec = now * 0.001;

  if (STATE.data) {
    if (STATE.playing) {
      STATE.accumSec += dt * STATE.speed;
      const period = STATE.mode === "replay" ? 0.24 : 0.22;
      if (STATE.accumSec >= period) {
        STATE.accumSec = 0;
        if (STATE.mode === "replay") {
          STATE.frameIdx = (STATE.frameIdx + 1) % STATE.data.meta.steps;
          applyFrame(getCurrentFrame(), tSec);
        } else if (STATE.liveEngine) {
          STATE.liveFrame = STATE.liveEngine.step(1.5);
          STATE.liveSurpriseHist.push(STATE.liveFrame.metrics.surprise_st);
          if (STATE.liveSurpriseHist.length > 60) STATE.liveSurpriseHist.shift();
          applyFrame(STATE.liveFrame, tSec);
        }
      }
    }

    // Smooth 60 FPS bulldozer interpolation + blade oscillation
    for (let i = 0; i < bulldozerGroups.length; i++) {
      const grp = bulldozerGroups[i];
      const tgt = bulldozerTargets[i];
      if (tgt.active && grp.visible) {
        grp.position.x += (tgt.x - grp.position.x) * 0.18;
        grp.position.y += (tgt.y - grp.position.y) * 0.18;
        grp.position.z += (tgt.z - grp.position.z) * 0.18;
        let diff = tgt.rotY - grp.rotation.y;
        while (diff > Math.PI) diff -= Math.PI * 2;
        while (diff < -Math.PI) diff += Math.PI * 2;
        grp.rotation.y += diff * 0.22;
        grp.userData.bladePivot.rotation.z = 0.12 * Math.sin(tSec * 8.0 + i);
      }
    }

    // 3D Wind Streamlines animation
    const frame = getCurrentFrame();
    if (windStreamMesh && STATE.showWindOverlay && frame) {
      const mph = frame.metrics.wind_mph || 35;
      let dr = 0.71;
      let dc = -0.7;
      if (STATE.mode === "lab" && STATE.liveEngine) {
        const rad = (STATE.liveEngine.windDeg * Math.PI) / 180.0;
        dr = -Math.cos(rad);
        dc = Math.sin(rad);
      } else if (frame.metrics.time_min < 45) {
        dr = 0.64;
        dc = -0.77;
      }
      const speedWorld = 8.0 + (mph / 90.0) * 32.0;
      const yaw = -Math.atan2(dr, dc);
      if (mph > 65) tmpColor.setHex(0xf97316);
      else if (mph > 42) tmpColor.setHex(0xfbbf24);
      else tmpColor.setHex(0x38bdf8);

      for (let i = 0; i < WIND_COUNT; i++) {
        const ws = windSeeds[i];
        ws.x += dc * speedWorld * dt;
        ws.z += dr * speedWorld * dt;
        if (ws.x > 78) ws.x -= 156;
        if (ws.x < -78) ws.x += 156;
        if (ws.z > 78) ws.z -= 156;
        if (ws.z < -78) ws.z += 156;
        dummy.position.set(ws.x, ws.yOff, ws.z);
        dummy.rotation.set(0, yaw, 0);
        dummy.scale.set(ws.len * (0.8 + mph / 90.0), 1, 1);
        dummy.updateMatrix();
        windStreamMesh.setMatrixAt(i, dummy.matrix);
        windStreamMesh.setColorAt(i, tmpColor);
      }
      windStreamMesh.instanceMatrix.needsUpdate = true;
      if (windStreamMesh.instanceColor) windStreamMesh.instanceColor.needsUpdate = true;
    }

    // Bulldozer Dust particles
    for (let i = dustParticles.length - 1; i >= 0; i--) {
      const dp = dustParticles[i];
      dp.y += dt * 2.2;
      dp.age += dt;
      if (dp.age > 1.4) dustParticles.splice(i, 1);
    }
    for (let i = 0; i < dustParticles.length; i++) {
      const dp = dustParticles[i];
      dummy.position.set(dp.x, dp.y, dp.z);
      dummy.scale.setScalar(0.6 + dp.age * 1.1);
      dummy.updateMatrix();
      dustMesh.setMatrixAt(i, dummy.matrix);
    }
    dustMesh.count = dustParticles.length;
    dustMesh.instanceMatrix.needsUpdate = true;

    if (satelliteGroup) {
      satelliteGroup.position.x = 18 + Math.sin(tSec * 0.25) * 26;
      satelliteGroup.position.z = -12 + Math.cos(tSec * 0.22) * 18;
      satelliteGroup.lookAt(fireGlowLight.position.x, 8, fireGlowLight.position.z);
    }
    if (STATE.camLerp > 0.01) {
      camera.position.lerp(STATE.camTargetPos, 0.08);
      controls.target.lerp(STATE.camTargetLook, 0.08);
      STATE.camLerp *= 0.92;
    }
  }

  controls.update();
  renderer.render(scene, camera);
}

async function init() {
  const resp = await fetch("./data/palisades_3d_scene.json");
  if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
  STATE.data = await resp.json();
  timeSlider.max = String(STATE.data.meta.steps - 1);
  const engTag = STATE.data.meta.deployed_engine ? ` · ${STATE.data.meta.deployed_engine}` : "";
  document.getElementById("physicsMeta").textContent = `${STATE.data.meta.fuel_model_code}${engTag} · ${STATE.data.meta.physics_summary}`;
  populatePhysicsModal(STATE.data);
  buildWorldMeshes(STATE.data);
  applyFrame(getCurrentFrame(), 0);
  loadingOverlay.classList.add("hidden");
  requestAnimationFrame(animate);
}

init().catch((err) => {
  loadingOverlay.querySelector(".loading-title").textContent = "Failed to load 3D physics dataset";
  loadingOverlay.querySelector(".loading-sub").textContent = String(err);
});
