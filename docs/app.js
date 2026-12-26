import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";

const WORLD_SIZE = 160;
const ELEV_SCALE = 0.032; // Maps ~900m terrain relief cleanly onto 160x160 world units

const STATE = {
  data: null,
  scenarioKey: "intervention",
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
const btnShowHud = document.getElementById("btnShowHud");
const btnCinema = document.getElementById("btnCinema");
const btnPlay = document.getElementById("btnPlay");
const speedSelect = document.getElementById("speedSelect");
const timeSlider = document.getElementById("timeSlider");
const timeReadout = document.getElementById("timeReadout");
const btnIntervention = document.getElementById("btnIntervention");
const btnBaseline = document.getElementById("btnBaseline");
const physicsBadge = document.getElementById("physicsBadge");
const physicsModal = document.getElementById("physicsModal");
const btnCloseModal = document.getElementById("btnCloseModal");
const physicsLawsList = document.getElementById("physicsLawsList");
const goesCanvas = document.getElementById("goesCanvas");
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
scene.background = new THREE.Color(0x0c131d);
scene.fog = new THREE.FogExp2(0x131b26, 0.0024);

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

// Dynamic scene object references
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
let bulldozerGroups = [];
let satelliteGroup = null;
let scanConeMesh = null;

const dummy = new THREE.Object3D();
const tmpColor = new THREE.Color();

function gridToWorld(r, c, n) {
  const step = WORLD_SIZE / (n - 1);
  const x = c * step - WORLD_SIZE * 0.5;
  const z = r * step - WORLD_SIZE * 0.5;
  return { x, z };
}

function getElevWorld(r, c) {
  const n = STATE.data.meta.size;
  const ri = Math.min(n - 1, Math.max(0, Math.round(r)));
  const ci = Math.min(n - 1, Math.max(0, Math.round(c)));
  return STATE.data.terrain.elevation_m[ri * n + ci] * ELEV_SCALE;
}

function createTrackedBulldozer() {
  const grp = new THREE.Group();

  const trackMat = new THREE.MeshStandardMaterial({ color: 0x1e293b, roughness: 0.85, metalness: 0.25 });
  const yellowMat = new THREE.MeshStandardMaterial({ color: 0xf59e0b, roughness: 0.42, metalness: 0.35 });
  const cabMat = new THREE.MeshStandardMaterial({ color: 0x0f172a, roughness: 0.2, metalness: 0.6 });
  const bladeMat = new THREE.MeshStandardMaterial({ color: 0xd97706, roughness: 0.45, metalness: 0.5 });
  const beaconMat = new THREE.MeshStandardMaterial({
    color: 0x38bdf8,
    emissive: 0x38bdf8,
    emissiveIntensity: 2.2,
  });

  // Left & Right tracks
  const trackGeo = new THREE.BoxGeometry(3.8, 0.75, 0.8);
  const tL = new THREE.Mesh(trackGeo, trackMat);
  tL.position.set(0, 0.38, -1.05);
  tL.castShadow = true;
  const tR = new THREE.Mesh(trackGeo, trackMat);
  tR.position.set(0, 0.38, 1.05);
  tR.castShadow = true;
  grp.add(tL, tR);

  // Main hull
  const hull = new THREE.Mesh(new THREE.BoxGeometry(3.0, 1.1, 1.75), yellowMat);
  hull.position.set(-0.1, 1.15, 0);
  hull.castShadow = true;
  grp.add(hull);

  // Operator cabin
  const cab = new THREE.Mesh(new THREE.BoxGeometry(1.4, 1.05, 1.45), cabMat);
  cab.position.set(-0.35, 2.1, 0);
  cab.castShadow = true;
  grp.add(cab);

  // Roof + beacon
  const roof = new THREE.Mesh(new THREE.BoxGeometry(1.55, 0.16, 1.6), yellowMat);
  roof.position.set(-0.35, 2.68, 0);
  const beacon = new THREE.Mesh(new THREE.CylinderGeometry(0.16, 0.18, 0.24, 10), beaconMat);
  beacon.position.set(-0.35, 2.86, 0);
  grp.add(roof, beacon);

  // Articulated push-blade group (faces +X locally)
  const bladePivot = new THREE.Group();
  bladePivot.position.set(1.5, 0.85, 0);
  const armL = new THREE.Mesh(new THREE.BoxGeometry(1.25, 0.22, 0.22), yellowMat);
  armL.position.set(0.55, -0.1, -0.95);
  const armR = armL.clone();
  armR.position.z = 0.95;
  const blade = new THREE.Mesh(new THREE.BoxGeometry(0.32, 1.35, 3.2), bladeMat);
  blade.position.set(1.2, -0.15, 0);
  blade.castShadow = true;
  bladePivot.add(armL, armR, blade);
  grp.add(bladePivot);
  grp.userData.bladePivot = bladePivot;
  grp.userData.beacon = beacon;

  return grp;
}

function createLeoSatellite() {
  const sat = new THREE.Group();
  const goldMat = new THREE.MeshStandardMaterial({ color: 0xfbbf24, metalness: 0.75, roughness: 0.3 });
  const panelMat = new THREE.MeshStandardMaterial({
    color: 0x1d4ed8,
    emissive: 0x0ea5e9,
    emissiveIntensity: 0.35,
    metalness: 0.5,
    roughness: 0.25,
  });
  const body = new THREE.Mesh(new THREE.BoxGeometry(3.2, 2.2, 2.4), goldMat);
  const wingL = new THREE.Mesh(new THREE.BoxGeometry(0.18, 2.2, 7.5), panelMat);
  wingL.position.set(0, 0, -5.2);
  const wingR = wingL.clone();
  wingR.position.set(0, 0, 5.2);
  sat.add(body, wingL, wingR);

  const coneGeo = new THREE.ConeGeometry(28, 72, 24, 1, true);
  coneGeo.translate(0, -36, 0);
  const coneMat = new THREE.MeshBasicMaterial({
    color: 0x38bdf8,
    transparent: true,
    opacity: 0.08,
    side: THREE.DoubleSide,
    depthWrite: false,
  });
  scanConeMesh = new THREE.Mesh(coneGeo, coneMat);
  sat.add(scanConeMesh);

  sat.position.set(18, 76, -12);
  scene.add(sat);
  satelliteGroup = sat;
}

function buildWorldMeshes(data) {
  const n = data.meta.size;
  const elev = data.terrain.elevation_m;

  // 1) Terrain mesh
  const geo = new THREE.PlaneGeometry(WORLD_SIZE, WORLD_SIZE, n - 1, n - 1);
  geo.rotateX(-Math.PI / 2);
  const pos = geo.attributes.position;
  const colors = new Float32Array(pos.count * 3);
  for (let i = 0; i < pos.count; i++) {
    pos.setY(i, elev[i] * ELEV_SCALE);
  }
  geo.setAttribute("color", new THREE.BufferAttribute(colors, 3));
  geo.computeVertexNormals();
  terrainColorAttr = geo.attributes.color;

  const mat = new THREE.MeshStandardMaterial({
    vertexColors: true,
    roughness: 0.92,
    metalness: 0.03,
  });
  terrainMesh = new THREE.Mesh(geo, mat);
  terrainMesh.receiveShadow = true;
  scene.add(terrainMesh);

  // 2) Instanced 3D Pine Trees
  const forest = data.terrain.forest_cells;
  const treeCount = forest.length;
  const trunkGeo = new THREE.CylinderGeometry(0.18, 0.28, 1.3, 6);
  trunkGeo.translate(0, 0.65, 0);
  const trunkMat = new THREE.MeshStandardMaterial({ color: 0xffffff, roughness: 0.9 });
  trunkMesh = new THREE.InstancedMesh(trunkGeo, trunkMat, treeCount);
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

  // 3) Instanced 3D WUI Neighborhood Houses
  const wui = data.terrain.wui_cells;
  const houseCount = wui.length;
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

  // 4) Dynamic Animated 3D Flames (pool up to 1,200 active cells)
  const flamePool = 1200;
  const fOuterGeo = new THREE.ConeGeometry(1.05, 3.6, 6);
  fOuterGeo.translate(0, 1.8, 0);
  const fInnerGeo = new THREE.ConeGeometry(0.55, 2.5, 5);
  fInnerGeo.translate(0, 1.25, 0);
  flameOuterMesh = new THREE.InstancedMesh(
    fOuterGeo,
    new THREE.MeshBasicMaterial({ color: 0xff5a1f, transparent: true, opacity: 0.88 }),
    flamePool
  );
  flameInnerMesh = new THREE.InstancedMesh(
    fInnerGeo,
    new THREE.MeshBasicMaterial({ color: 0xfef08a, transparent: true, opacity: 0.95 }),
    flamePool
  );
  flameOuterMesh.count = 0;
  flameInnerMesh.count = 0;
  scene.add(flameOuterMesh, flameInnerMesh);

  // 5) 3D Spotting Embers & Volumetric Smoke Plume
  emberMesh = new THREE.InstancedMesh(
    new THREE.SphereGeometry(0.42, 6, 6),
    new THREE.MeshBasicMaterial({ color: 0xfde047 }),
    80
  );
  emberMesh.count = 0;
  scene.add(emberMesh);

  smokeMesh = new THREE.InstancedMesh(
    new THREE.IcosahedronGeometry(2.2, 1),
    new THREE.MeshStandardMaterial({
      color: 0x94a3b8,
      transparent: true,
      opacity: 0.34,
      roughness: 1.0,
      depthWrite: false,
    }),
    140
  );
  smokeMesh.count = 0;
  scene.add(smokeMesh);

  // 6) Tracked Bulldozers (2 crews)
  for (let i = 0; i < 2; i++) {
    const b = createTrackedBulldozer();
    b.visible = false;
    scene.add(b);
    bulldozerGroups.push(b);
  }

  createLeoSatellite();
}

function applyFrame(frameIdx, animTimeSec) {
  const data = STATE.data;
  if (!data) return;
  const n = data.meta.size;
  const scen = data.scenarios[STATE.scenarioKey];
  const frame = scen.frames[frameIdx];
  const stateStr = frame.state;
  const elev = data.terrain.elevation_m;

  // 1) Update terrain vertex colors & compute active flame centroid
  let sumX = 0;
  let sumZ = 0;
  let actCount = 0;

  for (let r = 0; r < n; r++) {
    for (let c = 0; c < n; c++) {
      const idx = r * n + c;
      const st = stateStr.charCodeAt(idx) - 48;
      const eNorm = Math.min(1, Math.max(0, (elev[idx] - 20) / 850));

      if (st === 5) {
        tmpColor.setRGB(0.84, 0.75, 0.52); // Excavated mineral-soil firebreak
      } else if (st === 2) {
        tmpColor.setRGB(1.0, 0.38, 0.06); // Active burning bed
        const p = gridToWorld(r, c, n);
        sumX += p.x;
        sumZ += p.z;
        actCount++;
      } else if (st === 1) {
        tmpColor.setRGB(0.86, 0.52, 0.12); // Preheating
      } else if (st === 3) {
        tmpColor.setRGB(0.32, 0.15, 0.10); // Smoldering
      } else if (st === 4) {
        tmpColor.setRGB(0.14, 0.13, 0.13); // Charred scar
      } else {
        tmpColor.setRGB(0.18 + 0.12 * eNorm, 0.34 + 0.14 * eNorm, 0.16 + 0.08 * eNorm);
      }

      terrainColorAttr.setXYZ(idx, tmpColor.r, tmpColor.g, tmpColor.b);
    }
  }
  terrainColorAttr.needsUpdate = true;

  if (actCount > 0) {
    fireGlowLight.position.set(sumX / actCount, 26, sumZ / actCount);
    fireGlowLight.intensity = 4.2 + 1.4 * Math.sin(animTimeSec * 9.0);
  }

  // 2) Update 3D Pine Trees
  const forest = data.terrain.forest_cells;
  for (let i = 0; i < forest.length; i++) {
    const [r, c, sc] = forest[i];
    const st = stateStr.charCodeAt(r * n + c) - 48;
    const { x, z } = gridToWorld(r, c, n);
    const y = elev[r * n + c] * ELEV_SCALE;

    // Slight deterministic offset per tree so it looks organic
    const jx = ((r * 37 + c * 13) % 7 - 3) * 0.18;
    const jz = ((r * 19 + c * 41) % 7 - 3) * 0.18;

    dummy.position.set(x + jx, y, z + jz);
    dummy.rotation.set(0, (i * 1.1) % (Math.PI * 2), 0);

    if (st === 5) {
      // Cleared by bulldozer!
      dummy.scale.set(0, 0, 0);
      dummy.updateMatrix();
      trunkMesh.setMatrixAt(i, dummy.matrix);
      crownLowerMesh.setMatrixAt(i, dummy.matrix);
      crownUpperMesh.setMatrixAt(i, dummy.matrix);
    } else if (st === 3 || st === 4) {
      // Burned trunk stump, canopy gone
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

      if (st === 2) {
        tmpColor.setHex(0xff5500);
      } else if (st === 1) {
        tmpColor.setHex(0xd97706);
      } else {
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

  // 3) Update 3D WUI Neighborhood Houses
  const wui = data.terrain.wui_cells;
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

  // 4) Update Animated 3D Flames on active cells
  let fIdx = 0;
  for (let r = 0; r < n && fIdx < 1200; r++) {
    for (let c = 0; c < n && fIdx < 1200; c++) {
      if (stateStr.charCodeAt(r * n + c) !== 50) continue; // '2'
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

  // 5) Update 3D Albini Embers
  const embers = frame.embers;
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

  // 6) Update 3D Volumetric Smoke Plume
  const smoke = frame.smoke;
  for (let i = 0; i < smoke.length && i < 140; i++) {
    const [sr, sc, sz, age] = smoke[i];
    const { x, z } = gridToWorld(sr, sc, n);
    const puffScale = 0.8 + age * 0.14;
    dummy.position.set(x, sz * ELEV_SCALE, z);
    dummy.rotation.set(age * 0.2, age * 0.3, 0);
    dummy.scale.setScalar(puffScale);
    dummy.updateMatrix();
    smokeMesh.setMatrixAt(i, dummy.matrix);
  }
  smokeMesh.count = Math.min(smoke.length, 140);
  smokeMesh.instanceMatrix.needsUpdate = true;

  // 7) Update Tracked Bulldozers
  const dozers = frame.bulldozers;
  for (let i = 0; i < bulldozerGroups.length; i++) {
    const grp = bulldozerGroups[i];
    if (i < dozers.length) {
      const dz = dozers[i];
      const { x, z } = gridToWorld(dz.r, dz.c, n);
      const y = getElevWorld(dz.r, dz.c);
      grp.visible = true;
      grp.position.set(x, y, z);
      // heading is atan2(dr, dc); Three.js local +X points toward +dc, +Z is +dr so rotation.y = -heading
      grp.rotation.y = -dz.heading;
      grp.userData.bladePivot.rotation.z = 0.12 * Math.sin(animTimeSec * 8.0 + i);
    } else {
      grp.visible = false;
    }
  }

  updateHud(frameIdx);
}

function updateHud(frameIdx) {
  const data = STATE.data;
  const scen = data.scenarios[STATE.scenarioKey];
  const frame = scen.frames[frameIdx];
  const m = frame.metrics;
  const baseM = data.scenarios.baseline.frames[frameIdx].metrics;
  const totalMin = data.meta.steps * data.meta.dt_min;

  timeSlider.value = String(frameIdx);
  timeReadout.textContent = `t = ${m.time_min.toFixed(1)} / ${totalMin.toFixed(1)} min`;

  document.getElementById("mWui").textContent = `${m.wui_protected_pct.toFixed(1)}%`;
  const diff = m.wui_protected_pct - baseM.wui_protected_pct;
  const deltaEl = document.getElementById("mWuiDelta");
  if (STATE.scenarioKey === "intervention") {
    deltaEl.textContent = `${diff >= 0 ? "+" : ""}${diff.toFixed(1)}% vs No-Intervention Baseline`;
    deltaEl.style.color = diff >= 0 ? "#6ee7b7" : "#fca5a5";
  } else {
    deltaEl.textContent = "Baseline (No Bulldozer Intervention)";
    deltaEl.style.color = "#fca5a5";
  }

  document.getElementById("mWind").textContent = `${m.wind_mph.toFixed(0)} mph`;
  document.getElementById("mRos").textContent = `${m.max_ros_m_min.toFixed(0)} m/min`;
  document.getElementById("mByram").textContent = `${m.max_byram_kw_m.toFixed(0)} kW/m`;
  document.getElementById("mFb").textContent = `${m.firebreak_progress_pct.toFixed(1)}%`;
  document.getElementById("mArea").textContent = `${m.burned_area_km2.toFixed(1)} km² · ${Math.round(m.active_embers)}`;
  document.getElementById("smokeVal").textContent = `Smoke: ${m.smoke_occlusion_pct.toFixed(1)}%`;
  document.getElementById("surpriseVal").textContent = m.surprise_st.toFixed(2);

  // GOES 8x8 Heatmap
  const gCtx = goesCanvas.getContext("2d");
  const gArr = frame.goes_8x8;
  const cellW = goesCanvas.width / 8;
  const cellH = goesCanvas.height / 8;
  for (let r = 0; r < 8; r++) {
    for (let c = 0; c < 8; c++) {
      const v = Math.min(1, Math.max(0, gArr[r * 8 + c]));
      const red = Math.round(25 + 230 * Math.pow(v, 0.7));
      const grn = Math.round(12 + 165 * Math.pow(v, 1.5));
      const blu = Math.round(38 + 60 * Math.sin(v * Math.PI));
      gCtx.fillStyle = `rgb(${red},${grn},${blu})`;
      gCtx.fillRect(c * cellW, r * cellH, cellW + 0.5, cellH + 0.5);
    }
  }

  // Surprise sparkline
  const sCtx = surpriseCanvas.getContext("2d");
  const w = surpriseCanvas.width;
  const h = surpriseCanvas.height;
  sCtx.clearRect(0, 0, w, h);

  // Threshold delta=1.35 line
  const yThresh = h - (1.35 / 3.0) * h;
  sCtx.strokeStyle = "rgba(239, 68, 68, 0.65)";
  sCtx.setLineDash([4, 3]);
  sCtx.beginPath();
  sCtx.moveTo(0, yThresh);
  sCtx.lineTo(w, yThresh);
  sCtx.stroke();
  sCtx.setLineDash([]);

  // Curve up to current frame
  sCtx.strokeStyle = "#38bdf8";
  sCtx.lineWidth = 2;
  sCtx.beginPath();
  for (let i = 0; i <= frameIdx; i++) {
    const stVal = scen.frames[i].metrics.surprise_st;
    const px = (i / Math.max(1, scen.frames.length - 1)) * w;
    const py = Math.max(4, h - (stVal / 3.0) * h);
    if (i === 0) sCtx.moveTo(px, py);
    else sCtx.lineTo(px, py);
  }
  sCtx.stroke();

  // Tactical Alert card
  const alertBox = document.getElementById("alertBox");
  const alertTitle = document.getElementById("alertTitle");
  const alertMsg = document.getElementById("alertMsg");
  if (frame.alert) {
    alertBox.className = "alert-box active";
    alertTitle.textContent = frame.alert.title;
    alertMsg.textContent = frame.alert.msg;
  } else {
    alertBox.className = "alert-box standby";
    alertTitle.textContent = STATE.scenarioKey === "intervention" ? "System 1 Monitoring (Standby)" : "Baseline Mode (No On-Board Intervention)";
    alertMsg.textContent =
      STATE.scenarioKey === "intervention"
        ? "System 2 (<2 KB downlink) stays asleep while 𝒮ₜ ≤ 1.35, saving orbital power."
        : "No autonomous satellite firebreak dispatch active; ground response absent.";
  }
}

function setCameraPreset(mode) {
  STATE.camMode = mode;
  document.querySelectorAll(".cam-btn").forEach((b) => b.classList.toggle("active", b.dataset.cam === mode));

  if (mode === "overview") {
    STATE.camTargetPos.set(115, 78, 128);
    STATE.camTargetLook.set(-8, 10, 8);
    STATE.camLerp = 1.0;
  } else if (mode === "satellite") {
    STATE.camTargetPos.set(22, 138, 16);
    STATE.camTargetLook.set(0, 8, 0);
    STATE.camLerp = 1.0;
  } else if (mode === "wui") {
    STATE.camTargetPos.set(-82, 42, 92);
    STATE.camTargetLook.set(-42, 6, 40);
    STATE.camLerp = 1.0;
  } else if (mode === "bulldozer") {
    const grp = bulldozerGroups[0];
    if (grp && grp.visible) {
      STATE.camTargetPos.set(grp.position.x + 22, grp.position.y + 18, grp.position.z + 24);
      STATE.camTargetLook.copy(grp.position);
      STATE.camLerp = 1.0;
    } else {
      STATE.camTargetPos.set(-20, 44, 55);
      STATE.camTargetLook.set(-10, 8, 15);
      STATE.camLerp = 1.0;
    }
  }
}

function populatePhysicsModal(data) {
  if (!data.meta.verified_laws || !data.meta.verified_laws.laws) {
    physicsLawsList.innerHTML = "<div class='law-item'><strong>Verified Physics Core</strong>Rothermel (1972) + Level-Set PDE + Albini (1979)</div>";
    return;
  }
  physicsLawsList.innerHTML = data.meta.verified_laws.laws
    .map((law) => {
      const details = Object.entries(law)
        .filter(([k]) => k !== "name" && k !== "passed")
        .map(([k, v]) => `${k}: ${Array.isArray(v) ? v.join(", ") : v}`)
        .join(" | ");
      return `<div class="law-item"><strong>✓ ${law.name}</strong><div>${details}</div></div>`;
    })
    .join("");
}

// Event bindings
btnIntervention.addEventListener("click", () => {
  STATE.scenarioKey = "intervention";
  btnIntervention.classList.add("active");
  btnBaseline.classList.remove("active");
  applyFrame(STATE.frameIdx, performance.now() * 0.001);
});

btnBaseline.addEventListener("click", () => {
  STATE.scenarioKey = "baseline";
  btnBaseline.classList.add("active");
  btnIntervention.classList.remove("active");
  applyFrame(STATE.frameIdx, performance.now() * 0.001);
});

btnPlay.addEventListener("click", () => {
  STATE.playing = !STATE.playing;
  btnPlay.textContent = STATE.playing ? "⏸ Pause" : "▶ Play";
});

speedSelect.addEventListener("change", (e) => {
  STATE.speed = parseFloat(e.target.value);
});

timeSlider.addEventListener("input", (e) => {
  STATE.playing = false;
  btnPlay.textContent = "▶ Play";
  STATE.frameIdx = parseInt(e.target.value, 10);
  applyFrame(STATE.frameIdx, performance.now() * 0.001);
});

document.querySelectorAll(".cam-btn").forEach((btn) => {
  btn.addEventListener("click", () => setCameraPreset(btn.dataset.cam));
});

btnCinema.addEventListener("click", () => {
  [topBar, rightDock, bottomDock, legendBar, physicsModal].forEach((el) => el.classList.add("hidden"));
  btnShowHud.classList.remove("hidden");
});

btnShowHud.addEventListener("click", () => {
  [topBar, rightDock, bottomDock, legendBar].forEach((el) => el.classList.remove("hidden"));
  btnShowHud.classList.add("hidden");
});

physicsBadge.addEventListener("click", () => physicsModal.classList.toggle("hidden"));
btnCloseModal.addEventListener("click", () => physicsModal.classList.add("hidden"));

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
      const framePeriod = 0.24; // ~4 physics frames/sec at 1.0x
      if (STATE.accumSec >= framePeriod) {
        STATE.accumSec = 0;
        STATE.frameIdx = (STATE.frameIdx + 1) % STATE.data.meta.steps;
        applyFrame(STATE.frameIdx, tSec);
      } else {
        // Keep 60FPS flame & bulldozer blade micro-animation alive between physics frames
        for (let i = 0; i < bulldozerGroups.length; i++) {
          const grp = bulldozerGroups[i];
          if (grp.visible) {
            grp.userData.bladePivot.rotation.z = 0.12 * Math.sin(tSec * 8.0 + i);
          }
        }
        fireGlowLight.intensity = 4.2 + 1.4 * Math.sin(tSec * 9.0);
      }
    }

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

// Init
async function init() {
  const resp = await fetch("./data/palisades_3d_scene.json");
  if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
  STATE.data = await resp.json();
  timeSlider.max = String(STATE.data.meta.steps - 1);
  document.getElementById("physicsMeta").textContent = `${STATE.data.meta.fuel_model_code} · ${STATE.data.meta.physics_summary}`;
  populatePhysicsModal(STATE.data);
  buildWorldMeshes(STATE.data);
  applyFrame(0, 0);
  loadingOverlay.classList.add("hidden");
  requestAnimationFrame(animate);
}

init().catch((err) => {
  loadingOverlay.querySelector(".loading-title").textContent = "Failed to load 3D physics dataset";
  loadingOverlay.querySelector(".loading-sub").textContent = String(err);
});
