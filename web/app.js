/**
 * app.js — ECHOFORM 3D Acoustic Room Mesh Renderer & Web Audio Capture
 *
 * Uses Three.js to turn detected sonar echoes into a cinematic, rotatable
 * glowing wireframe room silhouette — illuminated live by an expanding
 * acoustic shockwave ring when the user hits SCAN.
 */

import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { generatePulse, analyzeRecording, buildSampleRoom, mergeMultiScanResults } from "./dsp.js";

// --- DOM refs ---
const host = document.getElementById("canvas-host");
const labelsLayer = document.getElementById("labels-layer");
const modePill = document.getElementById("mode-pill");
const metricsLine = document.getElementById("metrics-line");
const introOverlay = document.getElementById("intro-overlay");
const toastEl = document.getElementById("toast");

const btnScan = document.getElementById("btn-scan");
const btn3D = document.getElementById("btn-view-3d");
const btnTop = document.getElementById("btn-view-top");
const btnDemo = document.getElementById("btn-demo");
const btnLive = document.getElementById("btn-live");
const btnSettings = document.getElementById("btn-settings");
const settingsPanel = document.getElementById("settings");

// Settings controls
const optPings = document.getElementById("opt-pings");
const optMode = document.getElementById("opt-mode");
const optFStart = document.getElementById("opt-fstart");
const optDur = document.getElementById("opt-dur");
const optGain = document.getElementById("opt-gain");
const optSens = document.getElementById("opt-sens");
const optSpace = document.getElementById("opt-space");

function updateSettingLabels() {
  const f0 = Number(optFStart.value);
  const f1 = Math.min(20000, f0 + 4000);
  document.getElementById("lbl-band").textContent = `${(f0 / 1000).toFixed(0)}–${(f1 / 1000).toFixed(0)} kHz`;
  document.getElementById("lbl-dur").textContent = `${optDur.value} ms`;
  document.getElementById("lbl-gain").textContent = Number(optGain.value).toFixed(2);
  document.getElementById("lbl-sens").textContent = Number(optSens.value).toFixed(2);
  document.getElementById("lbl-space").textContent = `${Number(optSpace.value).toFixed(1)} cm`;
}
[optFStart, optDur, optGain, optSens, optSpace].forEach((el) => el.addEventListener("input", updateSettingLabels));
updateSettingLabels();

let toastTimer = null;
function showToast(msg, isError = false) {
  toastEl.textContent = msg;
  toastEl.classList.toggle("err", isError);
  toastEl.classList.add("show");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => toastEl.classList.remove("show"), 3200);
}

// --- Three.js scene setup ---
const scene = new THREE.Scene();
scene.background = new THREE.Color(0x02060c);
scene.fog = new THREE.FogExp2(0x02060c, 0.14);

const camera = new THREE.PerspectiveCamera(50, window.innerWidth / window.innerHeight, 0.05, 40);
camera.position.set(0, 2.35, 2.55);

const renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: "high-performance" });
renderer.setSize(window.innerWidth, window.innerHeight);
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
host.appendChild(renderer.domElement);

const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.dampingFactor = 0.06;
controls.target.set(0, 0.45, -1.9);
controls.maxPolarAngle = Math.PI * 0.48;
controls.minDistance = 1.2;
controls.maxDistance = 11.0;
controls.update();

// Camera preset transition state
let camTransition = null;
function transitionCamera(pos, target) {
  camTransition = {
    startPos: camera.position.clone(),
    endPos: new THREE.Vector3(...pos),
    startTarget: controls.target.clone(),
    endTarget: new THREE.Vector3(...target),
    t: 0,
  };
}

// --- Static architectural sonar stage ---
const gridGroup = new THREE.Group();
scene.add(gridGroup);

// Faint polar sonar floor rings
const MAX_RANGE = 4.5;
for (let r = 1; r <= 4; r++) {
  const pts = [];
  for (let i = 0; i <= 96; i++) {
    const a = -Math.PI * 0.48 + (i / 96) * Math.PI * 0.96;
    pts.push(new THREE.Vector3(r * Math.sin(a), 0.002, -r * Math.cos(a)));
  }
  const geo = new THREE.BufferGeometry().setFromPoints(pts);
  const mat = new THREE.LineBasicMaterial({
    color: 0x0e4d6e,
    transparent: true,
    opacity: 0.45 - r * 0.06,
  });
  gridGroup.add(new THREE.Line(geo, mat));
}

// Radial degree spokes
for (const deg of [-60, -30, 0, 30, 60]) {
  const a = (deg * Math.PI) / 180;
  const geo = new THREE.BufferGeometry().setFromPoints([
    new THREE.Vector3(0, 0.002, 0),
    new THREE.Vector3(MAX_RANGE * Math.sin(a), 0.002, -MAX_RANGE * Math.cos(a)),
  ]);
  const mat = new THREE.LineBasicMaterial({ color: 0x0a324a, transparent: true, opacity: 0.4 });
  gridGroup.add(new THREE.Line(geo, mat));
}

// Subtle fading Cartesian floor grid
const floorGrid = new THREE.GridHelper(12, 24, 0x0c3c57, 0x072133);
floorGrid.position.set(0, -0.002, -2.0);
floorGrid.material.transparent = true;
floorGrid.material.opacity = 0.45;
gridGroup.add(floorGrid);

// Laptop emitter beacon at origin
const beaconGeo = new THREE.ConeGeometry(0.11, 0.14, 4);
beaconGeo.rotateX(-Math.PI / 2);
beaconGeo.rotateZ(Math.PI / 4);
const beaconMat = new THREE.MeshBasicMaterial({ color: 0xffffff, wireframe: true });
const beacon = new THREE.Mesh(beaconGeo, beaconMat);
beacon.position.set(0, 0.05, 0);
scene.add(beacon);

const beaconGlow = new THREE.Mesh(
  new THREE.RingGeometry(0.06, 0.14, 32),
  new THREE.MeshBasicMaterial({
    color: 0x00e8ff,
    side: THREE.DoubleSide,
    transparent: true,
    opacity: 0.85,
  })
);
beaconGlow.rotation.x = -Math.PI / 2;
beaconGlow.position.set(0, 0.005, 0);
scene.add(beaconGlow);

// Expanding sonar shockwave rings
const shockwaveRings = [];
for (let i = 0; i < 2; i++) {
  const geo = new THREE.RingGeometry(0.95, 1.0, 96, 1, Math.PI * 0.04, Math.PI * 0.92);
  const mat = new THREE.MeshBasicMaterial({
    color: i === 0 ? 0x00f0ff : 0x38ffb8,
    side: THREE.DoubleSide,
    transparent: true,
    opacity: 0.0,
    blending: THREE.AdditiveBlending,
    depthWrite: false,
  });
  const mesh = new THREE.Mesh(geo, mat);
  mesh.rotation.x = -Math.PI / 2;
  mesh.rotation.z = 0; // sweeps forward along -Z
  mesh.position.set(0, 0.015 + i * 0.02, 0);
  scene.add(mesh);
  shockwaveRings.push({ mesh, mat, active: false, radius: 0.1, delay: i * 0.16, elapsed: 0 });
}

function triggerShockwave() {
  shockwaveRings.forEach((r, idx) => {
    r.active = true;
    r.radius = 0.08;
    r.elapsed = -idx * 0.14;
    r.mat.opacity = 0.0;
  });
}

// --- Dynamic reconstructed 3D room group ---
const roomGroup = new THREE.Group();
scene.add(roomGroup);

let activeEchoLabels = [];
let scanWaveRadius = 99; // controls reveal sweep as shockwave passes

function clearRoom() {
  while (roomGroup.children.length > 0) {
    const obj = roomGroup.children[0];
    roomGroup.remove(obj);
    if (obj.geometry) obj.geometry.dispose();
    if (obj.material) {
      if (Array.isArray(obj.material)) obj.material.forEach((m) => m.dispose());
      else obj.material.dispose();
    }
  }
  labelsLayer.innerHTML = "";
  activeEchoLabels = [];
}

/**
 * Reconstruct a glowing 3D curved acoustic wall mesh, horizontal contour
 * scanlines, vertical pillars, and floor footprint from detected echoes.
 */
function renderAcousticRoom(result, animateReveal = true) {
  clearRoom();
  introOverlay.classList.add("hidden");

  const { echoes, isStereo, t0Ms, isDemo } = result;
  if (!echoes || echoes.length === 0) {
    showToast("No echoes detected above threshold — lower sensitivity or turn volume up.", true);
    return;
  }

  // Update status pills & metrics
  if (isDemo) {
    modePill.textContent = "SAMPLE ROOM (DEMO)";
    modePill.className = "pill demo";
  } else if (isStereo) {
    modePill.textContent = "STEREO 2D ITD";
    modePill.className = "pill stereo";
  } else {
    modePill.textContent = "MONO RANGE";
    modePill.className = "pill";
  }
  metricsLine.textContent = isDemo
    ? `Sample acoustic silhouette · ${echoes.length} surfaces`
    : `${echoes.length} surfaces mapped · nearest ${(echoes[0].rangeM * 100).toFixed(0)} cm · t0 ${t0Ms.toFixed(0)} ms`;

  // Sort by angle left-to-right to form a continuous room wall silhouette
  const sorted = isStereo
    ? [...echoes].sort((a, b) => a.angleDeg - b.angleDeg)
    : (() => {
        // Mono fallback: build a graceful semicircle wall at the strongest detected distance
        const bestR = echoes[0].rangeM;
        const pts = [];
        for (let i = -8; i <= 8; i++) {
          const ang = i * 8;
          const rad = (ang * Math.PI) / 180;
          pts.push({
            x: bestR * Math.sin(rad),
            y: bestR * Math.cos(rad),
            rangeM: bestR,
            angleDeg: ang,
            strength: 0.78,
            confidence: 0.6,
          });
        }
        return pts;
      })();

  // Cluster spatially nearby echoes so we NEVER connect a close object
  // (e.g. 1.2 m chair) to a distant wall (4.0 m) with a fake diagonal curtain.
  const WALL_LINK_DIST = 1.25;
  const WALL_HEIGHT = 0.95; // clean uniform architectural wall height

  function buildWallSegment(clusterPts) {
    const ordered = [...clusterPts].sort((a, b) => a.angleDeg - b.angleDeg);
    const controlPts = ordered.map((e) => new THREE.Vector3(e.x, 0, -e.y));
    const curve = new THREE.CatmullRomCurve3(controlPts, false, "catmullrom", 0.35);
    const segs = Math.max(16, ordered.length * 10);
    const heightSegs = 6;
    const curvePts = curve.getPoints(segs);
    const avgStrength = ordered.reduce((s, p) => s + p.strength, 0) / ordered.length;

    const positions = [];
    const colors = [];
    const indices = [];
    const cBot = new THREE.Color(0x00a8ff);
    const cTop = new THREE.Color(0x38ffb8);

    for (let i = 0; i <= segs; i++) {
      const p = curvePts[i];
      for (let j = 0; j <= heightSegs; j++) {
        const v = j / heightSegs;
        positions.push(p.x, v * WALL_HEIGHT, p.z);
        const col = cBot.clone().lerp(cTop, v * 0.8);
        const fade = (0.55 + 0.45 * avgStrength) * (1.0 - 0.32 * v * v);
        colors.push(col.r * fade, col.g * fade, col.b * fade);
      }
    }

    const stride = heightSegs + 1;
    for (let i = 0; i < segs; i++) {
      for (let j = 0; j < heightSegs; j++) {
        const a = i * stride + j;
        const b = (i + 1) * stride + j;
        const c = (i + 1) * stride + (j + 1);
        const d = i * stride + (j + 1);
        indices.push(a, b, d, b, c, d);
      }
    }

    const wallGeo = new THREE.BufferGeometry();
    wallGeo.setAttribute("position", new THREE.Float32BufferAttribute(positions, 3));
    wallGeo.setAttribute("color", new THREE.Float32BufferAttribute(colors, 3));
    wallGeo.setIndex(indices);

    roomGroup.add(
      new THREE.Mesh(
        wallGeo,
        new THREE.MeshBasicMaterial({
          vertexColors: true,
          transparent: true,
          opacity: 0.14 + 0.1 * avgStrength,
          side: THREE.DoubleSide,
          blending: THREE.AdditiveBlending,
          depthWrite: false,
        })
      )
    );
    roomGroup.add(
      new THREE.Mesh(
        wallGeo,
        new THREE.MeshBasicMaterial({
          color: 0x00e8ff,
          wireframe: true,
          transparent: true,
          opacity: 0.34 + 0.18 * avgStrength,
          blending: THREE.AdditiveBlending,
          depthWrite: false,
        })
      )
    );

    [0.02, 0.35, 0.68, 1.0].forEach((lv, idx, arr) => {
      const lPts = curvePts.map((p) => new THREE.Vector3(p.x, lv * WALL_HEIGHT, p.z));
      roomGroup.add(
        new THREE.Line(
          new THREE.BufferGeometry().setFromPoints(lPts),
          new THREE.LineBasicMaterial({
            color: idx === 0 ? 0x00f0ff : idx === arr.length - 1 ? 0x6cffcc : 0x1ac8ff,
            transparent: true,
            opacity: idx === 0 ? 0.92 : idx === arr.length - 1 ? 0.72 : 0.32,
            blending: THREE.AdditiveBlending,
          })
        )
      );
    });
  }

  function buildIsolatedObject(e) {
    // Draw a crisp curved acoustic shield tangent to the laptop's line of sight.
    const halfSpanM = 0.22 + 0.18 * e.strength;
    const rad = Math.atan2(e.x, e.y);
    const tx = Math.cos(rad);
    const tz = Math.sin(rad);
    const p1 = { x: e.x - tx * halfSpanM, y: e.y + tz * halfSpanM, angleDeg: e.angleDeg - 1, strength: e.strength };
    const p2 = { x: e.x + tx * halfSpanM, y: e.y - tz * halfSpanM, angleDeg: e.angleDeg + 1, strength: e.strength };
    buildWallSegment([p1, p2]);
  }

  // Group echoes into connected walls vs isolated objects
  const visited = new Array(sorted.length).fill(false);
  const clusters = [];
  for (let i = 0; i < sorted.length; i++) {
    if (visited[i]) continue;
    const comp = [sorted[i]];
    visited[i] = true;
    const queue = [sorted[i]];
    while (queue.length > 0) {
      const cur = queue.shift();
      for (let j = 0; j < sorted.length; j++) {
        if (visited[j]) continue;
        const d = Math.hypot(cur.x - sorted[j].x, cur.y - sorted[j].y);
        if (d <= WALL_LINK_DIST) {
          visited[j] = true;
          comp.push(sorted[j]);
          queue.push(sorted[j]);
        }
      }
    }
    clusters.push(comp);
  }

  for (const comp of clusters) {
    if (comp.length >= 2) buildWallSegment(comp);
    else buildIsolatedObject(comp[0]);
  }

  // 3. Individual echo pillars + bright core nodes + faint sightlines
  echoes.forEach((e) => {
    const h = WALL_HEIGHT;
    const z = -e.y;

    // Vertical luminous rib
    const ribGeo = new THREE.BufferGeometry().setFromPoints([
      new THREE.Vector3(e.x, 0, z),
      new THREE.Vector3(e.x, h, z),
    ]);
    const ribMat = new THREE.LineBasicMaterial({
      color: 0x9cfaff,
      transparent: true,
      opacity: 0.25 + 0.55 * e.strength,
      blending: THREE.AdditiveBlending,
    });
    const rib = new THREE.Line(ribGeo, ribMat);
    rib.userData.rangeM = e.rangeM;
    roomGroup.add(rib);

    // Glowing node at surface top + base
    const nodeGeo = new THREE.SphereGeometry(0.032 + 0.026 * e.strength, 12, 12);
    const nodeMat = new THREE.MeshBasicMaterial({
      color: 0xe6ffff,
      transparent: true,
      opacity: 0.95,
    });
    const node = new THREE.Mesh(nodeGeo, nodeMat);
    node.position.set(e.x, h, z);
    node.userData.rangeM = e.rangeM;
    roomGroup.add(node);

    // Soft halo ring on the floor directly beneath each detected object
    const footGeo = new THREE.RingGeometry(0.04, 0.14 + 0.14 * e.strength, 24);
    const footMat = new THREE.MeshBasicMaterial({
      color: 0x00e8ff,
      side: THREE.DoubleSide,
      transparent: true,
      opacity: 0.32 + 0.35 * e.strength,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    });
    const foot = new THREE.Mesh(footGeo, footMat);
    foot.rotation.x = -Math.PI / 2;
    foot.position.set(e.x, 0.008, z);
    foot.userData.rangeM = e.rangeM;
    roomGroup.add(foot);

    // Faint floor ray connecting laptop to echo
    const rayGeo = new THREE.BufferGeometry().setFromPoints([
      new THREE.Vector3(0, 0.01, 0),
      new THREE.Vector3(e.x, 0.01, z),
    ]);
    const rayMat = new THREE.LineBasicMaterial({
      color: 0x00c8ff,
      transparent: true,
      opacity: 0.14,
      blending: THREE.AdditiveBlending,
    });
    roomGroup.add(new THREE.Line(rayGeo, rayMat));
  });

  // 4. Clean floating distance callouts for up to 6 strongest separated echoes
  const labelCandidates = [...echoes].sort((a, b) => b.strength - a.strength);
  const pickedLabels = [];
  for (const e of labelCandidates) {
    if (pickedLabels.length >= 6) break;
    const tooClose = pickedLabels.some((p) => Math.hypot(p.x - e.x, p.y - e.y) < 0.75);
    if (!tooClose) pickedLabels.push(e);
  }

  pickedLabels.forEach((e) => {
    const el = document.createElement("div");
    el.className = "echo-label";
    el.textContent = `${e.rangeM.toFixed(1)} m`;
    labelsLayer.appendChild(el);
    activeEchoLabels.push({
      el,
      pos: new THREE.Vector3(e.x, 1.08, -e.y),
      rangeM: e.rangeM,
    });
  });

  if (animateReveal) {
    scanWaveRadius = 0.1;
    triggerShockwave();
  } else {
    scanWaveRadius = 99;
  }
}

// --- Web Audio Single-Shot Stereo Capture ---
let audioCtx = null;
let micStream = null;

async function ensureMicStream() {
  if (micStream && micStream.active) return micStream;
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    throw new Error("This browser does not support microphone capture. Try Chrome or Edge over localhost/HTTPS.");
  }
  micStream = await navigator.mediaDevices.getUserMedia({
    audio: {
      channelCount: { ideal: 2 },
      echoCancellation: false,
      noiseSuppression: false,
      autoGainControl: false,
    },
  });
  return micStream;
}

async function performSingleScan() {
  const fStart = Number(optFStart.value);
  const fEnd = Math.min(20000, fStart + 4000);
  const durationSec = Number(optDur.value) / 1000.0;
  const gain = Number(optGain.value);
  const mode = optMode.value;
  const sensitivity = Number(optSens.value);
  const micSpacingM = Number(optSpace.value) / 100.0;
  const recordSec = 0.75;

  const stream = await ensureMicStream();
  if (!audioCtx) {
    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    audioCtx = new AudioCtx();
  }
  if (audioCtx.state === "suspended") await audioCtx.resume();

  const sampleRate = audioCtx.sampleRate;
  const pulse = generatePulse({
    fStart,
    fEnd,
    durationSec,
    sampleRate,
    mode,
    gain,
    tukeyAlpha: 0.5,
  });

  // Record stereo raw PCM frames via ScriptProcessorNode (universally supported
  // across Chrome, Edge, Firefox, Safari without requiring a separate worker file).
  const source = audioCtx.createMediaStreamSource(stream);
  const inputChannels = Math.min(2, Math.max(1, source.channelCount || 2));
  const bufferSize = 2048;
  const recorder = audioCtx.createScriptProcessor(bufferSize, inputChannels, 1);
  const muteGain = audioCtx.createGain();
  muteGain.gain.value = 0.0;

  const targetSamples = Math.ceil(recordSec * sampleRate);
  const leftChunks = [];
  const rightChunks = [];
  let captured = 0;

  const captureDone = new Promise((resolve) => {
    recorder.onaudioprocess = (ev) => {
      if (captured >= targetSamples) return;
      const inL = ev.inputBuffer.getChannelData(0);
      const inR = ev.inputBuffer.numberOfChannels >= 2 ? ev.inputBuffer.getChannelData(1) : null;
      leftChunks.push(new Float32Array(inL));
      if (inR) rightChunks.push(new Float32Array(inR));
      captured += inL.length;
      if (captured >= targetSamples) {
        recorder.disconnect();
        source.disconnect();
        muteGain.disconnect();
        resolve();
      }
    };
  });

  source.connect(recorder);
  recorder.connect(muteGain);
  muteGain.connect(audioCtx.destination);

  // Trigger visual shockwave & emit ONE soft swoosh
  triggerShockwave();
  const playBuf = audioCtx.createBuffer(1, pulse.length, sampleRate);
  playBuf.copyToChannel(pulse, 0);
  const playSrc = audioCtx.createBufferSource();
  playSrc.buffer = playBuf;
  playSrc.connect(audioCtx.destination);
  playSrc.start(audioCtx.currentTime + 0.04);

  await captureDone;

  // Flatten chunks
  const recLeft = new Float32Array(captured);
  let off = 0;
  for (const ch of leftChunks) {
    recLeft.set(ch, off);
    off += ch.length;
  }
  let recRight = null;
  if (rightChunks.length === leftChunks.length) {
    recRight = new Float32Array(captured);
    off = 0;
    for (const ch of rightChunks) {
      recRight.set(ch, off);
      off += ch.length;
    }
  }

  return analyzeRecording({
    emitted: pulse,
    recLeft,
    recRight,
    sampleRate,
    fStart,
    fEnd,
    minRangeM: 0.5,
    maxRangeM: MAX_RANGE,
    sensitivity,
    micSpacingM,
  });
}

// --- Button Handlers ---
let scanning = false;
let liveTimer = null;

async function handleScan() {
  if (scanning) return;
  scanning = true;
  btnScan.disabled = true;
  const pings = Number(optPings ? optPings.value : 1);
  try {
    const results = [];
    for (let i = 0; i < pings; i++) {
      btnScan.textContent = pings > 1 ? `SCAN ${i + 1}/${pings}…` : "SCANNING…";
      results.push(await performSingleScan());
      if (i < pings - 1) await new Promise((r) => setTimeout(r, 120));
    }
    const merged = pings > 1 ? mergeMultiScanResults(results) : results[0];
    renderAcousticRoom(merged, true);
  } catch (err) {
    console.error(err);
    showToast(err.message || "Scan failed — check mic permission.", true);
  } finally {
    scanning = false;
    btnScan.disabled = false;
    btnScan.textContent = "SCAN";
  }
}

btnScan.addEventListener("click", handleScan);

btn3D.addEventListener("click", () => {
  btn3D.classList.add("active");
  btnTop.classList.remove("active");
  transitionCamera([0, 2.35, 2.55], [0, 0.45, -1.9]);
});

btnTop.addEventListener("click", () => {
  btnTop.classList.add("active");
  btn3D.classList.remove("active");
  transitionCamera([0, 7.6, 0.01], [0, 0, -2.0]);
});

btnDemo.addEventListener("click", () => {
  const sample = buildSampleRoom();
  renderAcousticRoom(sample, true);
  showToast("Showing sample 3D acoustic room (no mic used).");
});

btnLive.addEventListener("click", () => {
  const active = btnLive.classList.toggle("active");
  if (active) {
    showToast("Live mode ON — scanning every 1.6s.");
    handleScan();
    liveTimer = setInterval(handleScan, 1600);
  } else {
    clearInterval(liveTimer);
    liveTimer = null;
    showToast("Live mode OFF — single-shot scan.");
  }
});

btnSettings.addEventListener("click", () => {
  settingsPanel.classList.toggle("open");
});

window.addEventListener("resize", () => {
  camera.aspect = window.innerWidth / window.innerHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(window.innerWidth, window.innerHeight);
});

// --- Animation Loop ---
const clock = new THREE.Clock();
const projVec = new THREE.Vector3();

function animate() {
  requestAnimationFrame(animate);
  const dt = Math.min(0.05, clock.getDelta());
  const elapsed = clock.getElapsedTime();

  // Subtle idle breathing on the laptop emitter beacon
  const pulseScale = 1.0 + 0.14 * Math.sin(elapsed * 2.8);
  beaconGlow.scale.set(pulseScale, pulseScale, 1);

  // Smooth camera transitions between 3D and Top views
  if (camTransition) {
    camTransition.t = Math.min(1, camTransition.t + dt * 1.9);
    const k = 1 - Math.pow(1 - camTransition.t, 3);
    camera.position.lerpVectors(camTransition.startPos, camTransition.endPos, k);
    controls.target.lerpVectors(camTransition.startTarget, camTransition.endTarget, k);
    if (camTransition.t >= 1) camTransition = null;
  }

  // Expanding sonar shockwave rings
  shockwaveRings.forEach((r) => {
    if (!r.active) return;
    r.elapsed += dt;
    if (r.elapsed < 0) return;
    const progress = r.elapsed / 1.15;
    if (progress >= 1) {
      r.active = false;
      r.mat.opacity = 0;
      return;
    }
    const rad = 0.08 + progress * (MAX_RANGE + 0.8);
    r.mesh.scale.set(rad, rad, 1);
    r.mat.opacity = (1 - progress) * 0.75;
    scanWaveRadius = Math.max(scanWaveRadius, rad);
  });

  // Update projected floating distance labels
  const w = window.innerWidth;
  const h = window.innerHeight;
  for (const item of activeEchoLabels) {
    projVec.copy(item.pos).project(camera);
    const visible = projVec.z < 1 && projVec.x > -1 && projVec.x < 1 && projVec.y > -1 && projVec.y < 1;
    item.el.style.opacity = visible ? "0.92" : "0";
    if (visible) {
      item.el.style.left = `${(projVec.x * 0.5 + 0.5) * w}px`;
      item.el.style.top = `${(-projVec.y * 0.5 + 0.5) * h}px`;
    }
  }

  controls.update();
  renderer.render(scene, camera);
}

animate();
