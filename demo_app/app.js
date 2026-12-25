/* AstroCompile — Research Product Website & Zero-Backend Interactive 3D Planetary Lab (ES Module)
 * - Research Product Landing Page (Hero Cinema Theater, NASA vs Cycles Swipe, 4-Pillar Pipeline,
 *   Dual-Rover Mars & Artemis III Lunar Benchmarks, BibTeX Citation, Dual License)
 * - Full-Horizon 3D Planetary World Lab (Stitched 1.5km Mars / 5km Moon terrain, GLSL Rayleigh+Mie
 *   Martian sky & starry Lunar vacuum sky with rising Earth, 0.25m Hapke SfS PBR maps, NASA 3D GLB
 *   rovers, Voronoi fractured rocks + cobble scatter, 708h Lunar synodic sun scrubber)
 * - Zero-Backend Client-Side Bekker-Wong / Janosi-Hanamoto Counterfactual Engine (1:1 server.py parity)
 */

import * as THREE from "three";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { DRACOLoader } from "three/addons/loaders/DRACOLoader.js";
import { computeBekkerJanosiCounterfactual } from "./counterfactual_engine.js";

const bustUrl = (u) => {
  if (!u) return "";
  if (u.startsWith("./") || u.startsWith("http://") || u.startsWith("https://") || u.startsWith("/")) {
    return u;
  }
  return `./${u}`;
};

const SOIL_COLORS = {
  exposed_bedrock: 0x64748b,
  fractured_pavement: 0x94a3b8,
  cohesive_regolith: 0xc97a4b,
  loose_aeolian_sand: 0xeab308,
  tar_megaripple: 0xf97316,
  dust_mantled_slope: 0xd99b66,
  lunar_highland_regolith: 0xa1a1aa,
};

const ARM_SHORT_LABELS = {
  baseline_bare: "Bare DTM",
  baseline_naive_cv: "Static CV",
  local_vlm_base: "Base VLM",
  local_vlm_evolved: "AstroCompile",
  teacher: "Frontier Teacher",
};

const ARM_BADGE_META = {
  baseline_bare: { text: "Bare DTM", cls: "accent-slate" },
  baseline_naive_cv: { text: "Static CV", cls: "accent-slate" },
  local_vlm_base: { text: "Base VLM (35B)", cls: "accent-cyan" },
  local_vlm_evolved: { text: "AstroCompile (Local 35B)", cls: "accent" },
  teacher: { text: "Frontier Teacher", cls: "accent-amber" },
};

const HERO_VIDEOS = {
  mars: {
    url: "./showcase_data/media/mars_jezero_cinema_flythrough.mp4",
    poster: "./showcase_data/assets/seg_03/cycles_hero.png",
    spec: "Cycles OptiX 1080p · 0.25m SfS",
    caption: "Jezero Steep Delta (Sol 698) — 1.5 km CTX horizon + 0.25 m Hapke SfS + Perseverance",
    siteKey: "seg_03",
  },
  moon: {
    url: "./showcase_data/media/lunar_shackleton_cinema_flythrough.mp4",
    poster: "./showcase_data/assets/lunar_shackleton/cycles_hero.png",
    spec: "Cycles OptiX 1080p · 1.18° Grazing Sun",
    caption: "Artemis III Shackleton Ridge (89.5°S) — 1 km LROC + 5 km LOLA skirt + 708h Sun + VIPER",
    siteKey: "lunar_shackleton",
  },
};

const LANDING_SWIPE_PRESETS = {
  seg_03: {
    real: "./showcase_data/assets/seg_03/real_navcam.png",
    sim: "./showcase_data/assets/seg_03/cycles_navcam.png",
    leftLabel: "Real NASA Perseverance Navcam (Sol 698)",
    rightLabel: "AstroCompile Cycles OptiX Render (0.25m SfS)",
    caption: "Matched CAHVORE stereo camera geometry on Jezero Steep Delta (+21.7° slope; Pitch r=0.863, Roll r=0.945 vs. NASA PDS4 IMU).",
  },
  seg_02: {
    real: "./showcase_data/assets/seg_02/real_navcam.png",
    sim: "./showcase_data/assets/seg_02/cycles_navcam.png",
    leftLabel: "Real NASA Perseverance Navcam (Sol 202)",
    rightLabel: "AstroCompile Cycles OptiX Render (TAR Field)",
    caption: "South Séítah Transverse Aeolian Ridges (6.44 m ripple wavelength recovered via 2D FFT & 0.25 m Hapke SfS).",
  },
  gale_curiosity: {
    real: "./showcase_data/assets/gale_curiosity/real_navcam.png",
    sim: "./showcase_data/assets/gale_curiosity/cycles_hero.png",
    leftLabel: "Real NASA MSL Curiosity Navcam (Sol 528)",
    rightLabel: "AstroCompile Zero-Shot Cycles Scene (3,700 km Transfer)",
    caption: "Dingo Gap sand ripple crossing in Gale Crater — compiled zero-shot with frozen Jezero skills + THEMIS TI 491.",
  },
  lunar_shackleton: {
    real: "./showcase_data/assets/lunar_shackleton/lroc_ortho.png",
    sim: "./showcase_data/assets/lunar_shackleton/cycles_hero.png",
    leftLabel: "Real NASA LROC NAC Orbital Reference (89.5°S)",
    rightLabel: "AstroCompile Cycles VIPER Scene (1.18° Grazing Sun)",
    caption: "Shackleton-de Gerlache Connecting Ridge — 221.25M-ray 708 h illumination & Diviner-validated thermal environment (6.90 K MAE).",
  },
};

const STATE = {
  view: "overview",
  leftTab: "navcam",
  threeReady: false,
  labBooted: false,
  manifest: null,
  siteCache: {},
  textureCache: {},
  glbCache: {},
  glbInflight: {},
  rockGeos: null,
  site: null,
  armKey: null,
  ablationMode: "blind",
  overlayMode: "photo",
  camMode: "orbital",
  playing: false,
  sunPlaying: false,
  lunarHour: 0,
  progress: 0.0,
  cfCurve: [],
  cfStats: null,
  showBoulders: true,
  showTracks: true,
  // Three.js scene objects
  renderer: null,
  scene: null,
  camera: null,
  gltfLoader: null,
  textureLoader: null,
  raycaster: null,
  resizeObserver: null,
  skyGroup: null,
  skyUniforms: null,
  terrainGroup: null,
  coreTerrainMat: null,
  sunLight: null,
  boulderClickables: [],
  roverAnchor: null,
  ingenuityAnchor: null,
  // Smooth damped camera state
  camTheta: 0.76,
  camPhi: 0.96,
  camDist: 108,
  camTarget: new THREE.Vector3(0, 0, 0),
  desiredPos: new THREE.Vector3(60, 45, 70),
  desiredLook: new THREE.Vector3(0, 0, 0),
  dragging: false,
  dragStart: [0, 0],
};

function $(id) {
  return document.getElementById(id);
}

let toastTimer = null;
function showToast(msg) {
  const el = $("toast");
  if (!el) return;
  el.textContent = msg;
  el.hidden = false;
  if (toastTimer) clearTimeout(toastTimer);
  toastTimer = setTimeout(() => {
    el.hidden = true;
  }, 2400);
}

function copyBibTeX() {
  const pre = $("bibtexCode");
  const text = pre ? pre.textContent.trim() : "";
  if (!text) return;
  if (navigator.clipboard && navigator.clipboard.writeText) {
    navigator.clipboard
      .writeText(text)
      .then(() => showToast("BibTeX copied to clipboard"))
      .catch(() => fallbackCopy(text));
  } else {
    fallbackCopy(text);
  }
}

function fallbackCopy(text) {
  const ta = document.createElement("textarea");
  ta.value = text;
  ta.style.position = "fixed";
  ta.style.opacity = "0";
  document.body.appendChild(ta);
  ta.select();
  try {
    document.execCommand("copy");
    showToast("BibTeX copied to clipboard");
  } catch {
    showToast("Select and copy BibTeX below");
  }
  document.body.removeChild(ta);
}

/* Deterministic PRNG for reproducible Voronoi rock facets & Golombek cobble scatter */
function mulberry32(seed) {
  let a = seed >>> 0;
  return function () {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function pointInPoly(x, y, poly) {
  let inside = false;
  for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
    const xi = poly[i][0], yi = poly[i][1];
    const xj = poly[j][0], yj = poly[j][1];
    const intersect = ((yi > y) !== (yj > y)) && (x < ((xj - xi) * (y - yi)) / (yj - yi + 1e-12) + xi);
    if (intersect) inside = !inside;
  }
  return inside;
}

function sampleGrid(grid, x, y, sx, sy) {
  const n = grid.length;
  const col = Math.max(0, Math.min(n - 1, ((x + 0.5 * sx) / sx) * (n - 1)));
  const row = Math.max(0, Math.min(n - 1, ((0.5 * sy - y) / sy) * (n - 1)));
  const r0 = Math.floor(row), c0 = Math.floor(col);
  const r1 = Math.min(n - 1, r0 + 1), c1 = Math.min(n - 1, c0 + 1);
  const dr = row - r0, dc = col - c0;
  return (
    grid[r0][c0] * (1 - dr) * (1 - dc) +
    grid[r0][c1] * (1 - dr) * dc +
    grid[r1][c0] * dr * (1 - dc) +
    grid[r1][c1] * dr * dc
  );
}

function querySoilUnit(x, y, patches, defaultUnit) {
  if (!patches || patches.length === 0) return defaultUnit;
  const ordered = [...patches].sort((a, b) => (b.priority || 0) - (a.priority || 0));
  for (const p of ordered) {
    if (p.polygon && p.polygon.length >= 3 && pointInPoly(x, y, p.polygon)) {
      return p.geologic_unit;
    }
  }
  return defaultUnit;
}

/* ============================================================================
 * 0. PRODUCT LANDING PAGE INTERACTIONS & VIEW ROUTER
 * ============================================================================ */
function wireInteractiveSwipe(wrapEl, sliderEl, clipEl, handleEl) {
  if (!wrapEl || !sliderEl || !clipEl || !handleEl) return;
  const apply = (val) => {
    const pct = Math.max(0, Math.min(100, parseFloat(val)));
    clipEl.style.clipPath = `inset(0 ${100 - pct}% 0 0)`;
    handleEl.style.left = `${pct}%`;
    sliderEl.value = String(Math.round(pct));
  };
  sliderEl.addEventListener("input", (e) => apply(e.target.value));

  let dragging = false;
  const setFromClientX = (clientX) => {
    const rect = wrapEl.getBoundingClientRect();
    if (rect.width <= 0) return;
    const pct = ((clientX - rect.left) / rect.width) * 100;
    apply(pct);
  };
  wrapEl.addEventListener("pointerdown", (e) => {
    dragging = true;
    setFromClientX(e.clientX);
    if (wrapEl.setPointerCapture) {
      try { wrapEl.setPointerCapture(e.pointerId); } catch {}
    }
  });
  wrapEl.addEventListener("pointermove", (e) => {
    if (dragging) setFromClientX(e.clientX);
  });
  wrapEl.addEventListener("pointerup", () => { dragging = false; });
  wrapEl.addEventListener("pointercancel", () => { dragging = false; });
  apply(50);
}

function setHeroVideo(key) {
  const spec = HERO_VIDEOS[key] || HERO_VIDEOS.mars;
  const vid = $("heroVideo");
  document.querySelectorAll(".cinema-pill").forEach((b) => {
    b.classList.toggle("active", b.dataset.heroVideo === key);
  });
  if (vid && vid.dataset.heroKey !== key) {
    vid.dataset.heroKey = key;
    vid.poster = spec.poster;
    vid.src = spec.url;
    vid.play().catch(() => {});
  }
  if ($("heroVideoSpec")) $("heroVideoSpec").textContent = spec.spec;
  if ($("heroVideoCaption")) $("heroVideoCaption").textContent = spec.caption;
  if ($("heroJumpSceneBtn")) $("heroJumpSceneBtn").dataset.launchLab = spec.siteKey;
}

function setLandingSwipePreset(siteKey) {
  const p = LANDING_SWIPE_PRESETS[siteKey] || LANDING_SWIPE_PRESETS.seg_03;
  document.querySelectorAll("#landingSwipeTabs .pill-tab").forEach((b) => {
    b.classList.toggle("active", b.dataset.swipePreset === siteKey);
  });
  if ($("landingSwipeReal")) $("landingSwipeReal").src = p.real;
  if ($("landingSwipeSim")) $("landingSwipeSim").src = p.sim;
  if ($("landingSwipeLeftLabel")) $("landingSwipeLeftLabel").textContent = p.leftLabel;
  if ($("landingSwipeRightLabel")) $("landingSwipeRightLabel").textContent = p.rightLabel;
  if ($("landingSwipeCaption")) $("landingSwipeCaption").textContent = p.caption;
  if ($("landingOpenSiteInLabBtn")) $("landingOpenSiteInLabBtn").dataset.launchLab = siteKey;
}

async function switchView(viewName, siteKey = null) {
  const isLab = viewName === "lab";
  STATE.view = isLab ? "lab" : "overview";

  const ov = $("overviewView");
  const lv = $("labView");
  if (ov) ov.hidden = isLab;
  if (lv) lv.hidden = !isLab;

  document.querySelectorAll(".view-btn").forEach((b) => {
    b.classList.toggle("active", b.dataset.view === STATE.view);
  });

  const heroVid = $("heroVideo");
  const labVid = $("cinemaVideo");
  if (isLab) {
    if (heroVid && !heroVid.paused) heroVid.pause();
    window.scrollTo({ top: 0, behavior: "instant" });
    ensureThreeViewport();
    resizeThreeViewport();
    if (STATE.manifest) {
      await ensureLabBooted(siteKey);
    }
    const hashTarget = siteKey ? `#lab/${siteKey}` : "#lab";
    if (window.location.hash !== hashTarget) {
      history.replaceState(null, "", hashTarget);
    }
  } else {
    if (labVid && !labVid.paused) labVid.pause();
    if (heroVid) heroVid.play().catch(() => {});
    if (window.location.hash.startsWith("#lab")) {
      history.replaceState(null, "", "#overview");
    }
  }
}

/* ============================================================================
 * 1. PROCEDURALLY FRACTURED ANGULAR ROCK GEOMETRIES (Voronoi cleavage planes)
 * ============================================================================ */
function createFracturedRockGeometries() {
  if (STATE.rockGeos) return STATE.rockGeos;
  const archetypes = [];
  for (let k = 0; k < 4; k++) {
    const rng = mulberry32(104729 + k * 7919);
    const base = new THREE.IcosahedronGeometry(1.0, 2);
    const pos = base.attributes.position;

    const planes = [];
    const nPlanes = 7 + (k % 3);
    for (let p = 0; p < nPlanes; p++) {
      const theta = rng() * Math.PI * 2;
      const phi = Math.acos(2 * rng() - 1);
      const nx = Math.sin(phi) * Math.cos(theta);
      const ny = Math.cos(phi);
      const nz = Math.sin(phi) * Math.sin(theta);
      const dist = 0.62 + rng() * 0.28;
      planes.push([nx, ny, nz, dist]);
    }

    const v = new THREE.Vector3();
    for (let i = 0; i < pos.count; i++) {
      v.fromBufferAttribute(pos, i);
      if (k >= 2) v.y *= 0.72;
      for (const [nx, ny, nz, d] of planes) {
        const dot = v.x * nx + v.y * ny + v.z * nz;
        if (dot > d) {
          const push = (dot - d) * 0.82;
          v.x -= nx * push;
          v.y -= ny * push;
          v.z -= nz * push;
        }
      }
      const n1 = Math.sin(v.x * 7.3 + k) * Math.cos(v.y * 8.1 - k) * Math.sin(v.z * 6.7);
      const n2 = Math.sin(v.x * 15.1 - v.z * 12.3) * 0.5;
      const disp = 1.0 + 0.065 * n1 + 0.03 * n2;
      v.multiplyScalar(disp);
      if (v.y < -0.35) v.y = -0.35 + (v.y + 0.35) * 0.35;
      pos.setXYZ(i, v.x, v.y, v.z);
    }

    const geom = base.index ? base.toNonIndexed() : base;
    geom.computeVertexNormals();
    const norms = geom.attributes.normal;
    const verts = geom.attributes.position;
    const cols = new Float32Array(verts.count * 3);
    for (let i = 0; i < verts.count; i++) {
      const ny = norms.getY(i);
      const vy = verts.getY(i);
      const dust = Math.max(0, Math.min(1, (ny - 0.35) * 1.4));
      const baseAo = Math.max(0.45, Math.min(1.0, (vy + 0.65) * 0.9));
      cols[i * 3] = (0.72 + 0.28 * dust) * baseAo;
      cols[i * 3 + 1] = (0.64 + 0.24 * dust) * baseAo;
      cols[i * 3 + 2] = (0.58 + 0.18 * dust) * baseAo;
    }
    geom.setAttribute("color", new THREE.BufferAttribute(cols, 3));
    archetypes.push(geom);
  }
  STATE.rockGeos = archetypes;
  return archetypes;
}

/* ============================================================================
 * 2. CUSTOM GLSL PLANETARY SKY DOMES (Mars Rayleigh+Mie Dust | Moon Vacuum+Earth)
 * ============================================================================ */
function buildMarsSkyDome(sunDir) {
  const uniforms = {
    uSunDir: { value: sunDir.clone().normalize() },
    uZenithColor: { value: new THREE.Color(0x28150f) },
    uMidSkyColor: { value: new THREE.Color(0x8a4d30) },
    uHorizonColor: { value: new THREE.Color(0xd89362) },
    uSunColor: { value: new THREE.Color(0xfff1d6) },
  };
  const mat = new THREE.ShaderMaterial({
    side: THREE.BackSide,
    depthWrite: false,
    fog: false,
    uniforms,
    vertexShader: `
      varying vec3 vWorldDir;
      void main() {
        vec4 wp = modelMatrix * vec4(position, 1.0);
        vWorldDir = normalize(position);
        gl_Position = projectionMatrix * viewMatrix * wp;
      }
    `,
    fragmentShader: `
      uniform vec3 uSunDir;
      uniform vec3 uZenithColor;
      uniform vec3 uMidSkyColor;
      uniform vec3 uHorizonColor;
      uniform vec3 uSunColor;
      varying vec3 vWorldDir;
      void main() {
        vec3 d = normalize(vWorldDir);
        float h = clamp(d.y, 0.0, 1.0);
        vec3 sky = mix(uHorizonColor, uMidSkyColor, pow(h, 0.42));
        sky = mix(sky, uZenithColor, pow(h, 1.35));
        float mu = max(dot(d, normalize(uSunDir)), 0.0);
        float mie = pow(mu, 14.0) * 0.48 + pow(mu, 180.0) * 1.4;
        sky += uSunColor * mie;
        if (d.y < 0.0) {
          sky = mix(uHorizonColor * 0.72, vec3(0.18, 0.10, 0.07), clamp(-d.y * 3.5, 0.0, 1.0));
        }
        gl_FragColor = vec4(sky, 1.0);
      }
    `,
  });
  const mesh = new THREE.Mesh(new THREE.SphereGeometry(2800, 32, 20), mat);
  return { mesh, uniforms };
}

function buildEarthTexture() {
  const c = document.createElement("canvas");
  c.width = 256;
  c.height = 128;
  const ctx = c.getContext("2d");
  const g = ctx.createLinearGradient(0, 0, 0, 128);
  g.addColorStop(0, "#dbeafe");
  g.addColorStop(0.14, "#1d4ed8");
  g.addColorStop(0.5, "#1e40af");
  g.addColorStop(0.86, "#1d4ed8");
  g.addColorStop(1, "#e0f2fe");
  ctx.fillStyle = g;
  ctx.fillRect(0, 0, 256, 128);
  ctx.fillStyle = "rgba(52, 138, 86, 0.82)";
  const rng = mulberry32(42);
  for (let i = 0; i < 24; i++) {
    ctx.beginPath();
    ctx.ellipse(rng() * 256, 24 + rng() * 80, 10 + rng() * 22, 6 + rng() * 14, rng() * 3, 0, Math.PI * 2);
    ctx.fill();
  }
  ctx.fillStyle = "rgba(248, 250, 252, 0.65)";
  for (let i = 0; i < 38; i++) {
    ctx.beginPath();
    ctx.ellipse(rng() * 256, 10 + rng() * 108, 12 + rng() * 36, 2 + rng() * 5, (rng() - 0.5) * 0.4, 0, Math.PI * 2);
    ctx.fill();
  }
  const tex = new THREE.CanvasTexture(c);
  if (THREE.SRGBColorSpace) tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

function buildMoonVacuumSky() {
  const grp = new THREE.Group();
  const rng = mulberry32(2026);
  const nStars = 1500;
  const pos = new Float32Array(nStars * 3);
  const cols = new Float32Array(nStars * 3);
  for (let i = 0; i < nStars; i++) {
    const theta = rng() * Math.PI * 2;
    const u = rng() * 0.92 + 0.05;
    const r = 3400;
    const s = Math.sqrt(1 - u * u);
    pos[i * 3] = r * s * Math.cos(theta);
    pos[i * 3 + 1] = r * u;
    pos[i * 3 + 2] = r * s * Math.sin(theta);
    const bright = 0.45 + 0.55 * Math.pow(rng(), 2.2);
    cols[i * 3] = bright * (0.9 + 0.1 * rng());
    cols[i * 3 + 1] = bright * (0.92 + 0.08 * rng());
    cols[i * 3 + 2] = bright;
  }
  const sGeo = new THREE.BufferGeometry();
  sGeo.setAttribute("position", new THREE.BufferAttribute(pos, 3));
  sGeo.setAttribute("color", new THREE.BufferAttribute(cols, 3));
  grp.add(
    new THREE.Points(
      sGeo,
      new THREE.PointsMaterial({ size: 2.2, vertexColors: true, sizeAttenuation: false, fog: false })
    )
  );

  const earth = new THREE.Mesh(
    new THREE.SphereGeometry(95, 32, 24),
    new THREE.MeshStandardMaterial({
      map: buildEarthTexture(),
      roughness: 0.6,
      metalness: 0.05,
      emissive: new THREE.Color(0x0c244a),
      emissiveIntensity: 0.65,
      fog: false,
    })
  );
  earth.position.set(-1400, 420, -2100);
  grp.add(earth);

  const halo = new THREE.Mesh(
    new THREE.SphereGeometry(103, 24, 18),
    new THREE.MeshBasicMaterial({
      color: 0x38bdf8,
      transparent: true,
      opacity: 0.22,
      side: THREE.BackSide,
      fog: false,
    })
  );
  halo.position.copy(earth.position);
  grp.add(halo);
  return grp;
}

/* ============================================================================
 * 3. REAL NASA 3D GLB ROVER LOADER (Deduplicated cache + Procedural Fallback)
 * ============================================================================ */
function buildDetailedProceduralRover(isMoon) {
  const g = new THREE.Group();
  const whiteMat = new THREE.MeshStandardMaterial({ color: isMoon ? 0xe4e4e7 : 0xf1f5f9, roughness: 0.42, metalness: 0.35 });
  const goldMat = new THREE.MeshStandardMaterial({ color: 0xd99b26, roughness: 0.32, metalness: 0.78 });
  const darkMat = new THREE.MeshStandardMaterial({ color: 0x1e293b, roughness: 0.62, metalness: 0.7 });
  const strutMat = new THREE.MeshStandardMaterial({ color: 0x94a3b8, roughness: 0.4, metalness: 0.75 });
  const scale = isMoon ? 0.62 : 1.0;

  const body = new THREE.Mesh(new THREE.BoxGeometry(1.75 * scale, 0.72 * scale, 2.45 * scale), whiteMat);
  body.position.set(0, 1.02 * scale, 0);
  body.castShadow = true;
  body.receiveShadow = true;
  g.add(body);

  const foil = new THREE.Mesh(new THREE.BoxGeometry(1.80 * scale, 0.42 * scale, 1.45 * scale), goldMat);
  foil.position.set(0, 0.98 * scale, 0.1 * scale);
  g.add(foil);

  if (!isMoon) {
    const rtg = new THREE.Mesh(new THREE.CylinderGeometry(0.24, 0.28, 0.95, 10), darkMat);
    rtg.rotation.x = Math.PI / 3.2;
    rtg.position.set(0, 1.25, 1.38);
    rtg.castShadow = true;
    g.add(rtg);
    const dish = new THREE.Mesh(new THREE.CylinderGeometry(0.32, 0.05, 0.14, 16), whiteMat);
    dish.rotation.x = -Math.PI / 4;
    dish.position.set(-0.55, 1.62, 0.65);
    g.add(dish);
  }

  const mast = new THREE.Mesh(new THREE.CylinderGeometry(0.08 * scale, 0.10 * scale, 1.05 * scale, 10), strutMat);
  mast.position.set(0.38 * scale, 1.82 * scale, -0.78 * scale);
  mast.castShadow = true;
  g.add(mast);

  const head = new THREE.Mesh(new THREE.BoxGeometry(0.56 * scale, 0.28 * scale, 0.34 * scale), whiteMat);
  head.position.set(0.38 * scale, 2.38 * scale, -0.78 * scale);
  head.castShadow = true;
  g.add(head);

  const lens = new THREE.Mesh(
    new THREE.CylinderGeometry(0.08 * scale, 0.08 * scale, 0.08 * scale, 12),
    new THREE.MeshStandardMaterial({ color: 0x38bdf8, emissive: 0x0369a1, metalness: 0.9, roughness: 0.15 })
  );
  lens.rotation.x = Math.PI / 2;
  lens.position.set(0.38 * scale, 2.38 * scale, -0.96 * scale);
  g.add(lens);

  const zOffs = isMoon ? [-0.82 * scale, 0.82 * scale] : [-1.12, 0.0, 1.12];
  const wRad = isMoon ? 0.25 : 0.28;
  const wWid = isMoon ? 0.20 : 0.36;
  for (const xSide of [-1.08 * scale, 1.08 * scale]) {
    const bar = new THREE.Mesh(new THREE.BoxGeometry(0.09 * scale, 0.09 * scale, 2.2 * scale), strutMat);
    bar.position.set(xSide * 0.92, 0.72 * scale, 0);
    bar.castShadow = true;
    g.add(bar);
    for (const zOff of zOffs) {
      const wheel = new THREE.Mesh(new THREE.CylinderGeometry(wRad, wRad, wWid, 18), darkMat);
      wheel.rotation.z = Math.PI / 2;
      wheel.position.set(xSide, wRad, zOff);
      wheel.castShadow = true;
      wheel.receiveShadow = true;
      g.add(wheel);
      const hub = new THREE.Mesh(new THREE.CylinderGeometry(wRad * 0.45, wRad * 0.45, wWid + 0.02, 10), goldMat);
      hub.rotation.z = Math.PI / 2;
      hub.position.set(xSide, wRad, zOff);
      g.add(hub);
    }
  }
  return g;
}

function formatRoverLabel(roverKey) {
  const map = {
    perseverance: "Perseverance Rover",
    curiosity: "Curiosity Rover",
    viper: "VIPER Lunar Rover",
    ingenuity: "Ingenuity Helicopter",
  };
  return map[roverKey] || roverKey;
}

function loadGlbOnce(roverKey, url, reg, isMoon) {
  if (STATE.glbCache[roverKey]) return Promise.resolve(STATE.glbCache[roverKey]);
  if (STATE.glbInflight[roverKey]) return STATE.glbInflight[roverKey];
  STATE.glbInflight[roverKey] = new Promise((resolve, reject) => {
    STATE.gltfLoader.load(
      bustUrl(url),
      (gltf) => {
        const root = gltf.scene;
        const box = new THREE.Box3().setFromObject(root);
        const size = new THREE.Vector3();
        box.getSize(size);
        if (reg && !reg.native_meters) {
          const maxSpan = Math.max(size.x, size.z, 1e-4);
          const targetLen = reg.target_length_m || (isMoon ? 1.85 : 3.1);
          root.scale.setScalar(targetLen / maxSpan);
        } else if (reg && reg.scale && reg.scale !== 1.0) {
          root.scale.setScalar(reg.scale);
        }
        root.updateMatrixWorld(true);
        const box2 = new THREE.Box3().setFromObject(root);
        const c2 = new THREE.Vector3();
        box2.getCenter(c2);
        root.position.set(-c2.x, -box2.min.y, -c2.z);
        root.traverse((obj) => {
          if (obj.isMesh) {
            obj.castShadow = true;
            obj.receiveShadow = true;
          }
        });
        const wrapper = new THREE.Group();
        wrapper.add(root);
        STATE.glbCache[roverKey] = wrapper;
        delete STATE.glbInflight[roverKey];
        resolve(wrapper);
      },
      undefined,
      (err) => {
        delete STATE.glbInflight[roverKey];
        reject(err);
      }
    );
  });
  return STATE.glbInflight[roverKey];
}

function attachRoverModel(roverKey, isMoon) {
  if (!STATE.roverAnchor) return;
  while (STATE.roverAnchor.children.length > 0) {
    STATE.roverAnchor.remove(STATE.roverAnchor.children[0]);
  }
  const reg = STATE.manifest && STATE.manifest.rover_models && STATE.manifest.rover_models[roverKey];
  const badge = $("roverModelBadge");
  const niceName = formatRoverLabel(roverKey);

  if (!reg || !reg.url || !STATE.gltfLoader) {
    STATE.roverAnchor.add(buildDetailedProceduralRover(isMoon));
    badge.textContent = niceName;
    return;
  }

  if (STATE.glbCache[roverKey]) {
    STATE.roverAnchor.add(STATE.glbCache[roverKey].clone());
    badge.textContent = niceName;
    return;
  }

  STATE.roverAnchor.add(buildDetailedProceduralRover(isMoon));
  badge.textContent = niceName;

  loadGlbOnce(roverKey, reg.url, reg, isMoon)
    .then((wrapper) => {
      if (
        STATE.site &&
        (STATE.site.rover_model || (STATE.site.body === "moon" ? "viper" : "perseverance")) === roverKey &&
        STATE.roverAnchor
      ) {
        while (STATE.roverAnchor.children.length > 0) {
          STATE.roverAnchor.remove(STATE.roverAnchor.children[0]);
        }
        STATE.roverAnchor.add(wrapper.clone());
        badge.textContent = niceName;
      }
    })
    .catch(() => {
      badge.textContent = niceName;
    });
}

/* ============================================================================
 * 4. ZERO-BACKEND CLIENT-SIDE COUNTERFACTUAL ENGINE (1:1 server.py parity)
 * ============================================================================ */
function computeLocalCounterfactual(site, arm) {
  const gravity = parseFloat($("sldGrav").value);
  const lambdaK = parseFloat($("sldLambda").value);
  const dFric = parseFloat($("sldFric").value);
  const dSlope = parseFloat($("sldSlope").value);

  $("valGrav").textContent = gravity.toFixed(2);
  $("valLambda").textContent = `${lambdaK.toFixed(2)}×`;
  $("valFric").textContent = `${dFric >= 0 ? "+" : ""}${dFric.toFixed(1)}°`;
  $("valSlope").textContent = `${dSlope >= 0 ? "+" : ""}${dSlope.toFixed(1)}°`;

  const baseGravity = site.gravity_mps2 ?? (site.body === "moon" ? 1.625 : 3.72076);
  const points =
    arm.scm_trace && arm.scm_trace.length >= 3
      ? arm.scm_trace
      : (site.nasa_truth && site.nasa_truth.waypoints) || [];

  const p0 = (arm.patches && arm.patches[0]) || {
    k_phi: site.body === "moon" ? 1.2e6 : 2.4e6,
    cohesion_pa: site.body === "moon" ? 700.0 : 2000.0,
    friction_deg: site.body === "moon" ? 36.0 : 35.0,
    n_sinkage: 1.05,
    janosi_k_m: 0.022,
  };

  const result = computeBekkerJanosiCounterfactual({
    base_gravity_mps2: baseGravity,
    gravity_mps2: gravity,
    stiffness_scale: lambdaK,
    friction_delta_deg: dFric,
    slope_offset_deg: dSlope,
    base_k_phi: p0.k_phi ?? (site.body === "moon" ? 1.2e6 : 2.4e6),
    base_cohesion_pa: p0.cohesion_pa ?? (site.body === "moon" ? 700.0 : 2000.0),
    base_friction_deg: p0.friction_deg ?? (site.body === "moon" ? 36.0 : 35.0),
    base_n_sinkage: p0.n_sinkage ?? 1.05,
    base_janosi_k_m: p0.janosi_k_m ?? 0.022,
    scm_trace: points,
  });

  STATE.cfCurve = result.curve;
  STATE.cfStats = {
    meanSlip: result.mean_slip,
    maxSlip: result.max_slip,
    meanSink: result.mean_sinkage_cm,
    risk: result.risk_status,
    paramsEffective: result.params_effective,
  };

  $("cfMeanSlip").textContent = `${(result.mean_slip * 100).toFixed(1)}%`;
  $("cfMaxSlip").textContent = `${(result.max_slip * 100).toFixed(1)}%`;
  $("cfSink").textContent = `${result.mean_sinkage_cm.toFixed(2)} cm`;
  const rb = $("cfRiskBadge");
  rb.textContent = result.risk_status;
  rb.className =
    "risk-badge " +
    (result.risk_status === "SAFE" ? "safe" : result.risk_status === "CAUTION" ? "caution" : "trap");

  drawTelemetryChart();
}

/* ============================================================================
 * 5. THREE.JS FULL-HORIZON ENGINE (Lazy Init + ResizeObserver + PBR + Rocks)
 * ============================================================================ */
function resizeThreeViewport() {
  if (!STATE.renderer || !STATE.camera) return;
  const wrap = $("viewportWrap");
  if (!wrap) return;
  const w = wrap.clientWidth;
  const h = wrap.clientHeight;
  if (w < 10 || h < 10) return;
  STATE.renderer.setSize(w, h, false);
  STATE.camera.aspect = w / h;
  STATE.camera.updateProjectionMatrix();
}

function ensureThreeViewport() {
  if (STATE.threeReady) return;
  const wrap = $("viewportWrap");
  const canvas = $("worldCanvas");
  if (!wrap || !canvas) return;

  try {
    STATE.renderer = new THREE.WebGLRenderer({ canvas, antialias: true, powerPreference: "high-performance" });
  } catch (err) {
    $("serverStatus").textContent = `WebGL unavailable in this browser (${err.message || err})`;
    return;
  }

  const w = Math.max(320, wrap.clientWidth || 640);
  const h = Math.max(240, wrap.clientHeight || 392);
  STATE.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  STATE.renderer.setSize(w, h, false);
  STATE.renderer.shadowMap.enabled = true;
  STATE.renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  STATE.renderer.toneMapping = THREE.ACESFilmicToneMapping;
  STATE.renderer.toneMappingExposure = 1.08;

  STATE.scene = new THREE.Scene();
  STATE.camera = new THREE.PerspectiveCamera(44, w / h, 0.2, 6500);
  STATE.raycaster = new THREE.Raycaster();
  STATE.textureLoader = new THREE.TextureLoader();

  const draco = new DRACOLoader();
  draco.setDecoderPath("./vendor/draco/");
  STATE.gltfLoader = new GLTFLoader();
  STATE.gltfLoader.setDRACOLoader(draco);

  const ambient = new THREE.AmbientLight(0xd9b89c, 0.24);
  ambient.name = "ambientLight";
  STATE.scene.add(ambient);

  const hemi = new THREE.HemisphereLight(0xf7c59f, 0x3b2316, 0.36);
  hemi.name = "hemiLight";
  STATE.scene.add(hemi);

  const sun = new THREE.DirectionalLight(0xfff3de, 2.35);
  sun.castShadow = true;
  sun.shadow.mapSize.width = 2048;
  sun.shadow.mapSize.height = 2048;
  sun.shadow.camera.near = 10;
  sun.shadow.camera.far = 520;
  const sRng = 92;
  sun.shadow.camera.left = -sRng;
  sun.shadow.camera.right = sRng;
  sun.shadow.camera.top = sRng;
  sun.shadow.camera.bottom = -sRng;
  sun.shadow.bias = -0.0005;
  sun.shadow.normalBias = 0.04;
  STATE.scene.add(sun);
  STATE.scene.add(sun.target);
  STATE.sunLight = sun;

  STATE.skyGroup = new THREE.Group();
  STATE.scene.add(STATE.skyGroup);

  STATE.terrainGroup = new THREE.Group();
  STATE.scene.add(STATE.terrainGroup);

  canvas.addEventListener("pointerdown", (e) => {
    STATE.dragging = true;
    STATE.dragStart = [e.clientX, e.clientY];
  });
  window.addEventListener("pointerup", (e) => {
    if (STATE.dragging) {
      const moved = Math.hypot(e.clientX - STATE.dragStart[0], e.clientY - STATE.dragStart[1]);
      if (moved < 5) handleBoulderClick(e);
    }
    STATE.dragging = false;
  });
  window.addEventListener("pointermove", (e) => {
    if (!STATE.dragging) return;
    if (STATE.camMode !== "free" && STATE.camMode !== "orbital") {
      setCameraMode("free");
    }
    const dx = e.clientX - STATE.dragStart[0];
    const dy = e.clientY - STATE.dragStart[1];
    STATE.dragStart = [e.clientX, e.clientY];
    STATE.camTheta -= dx * 0.0065;
    STATE.camPhi = Math.max(0.14, Math.min(1.50, STATE.camPhi - dy * 0.0055));
  });
  canvas.addEventListener(
    "wheel",
    (e) => {
      e.preventDefault();
      if (STATE.camMode === "chase" || STATE.camMode === "mastcam") setCameraMode("free");
      STATE.camDist = Math.max(12, Math.min(480, STATE.camDist * (1 + e.deltaY * 0.001)));
    },
    { passive: false }
  );

  window.addEventListener("resize", resizeThreeViewport);
  if (typeof ResizeObserver !== "undefined") {
    STATE.resizeObserver = new ResizeObserver(() => resizeThreeViewport());
    STATE.resizeObserver.observe(wrap);
  }

  STATE.threeReady = true;
  animateLoop();
}

function getTexture(url, isColor = true) {
  if (!url || !STATE.textureLoader) return null;
  const full = bustUrl(url);
  if (STATE.textureCache[full]) return STATE.textureCache[full];
  const tex = STATE.textureLoader.load(full);
  if (isColor && THREE.SRGBColorSpace) tex.colorSpace = THREE.SRGBColorSpace;
  tex.wrapS = THREE.ClampToEdgeWrapping;
  tex.wrapT = THREE.ClampToEdgeWrapping;
  tex.anisotropy = 8;
  STATE.textureCache[full] = tex;
  return tex;
}

function updateSunVector(azDeg, elDeg, isMoon) {
  const az = (azDeg * Math.PI) / 180.0;
  const el = Math.max(isMoon ? 2.2 : 6.0, elDeg) * (Math.PI / 180.0);
  const dir = new THREE.Vector3(
    Math.cos(el) * Math.sin(az),
    Math.sin(el),
    -Math.cos(el) * Math.cos(az)
  ).normalize();

  if (STATE.sunLight) {
    const tgt = STATE.camTarget || new THREE.Vector3();
    STATE.sunLight.position.copy(tgt).addScaledVector(dir, 220);
    STATE.sunLight.target.position.copy(tgt);
    STATE.sunLight.target.updateMatrixWorld();
    STATE.sunLight.intensity = isMoon ? (elDeg < -0.15 ? 0.45 : 2.75) : 2.35;
    STATE.sunLight.color.setHex(isMoon ? 0xffffff : 0xffe9cc);
  }
  if (STATE.skyUniforms && STATE.skyUniforms.uSunDir) {
    STATE.skyUniforms.uSunDir.value.copy(dir);
  }
}

function buildFarFieldSkirtMesh(site) {
  const isMoon = site.body === "moon";
  const sxCore = site.size_xy_m[0];
  const syCore = site.size_xy_m[1];
  const halfX = 0.5 * sxCore;
  const halfY = 0.5 * syCore;

  let ffSx = isMoon ? 3200 : 1500;
  let ffSy = isMoon ? 3200 : 1500;
  let grid = null;
  if (site.farfield && site.farfield.grid && site.farfield.grid.length > 4) {
    grid = site.farfield.grid;
    ffSx = site.farfield.size_xy_m[0] || ffSx;
    ffSy = site.farfield.size_xy_m[1] || ffSy;
  }

  const segs = grid ? grid.length - 1 : 64;
  const geom = new THREE.PlaneGeometry(ffSx, ffSy, segs, segs);
  geom.rotateX(-Math.PI / 2);
  const pos = geom.attributes.position;
  const cols = new Float32Array(pos.count * 3);
  const c = new THREE.Color();
  const coreMedZ = sampleGrid(site.dtm_grid_64, 0, 0, sxCore, syCore);

  for (let i = 0; i < pos.count; i++) {
    const x = pos.getX(i);
    const zThree = pos.getZ(i);
    const yLocal = -zThree;

    let elev;
    if (grid) {
      const colIdx = i % (segs + 1);
      const rowIdx = Math.floor(i / (segs + 1));
      elev = grid[rowIdx][colIdx];
    } else {
      const r = Math.hypot(x, yLocal);
      const ang = Math.atan2(yLocal, x);
      const rim = Math.max(0, (r - halfX * 1.4) / 280.0);
      elev = coreMedZ + rim * (14.0 * Math.sin(ang * 2.3 + 0.8) + 9.0 * Math.cos(ang * 4.1) + 6.0);
    }

    const insideCore = Math.abs(x) < halfX * 0.94 && Math.abs(yLocal) < halfY * 0.94;
    if (insideCore) {
      elev -= 1.8;
    } else {
      const edgeDist = Math.max(Math.abs(x) - halfX, Math.abs(yLocal) - halfY);
      if (edgeDist < 18.0 && edgeDist >= 0) {
        const coreEdgeZ = sampleGrid(
          site.dtm_grid_64,
          Math.max(-halfX, Math.min(halfX, x)),
          Math.max(-halfY, Math.min(halfY, yLocal)),
          sxCore,
          syCore
        );
        const w = edgeDist / 18.0;
        elev = coreEdgeZ * (1 - w) + elev * w - 0.15 * (1 - w);
      }
    }
    pos.setY(i, elev);

    const relH = Math.max(0, Math.min(1, (elev + 12) / 90));
    if (isMoon) {
      c.setRGB(0.24 + 0.34 * relH, 0.25 + 0.34 * relH, 0.27 + 0.35 * relH);
    } else {
      c.setRGB(0.56 + 0.22 * relH, 0.34 + 0.16 * relH, 0.22 + 0.10 * relH);
    }
    cols[i * 3] = c.r;
    cols[i * 3 + 1] = c.g;
    cols[i * 3 + 2] = c.b;
  }
  geom.setAttribute("color", new THREE.BufferAttribute(cols, 3));
  geom.computeVertexNormals();

  const mesh = new THREE.Mesh(
    geom,
    new THREE.MeshStandardMaterial({
      vertexColors: true,
      roughness: 0.96,
      metalness: 0.01,
    })
  );
  mesh.receiveShadow = false;
  return mesh;
}

function buildRoverWheelTracks(pathPts, grid, sx, sy, isMoon) {
  if (!pathPts || pathPts.length < 3) return null;
  const grp = new THREE.Group();
  const trackHalfW = isMoon ? 0.62 : 1.05;
  const trackColor = isMoon ? 0x18181b : 0x3b2217;

  for (const side of [-trackHalfW, trackHalfW]) {
    const verts = [];
    const stripW = isMoon ? 0.14 : 0.22;
    for (let i = 0; i < pathPts.length; i++) {
      const p = pathPts[i];
      const nxt = pathPts[Math.min(pathPts.length - 1, i + 1)];
      const prv = pathPts[Math.max(0, i - 1)];
      let dx = nxt.x - prv.x;
      let dy = nxt.y - prv.y;
      const len = Math.hypot(dx, dy) || 1.0;
      dx /= len;
      dy /= len;
      const perpX = -dy;
      const perpY = dx;

      const cx = p.x + perpX * side;
      const cy = p.y + perpY * side;
      const lx = cx - perpX * stripW;
      const ly = cy - perpY * stripW;
      const rx = cx + perpX * stripW;
      const ry = cy + perpY * stripW;
      const zl = sampleGrid(grid, lx, ly, sx, sy) + 0.04;
      const zr = sampleGrid(grid, rx, ry, sx, sy) + 0.04;
      verts.push(lx, zl, -ly, rx, zr, -ry);
    }
    const indices = [];
    for (let i = 0; i < pathPts.length - 1; i++) {
      const a = i * 2, b = a + 1, c = a + 2, d = a + 3;
      indices.push(a, b, c, b, d, c);
    }
    const geo = new THREE.BufferGeometry();
    geo.setAttribute("position", new THREE.Float32BufferAttribute(verts, 3));
    geo.setIndex(indices);
    geo.computeVertexNormals();
    grp.add(
      new THREE.Mesh(
        geo,
        new THREE.MeshBasicMaterial({
          color: trackColor,
          transparent: true,
          opacity: 0.48,
          side: THREE.DoubleSide,
          depthWrite: false,
        })
      )
    );
  }
  return grp;
}

function buildPathRibbon(pts, grid, sx, sy, colorHex, yLift = 0.28, radius = 0.16) {
  if (!pts || pts.length < 2) return null;
  const curvePts = pts.map((p) => {
    const x = Array.isArray(p) ? p[0] : p.x;
    const y = Array.isArray(p) ? p[1] : p.y;
    const z = sampleGrid(grid, x, y, sx, sy) + yLift;
    return new THREE.Vector3(x, z, -y);
  });
  const curve = new THREE.CatmullRomCurve3(curvePts);
  const tube = new THREE.TubeGeometry(curve, Math.min(200, pts.length * 4), radius, 6, false);
  return new THREE.Mesh(
    tube,
    new THREE.MeshBasicMaterial({ color: colorHex, transparent: true, opacity: 0.9 })
  );
}

function rebuild3DWorld() {
  const site = STATE.site;
  if (!site || !STATE.scene) return;
  const arm = site.arms[STATE.armKey];
  if (!arm) return;
  const isMoon = site.body === "moon";

  while (STATE.skyGroup.children.length > 0) {
    STATE.skyGroup.remove(STATE.skyGroup.children[0]);
  }
  STATE.skyUniforms = null;

  const amb = STATE.scene.getObjectByName("ambientLight");
  const hemi = STATE.scene.getObjectByName("hemiLight");
  if (isMoon) {
    STATE.scene.fog = null;
    STATE.renderer.setClearColor(0x010205, 1);
    STATE.skyGroup.add(buildMoonVacuumSky());
    if (amb) { amb.color.setHex(0x8bb6ea); amb.intensity = 0.28; }
    if (hemi) { hemi.color.setHex(0x7ca2d6); hemi.groundColor.setHex(0x1e293b); hemi.intensity = 0.24; }
  } else {
    STATE.scene.fog = new THREE.FogExp2(0xa66541, 0.0014);
    STATE.renderer.setClearColor(0x9b5d3b, 1);
    const { mesh, uniforms } = buildMarsSkyDome(new THREE.Vector3(-1, 0.6, 0.4));
    STATE.skyUniforms = uniforms;
    STATE.skyGroup.add(mesh);
    if (amb) { amb.color.setHex(0xe2b494); amb.intensity = 0.25; }
    if (hemi) { hemi.color.setHex(0xf4be95); hemi.groundColor.setHex(0x47281a); hemi.intensity = 0.36; }
  }

  while (STATE.terrainGroup.children.length > 0) {
    const child = STATE.terrainGroup.children.pop();
    if (child.geometry) child.geometry.dispose();
  }
  STATE.boulderClickables = [];

  const grid = site.dtm_grid_64;
  const tarGrid = site.tar_grid_64;
  const tiGrid = site.ti_grid_64;
  const psrGrid = site.lunar_708h && site.lunar_708h.illumination_grid_48;
  const n = grid.length;
  const sx = site.size_xy_m[0];
  const sy = site.size_xy_m[1];
  const defaultUnit = isMoon ? "lunar_highland_regolith" : "cohesive_regolith";

  STATE.terrainGroup.add(buildFarFieldSkirtMesh(site));

  const orthoTex = getTexture(site.assets && site.assets.hirise_ortho, true);
  const normalTex = getTexture(site.assets && site.assets.pbr_normal, false);
  const roughTex = getTexture(site.assets && site.assets.pbr_roughness, false);
  const aoTex = getTexture(site.assets && site.assets.pbr_ao, false);

  const geom = new THREE.PlaneGeometry(sx, sy, n - 1, n - 1);
  geom.rotateX(-Math.PI / 2);
  if (geom.attributes.uv) {
    geom.setAttribute("uv2", geom.attributes.uv.clone());
  }
  const pos = geom.attributes.position;
  const colors = new Float32Array(pos.count * 3);
  const baseTint = new THREE.Color();
  const ovCol = new THREE.Color();

  for (let i = 0; i < pos.count; i++) {
    const col = i % n;
    const row = Math.floor(i / n);
    const zVal = grid[row][col];
    pos.setY(i, zVal);

    const xLocal = -0.5 * sx + (col / (n - 1)) * sx;
    const yLocal = 0.5 * sy - (row / (n - 1)) * sy;

    if (isMoon) {
      baseTint.setRGB(0.88, 0.89, 0.91);
    } else {
      baseTint.setRGB(1.0, 0.72, 0.54);
    }

    if (STATE.overlayMode === "soil") {
      if (!isMoon && tiGrid && tiGrid.length > 2) {
        const ti = sampleGrid(tiGrid, xLocal, yLocal, sx, sy);
        const t = Math.max(0, Math.min(1, (ti - 100) / 450));
        ovCol.setRGB(0.95 * (1 - t) + 0.25 * t, 0.65 * (1 - t) + 0.68 * t, 0.18 * (1 - t) + 0.92 * t);
        baseTint.lerp(ovCol, 0.36);
      } else {
        const unit = querySoilUnit(xLocal, yLocal, arm.patches, defaultUnit);
        ovCol.setHex(SOIL_COLORS[unit] || 0xc97a4b);
        baseTint.lerp(ovCol, 0.30);
      }
    } else if (STATE.overlayMode === "hazard") {
      if (!isMoon && tarGrid && tarGrid.length > 2) {
        const tarV = sampleGrid(tarGrid, xLocal, yLocal, sx, sy);
        if (tarV > 0.35) {
          ovCol.setHex(0xf97316);
          baseTint.lerp(ovCol, 0.44);
        }
      } else if (isMoon && site.diviner_ra_grid_64) {
        const ra = sampleGrid(site.diviner_ra_grid_64, xLocal, yLocal, sx, sy);
        if (ra > 0.02) {
          ovCol.setHex(0xf59e0b);
          baseTint.lerp(ovCol, Math.min(0.5, ra * 6.0));
        }
      }
    } else if (STATE.overlayMode === "psr" && isMoon && psrGrid) {
      const illum = sampleGrid(psrGrid, xLocal, yLocal, sx, sy);
      if (illum < 0.08) {
        ovCol.setHex(0x0284c7);
        baseTint.lerp(ovCol, 0.55);
      } else if (illum > 0.60) {
        ovCol.setHex(0xfbbf24);
        baseTint.lerp(ovCol, 0.42);
      }
    }

    const uEdge = Math.min(col / (n - 1), 1.0 - col / (n - 1));
    const vEdge = Math.min(row / (n - 1), 1.0 - row / (n - 1));
    const edgeFrac = Math.min(uEdge, vEdge);
    if (edgeFrac < 0.06) {
      const f = 1.0 - edgeFrac / 0.06;
      const smoothF = f * f * (3.0 - 2.0 * f);
      const skirtCol = isMoon
        ? new THREE.Color(0.36, 0.37, 0.40)
        : new THREE.Color(0.64, 0.40, 0.27);
      baseTint.lerp(skirtCol, smoothF * 0.85);
    }

    colors[i * 3] = baseTint.r;
    colors[i * 3 + 1] = baseTint.g;
    colors[i * 3 + 2] = baseTint.b;
  }
  geom.setAttribute("color", new THREE.BufferAttribute(colors, 3));
  geom.computeVertexNormals();

  const terrainMat = new THREE.MeshStandardMaterial({
    map: orthoTex || null,
    normalMap: normalTex || null,
    normalScale: new THREE.Vector2(1.45, 1.45),
    roughnessMap: roughTex || null,
    aoMap: aoTex || null,
    aoMapIntensity: aoTex ? 0.65 : 0.0,
    vertexColors: true,
    roughness: roughTex ? 1.0 : 0.94,
    metalness: 0.02,
  });
  const terrainMesh = new THREE.Mesh(geom, terrainMat);
  terrainMesh.receiveShadow = true;
  STATE.coreTerrainMat = terrainMat;
  STATE.terrainGroup.add(terrainMesh);

  if (STATE.showBoulders) {
    const geos = createFracturedRockGeometries();
    const rockMat = new THREE.MeshStandardMaterial({
      color: isMoon ? 0x9e9ea6 : 0x6c4c3c,
      vertexColors: true,
      roughness: 0.92,
      metalness: 0.04,
    });

    const boulders = (arm.boulders || []).slice(0, 220);
    const buckets = [[], [], [], []];
    boulders.forEach((b, idx) => buckets[idx % 4].push(b));
    const dummy = new THREE.Object3D();

    buckets.forEach((list, k) => {
      if (!list.length) return;
      const inst = new THREE.InstancedMesh(geos[k], rockMat, list.length);
      inst.castShadow = true;
      inst.receiveShadow = true;
      inst.userData = { boulders: list };
      list.forEach((b, j) => {
        const a = Math.max(0.32, b.axes[0] || 0.5);
        const c = Math.max(0.22, b.axes[2] || 0.35);
        const d = Math.max(0.28, b.axes[1] || 0.4);
        const zSurf = sampleGrid(grid, b.x, b.y, sx, sy);
        dummy.position.set(b.x, zSurf + c * 0.34, -b.y);
        dummy.rotation.set(((b.slope || 0) * 0.25 * Math.PI) / 180, (b.yaw * Math.PI) / 180, 0);
        dummy.scale.set(a, c, d);
        dummy.updateMatrix();
        inst.setMatrixAt(j, dummy.matrix);
      });
      inst.instanceMatrix.needsUpdate = true;
      STATE.terrainGroup.add(inst);
      STATE.boulderClickables.push(inst);
    });

    const pathRef =
      arm.scm_trace && arm.scm_trace.length >= 2
        ? arm.scm_trace
        : (site.nasa_truth && site.nasa_truth.waypoints) || [];
    if (pathRef.length >= 2) {
      const nCobbles = 360;
      const cobInst = new THREE.InstancedMesh(geos[1], rockMat, nCobbles);
      cobInst.castShadow = false;
      cobInst.receiveShadow = true;
      const rng = mulberry32(site.site_id.length * 1337 + 99);
      for (let i = 0; i < nCobbles; i++) {
        const anchor = pathRef[Math.floor(rng() * pathRef.length)];
        const spread = Math.min(26, sx * 0.24);
        const cx = Math.max(-0.48 * sx, Math.min(0.48 * sx, anchor.x + (rng() - 0.5) * 2 * spread));
        const cy = Math.max(-0.48 * sy, Math.min(0.48 * sy, anchor.y + (rng() - 0.5) * 2 * spread));
        const zS = sampleGrid(grid, cx, cy, sx, sy);
        const rad = 0.07 + Math.pow(rng(), 2.4) * 0.24;
        dummy.position.set(cx, zS + rad * 0.28, -cy);
        dummy.rotation.set(rng() * 0.5, rng() * Math.PI * 2, rng() * 0.5);
        dummy.scale.set(rad * (0.9 + rng() * 0.5), rad * (0.55 + rng() * 0.4), rad * (0.8 + rng() * 0.5));
        dummy.updateMatrix();
        cobInst.setMatrixAt(i, dummy.matrix);
      }
      cobInst.instanceMatrix.needsUpdate = true;
      STATE.terrainGroup.add(cobInst);
    }
  }

  const isWide1km = sx > 400;
  if (STATE.sunLight) {
    const sRng = isWide1km ? 240 : 92;
    STATE.sunLight.shadow.camera.left = -sRng;
    STATE.sunLight.shadow.camera.right = sRng;
    STATE.sunLight.shadow.camera.top = sRng;
    STATE.sunLight.shadow.camera.bottom = -sRng;
    STATE.sunLight.shadow.camera.far = isWide1km ? 900 : 520;
    STATE.sunLight.shadow.camera.updateProjectionMatrix();
  }

  const pathPts =
    arm.scm_trace && arm.scm_trace.length >= 2
      ? arm.scm_trace
      : (site.nasa_truth && site.nasa_truth.waypoints) || [];
  if (STATE.showTracks && pathPts.length >= 3) {
    const tracks = buildRoverWheelTracks(pathPts, grid, sx, sy, isMoon);
    if (tracks) STATE.terrainGroup.add(tracks);
  }
  if (pathPts.length >= 2 && !isMoon) {
    const ribbon = buildPathRibbon(pathPts, grid, sx, sy, 0x38bdf8, 0.22, 0.16);
    if (ribbon) STATE.terrainGroup.add(ribbon);
  }

  if (isMoon && site.mission_routes) {
    const mr = site.mission_routes;
    const naivePts = mr.naive_path_local_m || mr.geometric_path || null;
    const safePts = mr.safe_corridor_local_m || mr.coupled_safe_path || null;
    const rad = isWide1km ? 0.78 : 0.14;
    const lift = isWide1km ? 0.55 : 0.24;
    if (naivePts) {
      const rN = buildPathRibbon(naivePts, grid, sx, sy, 0xef4444, lift, rad * 0.92);
      if (rN) STATE.terrainGroup.add(rN);
    }
    if (safePts) {
      const rS = buildPathRibbon(safePts, grid, sx, sy, 0x10b981, lift + 0.32, rad);
      if (rS) STATE.terrainGroup.add(rS);
    }
  } else if (isMoon && pathPts.length >= 2) {
    const ribbon = buildPathRibbon(pathPts, grid, sx, sy, 0x10b981, 0.28, 0.16);
    if (ribbon) STATE.terrainGroup.add(ribbon);
  }

  STATE.roverAnchor = new THREE.Group();
  STATE.terrainGroup.add(STATE.roverAnchor);
  const roverKey = site.rover_model || (isMoon ? "viper" : "perseverance");
  attachRoverModel(roverKey, isMoon);

  STATE.ingenuityAnchor = null;
  const ingReg = STATE.manifest && STATE.manifest.rover_models && STATE.manifest.rover_models.ingenuity;
  if (!isMoon && roverKey === "perseverance" && ingReg && ingReg.url && STATE.gltfLoader) {
    const ingGroup = new THREE.Group();
    STATE.terrainGroup.add(ingGroup);
    STATE.ingenuityAnchor = ingGroup;
    loadGlbOnce("ingenuity", ingReg.url, ingReg, false)
      .then((wrapper) => {
        if (STATE.ingenuityAnchor === ingGroup) ingGroup.add(wrapper.clone());
      })
      .catch(() => {});
  }

  const midPt = pathPts.length ? pathPts[Math.floor(pathPts.length * 0.5)] : { x: 0, y: 0 };
  const midZ = sampleGrid(grid, midPt.x, midPt.y, sx, sy);
  STATE.camTarget.set(midPt.x, midZ + 1.0, -midPt.y);

  if (isMoon) {
    applyLunarSunHour(STATE.lunarHour);
  } else {
    updateSunVector(site.sun_az_deg, site.sun_el_deg, false);
  }
  updateRoverPose();
}

function updateRoverPose() {
  const site = STATE.site;
  if (!site) return;
  const arm = site.arms[STATE.armKey];
  if (!arm) return;
  const pathPts =
    arm.scm_trace && arm.scm_trace.length >= 2
      ? arm.scm_trace
      : (site.nasa_truth && site.nasa_truth.waypoints) || [];
  if (!pathPts.length) return;

  const idx = Math.min(pathPts.length - 1, Math.floor(STATE.progress * (pathPts.length - 1)));
  const pt = pathPts[idx];
  const nxt = pathPts[Math.min(pathPts.length - 1, idx + 1)];

  $("hudDist").textContent = `${(pt.dist || 0).toFixed(1)} m`;
  $("hudSlip").textContent = `${((pt.slip || 0) * 100).toFixed(1)}%`;
  $("hudAtt").textContent = `${(pt.pitch || 0).toFixed(1)}° / ${(pt.roll || 0).toFixed(1)}°`;
  $("scrubberLabel").textContent = `${Math.round(STATE.progress * 100)}%`;

  if (STATE.roverAnchor) {
    const sx = site.size_xy_m[0], sy = site.size_xy_m[1];
    const zSurf = sampleGrid(site.dtm_grid_64, pt.x, pt.y, sx, sy);
    STATE.roverAnchor.position.set(pt.x, zSurf + 0.03, -pt.y);
    const dx = nxt.x - pt.x;
    const dz = -(nxt.y - pt.y);
    const heading = Math.hypot(dx, dz) > 1e-4 ? Math.atan2(dx, dz) : 0;
    STATE.roverAnchor.rotation.order = "YXZ";
    STATE.roverAnchor.rotation.set(
      -((pt.pitch || 0) * Math.PI) / 180.0,
      heading + Math.PI,
      ((pt.roll || 0) * Math.PI) / 180.0
    );
  }
}

function setCameraMode(mode) {
  STATE.camMode = mode;
  document.querySelectorAll(".cam-btn").forEach((b) => b.classList.toggle("active", b.dataset.cam === mode));
  if (mode === "orbital") {
    STATE.camTheta = 0.74;
    STATE.camPhi = 0.94;
    STATE.camDist = STATE.site && STATE.site.size_xy_m[0] > 400 ? 280 : 102;
  }
}

function updateDampedCamera() {
  if (!STATE.camera) return;
  if (STATE.camMode === "chase" && STATE.roverAnchor) {
    const rp = STATE.roverAnchor.position;
    const yaw = STATE.roverAnchor.rotation.y;
    const fwd = new THREE.Vector3(-Math.sin(yaw), 0, -Math.cos(yaw));
    STATE.desiredPos.copy(rp).addScaledVector(fwd, -11.5).add(new THREE.Vector3(0, 5.2, 0));
    STATE.desiredLook.copy(rp).addScaledVector(fwd, 9.0).add(new THREE.Vector3(0, 1.4, 0));
  } else if (STATE.camMode === "mastcam" && STATE.roverAnchor) {
    const rp = STATE.roverAnchor.position;
    const yaw = STATE.roverAnchor.rotation.y;
    const fwd = new THREE.Vector3(-Math.sin(yaw), 0, -Math.cos(yaw));
    STATE.desiredPos.copy(rp).add(new THREE.Vector3(0, 2.35, 0)).addScaledVector(fwd, 0.9);
    STATE.desiredLook.copy(rp).addScaledVector(fwd, 45.0).add(new THREE.Vector3(0, 1.2, 0));
  } else {
    const r = STATE.camDist;
    const t = STATE.camTarget;
    STATE.desiredPos.set(
      t.x + r * Math.sin(STATE.camPhi) * Math.sin(STATE.camTheta),
      t.y + r * Math.cos(STATE.camPhi),
      t.z + r * Math.sin(STATE.camPhi) * Math.cos(STATE.camTheta)
    );
    STATE.desiredLook.copy(t);
  }
  STATE.camera.position.lerp(STATE.desiredPos, 0.11);
  STATE.camera.lookAt(STATE.desiredLook);
}

function handleBoulderClick(event) {
  if (!STATE.boulderClickables.length || !STATE.camera) return;
  const rect = $("worldCanvas").getBoundingClientRect();
  const mouse = new THREE.Vector2(
    ((event.clientX - rect.left) / rect.width) * 2 - 1,
    -((event.clientY - rect.top) / rect.height) * 2 + 1
  );
  STATE.raycaster.setFromCamera(mouse, STATE.camera);
  const hits = STATE.raycaster.intersectObjects(STATE.boulderClickables, false);
  if (!hits.length) return;
  const hit = hits[0];
  const list = hit.object.userData && hit.object.userData.boulders;
  if (!list || hit.instanceId == null) return;
  const b = list[hit.instanceId];
  if (!b) return;
  $("boulderDetails").innerHTML =
    `ID: <b>${b.id}</b><br/>` +
    `Local XY: (${b.x.toFixed(1)}m, ${b.y.toFixed(1)}m)<br/>` +
    `Height: <b>${b.h.toFixed(2)} m</b> | Shadow: ${b.shadow_len.toFixed(2)} m<br/>` +
    `Slope: ${b.slope.toFixed(1)}° | Conf: ${(b.conf * 100).toFixed(0)}%<br/>` +
    `Source: <code>${b.source}</code>`;
  $("boulderInspector").hidden = false;
}

/* ============================================================================
 * 6. 708-HOUR LUNAR SYNODIC SUN SCRUBBER
 * ============================================================================ */
function applyLunarSunHour(hourVal) {
  STATE.lunarHour = hourVal;
  const site = STATE.site;
  if (!site || site.body !== "moon" || !site.lunar_708h) return;
  const l708 = site.lunar_708h;
  const frames = l708.frames || l708.hourly_frames || [];
  let az = (site.sun_az_deg + (hourVal / 708.73) * 360.0) % 360.0;
  let el = site.sun_el_deg + 1.45 * Math.sin((2 * Math.PI * hourVal) / 708.73);
  let litPct = (l708.mean_illumination_frac || 0.55) * 100;
  let tempK = 115.0;

  let frameUrl = null;
  if (frames.length >= 2) {
    const idx = Math.min(frames.length - 1, Math.round((hourVal / 708.0) * (frames.length - 1)));
    const f = frames[idx];
    az = f.sun_az_deg != null ? f.sun_az_deg : az;
    el = f.sun_el_deg != null ? f.sun_el_deg : el;
    if (f.illuminated_frac != null) litPct = f.illuminated_frac * 100;
    if (f.surface_temp_k != null) tempK = f.surface_temp_k;
    frameUrl = f.frame_url || null;
  }

  if (frameUrl && STATE.coreTerrainMat) {
    const sunTex = getTexture(frameUrl, true);
    if (sunTex && STATE.coreTerrainMat.map !== sunTex) {
      STATE.coreTerrainMat.map = sunTex;
      STATE.coreTerrainMat.needsUpdate = true;
    }
  }

  $("lunarHourLabel").textContent = `Hour ${Math.round(hourVal)}h (Day ${(hourVal / 24.0).toFixed(1)} / 29.5)`;
  $("lunarSunElAz").textContent = `El ${el.toFixed(2)}° / Az ${az.toFixed(0)}°`;
  $("lunarLitPct").textContent = `${litPct.toFixed(1)}%`;
  $("lunarTempK").textContent = `${tempK.toFixed(0)} K`;
  $("lunarMaxEclipse").textContent = `${(l708.max_eclipse_hr || 353).toFixed(0)}h`;
  updateSunVector(az, el, true);
}

function animateLoop() {
  requestAnimationFrame(animateLoop);
  if (STATE.view !== "lab") return;
  if (STATE.playing) {
    STATE.progress = (STATE.progress + 0.0032) % 1.0;
    $("roverScrubber").value = Math.round(STATE.progress * 100);
    updateRoverPose();
  }
  if (STATE.sunPlaying && STATE.site && STATE.site.body === "moon") {
    STATE.lunarHour = (STATE.lunarHour + 2.2) % 708;
    $("lunarHourSlider").value = Math.round(STATE.lunarHour);
    applyLunarSunHour(STATE.lunarHour);
  }
  if (STATE.ingenuityAnchor && STATE.roverAnchor) {
    const tSec = performance.now() * 0.001;
    const rp = STATE.roverAnchor.position;
    STATE.ingenuityAnchor.position.set(rp.x + 6.5, rp.y + 4.8 + Math.sin(tSec * 2.1) * 0.35, rp.z - 5.2);
    STATE.ingenuityAnchor.rotation.y = tSec * 0.45;
  }
  updateDampedCamera();
  if (STATE.renderer && STATE.scene && STATE.camera) {
    STATE.renderer.render(STATE.scene, STATE.camera);
  }
}

/* ============================================================================
 * 7. CHARTS (Telemetry Slip & 3-Domain Science Benchmarks)
 * ============================================================================ */
function drawTelemetryChart() {
  const canvas = $("telemetryCanvas");
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  const W = canvas.width, H = canvas.height;
  ctx.clearRect(0, 0, W, H);
  ctx.fillStyle = "#050a15";
  ctx.fillRect(0, 0, W, H);

  const site = STATE.site;
  if (!site) return;
  const arm = site.arms[STATE.armKey];
  const nasaWps = (site.nasa_truth && site.nasa_truth.waypoints) || [];
  const scm = (arm && arm.scm_trace) || [];
  const cf = STATE.cfCurve || [];

  const pad = { l: 46, r: 16, t: 14, b: 28 };
  const pw = W - pad.l - pad.r, ph = H - pad.t - pad.b;

  const maxDist = Math.max(
    10,
    ...(site.body === "mars" ? nasaWps.map((p) => p.dist || 0) : [0]),
    ...scm.map((p) => p.dist || 0),
    ...cf.map((p) => p.dist || 0)
  );
  const rawMaxSlip = Math.max(
    0.40,
    ...(site.body === "mars" ? nasaWps.map((p) => p.slip || 0) : [0]),
    ...scm.map((p) => p.slip || 0),
    ...cf.map((p) => p.slip || 0)
  );
  const maxSlip = Math.min(1.0, Math.ceil(rawMaxSlip * 5) / 5);

  ctx.strokeStyle = "#1c2c4a";
  ctx.lineWidth = 1;
  ctx.fillStyle = "#bdd0ee";
  ctx.font = "11px ui-monospace, Menlo, Consolas, monospace";
  for (let i = 0; i <= 4; i++) {
    const y = pad.t + ph * (1 - i / 4);
    ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(W - pad.r, y); ctx.stroke();
    ctx.fillText(`${Math.round((maxSlip * i * 100) / 4)}%`, 5, y + 4);
  }
  ctx.fillText("0m", pad.l, H - 8);
  ctx.fillText(`${(maxDist * 0.5).toFixed(0)}m`, pad.l + pw * 0.5 - 12, H - 8);
  ctx.fillText(`${maxDist.toFixed(0)}m traverse`, W - 92, H - 8);

  const plotLine = (pts, color, dashed = false, width = 2.1) => {
    if (pts.length < 2) return;
    ctx.save();
    ctx.strokeStyle = color;
    ctx.lineWidth = width;
    if (dashed) ctx.setLineDash([6, 4]);
    ctx.beginPath();
    pts.forEach((p, i) => {
      const x = pad.l + (Math.min(maxDist, p.dist || 0) / maxDist) * pw;
      const y = pad.t + ph * (1 - Math.min(maxSlip, Math.max(0, p.slip || 0)) / maxSlip);
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    });
    ctx.stroke();
    ctx.restore();
  };

  if (site.body === "mars") plotLine(nasaWps, "#38bdf8", false, 2.0);
  plotLine(scm, "#ff6b3d", false, 2.0);
  plotLine(cf, "#fbbf24", true, 2.3);
}

function drawAblationChart() {
  const canvas = $("ablationCanvas");
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  const W = canvas.width, H = canvas.height;
  ctx.clearRect(0, 0, W, H);
  ctx.fillStyle = "#050a15";
  ctx.fillRect(0, 0, W, H);

  const manifest = STATE.manifest || {};
  const blindRep = manifest.benchmark_reports && manifest.benchmark_reports.blind_leaderboard;
  const sciRep = manifest.science_reports || {};
  const galeRep = sciRep.gale_cross_mission;
  const lunarRep = sciRep.lunar_mission_study;

  let entries = [];
  let maxVal = 34;
  let unit = "%";

  if (STATE.ablationMode === "gale") {
    const arms = galeRep && (galeRep.arms || galeRep.arm_summary);
    if (arms) {
      const pick = (k) => arms[k] && (arms[k].slip_mae_mean ?? arms[k].mean_slip_mae) * 100;
      entries = [
        ["Bare DTM", pick("bare_dtm"), "#64748b"],
        ["Static CV", pick("static_cv"), "#60a5fa"],
        ["Const Soil", pick("const_soil"), "#94a3b8"],
        ["No TI/SfS", pick("no_ti_sfs"), "#f59e0b"],
        ["AstroCompile", pick("astrocompile"), "#10b981"],
      ].filter((x) => x[1] != null);
      const acA = arms.astrocompile || {};
      const cvA = arms.static_cv || {};
      const brA = arms.bare_dtm || {};
      const hz = acA.hazard_detection || {};
      const f1 = hz.f1 != null ? `Trap F1 ${Number(hz.f1).toFixed(2)}` : "";
      const l1Drop = (brA.orbital_l1_mean && acA.orbital_l1_mean != null)
        ? `L1 -${(((brA.orbital_l1_mean - acA.orbital_l1_mean) / brA.orbital_l1_mean) * 100).toFixed(1)}%`
        : "L1 -63.1%";
      const dropCv = (cvA.slip_mae_mean && acA.slip_mae_mean != null)
        ? `-${(((cvA.slip_mae_mean - acA.slip_mae_mean) / Math.max(cvA.slip_mae_mean, 1e-6)) * 100).toFixed(0)}% vs Static CV`
        : "";
      const nGale = (galeRep && galeRep.n_sites) || acA.n_sites || 20;
      $("ablationTitle").textContent = `Gale Crater Cross-Mission (Curiosity, N=${nGale})`;
      $("ablationBadge").textContent = [dropCv, f1, l1Drop].filter(Boolean).join(" · ");
      $("ablationNote").textContent = "Slip MAE (%)";
      maxVal = Math.max(24, ...entries.map((e) => e[1] * 1.28));
    }
  } else if (STATE.ablationMode === "lunar") {
    const routes = lunarRep && (lunarRep.routes || lunarRep.strategies);
    if (routes && typeof routes === "object") {
      const order = [
        ["geometric", "Geometric", "#ef4444"],
        ["solar_only", "Solar-Only", "#f59e0b"],
        ["terrain_only", "Terrain-Only", "#38bdf8"],
        ["astrocompile", "AstroCompile", "#10b981"],
      ];
      entries = order
        .filter(([k]) => routes[k])
        .map(([k, lbl, col]) => [
          lbl,
          routes[k].pred_p95_slip_pct ?? routes[k].corridor_max_eclipse_hr ?? 0,
          col,
          routes[k].corridor_max_eclipse_hr,
          routes[k].battery_survivable_viper,
        ]);
      unit = "%";
      const cp = routes.astrocompile;
      const geo = routes.geometric;
      const eclStr = cp ? `Eclipse ${cp.corridor_max_eclipse_hr.toFixed(1)}h (Survivable)` : "Coupled Safe Corridor";
      const slipDrop = (cp && geo && geo.pred_p95_slip_pct)
        ? `-${(((geo.pred_p95_slip_pct - cp.pred_p95_slip_pct) / geo.pred_p95_slip_pct) * 100).toFixed(0)}% p95 Slip · `
        : "";
      $("ablationTitle").textContent = "Artemis III 1 km Shackleton (708h)";
      $("ablationBadge").textContent = `${slipDrop}${eclStr}`;
      $("ablationNote").textContent = "Limit ≤354.4h";
      maxVal = Math.max(34, ...entries.map((e) => e[1] * 1.25));
    }
  } else if (blindRep && blindRep.arm_summary) {
    const armSum = blindRep.arm_summary;
    entries = [
      ["Bare DTM", armSum.bare_dtm && armSum.bare_dtm.slip_mae_mean * 100, "#64748b"],
      ["Static CV", armSum.naive_cv && armSum.naive_cv.slip_mae_mean * 100, "#94a3b8"],
      ["Base VLM", armSum.local_vlm_base && armSum.local_vlm_base.slip_mae_mean * 100, "#38bdf8"],
      ["AstroCompile", armSum.local_vlm_evolved && armSum.local_vlm_evolved.slip_mae_mean * 100, "#10b981"],
    ].filter((x) => x[1] != null);

    const sig = blindRep.significance_tests
      && blindRep.significance_tests.local_vlm_evolved_vs_local_vlm_base
      && blindRep.significance_tests.local_vlm_evolved_vs_local_vlm_base.slip_longitudinal_mae;
    const baseV = armSum.local_vlm_base ? armSum.local_vlm_base.slip_mae_mean : 0.2741;
    const evolV = armSum.local_vlm_evolved ? armSum.local_vlm_evolved.slip_mae_mean : 0.1243;
    const redPct = ((baseV - evolV) / Math.max(baseV, 1e-6)) * 100.0;
    const pBoot = sig && sig.bootstrap_p_two_sided != null ? sig.bootstrap_p_two_sided : 0.0002;
    const wins = sig && sig.wins_ties_losses ? `${sig.wins_ties_losses[0]}/${sig.n_pairs || 10}` : "9/10";
    $("ablationTitle").textContent = "Jezero Crater Blind Test (N=10)";
    $("ablationBadge").textContent = `-${redPct.toFixed(1)}% · p=${pBoot.toFixed(4)} · ${wins} wins`;
    $("ablationNote").textContent = "N=10 Blind (%)";
    maxVal = 34;
  }
  if (!entries.length) return;

  const pad = { l: 42, r: 10, t: 22, b: 26 };
  const pw = W - pad.l - pad.r, ph = H - pad.t - pad.b;
  const bw = (pw / entries.length) * 0.56;

  ctx.strokeStyle = "#1a2946";
  ctx.lineWidth = 1;
  ctx.fillStyle = "#bdd0ee";
  ctx.font = "10.5px ui-monospace, Menlo, Consolas, monospace";
  for (let i = 0; i <= 3; i++) {
    const valTick = Math.round((maxVal * i) / 3);
    const y = pad.t + ph * (1 - i / 3);
    ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(W - pad.r, y); ctx.stroke();
    ctx.fillText(`${valTick}${unit}`, 4, y + 3.5);
  }

  entries.forEach((entry, i) => {
    const [label, val, col, extraEcl, extraOk] = entry;
    const cx = pad.l + (i + 0.5) * (pw / entries.length);
    const x = cx - bw / 2;
    const bh = Math.min(ph, (val / maxVal) * ph);
    const y = pad.t + ph - bh;
    ctx.fillStyle = col;
    ctx.fillRect(x, y, bw, bh);

    ctx.textAlign = "center";
    ctx.fillStyle = col === "#10b981" ? "#34d399" : "#e6eefc";
    ctx.font = col === "#10b981"
      ? "bold 10.6px ui-monospace, Menlo, Consolas, monospace"
      : "10.2px ui-monospace, Menlo, Consolas, monospace";
    const topStr = extraEcl != null
      ? `${val.toFixed(1)}% (${extraEcl.toFixed(0)}h${extraOk ? "✓" : "✗"})`
      : `${val.toFixed(1)}${unit}`;
    ctx.fillText(topStr, cx, y - 5);

    ctx.fillStyle = "#c5d6f2";
    ctx.font = "10.1px ui-monospace, Menlo, Consolas, monospace";
    ctx.fillText(label, cx, H - 8);
  });
  ctx.textAlign = "left";
}

/* ============================================================================
 * 8. UI RENDERING & LAZY CINEMA VIDEO THEATER SYNC (Zero Duplicate MP4 Fetches)
 * ============================================================================ */
function updateCinemaTheater(site, arm) {
  const vidEl = $("cinemaVideo");
  const phEl = $("videoPlaceholder");
  const selEl = $("videoSelect");
  const globVids = (STATE.manifest && STATE.manifest.cinema_videos) || [];

  const siteMp4 = site.assets && site.assets.flythrough_mp4;
  const fallbackMp4 = globVids.length ? globVids[0].url : null;
  const activeUrl = siteMp4 || fallbackMp4;

  if (globVids.length > 1) {
    selEl.hidden = false;
    selEl.innerHTML = "";
    globVids.forEach((v) => {
      const opt = document.createElement("option");
      opt.value = v.url;
      opt.textContent = `${v.title} (${v.size_mb} MB)`;
      if (v.url === activeUrl) opt.selected = true;
      selEl.appendChild(opt);
    });
    selEl.onchange = () => {
      vidEl.dataset.rawSrc = selEl.value;
      vidEl.src = bustUrl(selEl.value);
      vidEl.play().catch(() => {});
    };
  } else {
    selEl.hidden = true;
  }

  vidEl.dataset.pendingSrc = activeUrl || "";

  if (activeUrl) {
    vidEl.hidden = false;
    phEl.hidden = true;
    $("videoTitle").textContent = "Blender 4.2 Cycles OptiX Cinema Flythrough (1080p 30fps)";
    if (STATE.view === "lab" && STATE.leftTab === "video") {
      if (vidEl.dataset.rawSrc !== activeUrl) {
        vidEl.dataset.rawSrc = activeUrl;
        vidEl.src = bustUrl(activeUrl);
      }
      vidEl.play().catch(() => {});
    }
  } else {
    vidEl.hidden = true;
    phEl.hidden = false;
    $("videoFallbackStill").src = bustUrl(
      (arm.images && (arm.images.cycles_hero || arm.images.navcam_render)) || site.assets.hirise_ortho || ""
    );
  }
}

function renderSiteUI() {
  const site = STATE.site;
  if (!site) return;
  const arm = site.arms[STATE.armKey];
  if (!arm) return;
  const isMoon = site.body === "moon";

  $("siteSubtitle").textContent = site.subtitle;
  const bodyBadge = $("hudBodyBadge");
  bodyBadge.textContent = isMoon ? "MOON 1.625 m/s²" : "MARS 3.72 m/s²";
  bodyBadge.className = "mini-badge" + (isMoon ? " moon" : "");

  const m = arm.metrics || {};
  $("kpiSlipLabel").textContent = isMoon ? "Sim p95 Slip" : "Slip MAE";
  $("kpiSlip").textContent = m.slip_longitudinal_mae != null
    ? `${(m.slip_longitudinal_mae * 100).toFixed(2)}%`
    : (m.mean_sim_slip != null ? `${(m.mean_sim_slip * 100).toFixed(1)}%` : "Zero-Shot");
  $("kpiIouLabel").textContent = isMoon ? "Shadow Frac" : "Shadow IoU";
  $("kpiIou").textContent = m.orbital_shadow_iou != null ? m.orbital_shadow_iou.toFixed(3) : "--";
  $("kpiNavcamLabel").textContent = isMoon ? "Solar Grazing" : "Navcam RMSE";
  $("kpiNavcam").textContent = m.navcam_horizon_rmse_px != null ? `${m.navcam_horizon_rmse_px.toFixed(1)} px` : (isMoon ? "1.18° Sun" : "Cycles Render");

  const armPillEl = $("kpiArmPill");
  const armMeta = isMoon
    ? { text: "AstroCompile Lunar (VIPER)", cls: "accent" }
    : (site.rover_model === "curiosity"
      ? { text: "AstroCompile (Curiosity)", cls: "accent-amber" }
      : (ARM_BADGE_META[STATE.armKey] || { text: arm.label, cls: "accent" }));
  armPillEl.className = `kpi-pill ${armMeta.cls}`;
  $("kpiActiveArm").textContent = armMeta.text;

  document.querySelectorAll("#soilLegend span[data-body]").forEach((el) => {
    el.hidden = el.dataset.body !== site.body;
  });
  $("optPsr").hidden = !isMoon;
  if (!isMoon && STATE.overlayMode === "psr") {
    STATE.overlayMode = "photo";
    $("overlayMode").value = "photo";
  }
  $("lunarScrubberBar").hidden = !isMoon;
  if (!isMoon) {
    STATE.sunPlaying = false;
    $("btnPlaySun").innerHTML = "&#9728; Play 708h Sun";
  }

  const ffTag = site.farfield ? ` | ${site.farfield.size_xy_m[0]}m Horizon` : "";
  const tiTag = (site.themis_ti && (site.themis_ti.mean_ti || site.themis_ti.ti_mean))
    ? ` | THEMIS TI ${Number(site.themis_ti.mean_ti || site.themis_ti.ti_mean).toFixed(0)}`
    : "";
  $("worldStatsLine").textContent = isMoon
    ? `${site.size_xy_m[0]}×${site.size_xy_m[1]}m LROC${ffTag} | Relief ${site.relief_m}m | ${arm.boulders.length} Rocks | 1.18° Sun`
    : `${site.size_xy_m[0]}×${site.size_xy_m[1]}m HiRISE${ffTag}${tiTag} | ${arm.boulders.length} Fractured Rocks`;

  const hasCycles = Boolean((arm.images && arm.images.cycles_navcam) || (site.assets && site.assets.cycles_navcam));
  const simImg = (arm.images && (arm.images.cycles_navcam || arm.images.navcam_render || arm.images.orbital_hapke))
    || (site.assets && (site.assets.cycles_navcam || site.assets.hirise_ortho)) || "";
  $("imgRealNavcam").src = bustUrl((site.assets && (site.assets.real_navcam || site.assets.hirise_ortho)) || "");
  $("imgSimNavcam").src = bustUrl(simImg);
  $("swipeLabelLeft").textContent = isMoon ? "LROC NAC Orbital Reference" : "Real NASA Observation";
  $("swipeLabelRight").textContent = isMoon
    ? "AstroCompile VIPER Render (1.18° Sun)"
    : (hasCycles ? "AstroCompile Cycles Render" : "AstroCompile Hapke Render");

  $("imgHiriseOrtho").src = bustUrl((site.assets && site.assets.hirise_ortho) || "");
  $("capHirise").textContent = `${isMoon ? "LROC NAC" : "HiRISE"} ${site.hirise_obs_id || ""} (Sun el ${site.sun_el_deg.toFixed(1)}°)`;

  const sfsHill = site.assets && site.assets.sfs_hillshade;
  $("imgOrbitalDiff").src = bustUrl(sfsHill || (arm.images && (arm.images.orbital_diff || arm.images.orbital_hapke)) || site.assets.hirise_ortho || "");
  $("capOrbitalDiff").textContent = sfsHill
    ? "0.25m Differentiable Hapke SfS Micro-Relief"
    : (isMoon ? "Mitsuba 3 Lunar Hapke (1.18° Grazing Sun)" : "Dark-Mode Shadow Diff (Green=TP, Cyan=FP, Red=FN)");

  updateCinemaTheater(site, arm);

  $("telemetryChartTitle").textContent = isMoon
    ? "Zero-Shot PyChrono ChViper SCM Slip Prediction (1.625 m/s²)"
    : (site.rover_model === "curiosity"
      ? "Real NASA MSL Curiosity VO Slip vs. AstroCompile"
      : "Real NASA PDS4 VO Slip vs. AstroCompile");
  $("lgNasaItem").hidden = isMoon;

  const pills = $("armPills");
  pills.innerHTML = "";
  Object.entries(site.arms).forEach(([k, v]) => {
    const btn = document.createElement("button");
    btn.className = "arm-pill" + (k === STATE.armKey ? " active" : "");
    btn.textContent = isMoon
      ? "AstroCompile Lunar (VIPER)"
      : (site.rover_model === "curiosity" ? "AstroCompile (THEMIS TI + 0.25m SfS)" : (ARM_SHORT_LABELS[k] || v.label));
    btn.title = v.label;
    btn.onclick = () => {
      STATE.armKey = k;
      renderSiteUI();
    };
    pills.appendChild(btn);
  });

  $("worldSpecJson").textContent = JSON.stringify(arm.world_spec_compact, null, 2);
  $("sldGrav").value = site.gravity_mps2.toFixed(2);
  computeLocalCounterfactual(site, arm);
  rebuild3DWorld();
}

async function selectSite(key) {
  if (!STATE.manifest) return;
  const entry = STATE.manifest.sites.find((s) => s.key === key) || STATE.manifest.sites[0];
  if (!entry) return;
  document.querySelectorAll(".site-btn").forEach((b) => {
    b.classList.toggle("active", b.dataset.siteKey === entry.key);
  });
  if (!STATE.siteCache[entry.key]) {
    const resp = await fetch(bustUrl(entry.file));
    STATE.siteCache[entry.key] = await resp.json();
  }
  STATE.site = STATE.siteCache[entry.key];
  STATE.armKey = STATE.site.default_arm;
  STATE.progress = 0.0;
  STATE.lunarHour = 0;
  $("lunarHourSlider").value = 0;
  $("roverScrubber").value = 0;
  $("boulderInspector").hidden = true;
  $("sldLambda").value = "1.00";
  $("sldFric").value = "0";
  $("sldSlope").value = "0";
  setCameraMode("orbital");
  renderSiteUI();
}

async function ensureLabBooted(siteKey = null) {
  if (!STATE.manifest) return;
  if (!STATE.labBooted) {
    const bar = $("siteBar");
    bar.innerHTML = "";
    STATE.manifest.sites.forEach((s) => {
      const btn = document.createElement("button");
      const cls = s.body === "moon" ? " moon" : (s.rover_model === "curiosity" ? " gale" : "");
      btn.className = "site-btn" + cls;
      btn.dataset.siteKey = s.key;
      btn.title = `${s.title} — ${s.badge}`;
      btn.innerHTML = `<span class="st-title">${s.title}</span><span class="st-badge">${s.badge}</span>`;
      btn.onclick = () => selectSite(s.key);
      bar.appendChild(btn);
    });
    if (STATE.manifest.science_reports && STATE.manifest.science_reports.gale_cross_mission) {
      STATE.ablationMode = "gale";
      document.querySelectorAll(".ab-tab").forEach((b) => b.classList.toggle("active", b.dataset.abMode === "gale"));
    }
    drawAblationChart();
    STATE.labBooted = true;
  }
  const target = siteKey || (STATE.site ? STATE.site.key : STATE.manifest.sites[0].key);
  if (!STATE.site || (siteKey && STATE.site.key !== siteKey)) {
    await selectSite(target);
  }
}

function wireControls() {
  // Primary view switcher & launch CTAs
  document.querySelectorAll(".view-btn").forEach((btn) => {
    btn.onclick = () => switchView(btn.dataset.view);
  });
  if ($("btnBackOverview")) {
    $("btnBackOverview").onclick = () => switchView("overview");
  }
  if ($("brandHomeLink")) {
    $("brandHomeLink").onclick = (e) => {
      e.preventDefault();
      switchView("overview");
      window.scrollTo({ top: 0, behavior: "smooth" });
    };
  }
  if ($("navLicenseLink")) {
    $("navLicenseLink").onclick = (e) => {
      if (STATE.view === "lab") {
        e.preventDefault();
        switchView("overview");
        setTimeout(() => {
          const el = $("licenseSection");
          if (el) el.scrollIntoView({ behavior: "smooth" });
        }, 40);
      }
    };
  }
  document.querySelectorAll("[data-launch-lab]").forEach((btn) => {
    btn.addEventListener("click", () => {
      switchView("lab", btn.dataset.launchLab || "seg_03");
    });
  });

  // Hero cinema video switcher
  document.querySelectorAll(".cinema-pill").forEach((btn) => {
    btn.onclick = () => setHeroVideo(btn.dataset.heroVideo);
  });

  // Landing photorealism swipe switcher + interactive pointer drag
  document.querySelectorAll("#landingSwipeTabs .pill-tab").forEach((btn) => {
    btn.onclick = () => setLandingSwipePreset(btn.dataset.swipePreset);
  });
  wireInteractiveSwipe(
    $("landingSwipeWrap"),
    $("landingSwipeSlider"),
    $("landingSwipeReal"),
    $("landingSwipeHandle")
  );

  // BibTeX copy buttons
  if ($("copyBibBtn")) $("copyBibBtn").onclick = copyBibTeX;
  if ($("heroCopyBibBtn")) $("heroCopyBibBtn").onclick = copyBibTeX;

  // Lab Left Tabs (lazy-load cinemaVideo only when Cinema Video tab opened!)
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.onclick = () => {
      document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      const tgt = btn.dataset.leftTab;
      STATE.leftTab = tgt;
      $("leftTabNavcam").classList.toggle("active", tgt === "navcam");
      $("leftTabVideo").classList.toggle("active", tgt === "video");
      $("leftTabOrbital").classList.toggle("active", tgt === "orbital");
      const vidEl = $("cinemaVideo");
      if (vidEl) {
        if (tgt === "video") {
          const pending = vidEl.dataset.pendingSrc;
          if (pending && vidEl.dataset.rawSrc !== pending) {
            vidEl.dataset.rawSrc = pending;
            vidEl.src = bustUrl(pending);
          }
          vidEl.play().catch(() => {});
        } else if (!vidEl.paused) {
          vidEl.pause();
        }
      }
    };
  });

  // Lab NASA vs Cycles interactive swipe
  wireInteractiveSwipe($("navcamSwipe"), $("swipeSlider"), $("imgRealNavcam"), $("swipeHandle"));

  document.querySelectorAll(".cam-btn").forEach((btn) => {
    btn.onclick = () => setCameraMode(btn.dataset.cam);
  });

  $("overlayMode").onchange = (e) => {
    STATE.overlayMode = e.target.value;
    rebuild3DWorld();
  };
  $("chkBoulders").onchange = (e) => { STATE.showBoulders = e.target.checked; rebuild3DWorld(); };
  $("chkTracks").onchange = (e) => { STATE.showTracks = e.target.checked; rebuild3DWorld(); };
  $("btnCloseBoulder").onclick = () => { $("boulderInspector").hidden = true; };

  $("btnPlayPause").onclick = () => {
    STATE.playing = !STATE.playing;
    $("btnPlayPause").innerHTML = STATE.playing ? "&#10074;&#10074; Pause" : "&#9654; Play Rover";
  };
  $("roverScrubber").oninput = (e) => {
    STATE.progress = parseFloat(e.target.value) / 100.0;
    updateRoverPose();
  };

  $("lunarHourSlider").oninput = (e) => applyLunarSunHour(parseFloat(e.target.value));
  $("btnPlaySun").onclick = () => {
    STATE.sunPlaying = !STATE.sunPlaying;
    $("btnPlaySun").innerHTML = STATE.sunPlaying ? "&#10074;&#10074; Pause Sun" : "&#9728; Play 708h Sun";
  };

  document.querySelectorAll(".ab-tab").forEach((btn) => {
    btn.onclick = () => {
      document.querySelectorAll(".ab-tab").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      STATE.ablationMode = btn.dataset.abMode;
      drawAblationChart();
    };
  });

  ["sldGrav", "sldLambda", "sldFric", "sldSlope"].forEach((id) => {
    $(id).oninput = () => {
      if (STATE.site && STATE.armKey) computeLocalCounterfactual(STATE.site, STATE.site.arms[STATE.armKey]);
    };
  });
  $("btnResetCf").onclick = () => {
    if (!STATE.site) return;
    $("sldGrav").value = STATE.site.gravity_mps2.toFixed(2);
    $("sldLambda").value = "1.00";
    $("sldFric").value = "0";
    $("sldSlope").value = "0";
    computeLocalCounterfactual(STATE.site, STATE.site.arms[STATE.armKey]);
  };
}

async function boot() {
  wireControls();
  const heroVid = $("heroVideo");
  if (heroVid) heroVid.dataset.heroKey = "mars";

  try {
    const resp = await fetch(bustUrl("./showcase_data/manifest.json"));
    STATE.manifest = await resp.json();
    const nRovers = Object.keys(STATE.manifest.rover_models || {}).length;
    const nVid = (STATE.manifest.cinema_videos || []).length;
    $("serverStatus").textContent =
      `Static Ready | ${STATE.manifest.sites.length} Sites | ${nRovers} NASA 3D Rovers | ${nVid} Cycles Flythroughs | Client-Side Physics`;

    // Support direct deep links (#lab or #lab/lunar_shackleton)
    const hash = window.location.hash || "";
    if (hash === "#lab" || hash.startsWith("#lab/")) {
      const siteFromHash = hash.startsWith("#lab/") ? hash.slice(5) : null;
      await switchView("lab", siteFromHash);
    }
  } catch (err) {
    $("serverStatus").textContent = `Error loading showcase_data/manifest.json: ${err}`;
  }
}

/* -------------------------------------------------------------------------- */
/* Subtle Footer View Counter (PV + UV via Abacus, zero tracking cookies)     */
/* -------------------------------------------------------------------------- */
async function initVisitCounter() {
  const el = document.getElementById("visitStats");
  if (!el) return;
  const ns = "zcablii-astrocompile-site";
  const host = (window.location.hostname || "").toLowerCase();
  const isLocal = !host || host === "localhost" || host === "127.0.0.1" || window.location.protocol === "file:";
  const base = "https://abacus.jasoncameron.dev";

  const fetchVal = async (path) => {
    try {
      const res = await fetch(`${base}/${path}`, { mode: "cors", cache: "no-store" });
      if (!res.ok) return null;
      const data = await res.json();
      return typeof data?.value === "number" && data.value >= 0 ? data.value : null;
    } catch {
      return null;
    }
  };

  let uvAlready = false;
  try {
    uvAlready = window.localStorage.getItem("astrocompile_uv_seen") === "1";
  } catch {
    uvAlready = false;
  }

  const pvPath = isLocal ? `get/${ns}/views` : `hit/${ns}/views`;
  const uvPath = (isLocal || uvAlready) ? `get/${ns}/visitors` : `hit/${ns}/visitors`;

  const [pv, uv] = await Promise.all([fetchVal(pvPath), fetchVal(uvPath)]);
  if (!isLocal && !uvAlready && uv !== null) {
    try { window.localStorage.setItem("astrocompile_uv_seen", "1"); } catch {}
  }

  if (pv === null && uv === null) return;
  const parts = [];
  if (pv !== null) parts.push(`${pv.toLocaleString()} views`);
  if (uv !== null) parts.push(`${uv.toLocaleString()} visitors`);
  el.textContent = `· ${parts.join(" · ")}`;
  el.hidden = false;
}

boot();
initVisitCounter();
