// Renders whatever the backend's scene message describes. Z is up, as in pybullet.
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { OBJLoader } from "three/addons/loaders/OBJLoader.js";
import { STLLoader } from "three/addons/loaders/STLLoader.js";
import { ColladaLoader } from "three/addons/loaders/ColladaLoader.js";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { RoundedBoxGeometry } from "three/addons/geometries/RoundedBoxGeometry.js";
import { RoomEnvironment } from "three/addons/environments/RoomEnvironment.js";
import { toCreasedNormals } from "three/addons/utils/BufferGeometryUtils.js";

const ROBOT_TINT = 0xb4b8bd;
const meshCache = new Map();

export class Viewer {
  constructor(canvas) {
    this.renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = THREE.PCFShadowMap; // shadow.radius only blurs with PCF, not PCFSoft
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.scene = new THREE.Scene();
    this.scene.background = backdrop();
    this.camera = new THREE.PerspectiveCamera(40, 1, 0.01, 20);
    this.camera.up.set(0, 0, 1);
    this.camera.position.set(0.9, -0.9, 0.75);
    this.controls = new OrbitControls(this.camera, canvas);
    this.controls.target.set(0, 0, 0.1);
    this.controls.update();

    // soft image-based fill so shadowed sides aren't flat
    const pmrem = new THREE.PMREMGenerator(this.renderer);
    this.scene.environment = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
    this.scene.environmentIntensity = 0.5;
    this.scene.add(new THREE.HemisphereLight(0xffffff, 0x6b6358, 0.5));
    const sun = new THREE.DirectionalLight(0xffffff, 2.0);
    sun.position.set(0.6, -0.8, 1.6);
    sun.castShadow = true;
    sun.shadow.mapSize.set(2048, 2048);
    sun.shadow.intensity = 0.55;
    sun.shadow.radius = 6;
    sun.shadow.bias = -0.0004;
    sun.shadow.normalBias = 0.01;
    this.sun = sun;
    Object.assign(sun.shadow.camera, { left: -1, right: 1, top: 1, bottom: -1, near: 0.1, far: 4 });
    this.scene.add(sun);

    this.root = new THREE.Group();
    this.scene.add(this.root);
    this.nodes = [];
    this.bodies = [];
    this.effects = [];          // markers and highlight boxes that fade out
    this.ghost = null;
    new ResizeObserver(() => this.resize()).observe(canvas);
    this.renderer.setAnimationLoop(() => {
      this.tick();
      this.renderer.render(this.scene, this.camera);
    });
  }

  resize() {
    const c = this.renderer.domElement;
    this.renderer.setSize(c.clientWidth, c.clientHeight, false);
    this.camera.aspect = c.clientWidth / Math.max(c.clientHeight, 1);
    this.camera.updateProjectionMatrix();
  }

  load(msg) {
    if (msg.engine === "mujoco") msg = fromMujoco(msg);
    this.root.clear();
    if (msg.camera && msg.scene !== this.sceneName) {   // new scene: frame it
      this.sceneName = msg.scene;
      this.camera.position.set(...msg.camera.pos);
      this.controls.target.set(...msg.camera.target);
      this.controls.update();
      const e = msg.camera.extent;
      const res = e > 1.5 ? 4096 : 2048;     // a room needs a sharper shadow map than a tabletop
      if (this.sun.shadow.mapSize.x !== res) {
        this.sun.shadow.mapSize.set(res, res);
        this.sun.shadow.map?.dispose();
        this.sun.shadow.map = null;
      }
      Object.assign(this.sun.shadow.camera, { left: -e, right: e, top: e, bottom: -e, far: 4 * e + 2 });
      this.sun.position.set(0.6 * e, -0.8 * e, 1.6 * e + 0.6);
      this.sun.shadow.camera.updateProjectionMatrix();
      this.camera.far = 10 * e + 10;
      this.camera.updateProjectionMatrix();
    }
    this.ghostEnd(0);
    this.bodies = msg.nodes.map((n) => n.body);
    this.nodes = msg.nodes.map((node) => {
      const g = new THREE.Group();
      g.matrixAutoUpdate = true;
      for (const v of node.visuals) this.addVisual(g, v, node.body, msg.tint);
      this.root.add(g);
      return g;
    });
    this.frame(msg.frame);
  }

  frame(poses) {
    if (ArrayBuffer.isView(poses)) {       // MuJoCo: one flat array, 7 numbers per node
      for (let i = 0; i < this.nodes.length && 7 * i < poses.length; i++) {
        this.nodes[i].position.set(poses[7 * i], poses[7 * i + 1], poses[7 * i + 2]);
        this.nodes[i].quaternion.set(poses[7 * i + 3], poses[7 * i + 4], poses[7 * i + 5], poses[7 * i + 6]);
      }
      return;
    }
    poses.forEach((p, i) => {
      const g = this.nodes[i];
      if (!g) return;
      g.position.set(p[0], p[1], p[2]);
      g.quaternion.set(p[3], p[4], p[5], p[6]);
    });
  }

  // --- overlays ---------------------------------------------------------------------
  tick() {
    const now = performance.now();
    this.effects = this.effects.filter((e) => {
      const k = (now - e.t0) / e.ms;
      if (k >= 1) {
        this.scene.remove(e.obj);
        return false;
      }
      e.obj.traverse((o) => { if (o.material) o.material.opacity = e.opacity * (1 - k * k); });
      return true;
    });
  }

  fade(obj, ms, opacity = 1) {
    obj.traverse((o) => { if (o.material) o.material.transparent = true; });
    this.scene.add(obj);
    this.effects.push({ obj, t0: performance.now(), ms, opacity });
  }

  /** Where the robot was told to move. */
  target(pos) {
    const g = new THREE.Group();
    const mat = new THREE.MeshBasicMaterial({ color: 0xf09100, depthTest: false });
    const dot = new THREE.Mesh(new THREE.SphereGeometry(0.008, 16, 12), mat);
    const ring = new THREE.Mesh(new THREE.RingGeometry(0.018, 0.024, 32), mat.clone());
    ring.material.side = THREE.DoubleSide;
    const drop = new THREE.Line(new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(0, 0, 0), new THREE.Vector3(0, 0, -pos[2])]),
      new THREE.LineDashedMaterial({ color: 0xf09100, dashSize: 0.01, gapSize: 0.008 }));
    drop.computeLineDistances();
    g.add(dot, ring, drop);
    g.position.set(...pos);
    g.renderOrder = 10;
    this.fade(g, 2500, 0.9);
  }

  /** Box around objects the agent made predictions about. */
  highlight(names) {
    for (const name of names || []) {
      const box = new THREE.Box3();
      this.bodies.forEach((b, i) => { if (b === name) box.expandByObject(this.nodes[i]); });
      if (box.isEmpty()) continue;
      box.expandByScalar(0.008);
      this.fade(new THREE.Box3Helper(box, 0xf09100), 2500, 1);
    }
  }

  /** Translucent replay of a simulate() rehearsal. */
  ghostStart() {
    this.ghostEnd(0);
    const mat = new THREE.MeshStandardMaterial({ color: 0x6fa8dc, transparent: true, opacity: 0.35, depthWrite: false });
    this.ghost = new THREE.Group();
    this.ghostNodes = this.nodes.map((g, i) => {
      if (this.bodies[i] === "table" || this.bodies[i] === "floor") return null;
      const c = g.clone(true);
      c.traverse((o) => { if (o.isMesh) { o.material = mat; o.castShadow = false; } });
      this.ghost.add(c);
      return c;
    });
    this.scene.add(this.ghost);
  }

  ghostFrame(poses) {
    if (!this.ghost) this.ghostStart();
    poses.forEach((p, i) => {
      const g = this.ghostNodes[i];
      if (!g) return;
      g.position.set(p[0], p[1], p[2]);
      g.quaternion.set(p[3], p[4], p[5], p[6]);
    });
  }

  ghostEnd(ms = 900) {
    if (!this.ghost) return;
    const g = this.ghost;
    this.ghost = null;
    if (ms) this.fade(g, ms, 0.35);
    else this.scene.remove(g);
  }

  addVisual(group, v, body, tint) {
    const isRobot = body === "robot";
    const [r, gr, b, a] = v.rgba;
    const white = r > 0.99 && gr > 0.99 && b > 0.99;
    // pybullet colors are sRGB
    const color = isRobot && tint ? new THREE.Color(tint)
      : isRobot && white ? new THREE.Color(ROBOT_TINT) : new THREE.Color().setRGB(r, gr, b, THREE.SRGBColorSpace);
    const mat = isRobot
      ? new THREE.MeshStandardMaterial({ color, roughness: 0.4, metalness: 0.15 })
      : new THREE.MeshPhysicalMaterial({
          color, roughness: 0.45, clearcoat: 0.3, clearcoatRoughness: 0.4, transparent: a < 1, opacity: a,
        });
    if (body === "table" || body === "island" || v.material === "wood") {
      mat.map = woodTexture(color);
      mat.color.set(0xffffff);
      mat.roughness = 0.7;
      mat.clearcoat = 0;
    } else if (v.material) {
      applyMaterial(mat, v.material, color, v.size);
    }
    const holder = new THREE.Group();
    holder.position.set(...v.pos);
    holder.quaternion.set(...v.quat);
    group.add(holder);
    const put = (geom, rotX = false) => {
      const m = new THREE.Mesh(geom, mat);
      if (rotX) m.rotation.x = Math.PI / 2; // three cylinders run along Y, pybullet's along Z
      m.castShadow = m.receiveShadow = true;
      holder.add(m);
    };
    if (v.geom === "box") {
      const bevel = Math.min(Math.min(...v.size) * 0.12, 0.006);
      put(new RoundedBoxGeometry(...v.size, 4, bevel));
    } else if (v.geom === "sphere") put(new THREE.SphereGeometry(v.radius, 48, 32));
    else if (v.geom === "cylinder") put(new THREE.CylinderGeometry(v.radius, v.radius, v.length, 64, 1), true);
    else if (v.geom === "capsule") put(new THREE.CapsuleGeometry(v.radius, v.length, 12, 48), true);
    else if (v.geom === "mesh" && v.vert) {        // MuJoCo: the mesh arrives as arrays
      const geom = new THREE.BufferGeometry();
      geom.setAttribute("position", new THREE.BufferAttribute(v.vert, 3));
      geom.setIndex(new THREE.BufferAttribute(v.face, 1));
      geom.computeVertexNormals();
      mat.side = THREE.DoubleSide;        // some CAD parts are open shells
      put(geom);
    } else if (v.geom === "mesh") {
      holder.scale.set(...(v.scale || [1, 1, 1]));
      loadMesh(v.mesh).then((obj) => {
        obj.traverse((o) => {
          if (o.isMesh) {
            if (!v.textured) o.material = mat;    // scanned objects keep their own texture
            o.castShadow = o.receiveShadow = true;
          }
        });
        holder.add(obj);
      }).catch((e) => console.warn("mesh failed", v.mesh, e));
    }
  }
}

// --- MuJoCo scenes: one node per visual geom, posed by the frame array ---------------------------
function fromMujoco(msg) {
  const robot = (body) => (msg.robots || []).some((p) => body.startsWith(p));
  const nodes = msg.geoms.map((g) => {
    const body = robot(g.body) ? "robot" : g.body;
    const v = { geom: g.geom, rgba: g.rgba, pos: [0, 0, 0], quat: [0, 0, 0, 1] };
    const [a, b, c] = g.size;
    if (g.geom === "box") v.size = [2 * a, 2 * b, 2 * c];
    else if (g.geom === "sphere") v.radius = a;
    else if (g.geom === "cylinder" || g.geom === "capsule") Object.assign(v, { radius: a, length: 2 * b });
    else if (g.geom === "plane") Object.assign(v, { geom: "box", size: [2 * a, 2 * b, 0.02], pos: [0, 0, -0.01], material: "tile" });
    else if (g.geom === "mesh") Object.assign(v, { vert: g.vert, face: g.face });
    return { body, visuals: [v] };
  });
  return { ...msg, nodes, frame: msg.frame };
}

// --- materials from the backend's hints (no image assets) ---------------------------------------
function applyMaterial(mat, kind, color, size) {
  const set = (o) => Object.assign(mat, { clearcoat: 0, clearcoatRoughness: 0.3, metalness: 0, ...o });
  if (kind === "steel") set({ metalness: 0.85, roughness: 0.32, envMapIntensity: 1.1 });
  else if (kind === "glass") set({ color: new THREE.Color(0x15181c), roughness: 0.05, clearcoat: 1, clearcoatRoughness: 0.03, envMapIntensity: 1.4 });
  else if (kind === "granite") set({ map: graniteTexture(), color: new THREE.Color(0xffffff), roughness: 0.3, clearcoat: 0.6 });
  else if (kind === "paint") set({ roughness: 0.55, clearcoat: 0.15 });
  else if (kind === "plastic") set({ roughness: 0.6 });
  else if (kind === "tile") {
    const t = tileTexture().clone();
    const span = size ? Math.max(size[0], size[1]) : 4;
    t.repeat.set(span / 1.2, span / 1.2);       // 30 cm tiles, four per texture
    t.needsUpdate = true;
    set({ map: t, color: new THREE.Color(0xffffff), roughness: 0.55, clearcoat: 0.1 });
  }
}

function canvasTexture(size, draw, repeat = false) {
  const c = document.createElement("canvas");
  c.width = c.height = size;
  draw(c.getContext("2d"), size);
  const t = new THREE.CanvasTexture(c);
  t.colorSpace = THREE.SRGBColorSpace;
  t.anisotropy = 8;
  if (repeat) t.wrapS = t.wrapT = THREE.RepeatWrapping;
  return t;
}

let granite = null;
function graniteTexture() {
  granite ??= canvasTexture(512, (g, n) => {
    g.fillStyle = "#3a3b3e";
    g.fillRect(0, 0, n, n);
    let seed = 11;
    const rand = () => ((seed = (seed * 16807) % 2147483647) / 2147483647);
    for (let i = 0; i < 9000; i++) {
      const l = rand();
      g.fillStyle = l > 0.93 ? "rgba(225,222,215,0.8)" : l > 0.6 ? "rgba(90,90,95,0.7)" : "rgba(20,20,22,0.6)";
      const r = rand() * 2.2 + 0.4;
      g.fillRect(rand() * n, rand() * n, r, r);
    }
  }, true);
  return granite;
}

let tiles = null;
function tileTexture() {
  tiles ??= canvasTexture(512, (g, n) => {
    const k = n / 4;
    let seed = 5;
    const rand = () => ((seed = (seed * 16807) % 2147483647) / 2147483647);
    g.fillStyle = "#b9b4ab";                      // grout
    g.fillRect(0, 0, n, n);
    for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) {
      const v = 214 + Math.round(rand() * 14);
      g.fillStyle = `rgb(${v},${v - 3},${v - 9})`;
      g.fillRect(i * k + 2, j * k + 2, k - 4, k - 4);
    }
  }, true);
  return tiles;
}

// soft vertical gradient behind everything
function backdrop() {
  return canvasTexture(256, (g, n) => {
    const grad = g.createLinearGradient(0, 0, 0, n);
    grad.addColorStop(0, "#f7f5f1");
    grad.addColorStop(1, "#dcd7cf");
    g.fillStyle = grad;
    g.fillRect(0, 0, n, n);
  });
}

// procedural wood grain, so the table needs no image assets
let wood = null;
function woodTexture(base) {
  if (wood) return wood;
  const c = document.createElement("canvas");
  c.width = c.height = 1024;
  const g = c.getContext("2d");
  const hsl = {};
  base.getHSL(hsl, THREE.SRGBColorSpace);
  g.fillStyle = `hsl(${hsl.h * 360}, ${hsl.s * 100}%, ${hsl.l * 100}%)`;
  g.fillRect(0, 0, 1024, 1024);
  let seed = 7;
  const rand = () => ((seed = (seed * 16807) % 2147483647) / 2147483647);
  for (let i = 0; i < 260; i++) {
    const y0 = rand() * 1024, amp = 4 + rand() * 14, freq = 0.002 + rand() * 0.006, phase = rand() * 6.28;
    const dl = (rand() - 0.5) * 0.12;
    g.strokeStyle = `hsla(${hsl.h * 360}, ${hsl.s * 100}%, ${(hsl.l + dl) * 100}%, ${0.25 + rand() * 0.35})`;
    g.lineWidth = 0.6 + rand() * 2.4;
    g.beginPath();
    for (let x = 0; x <= 1024; x += 8) g.lineTo(x, y0 + amp * Math.sin(x * freq + phase));
    g.stroke();
  }
  wood = new THREE.CanvasTexture(c);
  wood.colorSpace = THREE.SRGBColorSpace;
  wood.anisotropy = 8;
  return wood;
}

function loadMesh(url) {
  if (!meshCache.has(url)) {
    const ext = url.split(".").pop().toLowerCase();
    let p;
    // some pybullet_data OBJs have stray "l" elements, which make OBJLoader draw the whole group as lines
    if (ext === "obj") p = fetch(url).then((r) => r.text()).then((t) => new OBJLoader().parse(t.replace(/^l .*$/gm, "")));
    // STL has per-face normals only; smooth them but keep edges sharper than 30 deg
    else if (ext === "stl") p = new STLLoader().loadAsync(url).then((g) => new THREE.Mesh(toCreasedNormals(g, Math.PI / 6)));
    else if (ext === "glb") p = new GLTFLoader().loadAsync(url).then((g) => g.scene);
    else if (ext === "dae") p = new ColladaLoader().loadAsync(url).then((c) => {
      c.scene.rotation.set(0, 0, 0); // collada files carry their own up axis; pybullet ignores it
      return c.scene;
    });
    else p = Promise.reject(new Error(`unsupported mesh ${ext}`));
    meshCache.set(url, p);
  }
  return meshCache.get(url).then((o) => o.clone(true));
}
