// 3D view of the simulation (Three.js).
// World axes: x = grid x, y = height, z = grid y (south). 1 unit = 0.5 m.
import * as THREE from 'three';
import { OrbitControls, EffectComposer, RenderPass, UnrealBloomPass, OutputPass, GTAOPass,
  RoomEnvironment } from 'three';

const ZERO_MATRIX = new THREE.Matrix4().makeScale(0, 0, 0);
const MONITOR = 0x1d2228, KEYBOARD = 0xc9ccd1, PAPER = 0xf7f7f4, TABLETOP = 0x5a4130;
const BOOKS = [0x8c2f2f, 0x2f4f8c, 0x3c7a4a, 0xb08a2e, 0x6a3c7a, 0x2f6f7a];

const FURNITURE = {
  // kind: [height, inset, colour]
  desk: [1.45, 0.06, 0x96704e], reception_desk: [1.8, 0.02, 0x785c46],
  table: [1.4, 0.08, 0xb09470], conference_table: [1.4, 0.0, 0x6e523c],
  chair: [0.95, 0.22, 0x3e608c], cabinet: [2.0, 0.06, 0x808c96],
  bookshelf: [2.1, 0.06, 0x705640], sofa: [1.0, 0.04, 0x58745c], printer: [1.2, 0.12, 0xc4c6ca],
};
const PANIC = [[0, [70, 140, 235]], [0.35, [245, 215, 70]], [0.6, [250, 140, 40]],
               [0.85, [225, 40, 40]], [1, [180, 20, 60]]];
const ROLE_HELMET = { attack: 0xc8281e, search: 0xf0aa1e, command: 0xf5f5f5, pump: 0xc8281e };
const TAG_COLOUR = { RED: 0xe12d2d, YELLOW: 0xf0c828, GREEN: 0x3cbe5a };
const FF_LABEL = { 'Running in': 'RESCUE', 'Exterior attack': 'WATER', Command: 'COMMAND',
  Pump: 'PUMP', Carrying: 'CARRY', Escorting: 'ESCORT', Extinguishing: 'WATER',
  Rescuing: 'RESCUE', 'Attacking fire': 'HOSE', Searching: 'SEARCH', Recovering: 'RECOVER',
  'To casualty': 'RECOVER', Leaving: 'EXIT', 'Waiting for water': 'NO WATER YET',
  'Forcing a jammed door': 'FORCING DOOR', 'Clearing debris': 'CLEARING', 'Freeing a trapped person': 'FREEING' };
// Search & rescue team after an earthquake (no fire): no hose / water / pump jobs.
// Occupants helping each other after an earthquake.
const HELP_LABEL = { 'Freeing a trapped colleague': 'HELPING', 'Going to help a trapped colleague': 'HELPING',
  'Forcing the jammed door': 'FORCING DOOR', 'Clearing debris': 'CLEARING',
  'First aid for an injured colleague': 'FIRST AID' };
const HELP_POSE = { 'Freeing a trapped colleague': 'lift', 'Forcing the jammed door': 'force',
  'Clearing debris': 'lift', 'First aid for an injured colleague': 'treat' };
const USAR_LABEL = { HOSE: 'RESCUE', WATER: null, PUMP: 'SUPPORT', 'NO WATER YET': null };
const PM_LABEL = { Treating: 'TREATING', Stretcher: 'STRETCHER', 'Carrying in': 'STRETCHER',
  'Setting up': 'SET UP', Checking: 'CHECK', 'At entrance': 'STANDBY', 'To pickup': 'PICKUP' };
const MOVING_PM = new Set(['To patient', 'To stretcher', 'Stretcher', 'To triage', 'To entrance',
  'To evacuee', 'To pickup', 'Carrying in']);

function panicColour(v) {
  v = Math.max(0, Math.min(1, v));
  for (let i = 0; i < PANIC.length - 1; i++) {
    const [p0, c0] = PANIC[i], [p1, c1] = PANIC[i + 1];
    if (v <= p1) {
      const t = (v - p0) / (p1 - p0);
      return new THREE.Color(...c0.map((a, k) => (a + (c1[k] - a) * t) / 255));
    }
  }
  return new THREE.Color(180 / 255, 20 / 255, 60 / 255);
}
// Label importance: hazards and people in trouble first, then signs, then
// roles, then room names.
function labelPriority(cls) {
  if (/\b(warn|sos|dead|help|blocked|plus)\b/.test(cls)) return 6;
  if (/\b(liftsign|recall|ladder|propped|triage|casualty|exitsign)\b/.test(cls)) return 5;
  if (/\bassembly\b/.test(cls)) return 4;
  if (/\broom\b/.test(cls)) return 1;
  return 3;
}

function hash(a, b, c = 0) {
  let h = (a * 374761393 + b * 668265263 + c * 2147483647) | 0;
  h = (h ^ (h >>> 13)) * 1274126177;
  return ((h ^ (h >>> 16)) >>> 0) / 4294967295;
}

// ---------------------------------------------------------------------
// Soft round particles with per-particle colour, alpha and size.
// ---------------------------------------------------------------------
class Particles {
  // shape: 'round' (soft disc), 'flame' (animated tongue of fire) or
  // 'puff' (billowing smoke with a noisy edge).
  constructor(capacity, blending, depthTest = true, shape = 'round') {
    this.capacity = capacity;
    this.geo = new THREE.BufferGeometry();
    this.pos = new Float32Array(capacity * 3);
    this.col = new Float32Array(capacity * 4);
    this.size = new Float32Array(capacity);
    this.geo.setAttribute('position', new THREE.BufferAttribute(this.pos, 3).setUsage(THREE.DynamicDrawUsage));
    this.geo.setAttribute('aColor', new THREE.BufferAttribute(this.col, 4).setUsage(THREE.DynamicDrawUsage));
    this.geo.setAttribute('aSize', new THREE.BufferAttribute(this.size, 1).setUsage(THREE.DynamicDrawUsage));
    const SHAPE = { round: 0, flame: 1, puff: 2 }[shape];
    this.mat = new THREE.ShaderMaterial({
      uniforms: { uScale: { value: 400 }, uLinear: { value: 0 }, uBoost: { value: 1 }, uTime: { value: 0 } },
      defines: { SHAPE },
      vertexShader: `
        attribute vec4 aColor; attribute float aSize; uniform float uScale; varying vec4 vColor; varying float vSeed;
        void main() {
          vColor = aColor;
          vSeed = fract(sin(dot(position.xz, vec2(12.9898, 78.233))) * 43758.5453);
          vec4 mv = modelViewMatrix * vec4(position, 1.0);
          gl_PointSize = aSize * uScale / max(0.5, -mv.z);
          gl_Position = projectionMatrix * mv;
        }`,
      fragmentShader: `
        varying vec4 vColor; varying float vSeed; uniform float uLinear; uniform float uBoost; uniform float uTime;
        float h21(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }
        float vnoise(vec2 p) {
          vec2 i = floor(p), f = fract(p); f = f * f * (3.0 - 2.0 * f);
          return mix(mix(h21(i), h21(i + vec2(1, 0)), f.x), mix(h21(i + vec2(0, 1)), h21(i + vec2(1, 1)), f.x), f.y);
        }
        float fbm(vec2 p) { return 0.55 * vnoise(p) + 0.3 * vnoise(p * 2.1) + 0.15 * vnoise(p * 4.3); }
        void main() {
          vec2 pc = gl_PointCoord;
        #if SHAPE == 1
          // Tongue of fire: wide and bright at the base, narrow and flickering at the tip.
          float v = 1.0 - pc.y;                       // 0 = base, 1 = tip
          float t = uTime * 2.6 + vSeed * 40.0;
          float x = (pc.x - 0.5) * 2.0;
          x += (fbm(vec2(v * 3.0 - t, vSeed * 9.0)) - 0.5) * 0.9 * v;
          float w = 0.92 * pow(max(0.0, 1.0 - v), 0.7) * smoothstep(0.0, 0.16, v + 0.02);
          float n = fbm(vec2(x * 2.0, v * 4.0 - t * 1.4));
          w *= 0.75 + 0.5 * n;
          float m = smoothstep(w, w * 0.45, abs(x));
          if (m <= 0.001) discard;
          float core = clamp(1.0 - abs(x) / max(w, 0.001), 0.0, 1.0) * (1.0 - v * 0.85);
          vec3 red = vec3(0.85, 0.12, 0.02), orange = vec3(1.0, 0.45, 0.05), yellow = vec3(1.0, 0.85, 0.35);
          vec3 c = mix(red, orange, smoothstep(0.0, 0.45, core));
          c = mix(c, yellow, smoothstep(0.45, 0.85, core));
          c = mix(c, vec3(1.0, 0.97, 0.85), smoothstep(0.85, 1.0, core));
          float a = m * vColor.a * (1.0 - v * v) * (0.55 + 0.45 * core);
          if (uLinear > 0.5) c = pow(c, vec3(2.2)) * (1.0 + 1.3 * core);   // HDR core glows with bloom
          gl_FragColor = vec4(c * vColor.rgb, a);
        #elif SHAPE == 2
          // Billowing smoke: soft disc with a noisy, churning edge.
          vec2 d = pc - 0.5;
          float r = length(d) * 2.0;
          float n = fbm(pc * 3.2 + vec2(vSeed * 17.0, uTime * 0.08 + vSeed * 5.0));
          float a = vColor.a * smoothstep(1.0, 0.25, r + (n - 0.5) * 0.7);
          if (a <= 0.002) discard;
          vec3 c = vColor.rgb * (0.75 + 0.5 * n);
          if (uLinear > 0.5) { c = pow(c, vec3(2.2)); a = 1.0 - pow(1.0 - a, uBoost); }
          gl_FragColor = vec4(c, a);
        #else
          vec2 d = pc - 0.5;
          float r = length(d) * 2.0;
          if (r > 1.0) discard;
          float a = vColor.a * smoothstep(1.0, 0.0, r);
          // Colours are given in sRGB; the post-processing path works in
          // linear light and converts back at the end.
          vec3 c = vColor.rgb;
          if (uLinear > 0.5) {
            c = pow(c, vec3(2.2));
            a = 1.0 - pow(1.0 - a, uBoost);   // same apparent density as before
          }
          gl_FragColor = vec4(c, a);
        #endif
        }`,
      transparent: true, depthWrite: false, depthTest, blending,
    });
    this.points = new THREE.Points(this.geo, this.mat);
    this.points.frustumCulled = false;
    this.n = 0;
  }
  begin() { this.n = 0; }
  add(x, y, z, r, g, b, a, s) {
    if (this.n >= this.capacity) return;
    const i = this.n++;
    this.pos[i * 3] = x; this.pos[i * 3 + 1] = y; this.pos[i * 3 + 2] = z;
    this.col[i * 4] = r; this.col[i * 4 + 1] = g; this.col[i * 4 + 2] = b; this.col[i * 4 + 3] = a;
    this.size[i] = s;
  }
  end() {
    this.geo.setDrawRange(0, this.n);
    for (const k of ['position', 'aColor', 'aSize']) this.geo.attributes[k].needsUpdate = true;
  }
}

// Office workers' business attire, fixed per person (from their id).
const JACKETS = [0x2b2f36, 0x1e2840, 0x50555d, 0x1a1b1e, 0x8f7d62, 0x3e3229, 0x2d3a4a, 0x5b2a35];
const SHIRTS = [0xf4f5f7, 0xf4f5f7, 0xdfe9f7, 0xf2e1e6, 0xe6e1f2, 0xf7f1e1];
const TIES = [0x8c1d2a, 0x1e3a6e, 0x5a1f4a, 0x2d5a3c, 0xb0892a, 0x333333];
function attire(id) {
  const r = (k) => hash(id, 101 + k);
  const jacket = r(1) < 0.72 ? JACKETS[Math.floor(r(2) * JACKETS.length)] : null;
  const shirt = SHIRTS[Math.floor(r(3) * SHIRTS.length)];
  const skirt = r(4) < 0.3;
  const tie = !skirt && r(5) < 0.6 ? TIES[Math.floor(r(6) * TIES.length)] : null;
  const trousers = jacket && r(7) < 0.75 ? jacket : [0x262a31, 0x3a3f48, 0x2c2622, 0x1c2433][Math.floor(r(8) * 4)];
  return { jacket, shirt, tie, skirt, trousers };
}

// Visitors: casual clothes and a red visitor lanyard.
const TEES = [0x2f6fb5, 0xb53a3a, 0x3c8f5a, 0x7a4fa0, 0xd9822b, 0x2a9d9d, 0xc9b23a];
function visitorAttire(id) {
  return { jacket: null, shirt: TEES[Math.floor(hash(id, 303) * TEES.length)], tie: 0xd0262c,
    skirt: false, trousers: [0x2f4a78, 0x3a5a8c, 0x2b2b2b][Math.floor(hash(id, 304) * 3)] };
}
const dress = (p) => p.vis ? visitorAttire(p.id) : attire(p.id);

const SKIN = [0xecc8a0, 0xd9a77c, 0xb9825a, 0x8d5a3b, 0xf3d4b5, 0x6e4430];
const HAIR = [0x2b1d14, 0x4a3020, 0x111111, 0x7a5230, 0xb08a55, 0x3a3a3a, 0x8c8c8c];
// Heatmap colour ramp: blue -> cyan -> yellow -> red.
function heatColour(v, out) {
  const stops = [[0, 0.15, 0.35, 0.95], [0.35, 0.1, 0.85, 0.9], [0.65, 1.0, 0.9, 0.15], [1, 0.9, 0.1, 0.1]];
  for (let i = 1; i < stops.length; i++) {
    if (v <= stops[i][0]) {
      const a = stops[i - 1], b = stops[i], t = (v - a[0]) / (b[0] - a[0]);
      return out.setRGB(a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t, a[3] + (b[3] - a[3]) * t);
    }
  }
  return out.setRGB(0.9, 0.1, 0.1);
}

function strHash(str) {
  let h = 2166136261;
  for (let i = 0; i < str.length; i++) { h ^= str.charCodeAt(i); h = Math.imul(h, 16777619); }
  return ((h >>> 0) % 10007) / 10007;
}

// Instanced mesh helper: set instance i from position / rotation / scale / colour.
class Instances {
  constructor(geometry, material, capacity, { shadow = true } = {}) {
    this.mesh = new THREE.InstancedMesh(geometry, material, capacity);
    this.mesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    this.mesh.castShadow = shadow;
    this.mesh.receiveShadow = shadow;
    this.mesh.frustumCulled = false;
    this.capacity = capacity;
    this.n = 0;
    this._m = new THREE.Matrix4(); this._q = new THREE.Quaternion();
    this._e = new THREE.Euler(); this._p = new THREE.Vector3(); this._s = new THREE.Vector3();
    this._c = new THREE.Color();
  }
  begin() { this.n = 0; }
  add(x, y, z, sx = 1, sy = 1, sz = 1, rx = 0, ry = 0, rz = 0, colour = null) {
    if (this.n >= this.capacity) return -1;
    const i = this.n++;
    this._e.set(rx, ry, rz); this._q.setFromEuler(this._e);
    this._p.set(x, y, z); this._s.set(sx, sy, sz);
    this._m.compose(this._p, this._q, this._s);
    this.mesh.setMatrixAt(i, this._m);
    if (colour !== null) {
      if (colour instanceof THREE.Color) this.mesh.setColorAt(i, colour);
      else this.mesh.setColorAt(i, this._c.set(colour));
    }
    return i;
  }
  end() {
    this.mesh.count = this.n;
    this.mesh.instanceMatrix.needsUpdate = true;
    if (this.mesh.instanceColor) this.mesh.instanceColor.needsUpdate = true;
  }
}

// ---------------------------------------------------------------------
// People with a torso, head, two arms, two legs and an optional helmet.
// Every part is one instanced mesh; each person adds one instance per part.
// Units: 1 = 0.5 m, so a person is about 3.5 units (1.75 m) tall.
// ---------------------------------------------------------------------
class Figures {
  constructor(scene, capacity) {
    const std = (o) => new THREE.MeshStandardMaterial({ roughness: 0.75, ...o });
    // Rounded limbs (capsules) and a tapered torso.
    const legGeo = new THREE.CapsuleGeometry(0.16, 1.2, 4, 8).translate(0, -0.72, 0);
    const armGeo = new THREE.CapsuleGeometry(0.115, 0.98, 4, 8).translate(0, -0.6, 0);
    const torsoGeo = new THREE.CylinderGeometry(0.5, 0.42, 1.15, 12).scale(0.88, 1, 0.52);
    const vestGeo = new THREE.CylinderGeometry(0.5, 0.42, 1.15, 12, 1, true).scale(0.93, 1.0, 0.57);
    const headGeo = new THREE.SphereGeometry(0.31, 14, 12);
    const hatGeo = new THREE.SphereGeometry(0.36, 14, 6, 0, Math.PI * 2, 0, Math.PI / 2).scale(1, 0.8, 1.05);
    const brimGeo = new THREE.CylinderGeometry(0.46, 0.46, 0.05, 16);
    const hairGeo = new THREE.SphereGeometry(0.33, 12, 6, 0, Math.PI * 2, 0, Math.PI / 2.1).scale(1, 0.9, 1.02);
    const handGeo = new THREE.SphereGeometry(0.12, 8, 6);
    const shoeGeo = new THREE.BoxGeometry(0.3, 0.16, 0.48).translate(0, 0, 0.08);
    const tankGeo = new THREE.CapsuleGeometry(0.17, 0.62, 4, 10);
    const bagGeo = new THREE.BoxGeometry(0.62, 0.62, 0.3);
    // V of shirt showing between the jacket lapels (a flattened, upside-down cone).
    const frontGeo = new THREE.ConeGeometry(0.24, 0.55, 3).rotateZ(Math.PI).rotateY(Math.PI / 3).scale(1, 1, 0.3);
    const tieGeo = new THREE.BoxGeometry(0.1, 0.52, 0.04);
    const skirtGeo = new THREE.CylinderGeometry(0.44, 0.5, 0.72, 12).scale(1, 1, 0.62);
    this.torso = new Instances(torsoGeo, std({}), capacity);
    this.head = new Instances(headGeo, std({}), capacity);
    this.hat = new Instances(hatGeo, std({ roughness: 0.35 }), capacity);
    this.brim = new Instances(brimGeo, std({ roughness: 0.4 }), capacity);
    this.hair = new Instances(hairGeo, std({ roughness: 0.9 }), capacity);
    this.hands = new Instances(handGeo, std({}), capacity * 2);
    this.shoes = new Instances(shoeGeo, std({ roughness: 0.6 }), capacity * 2);
    this.legs = new Instances(legGeo, std({}), capacity * 2);
    this.arms = new Instances(armGeo, std({}), capacity * 2);
    this.tanks = new Instances(tankGeo, std({ metalness: 0.5, roughness: 0.35 }), 120);
    this.bags = new Instances(bagGeo, std({ roughness: 0.6 }), 80);
    this.fronts = new Instances(frontGeo, std({ roughness: 0.6 }), capacity);
    this.ties = new Instances(tieGeo, std({ roughness: 0.45 }), capacity);
    this.skirts = new Instances(skirtGeo, std({ roughness: 0.7 }), capacity);
    // Uniform overlays: white instance colour shows the texture as drawn.
    this.vests = {};
    for (const kind of ['medic', 'fire', 'warden']) {
      this.vests[kind] = new Instances(vestGeo, std({ map: vestTexture(kind), roughness: 0.55 }), capacity);
    }
    this.parts = [this.torso, this.head, this.hat, this.brim, this.hair, this.hands, this.shoes,
      this.legs, this.arms, this.tanks, this.bags, this.fronts, this.ties, this.skirts,
      ...Object.values(this.vests)];
    for (const p of this.parts) scene.add(p.mesh);
    this._base = new THREE.Matrix4(); this._part = new THREE.Matrix4(); this._out = new THREE.Matrix4();
    this._q = new THREE.Quaternion(); this._e = new THREE.Euler(0, 0, 0, 'YXZ');
    this._p = new THREE.Vector3(); this._s = new THREE.Vector3(1, 1, 1); this._c = new THREE.Color();
    this._tmpR = new THREE.Matrix4(); this._tmpM = new THREE.Matrix4(); this._tmpOff = new THREE.Matrix4();
  }
  begin() { for (const p of this.parts) p.begin(); }
  end() { for (const p of this.parts) p.end(); }

  // A part hanging from a joint: joint position, joint rotation, then an
  // offset along the limb (hands at the end of arms, shoes under legs).
  _putEnd(inst, jx, jy, jz, rx, rz, ox, oy, oz, colour) {
    if (inst.n >= inst.capacity) return;
    this._e.set(rx, 0, rz, 'YXZ');
    this._q.setFromEuler(this._e);
    this._p.set(jx, jy, jz); this._s.set(1, 1, 1);
    this._part.compose(this._p, this._q, this._s);
    this._part.multiply(this._tmpOff.makeTranslation(ox, oy, oz));
    this._out.multiplyMatrices(this._base, this._part);
    const i = inst.n++;
    inst.mesh.setMatrixAt(i, this._out);
    inst.mesh.setColorAt(i, colour instanceof THREE.Color ? colour : this._c.set(colour));
  }

  _put(inst, ox, oy, oz, rx, rz, colour, sx = 1, sy = 1, sz = 1) {
    if (inst.n >= inst.capacity) return;
    this._e.set(rx, 0, rz, 'YXZ');
    this._q.setFromEuler(this._e);
    this._p.set(ox, oy, oz); this._s.set(sx, sy, sz);
    this._part.compose(this._p, this._q, this._s);
    this._out.multiplyMatrices(this._base, this._part);
    const i = inst.n++;
    inst.mesh.setMatrixAt(i, this._out);
    inst.mesh.setColorAt(i, colour instanceof THREE.Color ? colour : this._c.set(colour));
  }

  // pose: walk | idle | lie | crawl | phone | spray | treat | climb | carry
  add(x, y, z, heading, o) {
    const pose = o.pose || 'idle';
    const ph = o.phase || 0;
    let swing = 0, armSwing = 0;
    if (pose === 'walk') { swing = Math.sin(ph) * (o.run ? 0.75 : 0.5); armSwing = -swing * 0.8; }
    if (pose === 'crawl') { swing = Math.sin(ph) * 0.35; armSwing = -swing; }
    if (pose === 'climb') { swing = Math.sin(ph) * 0.45; armSwing = Math.sin(ph + Math.PI) * 0.4; }
    const heave = (pose === 'force' || pose === 'lift') ? Math.max(0, Math.sin(ph)) : 0;
    // Whole-body transform: position, heading, then pose tilt.
    const B = this._base;
    B.makeTranslation(x, y, z);
    B.multiply(this._tmpR.makeRotationY(heading));
    const M = this._tmpM;
    if (pose === 'lie') {
      B.multiply(M.makeTranslation(0, 0.3, 1.5));
      B.multiply(M.makeRotationX(-Math.PI / 2));
    } else if (pose === 'carried') {
      B.multiply(M.makeTranslation(0, 2.75, 0));
      B.multiply(M.makeRotationY(Math.PI / 2));
      B.multiply(M.makeTranslation(0, 0, 1.5));
      B.multiply(M.makeRotationX(-Math.PI / 2));
    } else if (pose === 'crawl') {
      B.multiply(M.makeTranslation(0, 0.35, -1.0));
      B.multiply(M.makeRotationX(1.2));
    } else if (pose === 'sit') {
      B.multiply(M.makeTranslation(0, -0.45, 0));
    } else if (pose === 'cover') {
      // Drop, cover and hold: a compact crouch on the spot (no lean out of
      // the figure's footprint), hands over the head.
      B.multiply(M.makeTranslation(0, -1.1, -0.1));
      B.multiply(M.makeRotationX(0.3));
    } else if (pose === 'force') {
      // Shoulder-charging / shoving a jammed door: rhythmic lunge forward.
      B.multiply(M.makeTranslation(0, -0.15, 0.1 + 0.35 * heave));
      B.multiply(M.makeRotationX(0.2 + 0.3 * heave));
    } else if (pose === 'lift') {
      // Bent over, heaving debris up.
      B.multiply(M.makeTranslation(0, -0.55 + 0.25 * heave, 0.2));
      B.multiply(M.makeRotationX(0.85 - 0.4 * heave));
    }
    let shirt = o.shirt, pants = o.pants || 0x3a4252;
    const suit = o.suit;
    if (suit) {
      // Business attire: jacket (or just a shirt/blouse), tie, trousers or a skirt.
      shirt = suit.jacket !== null ? suit.jacket : suit.shirt;
      o = { ...o, sleeve: shirt };
      pants = suit.skirt ? 0x3b3533 : suit.trousers;
    }
    const seed = o.seed !== undefined ? o.seed : (o.pick ? strHash(o.pick) : 0.5);
    const skin = o.skin || SKIN[Math.floor(seed * 997) % SKIN.length];
    const hipY = 1.55, shoulderY = 2.62;
    this._put(this.torso, 0, 2.1, 0, 0, 0, shirt);
    if (suit) {
      if (suit.jacket !== null) this._put(this.fronts, 0, 2.4, 0.225, 0, 0, suit.shirt);
      if (suit.tie !== null) this._put(this.ties, 0, 2.3, 0.265, 0, 0, suit.tie);
      if (suit.skirt) this._put(this.skirts, 0, 1.22, 0, 0, 0, suit.trousers);
    }
    if (o.vest) this._put(this.vests[o.vest], 0, 2.1, 0, 0, 0, 0xffffff);
    this._put(this.head, 0, 3.0, 0, 0, 0, skin);
    if (o.hat !== undefined && o.hat !== null) {
      this._put(this.hat, 0, 3.08, 0, 0, 0, o.hat);
      if (o.brim) this._put(this.brim, 0, 3.1, -0.04, 0, 0, o.hat);
    } else if (!o.skin) {
      // tilted back: covers the crown and the back of the head, not the face
      this._put(this.hair, 0, 3.04, -0.03, -0.45, 0, HAIR[Math.floor(seed * 7919) % HAIR.length]);
    }
    if (o.pack === 'tank') {                 // breathing-apparatus cylinder on the back
      this._put(this.tanks, 0, 2.15, -0.42, 0, 0, 0xd9dde2);
    } else if (o.pack === 'bag') {           // paramedic's response bag
      this._put(this.bags, 0, 2.2, -0.38, 0, 0, 0xc0262c);
    }
    let legL = swing, legR = -swing;
    if (pose === 'treat') { legL = -1.4; legR = -0.2; }
    if (pose === 'sit') { legL = -1.45; legR = -1.45; }
    if (pose === 'cover') { legL = -1.55; legR = -1.55; }
    if (pose === 'force') { legL = 0.45; legR = -0.35; }
    if (pose === 'lift') { legL = -0.7; legR = -0.7; }
    if (pose === 'brace') { legL = 0.25; legR = -0.25; }
    this._put(this.legs, -0.21, hipY, 0, legL, 0, pants);
    this._put(this.legs, 0.21, hipY, 0, legR, 0, pants);
    const shoe = o.boots || (o.skin && o.skin === o.shirt ? o.skin : 0x2a2622);   // covered body: all sheet
    this._putEnd(this.shoes, -0.21, hipY, 0, legL, 0, 0, -1.48, 0, shoe);
    this._putEnd(this.shoes, 0.21, hipY, 0, legR, 0, 0, -1.48, 0, shoe);
    let armL = armSwing, armR = -armSwing, armLz = 0.08, armRz = -0.08;
    if (pose === 'phone') { armR = -2.3; armRz = 0.25; armL = -0.2; }
    if (pose === 'spray') { armL = -1.35; armR = -1.45; armLz = 0.35; armRz = -0.35; }
    if (pose === 'treat') { armL = -1.0; armR = -1.1; }
    if (pose === 'climb') { armL = -2.6 + armSwing; armR = -2.6 - armSwing; }
    if (pose === 'carry') { armL = -2.9; armR = -2.9; }
    if (pose === 'wave' || (pose === 'sit' && o.wave)) { armR = -2.9 + Math.sin(ph * 3) * 0.3; armRz = -0.4; }
    else if (pose === 'sit') { armL = -0.5; armR = -0.5; }
    if (pose === 'push') { armL = -1.25; armR = -1.25; }
    if (pose === 'cover') { armL = -2.7; armR = -2.7; armLz = 0.55; armRz = -0.55; }   // hands over the head
    if (pose === 'force') { armL = -1.5 - 0.3 * heave; armR = -1.5 - 0.3 * heave; }
    if (pose === 'lift') { armL = -1.0 - 0.6 * heave; armR = -1.0 - 0.6 * heave; }
    if (pose === 'brace') { armL = -0.6; armR = -0.6; armLz = 0.7; armRz = -0.7; }    // arms out for balance
    this._put(this.arms, -0.56, shoulderY, 0, armL, armLz, o.sleeve || shirt);
    this._put(this.arms, 0.56, shoulderY, 0, armR, armRz, o.sleeve || shirt);
    const hand = o.gloves || skin;
    this._putEnd(this.hands, -0.56, shoulderY, 0, armL, armLz, 0, -1.2, 0, hand);
    this._putEnd(this.hands, 0.56, shoulderY, 0, armR, armRz, 0, -1.2, 0, hand);
  }
}

// ---------------------------------------------------------------------
// Procedural textures (drawn on canvases, no image files needed).
// ---------------------------------------------------------------------
function canvasTexture(w, h, draw, { repeat = true, srgb = true } = {}) {
  const c = document.createElement('canvas');
  c.width = w; c.height = h;
  draw(c.getContext('2d'), w, h);
  const t = new THREE.CanvasTexture(c);
  if (repeat) t.wrapS = t.wrapT = THREE.RepeatWrapping;
  if (srgb) t.colorSpace = THREE.SRGBColorSpace;
  t.anisotropy = 4;
  return t;
}

// Light grey noise with speckles: multiplied with each ground colour.
function groundTexture(kind) {
  return canvasTexture(256, 256, (g, w, h) => {
    g.fillStyle = '#e6e6e6'; g.fillRect(0, 0, w, h);
    let seed = kind.length * 977;
    const rnd = () => { seed = (seed * 16807) % 2147483647; return seed / 2147483647; };
    if (kind === 'grass') {
      for (let i = 0; i < 2600; i++) {
        const v = 170 + rnd() * 85 | 0;
        g.fillStyle = `rgb(${v - 10},${v},${v - 20})`;
        g.fillRect(rnd() * w, rnd() * h, 1 + rnd() * 2, 2 + rnd() * 4);
      }
    } else if (kind === 'asphalt') {
      for (let i = 0; i < 5000; i++) {
        const v = 150 + rnd() * 105 | 0;
        g.fillStyle = `rgb(${v},${v},${v})`;
        g.fillRect(rnd() * w, rnd() * h, 1.4, 1.4);
      }
      g.strokeStyle = 'rgba(80,80,80,.35)'; g.lineWidth = 1.2;
      for (let i = 0; i < 6; i++) {          // a few hairline cracks
        let x = rnd() * w, y = rnd() * h;
        g.beginPath(); g.moveTo(x, y);
        for (let k = 0; k < 6; k++) { x += (rnd() - 0.5) * 30; y += (rnd() - 0.5) * 30; g.lineTo(x, y); }
        g.stroke();
      }
    } else {                                  // paving slabs
      for (let i = 0; i < 1800; i++) {
        const v = 190 + rnd() * 65 | 0;
        g.fillStyle = `rgb(${v},${v},${v})`;
        g.fillRect(rnd() * w, rnd() * h, 1.5, 1.5);
      }
      g.strokeStyle = 'rgba(110,110,110,.55)'; g.lineWidth = 2;
      for (let k = 0; k <= 4; k++) {
        g.beginPath(); g.moveTo(0, k * 64); g.lineTo(w, k * 64); g.stroke();
        g.beginPath(); g.moveTo(k * 64, 0); g.lineTo(k * 64, h); g.stroke();
      }
    }
  });
}

// Uniform overlays wrapped round the torso (u = around the body, v = up).
// Paramedic: hi-vis yellow jacket, two silver reflective bands and a
// green/yellow chequered (Battenburg) band. Firefighter: turnout coat with
// yellow-silver-yellow reflective bands. Warden: lime vest with one band.
function vestTexture(kind) {
  return canvasTexture(128, 128, (g, w, h) => {
    const silver = '#e4e8ee';
    if (kind === 'medic') {
      g.fillStyle = '#d7ea1f'; g.fillRect(0, 0, w, h);
      const sq = w / 16;
      for (let i = 0; i < 16; i++) for (let r = 0; r < 2; r++) {
        g.fillStyle = (i + r) % 2 ? '#d7ea1f' : '#1f7d43';
        g.fillRect(i * sq, h - 2 * sq + r * sq, sq, sq);
      }
      g.fillStyle = silver;
      g.fillRect(0, h * 0.42, w, h * 0.09);
      g.fillRect(0, h * 0.62, w, h * 0.09);
      g.fillStyle = '#1f7d43';                 // green shoulder yoke
      g.fillRect(0, 0, w, h * 0.14);
    } else if (kind === 'fire') {
      g.fillStyle = '#c9a33f'; g.fillRect(0, 0, w, h);
      for (const y of [0.36, 0.7]) {
        g.fillStyle = '#e8ec2a'; g.fillRect(0, h * y, w, h * 0.12);
        g.fillStyle = silver; g.fillRect(0, h * (y + 0.035), w, h * 0.05);
      }
    } else {                                   // warden
      g.fillStyle = '#c6f432'; g.fillRect(0, 0, w, h);
      g.fillStyle = silver; g.fillRect(0, h * 0.55, w, h * 0.1);
    }
  });
}

// Ambulance side: white with a green/yellow chequered band and a red stripe.
function ambulanceSideTexture() {
  return canvasTexture(512, 256, (g, w, h) => {
    g.fillStyle = '#f4f5f7'; g.fillRect(0, 0, w, h);
    const sq = 32;
    for (let i = 0; i < w / sq; i++) for (let r = 0; r < 2; r++) {
      g.fillStyle = (i + r) % 2 ? '#e8ec22' : '#1f7d43';
      g.fillRect(i * sq, h * 0.55 + r * sq, sq, sq);
    }
    g.fillStyle = '#d2282e'; g.fillRect(0, h * 0.55 - 14, w, 10);
    g.fillStyle = '#1f7d43'; g.font = 'bold 44px Arial'; g.textAlign = 'center';
    g.fillText('AMBULANCE', w / 2, h * 0.38);
    g.fillStyle = '#d2282e';                   // star-of-life style cross
    g.fillRect(w * 0.86, h * 0.12, 18, 54); g.fillRect(w * 0.86 - 18, h * 0.12 + 18, 54, 18);
  }, { repeat: false });
}

// Interior floor finish: fine speckle (carpet / vinyl) with faint tile joints
// every 2 cells. Multiplied with each room's floor colour.
function floorTexture() {
  return canvasTexture(256, 256, (g, w, h) => {
    g.fillStyle = '#ededed'; g.fillRect(0, 0, w, h);
    let seed = 11;
    const rnd = () => { seed = (seed * 16807) % 2147483647; return seed / 2147483647; };
    for (let i = 0; i < 5000; i++) {
      const v = 215 + Math.floor(rnd() * 40);
      g.fillStyle = `rgb(${v},${v},${v})`;
      g.fillRect(rnd() * w, rnd() * h, 1.5, 1.5);
    }
    g.strokeStyle = 'rgba(90,90,90,0.22)'; g.lineWidth = 2;
    g.strokeRect(1, 1, w - 2, h - 2);
  });
}

// Soft cumulus cloud (white puffs on transparent).
function cloudTexture(seedBase) {
  return canvasTexture(256, 128, (g, w, h) => {
    let seed = seedBase;
    const rnd = () => { seed = (seed * 16807) % 2147483647; return seed / 2147483647; };
    for (let i = 0; i < 14; i++) {
      const x = w * (0.18 + rnd() * 0.64), y = h * (0.45 + rnd() * 0.25), r = 18 + rnd() * 30;
      const grd = g.createRadialGradient(x, y, 0, x, y, r);
      grd.addColorStop(0, 'rgba(255,255,255,0.85)');
      grd.addColorStop(0.6, 'rgba(255,255,255,0.45)');
      grd.addColorStop(1, 'rgba(255,255,255,0)');
      g.fillStyle = grd; g.beginPath(); g.arc(x, y, r, 0, Math.PI * 2); g.fill();
    }
  }, { repeat: false });
}

// Building name sign.
function signTexture(text) {
  return canvasTexture(1024, 96, (g, w, h) => {
    g.fillStyle = '#1d2733'; g.fillRect(0, 0, w, h);
    g.fillStyle = '#e9eef4';
    g.font = 'bold 58px Arial, sans-serif'; g.textAlign = 'center'; g.textBaseline = 'middle';
    g.fillText(text, w / 2, h / 2 + 3);
  }, { repeat: false });
}

function windowTexture() {
  const c = document.createElement('canvas');
  c.width = 128; c.height = 64;
  const g = c.getContext('2d');
  g.fillStyle = '#d8d8d8'; g.fillRect(0, 0, 128, 64);
  // one storey = 64 px high, 2 windows across
  for (let i = 0; i < 2; i++) {
    const x = 8 + i * 64;
    const grad = g.createLinearGradient(0, 18, 0, 50);
    grad.addColorStop(0, '#5f7f9f'); grad.addColorStop(1, '#3d5571');
    g.fillStyle = grad; g.fillRect(x, 16, 48, 34);
    g.fillStyle = 'rgba(255,255,255,0.18)'; g.fillRect(x, 16, 48, 5);
    g.fillStyle = '#9aa0a6'; g.fillRect(x + 23, 16, 2, 34);
  }
  const t = new THREE.CanvasTexture(c);
  t.wrapS = t.wrapT = THREE.RepeatWrapping;
  t.colorSpace = THREE.SRGBColorSpace;
  t.anisotropy = 4;
  return t;
}

// Lit windows at night (emissive map with the same 2-windows-per-tile layout).
function litWindowTexture() {
  const c = document.createElement('canvas');
  c.width = 512; c.height = 256;
  const g = c.getContext('2d');
  g.fillStyle = '#000'; g.fillRect(0, 0, 512, 256);
  for (let ty = 0; ty < 4; ty++) for (let tx = 0; tx < 4; tx++) for (let i = 0; i < 2; i++) {
    const r = hash(tx * 7 + i, ty * 13 + 3);
    if (r > 0.45) continue;
    const warm = r < 0.3 ? '#ffd28a' : '#cfe4ff';
    g.fillStyle = warm;
    g.fillRect(tx * 128 + 8 + i * 64, ty * 64 + 16, 48, 34);
  }
  const t = new THREE.CanvasTexture(c);
  t.wrapS = t.wrapT = THREE.RepeatWrapping;
  t.repeat.set(0.25, 0.25);
  t.colorSpace = THREE.SRGBColorSpace;
  return t;
}

// =====================================================================
export class SceneView {
  constructor(canvas, labelLayer) {
    this.canvas = canvas;
    this.labelLayer = labelLayer;
    this.renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: false,
      powerPreference: 'high-performance' });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = THREE.PCFShadowMap;
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.05;

    this.scene = new THREE.Scene();
    this.scene.fog = new THREE.Fog(0xb9c6d2, 160, 460);
    this.camera = new THREE.PerspectiveCamera(42, 1, 0.5, 2000);
    this._buildSky();
    this._buildClouds();
    // Soft image-based light from a neutral studio environment: gives glass,
    // metal and painted surfaces realistic reflections.
    const pmrem = new THREE.PMREMGenerator(this.renderer);
    this.scene.environment = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
    this.scene.environmentIntensity = 0.35;
    pmrem.dispose();

    // "Effects": soft light halos around flames, street lamps and the
    // vehicles' flashing lights (cheap additive sprites, can be switched off).
    this.effects = true;
    this._v3 = new THREE.Vector3();
    this.controls = new OrbitControls(this.camera, canvas);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.08;
    this.controls.maxPolarAngle = Math.PI * 0.47;
    this.controls.minDistance = 6;
    this.controls.maxDistance = 420;
    this.controls.screenSpacePanning = false;
    this.controls.listenToKeyEvents(window);

    // Light.
    const hemi = new THREE.HemisphereLight(0xdce8f5, 0x4a4a3c, 0.95);
    this.scene.add(hemi);
    this.sun = new THREE.DirectionalLight(0xfff1dc, 2.1);
    this.sun.position.set(-60, 110, 70);
    this.sun.castShadow = true;
    this.sun.shadow.mapSize.set(2048, 2048);
    const sc = this.sun.shadow.camera;
    sc.left = -70; sc.right = 70; sc.top = 70; sc.bottom = -70; sc.near = 10; sc.far = 320;
    this.sun.shadow.bias = -0.0006;
    this.sun.shadow.normalBias = 0.04;
    this.sun.shadow.radius = 3;          // softer shadow edges
    this.scene.add(this.sun);
    this.scene.add(this.sun.target);
    this.hemi = hemi;
    this.fireLights = [];
    for (let i = 0; i < 4; i++) {
      const l = new THREE.PointLight(0xff7a2a, 0, 26, 1.6);
      this.scene.add(l);
      this.fireLights.push(l);
    }
    // Night lights (always present, intensity 0 by day, so shaders never
    // need recompiling when switching day/night).
    this.officeLights = [];
    for (let i = 0; i < 3; i++) {
      const l = new THREE.PointLight(0xfff0d6, 0, 46, 1.3);
      this.scene.add(l); this.officeLights.push(l);
    }
    this.streetLights = [];
    for (let i = 0; i < 2; i++) {
      const l = new THREE.PointLight(0xffd59a, 0, 45, 1.4);
      this.scene.add(l); this.streetLights.push(l);
    }
    this.sirenLights = [];
    for (let i = 0; i < 2; i++) {
      const l = new THREE.PointLight(i ? 0x3060ff : 0xff2a2a, 0, 22, 1.5);
      this.scene.add(l); this.sirenLights.push(l);
    }
    this.night = false;
    this.follow = null;             // key of the followed person ('o12', 'f3', 'm1')
    this.pickables = [];

    this.spacing = 10;
    this.wallHeight = 2.4;
    this.fullWalls = false;
    this.activeFloor = null;      // null = all
    this.showLabels = true;
    this.showCity = true;
    this.placing = false;
    this.layout = null;
    this.state = null;
    this.prevState = null;
    this.display = new Map();     // smoothed positions by key
    this._last = performance.now();
    this.time = 0;
    this.labelPool = [];
    this.labelUsed = 0;

    this._buildDynamic();
    this._initPost();
    this._resize();
    window.addEventListener('resize', () => this._resize());
    new ResizeObserver(() => this._resize()).observe(canvas.parentElement);
  }

  _buildSky() {
    // Gradient sky dome with a sun glow; stars at night.
    this.skyUniforms = {
      uTop: { value: new THREE.Color(0x5d93cf) }, uHorizon: { value: new THREE.Color(0xd5e3ee) },
      uBottom: { value: new THREE.Color(0xb9c6d2) }, uSun: { value: new THREE.Vector3(-0.45, 0.75, 0.5).normalize() },
      uSunColour: { value: new THREE.Color(0xfff1d6) }, uSunStrength: { value: 1.0 },
    };
    const sky = new THREE.Mesh(new THREE.SphereGeometry(1500, 32, 16), new THREE.ShaderMaterial({
      uniforms: this.skyUniforms, side: THREE.BackSide, depthWrite: false, fog: false,
      vertexShader: `varying vec3 vDir;
        void main() { vDir = normalize(position); gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }`,
      fragmentShader: `uniform vec3 uTop, uHorizon, uBottom, uSunColour; uniform vec3 uSun; uniform float uSunStrength;
        varying vec3 vDir;
        void main() {
          float h = vDir.y;
          vec3 c = h > 0.0 ? mix(uHorizon, uTop, pow(clamp(h, 0.0, 1.0), 0.55)) : mix(uHorizon, uBottom, clamp(-h * 4.0, 0.0, 1.0));
          float sun = max(dot(normalize(vDir), uSun), 0.0);
          c += uSunColour * (pow(sun, 600.0) * 2.5 + pow(sun, 12.0) * 0.25) * uSunStrength;
          gl_FragColor = vec4(c, 1.0);
          #include <tonemapping_fragment>
          #include <colorspace_fragment>
        }`,
    }));
    sky.renderOrder = -1;
    sky.frustumCulled = false;
    this.sky = sky;
    this.scene.add(sky);
    // Stars (night only).
    const n = 900, pos = new Float32Array(n * 3);
    let seed = 7;
    const rnd = () => { seed = (seed * 16807) % 2147483647; return seed / 2147483647; };
    for (let i = 0; i < n; i++) {
      const u = rnd() * Math.PI * 2, v = 0.08 + rnd() * 0.9;
      const r = 1400, y = Math.sin(v * Math.PI / 2);
      pos.set([Math.cos(u) * Math.sqrt(1 - y * y) * r, y * r, Math.sin(u) * Math.sqrt(1 - y * y) * r], i * 3);
    }
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.BufferAttribute(pos, 3));
    this.stars = new THREE.Points(g, new THREE.PointsMaterial({ color: 0xffffff, size: 2.2, sizeAttenuation: false,
      fog: false, transparent: true, opacity: 0.85, depthWrite: false }));
    this.stars.visible = false;
    this.stars.frustumCulled = false;
    this.scene.add(this.stars);
  }

  // Post-processing ("Effects"): HDR rendering with multisampling, ambient
  // occlusion (soft contact shadows in corners and under furniture), bloom
  // (flames, emergency lights and signs glow) and filmic tone mapping.
  _initPost() {
    try {
      const rt = new THREE.WebGLRenderTarget(4, 4, { type: THREE.HalfFloatType, samples: 4 });
      const c = new EffectComposer(this.renderer, rt);
      c.addPass(new RenderPass(this.scene, this.camera));
      const ao = new GTAOPass(this.scene, this.camera, 4, 4);
      ao.updateGtaoMaterial({ radius: 1.6, distanceExponent: 1.4, thickness: 1.5, scale: 1.0, samples: 12 });
      ao.updatePdMaterial({ radius: 6, samples: 12 });
      ao.blendIntensity = 0.85;
      // Glass, smoke sheets and other see-through surfaces must not cast AO.
      const hidePoints = ao._overrideVisibility.bind(ao);
      ao._overrideVisibility = () => {
        hidePoints();
        this.scene.traverse(o => {
          if (o.visible && (o.isSprite || ((o.isMesh || o.isInstancedMesh) && o.material && o.material.transparent))) {
            o.visible = false; ao._visibilityCache.push(o);
          }
        });
      };
      c.addPass(ao);
      const bloom = new UnrealBloomPass(new THREE.Vector2(4, 4), 0.45, 0.5, 1.0);
      c.addPass(bloom);
      c.addPass(new OutputPass());
      this.composer = c; this.aoPass = ao; this.bloomPass = bloom;
      this.quality = 'high';            // 'high' = AO + bloom, 'medium' = bloom only
      this._frameTimes = [];
    } catch (err) {
      console.warn('Post-processing unavailable, using plain rendering', err);
      this.composer = null;
    }
  }

  setEffects(on) {
    this.effects = on;
  }

  setQuality(q) {
    this.quality = q;
    this._frameTimes = [];
  }

  _resize() {
    const el = this.canvas.parentElement;
    const w = el.clientWidth, h = el.clientHeight;
    this.renderer.setSize(w, h, false);
    if (this.composer) {
      this.composer.setPixelRatio(this.renderer.getPixelRatio());
      this.composer.setSize(w, h);
    }

    this.camera.aspect = w / Math.max(1, h);
    this.camera.updateProjectionMatrix();
    this.width = w; this.height = h;
    const s = h / (2 * Math.tan(THREE.MathUtils.degToRad(this.camera.fov / 2)));
    for (const p of [this.fireParticles, this.smokeParticles, this.waterParticles, this.steamParticles, this.halos, this.flames])
      if (p) p.mat.uniforms.uScale.value = s * this.renderer.getPixelRatio();
  }

  floorY(f) { return f * this.spacing; }

  // =================================================================
  // STATIC SCENE (building, site, city) - rebuilt when the layout changes
  // =================================================================
  setLayout(layout) {
    const first = !this.layout;
    this.layout = layout;
    if (this.staticGroup) this.scene.remove(this.staticGroup);
    this.staticGroup = new THREE.Group();
    this.scene.add(this.staticGroup);
    this._buildGround();
    this._buildSite();
    this._buildBuilding();
    if (!this.cityGroup) this._buildCity();
    this.furnitureState = new Map();
    if (first) this.resetView();
  }

  setSpacing(v) {
    this.spacing = v;
    if (this.layout) {
      this.scene.remove(this.staticGroup);
      this.staticGroup = new THREE.Group();
      this.scene.add(this.staticGroup);
      this._buildGround(); this._buildSite(); this._buildBuilding();
      this.furnitureState = new Map();
    }
  }

  setRoof(on) {
    this.showRoof = on;
    if (this.roofGroup) this.roofGroup.visible = on;
  }

  setFullWalls(on) { this.fullWalls = on; this.wallHeight = on ? 5.4 : 2.4; this.setSpacing(this.spacing); }

  setFloor(f) {
    this.activeFloor = f;
    if (!this.floorGroups) return;
    this.floorGroups.forEach((g, i) => { g.visible = f === null || i <= f; });
    if (this.piers) this.piers.visible = f === null;
  }

  floorVisible(layer) { return this.activeFloor === null || layer <= this.activeFloor; }

  setCity(on) {
    this.showCity = on;
    if (this.cityGroup) this.cityGroup.visible = on;
    for (const m of [this.carBodies, this.carCabins, this.carWheels, this.carLights, this.carTail]) m.mesh.visible = on;
  }

  // Drifting clouds high above the city (sprites, always facing the camera).
  _buildClouds() {
    this.clouds = new THREE.Group();
    const texes = [cloudTexture(3), cloudTexture(17), cloudTexture(29), cloudTexture(41)];
    this.cloudMats = texes.map(t => new THREE.SpriteMaterial({ map: t, transparent: true, depthWrite: false,
      fog: false, opacity: 0.9, color: 0xffffff }));
    let seed = 5;
    const rnd = () => { seed = (seed * 16807) % 2147483647; return seed / 2147483647; };
    for (let i = 0; i < 34; i++) {
      const sp = new THREE.Sprite(this.cloudMats[i % 4]);
      const a = rnd() * Math.PI * 2, r = 260 + rnd() * 650;
      sp.position.set(15 + Math.cos(a) * r, 140 + rnd() * 120, 12 + Math.sin(a) * r);
      const sc = 110 + rnd() * 140;
      sp.scale.set(sc, sc * 0.5, 1);
      sp.renderOrder = -0.5;
      this.clouds.add(sp);
    }
    this.scene.add(this.clouds);
  }

  // Sky / time of day: 'day', 'sunset' or 'night'.
  setSky(mode) {
    this.skyMode = mode;
    this.setNight(mode === 'night');
    const U = this.skyUniforms;
    if (mode === 'sunset') {
      this.sun.position.set(-150, 32, 55);
      this.sun.color.set(0xff9a55);
      this.sun.intensity = 1.9;
      this.hemi.color.set(0xe9b9a0); this.hemi.groundColor.set(0x3e3236); this.hemi.intensity = 0.6;
      U.uTop.value.set(0x3d5c8f); U.uHorizon.value.set(0xf4a76b); U.uBottom.value.set(0xc9a08a);
      U.uSunColour.value.set(0xffc58a); U.uSunStrength.value = 1.4;
      U.uSun.value.set(-150, 32, 55).normalize();
      this.scene.fog.color.set(0xd9a98c);
      this.renderer.toneMappingExposure = 1.1;
      this.scene.environmentIntensity = 0.25;
      for (const m of this.cloudMats) { m.color.set(0xffc9a0); m.opacity = 0.9; }
      if (this.cityBuildings) for (const b of this.cityBuildings) b.mats[0].emissiveIntensity = 0.35;
    } else {
      this.sun.position.set(-60, 110, 70);
      U.uSun.value.set(-0.45, 0.75, 0.5).normalize();
      this.hemi.groundColor.set(0x4a4a3c);
      for (const m of this.cloudMats) {
        m.color.set(mode === 'night' ? 0x2a3348 : 0xffffff);
        m.opacity = mode === 'night' ? 0.35 : 0.9;
      }
    }
    if (this.signMat) this.signMat.emissiveIntensity = mode === 'day' ? 0.15 : 1.4;
  }

  setNight(on) {
    this.night = on;
    // Night power failure: the building's own lights are out, so the scene
    // is lit mostly by moonlight, street lamps and emergency lighting.
    const dark = on && this.powerOut;
    this.hemi.intensity = on ? (dark ? 0.06 : 0.16) : 0.95;
    this.hemi.color.set(on ? 0x5a6c9a : 0xdce8f5);
    this.sun.intensity = on ? (dark ? 0.12 : 0.28) : 2.1;
    this.sun.color.set(on ? 0x9fb4ff : 0xfff1dc);
    this.scene.fog.color.set(on ? 0x0b111c : 0xb9c6d2);
    const U = this.skyUniforms;
    U.uTop.value.set(on ? 0x03060d : 0x5d93cf);
    U.uHorizon.value.set(on ? (dark ? 0x0c1220 : 0x16223a) : 0xd5e3ee);
    U.uBottom.value.set(on ? 0x0b111c : 0xb9c6d2);
    U.uSunColour.value.set(on ? 0xbfd0ff : 0xfff1d6);
    U.uSunStrength.value = on ? 0.35 : 1.0;          // the moon at night
    this.stars.visible = on;
    this.renderer.toneMappingExposure = on ? (dark ? 1.0 : 1.25) : 1.05;
    this.scene.environmentIntensity = on ? 0.04 : 0.35;
    if (this.bloomPass) {
      this.bloomPass.strength = on ? 0.32 : 0.45;
      this.bloomPass.threshold = on ? 1.3 : 1.0;
      this.bloomPass.radius = on ? 0.2 : 0.5;
    }
    this.canvas.parentElement.classList.toggle('night', on);
    if (this.cityBuildings) for (const b of this.cityBuildings) b.mats[0].emissiveIntensity = on ? 1.1 : 0;
    if (this.lampHeads) this.lampHeads.material.emissiveIntensity = on ? 2.2 : 0.05;
    if (this.layout) {
      const L = this.layout;
      this.officeLights.forEach((l, f) => {
        l.position.set(L.width / 2, f * this.spacing + this.spacing - 1.2, L.height / 2);
        // Power failure: only dim battery emergency lighting is left.
        l.intensity = on && f < L.floors ? (this.powerOut ? 16 : 140) : 0;
        l.color.set(this.powerOut ? 0xcfe6ff : 0xfff0d6);
      });
      const c = L.city;
      this.streetLights[0].position.set(-6, 7, c.main_street[0] - 2.5);
      this.streetLights[1].position.set(32, 7, c.main_street[0] - 2.5);
      this.streetLights.forEach(l => { l.intensity = on ? 160 : 0; });
    }
  }

  setPowerOut(on) {
    this.powerOut = on;
    this.setSky(this.skyMode || (this.night ? 'night' : 'day'));
  }

  setShadows(on) {
    this.renderer.shadowMap.enabled = on;
    this.sun.castShadow = on;
    this.scene.traverse(o => { if (o.material) o.material.needsUpdate = true; });
  }

  // Camera presets: fly smoothly to a named view. 'tour' orbits slowly.
  setTour(on) { this.tour = on; }

  viewPreset(name) {
    if (!this.layout) return;
    const L = this.layout, S = this.spacing, cx = L.width / 2, cz = L.height / 2;
    const V = (px, py, pz, tx, ty, tz) => ({ pos: new THREE.Vector3(px, py, pz), target: new THREE.Vector3(tx, ty, tz) });
    let v = null;
    if (name === 'overview') v = V(cx - 38, 52, cz + 62, cx, 4, cz + 2);
    else if (name === 'top') v = V(cx, 95, cz + 0.5, cx, 0, cz);
    else if (name === 'street') v = V(cx + 46, 9, cz + 52, cx, 9, cz);
    else if (name === 'hazard') {
      const c = (this.fireClusters || [])[0];
      const f = c ? c.f : (this.activeFloor ?? 0);
      const hx = c ? c.x / c.n : cx, hz = c ? c.y / c.n : cz;
      const y = f * S + 1;
      v = V(hx - 16, y + 22, hz + 22, hx, y, hz);
    } else if (name === 'assembly') {
      const a = (this.assemblyPos || [])[0] || [cx - 18, cz + 14];
      v = V(a[0] - 14, 16, a[1] + 20, a[0], 1, a[1]);
    }
    if (!v) return;
    this.follow = null; this.savedView = null;
    this.flyTo = v;
  }

  resetView() {
    this.follow = null;
    this.savedView = null;
    this.flyTo = null;
    const L = this.layout;
    const cx = L.width / 2, cz = L.height / 2;
    this.controls.target.set(cx, 4, cz + 2);
    this.camera.position.set(cx - 38, 52, cz + 62);
    this.controls.update();
  }

  _plane(x0, x1, z0, z1, y, colour, group, opts = {}) {
    const geo = new THREE.PlaneGeometry(x1 - x0, z1 - z0);
    geo.rotateX(-Math.PI / 2);
    let map = null;
    if (opts.tex) {          // tiled ground texture, about one tile per opts.tile units
      if (!this._groundTex) this._groundTex = {};
      if (!this._groundTex[opts.tex]) this._groundTex[opts.tex] = groundTexture(opts.tex);
      map = this._groundTex[opts.tex].clone();
      map.needsUpdate = true;
      const tile = opts.tile || 8;
      map.repeat.set((x1 - x0) / tile, (z1 - z0) / tile);
    }
    const mat = new THREE.MeshStandardMaterial({ color: colour, roughness: 0.95, metalness: 0, map,
      polygonOffset: true, polygonOffsetFactor: -(opts.layer || 0), polygonOffsetUnits: -(opts.layer || 0) * 4,
      ...(opts.mat || {}) });
    const m = new THREE.Mesh(geo, mat);
    m.position.set((x0 + x1) / 2, y, (z0 + z1) / 2);
    m.receiveShadow = true;
    group.add(m);
    return m;
  }

  _buildGround() {
    const g = new THREE.Group();
    this.staticGroup.add(g);
    this.groundGroup = g;
    const c = this.layout.city;
    const [X0, X1, Y0, Y1] = c.bounds;
    const S = c.sidewalk;
    this.landBeyond = this._plane(X0 - 200, X1 + 200, Y0 - 200, Y1 + 200, -0.05, 0x7c8076, g);   // land beyond
    this._plane(X0, X1, Y0, Y1, 0, 0x8e9196, g, { layer: 1, tex: 'paving', tile: 8 });   // paving
    // Office lot lawn.
    this._plane(c.west_avenue[1] + S, c.east_avenue[0] - S, c.north_street[1] + S, c.main_street[0] - S,
      0.01, 0x5d8a5e, g, { layer: 2, tex: 'grass', tile: 10 });
    const [px0, px1, py0, py1] = c.park;
    this._plane(px0, px1, py0, py1, 0.01, 0x5f9c62, g, { layer: 2, tex: 'grass', tile: 10 });
    this._plane(px0, px1, (py0 + py1) / 2 - 0.8, (py0 + py1) / 2 + 0.8, 0.02, 0xa89c84, g, { layer: 3 });
    this._plane((px0 + px1) / 2 - 0.8, (px0 + px1) / 2 + 0.8, py0, py1, 0.02, 0xa89c84, g, { layer: 3 });
    // Sidewalks and roads.
    for (const [a, b] of [c.main_street, c.north_street])
      this._plane(X0, X1, a - S, b + S, 0.02, 0x9fa2a6, g, { layer: 3, tex: 'paving', tile: 4 });
    for (const [a, b] of [c.west_avenue, c.east_avenue])
      this._plane(a - S, b + S, Y0, Y1, 0.02, 0x9fa2a6, g, { layer: 3, tex: 'paving', tile: 4 });
    for (const [a, b] of [c.main_street, c.north_street])
      this._plane(X0, X1, a, b, 0.03, 0x3d4047, g, { layer: 4, tex: 'asphalt', tile: 12 });
    for (const [a, b] of [c.west_avenue, c.east_avenue])
      this._plane(a, b, Y0, Y1, 0.035, 0x3d4047, g, { layer: 5, tex: 'asphalt', tile: 12 });
    // Lane markings (instanced).
    const dashGeo = new THREE.PlaneGeometry(1, 1); dashGeo.rotateX(-Math.PI / 2);
    const dashes = new Instances(dashGeo, new THREE.MeshStandardMaterial({ color: 0xd8cc7a,
      polygonOffset: true, polygonOffsetFactor: -6, polygonOffsetUnits: -24 }), 400, { shadow: false });
    dashes.mesh.receiveShadow = true;
    for (const [a, b] of [c.main_street, c.north_street]) {
      const mid = (a + b) / 2;
      for (let x = X0; x < X1; x += 8) dashes.add(x + 2, 0.05, mid, 4, 1, 0.3);
    }
    for (const [a, b] of [c.west_avenue, c.east_avenue]) {
      const mid = (a + b) / 2;
      for (let y = Y0; y < Y1; y += 8) dashes.add(mid, 0.05, y + 2, 0.3, 1, 4);
    }
    // Zebra crossings.
    for (const [a, b] of [c.west_avenue, c.east_avenue])
      for (const [ya, yb] of [c.main_street, c.north_street])
        for (let k = 0; k < 5; k++) {
          const yy = ya + 0.9 + k * 1.1;
          dashes.add(a - 2, 0.05, yy, 2, 1, 0.55, 0, 0, 0);
          dashes.add(b + 2, 0.05, yy, 2, 1, 0.55, 0, 0, 0);
        }
    dashes.end();
    g.add(dashes.mesh);
  }

  _buildSite() {
    const g = new THREE.Group();
    this.staticGroup.add(g);
    const s = this.layout.site;
    for (const [x0, x1, y0, y1] of s.forecourts) this._plane(x0, x1, y0, y1, 0.04, 0x8a8c92, g, { layer: 6 });
    for (const [cx, cy] of s.assembly) this._plane(cx - 4.5, cx + 4.5, cy - 4, cy + 4, 0.045, 0x4f9a5f, g, { layer: 7 });
    // Triage tarp and the holding area for the deceased are not there from
    // the start: the paramedics lay out the triage area when they arrive, and
    // the screened holding area is only put up once a death is confirmed.
    this.triageGroup = new THREE.Group();
    this.holdingGroup = new THREE.Group();
    this.triageGroup.visible = false;
    this.holdingGroup.visible = false;
    g.add(this.triageGroup, this.holdingGroup);
    let [a, b, c, d] = s.triage_rect; this._plane(a, b, c, d, 0.045, 0x9a5555, this.triageGroup, { layer: 7 });
    [a, b, c, d] = s.casualty_rect; this._plane(a, b, c, d, 0.045, 0x4a4a52, this.holdingGroup, { layer: 7 });
    // The screens go in their own group so they can rise while being put up.
    const hg = new THREE.Group();
    this.holdingScreens = hg;
    this.holdingGroup.add(hg);
    // Privacy screens around the holding area for the deceased (a gap on
    // the east side is the way in), so evacuees and bystanders cannot see in.
    const screenMat = new THREE.MeshStandardMaterial({ color: 0x5f7f99, roughness: 0.9, side: THREE.DoubleSide });
    const postMat = new THREE.MeshStandardMaterial({ color: 0x8a9099, metalness: 0.5, roughness: 0.4 });
    const box = new THREE.BoxGeometry(1, 1, 1);
    const H = 2.6, PANEL = 2.0;
    const wall = (x0, z0, x1, z1, gapFrom = null, gapTo = null) => {
      const len = Math.hypot(x1 - x0, z1 - z0), n = Math.ceil(len / PANEL);
      for (let i = 0; i < n; i++) {
        const t0 = i / n, t1 = (i + 1) / n, tm = (t0 + t1) / 2;
        if (gapFrom !== null && tm > gapFrom && tm < gapTo) continue;
        const x = x0 + (x1 - x0) * tm, z = z0 + (z1 - z0) * tm;
        const panel = new THREE.Mesh(box, screenMat);
        panel.scale.set(len / n - 0.08, H, 0.06);
        panel.position.set(x, H / 2 + 0.25, z);
        panel.rotation.y = -Math.atan2(z1 - z0, x1 - x0);
        panel.castShadow = true;
        hg.add(panel);
        const post = new THREE.Mesh(box, postMat);
        post.scale.set(0.1, H + 0.3, 0.1);
        post.position.set(x0 + (x1 - x0) * t0, (H + 0.3) / 2, z0 + (z1 - z0) * t0);
        hg.add(post);
      }
    };
    wall(a, c, b, c);              // north
    wall(a, d, b, d);              // south
    wall(a, c, a, d);              // west
    wall(b, c, b, d, 0.4, 0.6);    // east, with the way in
    this._trees(g, s.trees);
    this._buildStreetscape(g);
  }

  // Decoration only: curbs, planters along the facades, park benches and
  // bins, and a small car park.
  _buildStreetscape(g) {
    const L = this.layout, c = L.city, W = L.width, H = L.height;
    const [X0, X1, Y0, Y1] = c.bounds;
    const box = new THREE.BoxGeometry(1, 1, 1);
    const curbMat = new THREE.MeshStandardMaterial({ color: 0xb9bbbd, roughness: 0.9 });
    const curbs = new Instances(box, curbMat, 16, { shadow: false });
    for (const [a, b] of [c.main_street, c.north_street])
      for (const z of [a, b]) curbs.add((X0 + X1) / 2, 0.1, z, X1 - X0, 0.16, 0.28);
    for (const [a, b] of [c.west_avenue, c.east_avenue])
      for (const x of [a, b]) curbs.add(x, 0.105, (Y0 + Y1) / 2, 0.28, 0.17, Y1 - Y0);
    curbs.end();
    g.add(curbs.mesh);

    // Footpaths: from both side exits round to the main street, a path from
    // the front of the building, and zebra crossings over the main street.
    const pathMat = new THREE.MeshStandardMaterial({ color: 0xc9c3b6, roughness: 0.95, polygonOffset: true,
      polygonOffsetFactor: -3, polygonOffsetUnits: -12 });
    const paths = new Instances(new THREE.PlaneGeometry(1, 1).rotateX(-Math.PI / 2), pathMat, 12, { shadow: false });
    paths.mesh.receiveShadow = true;
    const ys = L.exits.filter(e => e[0] === 0).map(e => e[2]);
    const ey = (Math.min(...ys) + Math.max(...ys)) / 2, sideY = c.main_street[0] - c.sidewalk;
    const wx = -8, ex = W + 7;
    paths.add((wx - 1.2 + -0.5) / 2, 0.025, ey, -0.5 - wx + 2.4, 1, 3.2);          // west exit -> west path
    paths.add(wx, 0.025, (ey + sideY) / 2, 3.2, 1, sideY - ey + 3.2);             // west path -> main street
    paths.add((W - 0.5 + ex + 1.2) / 2, 0.025, ey, ex - W + 2.9, 1, 3.2);          // east exit -> east path
    paths.add(ex, 0.025, (ey + sideY) / 2, 3.2, 1, sideY - ey + 3.2);             // east path -> main street
    paths.add(W / 2 - 0.5, 0.025, (H - 0.5 + sideY) / 2, 5, 1, sideY - H + 0.5);  // front path
    paths.end();
    g.add(paths.mesh);
    const zebra = new Instances(new THREE.PlaneGeometry(1, 1).rotateX(-Math.PI / 2),
      new THREE.MeshStandardMaterial({ color: 0xf0f0ec, polygonOffset: true, polygonOffsetFactor: -8,
        polygonOffsetUnits: -30 }), 60, { shadow: false });
    const [ma, mb] = c.main_street;
    for (const x of [wx, ex, W / 2 - 0.5])
      for (let z = ma + 0.5; z < mb - 0.3; z += 0.6) zebra.add(x, 0.06, z, 3.0, 1, 0.32);
    zebra.end();
    g.add(zebra.mesh);

    // Planters with shrubs and flowers along the north and south facades.
    const planterMat = new THREE.MeshStandardMaterial({ color: 0x8d8a84, roughness: 0.9 });
    const soilMat = new THREE.MeshStandardMaterial({ color: 0x4a3a2c, roughness: 1 });
    const shrubMat = new THREE.MeshStandardMaterial({ color: 0x4e8f4f, roughness: 0.85, flatShading: true });
    const flowerMat = new THREE.MeshStandardMaterial({ roughness: 0.7 });
    const planters = new Instances(box, planterMat, 4, {});
    const soil = new Instances(box, soilMat, 4, { shadow: false });
    const shrubs = new Instances(new THREE.IcosahedronGeometry(0.55, 1), shrubMat, 60, {});
    const flowers = new Instances(new THREE.SphereGeometry(0.16, 6, 5), flowerMat, 200, { shadow: false });
    const FLOWER = [0xe2574c, 0xf2c14e, 0xf7f7f7, 0xc265c9];
    for (const z of [-1.6, H + 0.6]) {
      planters.add(W / 2 - 0.5, 0.3, z, W - 4, 0.6, 1.3);
      soil.add(W / 2 - 0.5, 0.61, z, W - 4.3, 0.04, 1.0);
      for (let x = 2; x < W - 3; x += 2.4) {
        shrubs.add(x, 0.95, z, 1, 0.85, 1, hash(x | 0, z | 0) * 3, 0, 0);
        for (let k = 0; k < 3; k++)
          flowers.add(x + 1.0 + (hash(x | 0, k) - 0.5) * 0.6, 0.72, z + (hash(k, x | 0) - 0.5) * 0.7, 1, 1, 1, 0, 0, 0,
            FLOWER[(Math.floor(x) + k) % FLOWER.length]);
      }
    }
    planters.end(); soil.end(); shrubs.end(); flowers.end();
    g.add(planters.mesh, soil.mesh, shrubs.mesh, flowers.mesh);

    // Park benches and litter bins along the park paths.
    const [px0, px1, py0, py1] = c.park;
    const pmx = (px0 + px1) / 2, pmy = (py0 + py1) / 2;
    const woodMat = new THREE.MeshStandardMaterial({ color: 0x8a5a36, roughness: 0.8 });
    const ironMat = new THREE.MeshStandardMaterial({ color: 0x30353b, roughness: 0.5, metalness: 0.5 });
    const seats = new Instances(box, woodMat, 60, {});
    const legs = new Instances(box, ironMat, 120, {});
    const bins = new Instances(new THREE.CylinderGeometry(0.32, 0.28, 0.9, 10), ironMat, 20, {});
    const bench = (x, z, alongX) => {
      const sx = alongX ? 2.2 : 0.6, sz = alongX ? 0.6 : 2.2;
      seats.add(x, 0.55, z, sx, 0.1, sz);
      seats.add(x + (alongX ? 0 : 0.28), 0.95, z + (alongX ? 0.28 : 0), alongX ? 2.2 : 0.08, 0.6, alongX ? 0.08 : 2.2);
      legs.add(x - (alongX ? 0.9 : 0), 0.27, z - (alongX ? 0 : 0.9), 0.1, 0.55, 0.5);
      legs.add(x + (alongX ? 0.9 : 0), 0.27, z + (alongX ? 0 : 0.9), 0.1, 0.55, 0.5);
    };
    for (const dx of [-24, -12, 12, 24]) { bench(pmx + dx, pmy - 1.9, true); bench(pmx + dx + 4, pmy + 1.9, true); }
    for (const dy of [-5, 5]) { bench(pmx - 1.9, pmy + dy, false); bench(pmx + 1.9, pmy + dy + 2, false); }
    for (const dx of [-18, 0.5, 18]) bins.add(pmx + dx, 0.45, pmy - 1.6);
    seats.end(); legs.end(); bins.end();
    g.add(seats.mesh, legs.mesh, bins.mesh);

    // Small car park east of the office (between the lawn and the next block).
    const lot = [50, 64, -14, 0];
    this._plane(lot[0], lot[1], lot[2], lot[3], 0.03, 0x45484e, g, { layer: 6, tex: 'asphalt', tile: 8 });
    const lines = new Instances(new THREE.PlaneGeometry(1, 1).rotateX(-Math.PI / 2),
      new THREE.MeshStandardMaterial({ color: 0xe8e8e8, polygonOffset: true, polygonOffsetFactor: -6,
        polygonOffsetUnits: -24 }), 40, { shadow: false });
    const parkBody = new Instances(box, new THREE.MeshStandardMaterial({ roughness: 0.4, metalness: 0.3 }), 12, {});
    const parkCab = new Instances(box, new THREE.MeshStandardMaterial({ color: 0x2b3440, roughness: 0.2, metalness: 0.3 }), 12, {});
    const CARS = [0x3c5aa0, 0xaa2828, 0xdcdce1, 0x28282e, 0x787d84, 0xc8a028];
    let n = 0;
    for (const [z0, dir] of [[lot[2] + 0.2, 1], [lot[3] - 0.2, -1]]) {
      for (let x = lot[0] + 0.5; x <= lot[1] - 0.5 + 1e-6; x += 2.6) {
        lines.add(x, 0.06, z0 + dir * 2.4, 0.12, 1, 4.6);
        if (x + 1.3 < lot[1] && hash(x | 0, z0 | 0) > 0.35) {
          const cx = x + 1.3, cz = z0 + dir * 2.4, col = CARS[n++ % CARS.length];
          parkBody.add(cx, 0.55, cz, 1.7, 0.7, 3.9, 0, 0, 0, col);
          parkCab.add(cx, 1.15, cz + dir * 0.15, 1.5, 0.55, 2.0);
        }
      }
    }
    lines.end(); parkBody.end(); parkCab.end();
    g.add(lines.mesh, parkBody.mesh, parkCab.mesh);
  }

  _trees(group, list) {
    const trunk = new Instances(new THREE.CylinderGeometry(0.16, 0.26, 3.2, 7),
      new THREE.MeshStandardMaterial({ color: 0x5c4634, roughness: 0.9 }), list.length);
    const crown = new Instances(new THREE.IcosahedronGeometry(1.5, 1),
      new THREE.MeshStandardMaterial({ roughness: 0.85, flatShading: true }), list.length * 4);
    const GREENS = [0x3f7a49, 0x4f8f57, 0x5a9a4e, 0x376f45, 0x6aa356];
    const col = new THREE.Color();
    for (const [x, y] of list) {
      const h = 0.85 + hash(x | 0, y | 0) * 0.4, g0 = Math.floor(hash(y | 0, x | 0) * 4);
      trunk.add(x, 1.6 * h, y, 1, h, 1);
      // Three overlapping clumps of leaves in slightly different greens.
      const clumps = [[0, 3.9, 0, 1.15], [0.75, 4.5, -0.4, 0.85], [-0.6, 4.6, 0.45, 0.8], [0.1, 5.3, 0.1, 0.7]];
      clumps.forEach(([dx, dy, dz, sc], k) => {
        col.set(GREENS[(g0 + k) % GREENS.length]);
        crown.add(x + dx * h, dy * h, y + dz * h, sc * h, sc * h * 0.95, sc * h,
          hash(x | 0, k) * 3, hash(k, y | 0) * 3, 0, col);
      });
    }
    trunk.end(); crown.end();
    group.add(trunk.mesh, crown.mesh);
  }

  _buildBuilding() {
    const L = this.layout;
    const W = L.width, H = L.height, S = this.spacing;
    this.floorGroups = [];
    const wallMat = new THREE.MeshStandardMaterial({ color: 0xc8ced6, roughness: 0.85 });
    const extMat = new THREE.MeshStandardMaterial({ color: 0x9aa3ae, roughness: 0.8 });
    const slabMat = new THREE.MeshStandardMaterial({ color: 0x5b636e, roughness: 0.9 });
    const stepMat = new THREE.MeshStandardMaterial({ color: 0xb0aca4, roughness: 0.9 });
    const glassMat = new THREE.MeshPhysicalMaterial({ color: 0xa9cfe9, transparent: true, opacity: 0.22,
      roughness: 0.04, metalness: 0.0, ior: 1.5, specularIntensity: 1.0, clearcoat: 1.0,
      clearcoatRoughness: 0.05, envMapIntensity: 2.2, depthWrite: false, side: THREE.DoubleSide });
    const frameMat = new THREE.MeshStandardMaterial({ color: 0x55606c, roughness: 0.6 });
    const capMat = new THREE.MeshStandardMaterial({ color: 0x6b7480, roughness: 0.6 });
    const bandMat = new THREE.MeshStandardMaterial({ color: 0xe4e7eb, roughness: 0.7 });
    const plinthMat = new THREE.MeshStandardMaterial({ color: 0x4a4f57, roughness: 0.55, metalness: 0.1 });
    const box = new THREE.BoxGeometry(1, 1, 1);
    const wh = this.wallHeight;

    for (let f = 0; f < L.floors; f++) {
      const g = new THREE.Group();
      g.position.y = f * S;
      this.staticGroup.add(g);
      this.floorGroups.push(g);
      // Slab with the stair openings left out (simple: full slab under floor, voids drawn dark).
      const slab = new THREE.Mesh(box, slabMat);
      slab.scale.set(W, 0.45, H);
      slab.position.set(W / 2 - 0.5, -0.24, H / 2 - 0.5);
      slab.receiveShadow = true; slab.castShadow = true;
      g.add(slab);

      // Floor finish (vertex-coloured rectangles).
      const rects = L.floor_rects.filter(r => r[0] === f);
      const pos = [], col = [], idx = [], uvs = [];
      const tmp = new THREE.Color();
      rects.forEach(([, x0, x1, y0, y1, hex], i) => {
        tmp.set(hex);
        const b = i * 4;
        // Slightly above the ground floor's lawn/paving planes so the
        // ground-floor finish is not hidden by them.
        pos.push(x0, 0.05, y0, x1, 0.05, y0, x1, 0.05, y1, x0, 0.05, y1);
        uvs.push(x0 / 2, y0 / 2, x1 / 2, y0 / 2, x1 / 2, y1 / 2, x0 / 2, y1 / 2);
        for (let k = 0; k < 4; k++) col.push(tmp.r, tmp.g, tmp.b);
        idx.push(b, b + 2, b + 1, b, b + 3, b + 2);
      });
      const fg = new THREE.BufferGeometry();
      fg.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
      fg.setAttribute('color', new THREE.Float32BufferAttribute(col, 3));
      fg.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2));
      fg.setIndex(idx); fg.computeVertexNormals();
      this._floorTex = this._floorTex || floorTexture();
      const floor = new THREE.Mesh(fg, new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.85,
        map: this._floorTex }));
      floor.receiveShadow = true;
      g.add(floor);

      // Walls: interior ones low (cut-away) so the inside is visible; the
      // outer walls go up to a window sill.
      const runs = L.walls.filter(w => w[0] === f);
      const inner = new Instances(box, wallMat, runs.length, {});
      const outer = new Instances(box, extMat, runs.length, {});
      // Dark cap on top of every cut-away wall: reads like an architect's model.
      const caps = new Instances(box, capMat, runs.length, { shadow: false });
      for (const [, x0, x1, y] of runs) {
        const perimeter = y === 0 || y === H - 1 || x0 === 0 || x1 === W - 1;
        const target = perimeter ? outer : inner;
        const h = perimeter ? Math.min(wh, 2.2) : wh;
        target.add((x0 + x1) / 2, h / 2, y, x1 - x0 + 1, h, 1);
        caps.add((x0 + x1) / 2, h + 0.04, y, x1 - x0 + 1.04, 0.08, 1.04);
      }
      inner.end(); outer.end(); caps.end();
      g.add(inner.mesh, outer.mesh, caps.mesh);

      // Glass curtain wall with frames above the sill on all four sides.
      const top = S - 0.45, sill = 2.2, gh = top - sill;
      const panes = [
        [W / 2 - 0.5, -0.5, W, 0.06], [W / 2 - 0.5, H - 0.5, W, 0.06],
        [-0.5, H / 2 - 0.5, 0.06, H], [W - 0.5, H / 2 - 0.5, 0.06, H],
      ];
      for (const [x, z, sx, sz] of panes) {
        const m = new THREE.Mesh(box, glassMat);
        m.scale.set(sx, gh, sz); m.position.set(x, sill + gh / 2, z);
        m.renderOrder = 2;
        g.add(m);
      }
      const frames = new Instances(box, frameMat, 400, {});
      for (let x = -0.5; x <= W - 0.5 + 1e-6; x += 1.5) {
        const major = Math.abs(((x + 0.5) / 3) % 1) < 1e-6;
        const t = major ? 0.2 : 0.09;
        frames.add(x, sill + gh / 2, -0.5, t, gh, t + 0.06);
        frames.add(x, sill + gh / 2, H - 0.5, t, gh, t + 0.06);
      }
      for (let y = -0.5; y <= H - 0.5 + 1e-6; y += 1.5) {
        const major = Math.abs(((y + 0.5) / 3) % 1) < 1e-6;
        const t = major ? 0.2 : 0.09;
        frames.add(-0.5, sill + gh / 2, y, t + 0.06, gh, t);
        frames.add(W - 0.5, sill + gh / 2, y, t + 0.06, gh, t);
      }
      // Horizontal transom a third of the way up the glass.
      const ty = sill + gh * 0.36;
      frames.add(W / 2 - 0.5, ty, -0.5, W, 0.08, 0.14);
      frames.add(W / 2 - 0.5, ty, H - 0.5, W, 0.08, 0.14);
      frames.add(-0.5, ty, H / 2 - 0.5, 0.14, 0.08, H);
      frames.add(W - 0.5, ty, H / 2 - 0.5, 0.14, 0.08, H);
      frames.add(W / 2 - 0.5, top, -0.5, W, 0.25, 0.25);
      frames.add(W / 2 - 0.5, top, H - 0.5, W, 0.25, 0.25);
      frames.add(-0.5, top, H / 2 - 0.5, 0.25, 0.25, H);
      frames.add(W - 0.5, top, H / 2 - 0.5, 0.25, 0.25, H);
      frames.end();
      g.add(frames.mesh);
      // Light facade band along each slab edge (spandrel), slightly proud
      // of the glass, so the floors read clearly from outside.
      const bands = new Instances(box, bandMat, 4, {});
      const by = -0.2, bh = 0.62, o = 0.16;
      bands.add(W / 2 - 0.5, by, -0.5 - o, W + 2 * o + 0.3, bh, 0.3);
      bands.add(W / 2 - 0.5, by, H - 0.5 + o, W + 2 * o + 0.3, bh, 0.3);
      bands.add(-0.5 - o, by, H / 2 - 0.5, 0.3, bh, H + 2 * o);
      bands.add(W - 0.5 + o, by, H / 2 - 0.5, 0.3, bh, H + 2 * o);
      bands.end();
      g.add(bands.mesh);

      // Stair steps.
      const steps = L.steps.filter(s => s[0] === f);
      const st = new Instances(box, stepMat, steps.length, {});
      for (const [, x0, x1, y0, y1, frac] of steps) {
        const h = frac * S;
        st.add((x0 + x1) / 2, h / 2, (y0 + y1) / 2, x1 - x0, h, y1 - y0);
      }
      st.end();
      g.add(st.mesh);
      // Stairwell openings: dark cut-outs in the floor above the flights.
      const voids = L.voids.filter(v => v[0] === f);
      if (voids.length) {
        const vm = new Instances(box, new THREE.MeshStandardMaterial({ color: 0x2a2f36 }), voids.length, { shadow: false });
        for (const [, x, y] of voids) vm.add(x, 0.02, y, 1, 0.02, 1);
        vm.end();
        g.add(vm.mesh);
      }
    }

    // Furniture (all floors in one instanced mesh per floor; colours change with damage).
    this.furniture = [];
    for (let f = 0; f < L.floors; f++) {
      const items = L.furniture.filter(it => it[0] === f);
      const inst = new Instances(box, new THREE.MeshStandardMaterial({ roughness: 0.75 }), items.length * 5, {});
      const index = new Map();
      for (const [, x, y, kind] of items) {
        index.set(`${x},${y}`, { kind, x, y });
      }
      this.furniture.push({ inst, index, items });
      this.floorGroups[f].add(inst.mesh);
      this._drawFurniture(f, new Map());
    }

    // Lift shaft through every floor (lifts are recalled to the ground
    // floor and out of service during the fire).
    const shaftMat = new THREE.MeshStandardMaterial({ color: 0x34506e, roughness: 0.55, metalness: 0.2,
      transparent: true, opacity: 0.38, depthWrite: false });
    const roofMat = new THREE.MeshStandardMaterial({ color: 0x34506e, roughness: 0.55, metalness: 0.2 });
    const liftMat = new THREE.MeshStandardMaterial({ color: 0xc9d1d9, metalness: 0.8, roughness: 0.25 });
    const liftFrameMat = new THREE.MeshStandardMaterial({ color: 0x24384f, roughness: 0.5 });
    const carMat = new THREE.MeshStandardMaterial({ color: 0xfff4dc, emissive: 0xffe9b8, emissiveIntensity: 0.6 });
    this.liftLamps = [];
    this.liftDoors = [];
    const lifts = L.elevators || [];
    for (const lift of lifts) {
      const g = this.floorGroups[lift.floor];
      const xs = lift.doors.map(d => d[1]), wy = lift.doors[0][2];
      const x0 = Math.min(...xs) - 0.5, x1 = Math.max(...xs) + 0.5;
      const h = S - 0.45;
      // Shaft walls (full storey height, so they show above the cut-away walls).
      const shaft = new THREE.Mesh(box, shaftMat);
      shaft.scale.set(x1 - x0 + 0.2, h, 1.0);
      shaft.position.set((x0 + x1) / 2, h / 2, wy);
      shaft.castShadow = true; shaft.receiveShadow = true;
      g.add(shaft);
      for (const x of xs) {
        const frame = new THREE.Mesh(box, liftFrameMat);
        frame.scale.set(0.98, 2.6, 0.08); frame.position.set(x, 1.3, wy + 0.53);
        g.add(frame);
        const pair = [];
        for (const side of [-1, 1]) {
          const door = new THREE.Mesh(box, liftMat);
          door.scale.set(0.4, 2.3, 0.06);
          door.position.set(x + side * 0.2, 1.15, wy + 0.58);
          door.userData.closedX = x + side * 0.2;
          door.userData.openX = x + side * 0.62;
          g.add(door);
          pair.push(door);
        }
        this.liftDoors.push({ floor: lift.floor, x, doors: pair });
      }
      // Sign above the doors: "LIFT", red when out of service.
      const sign = new THREE.Mesh(new THREE.BoxGeometry(x1 - x0 - 0.3, 0.35, 0.06),
        new THREE.MeshStandardMaterial({ color: 0x1b2a3a, emissive: 0x3fa9ff, emissiveIntensity: 0.8 }));
      sign.position.set((x0 + x1) / 2, 2.95, wy + 0.56);
      g.add(sign);
      this.liftLamps.push(sign);
    }
    // The two lift cars travel up and down inside the (see-through) shaft.
    this.liftCars = [];
    if (lifts.length) {
      const ground = lifts.find(l => l.floor === 0) || lifts[0];
      const wy = ground.doors[0][2];
      for (const d of ground.doors) {
        const car = new THREE.Mesh(box, carMat.clone());
        car.scale.set(0.85, 2.2, 0.7);
        car.position.set(d[1], 1.1, wy + 0.05);
        car.castShadow = true;
        this.staticGroup.add(car);
        this.liftCars.push({ x: d[1], mesh: car });
      }
    }
    if (lifts.length) {
      // Lift motor room on the roof.
      const top = lifts.reduce((a, b) => (a.floor > b.floor ? a : b));
      const xs = top.doors.map(d => d[1]);
      const room = new THREE.Mesh(box, roofMat);
      room.scale.set(Math.max(...xs) - Math.min(...xs) + 2.6, 2.2, 2.6);
      room.position.set((Math.min(...xs) + Math.max(...xs)) / 2, L.floors * S - 0.45 + 1.1, top.doors[0][2]);
      room.castShadow = true;
      this.staticGroup.add(room);
      this.liftRoof = room;
    }

    // Exits.
    const exitGroup = new THREE.Group();
    this.floorGroups[0].add(exitGroup);
    const exitMat = new THREE.MeshStandardMaterial({ color: 0x2bd27a, emissive: 0x1aa85c, emissiveIntensity: 1.6 });
    for (const [, x, y] of L.exits) {
      const post = new THREE.Mesh(box, exitMat);
      post.scale.set(x === 0 || x === W - 1 ? 0.25 : 1, 0.35, x === 0 || x === W - 1 ? 1 : 0.25);
      post.position.set(x, 3.3, y);
      exitGroup.add(post);
    }
    this._buildDecor(plinthMat);
  }

  // Decoration only (no effect on the model): plants and rugs in the rooms,
  // a stone plinth, entrance canopies and the building's name sign.
  _buildDecor(plinthMat) {
    const L = this.layout, W = L.width, H = L.height, S = this.spacing;
    const bandMat2 = new THREE.MeshStandardMaterial({ color: 0xe4e7eb, roughness: 0.7 });
    const box = new THREE.BoxGeometry(1, 1, 1);
    const furn = new Set(L.furniture.map(([f, x, y]) => `${f},${x},${y}`));
    const potGeo = new THREE.CylinderGeometry(0.2, 0.15, 0.42, 10);
    const leafGeo = new THREE.IcosahedronGeometry(0.42, 1);
    const RUG = [0x6d5a4b, 0x4c5d70, 0x5d6b57, 0x7a5c5c];
    for (let f = 0; f < L.floors; f++) {
      const rooms = (L.room_boxes || []).filter(r => r[0] === f);
      const pots = new Instances(potGeo, new THREE.MeshStandardMaterial({ color: 0xd7d2c8, roughness: 0.6 }), rooms.length * 2, {});
      const leaves = new Instances(leafGeo, new THREE.MeshStandardMaterial({ color: 0x3f8a4c, roughness: 0.8, flatShading: true }),
        rooms.length * 4, {});
      const rugs = new Instances(new THREE.PlaneGeometry(1, 1).rotateX(-Math.PI / 2),
        new THREE.MeshStandardMaterial({ roughness: 1, polygonOffset: true, polygonOffsetFactor: -1, polygonOffsetUnits: -4 }),
        rooms.length, { shadow: false });
      rugs.mesh.receiveShadow = true;
      for (const [, x0, y0, x1, y1, name] of rooms) {
        if (/server|storage|archive|restroom|print/i.test(name)) continue;
        // A potted plant in two opposite corners that are free of furniture.
        for (const [cx, cy] of [[x0, y0], [x1, y1]]) {
          if (furn.has(`${f},${cx},${cy}`)) continue;
          const ox = cx === x0 ? -0.18 : 0.18, oy = cy === y0 ? -0.18 : 0.18;
          pots.add(cx + ox, 0.26, cy + oy);
          leaves.add(cx + ox, 0.78, cy + oy, 1, 1.15, 1, hash(cx, cy, f) * 3, 0, 0);
          leaves.add(cx + ox + 0.12, 1.05, cy + oy - 0.08, 0.7, 0.8, 0.7, 0, hash(cy, cx, f) * 3, 0);
        }
        // A rug in meeting rooms, offices of managers and the lobby.
        if (/meeting|board|training|lobby|director|manager/i.test(name) && x1 - x0 >= 4 && y1 - y0 >= 4) {
          rugs.add((x0 + x1) / 2, 0.056, (y0 + y1) / 2, x1 - x0 - 1.4, 1, y1 - y0 - 1.4, 0, 0, 0,
            RUG[Math.floor(hash(x0, y0, f) * RUG.length)]);
        }
      }
      pots.end(); leaves.end(); rugs.end();
      this.floorGroups[f].add(pots.mesh, leaves.mesh, rugs.mesh);
    }
    const g0 = this.floorGroups[0];
    // Dark stone plinth around the ground floor (gaps at the doors).
    const exitRows = new Set(L.exits.map(([, , y]) => y));
    const pl = new Instances(box, plinthMat, 80, {});
    const ph = 0.45, o = 0.2;
    pl.add(W / 2 - 0.5, ph / 2, -0.5 - o, W + 0.8, ph, 0.4);
    pl.add(W / 2 - 0.5, ph / 2, H - 0.5 + o, W + 0.8, ph, 0.4);
    for (const xs of [-0.5 - o, W - 0.5 + o]) {
      for (let y = 0; y < H; y++) {
        if (exitRows.has(y) || exitRows.has(y - 1) || exitRows.has(y + 1)) continue;
        pl.add(xs, ph / 2, y, 0.4, ph, 1.0);
      }
    }
    pl.end();
    g0.add(pl.mesh);
    // Entrance canopies over the side doors.
    const ys = [...exitRows], yc = (Math.min(...ys) + Math.max(...ys)) / 2, span = ys.length + 2.4;
    const canopyMat = new THREE.MeshStandardMaterial({ color: 0x2b3440, roughness: 0.4, metalness: 0.4 });
    const can = new Instances(box, canopyMat, 8, {});
    for (const [x, d] of [[-0.5, -1], [W - 0.5, 1]]) {
      can.add(x + d * 1.5, 3.1, yc, 3.0, 0.16, span);
      can.add(x + d * 2.85, 1.55, yc - span / 2 + 0.25, 0.12, 3.1, 0.12);
      can.add(x + d * 2.85, 1.55, yc + span / 2 - 0.25, 0.12, 3.1, 0.12);
    }
    can.end();
    g0.add(can.mesh);
    // Stone corner piers running the full height of the building.
    const pierMat = new THREE.MeshStandardMaterial({ color: 0xbfbab1, roughness: 0.75 });
    const total = L.floors * S - 0.45;
    const piers = new Instances(box, pierMat, 4, {});
    for (const [px, pz] of [[-0.5, -0.5], [W - 0.5, -0.5], [-0.5, H - 0.5], [W - 0.5, H - 0.5]])
      piers.add(px, total / 2, pz, 0.85, total + 0.3, 0.85);
    piers.end();
    this.staticGroup.add(piers.mesh);
    this.piers = piers.mesh;
    // Low parapet around the roof edge (keeps the top floor visible) and an
    // optional flat roof with plant, switched on with the Roof button.
    const top = this.floorGroups[L.floors - 1];
    const par = new Instances(box, bandMat2, 4, {});
    const ry = S - 0.45 + 0.3;
    par.add(W / 2 - 0.5, ry, -0.5 - 0.16, W + 0.6, 0.6, 0.32);
    par.add(W / 2 - 0.5, ry, H - 0.5 + 0.16, W + 0.6, 0.6, 0.32);
    par.add(-0.5 - 0.16, ry, H / 2 - 0.5, 0.32, 0.6, H + 0.6);
    par.add(W - 0.5 + 0.16, ry, H / 2 - 0.5, 0.32, 0.6, H + 0.6);
    par.end();
    top.add(par.mesh);
    const roof = new THREE.Group();
    const roofSlab = new THREE.Mesh(box, new THREE.MeshStandardMaterial({ color: 0x7b828b, roughness: 0.9 }));
    roofSlab.scale.set(W + 0.2, 0.35, H + 0.2);
    roofSlab.position.set(W / 2 - 0.5, S - 0.45 + 0.18, H / 2 - 0.5);
    roofSlab.castShadow = true; roofSlab.receiveShadow = true;
    roof.add(roofSlab);
    const plantMat = new THREE.MeshStandardMaterial({ color: 0xa7adb4, roughness: 0.5, metalness: 0.4 });
    for (const [x, z, sx, sz, h] of [[6, 5, 4, 3, 1.6], [22, 6, 3, 3, 1.2], [8, 18, 5, 2.4, 1.0], [22, 18, 2.4, 2.4, 2.2]]) {
      const u = new THREE.Mesh(box, plantMat);
      u.scale.set(sx, h, sz); u.position.set(x, S - 0.45 + 0.35 + h / 2, z);
      u.castShadow = true;
      roof.add(u);
    }
    roof.visible = !!this.showRoof;
    top.add(roof);
    this.roofGroup = roof;
    // Name sign on the street side (above the ground floor).
    const signMat = new THREE.MeshStandardMaterial({ map: signTexture('CS 3110 OFFICE BUILDING'),
      emissive: 0xffffff, emissiveMap: signTexture('CS 3110 OFFICE BUILDING'), emissiveIntensity: 0.15, roughness: 0.5 });
    const sign = new THREE.Mesh(new THREE.PlaneGeometry(12, 1.1), signMat);
    sign.position.set(W / 2 - 0.5, -0.2, H - 0.5 + 0.33);
    (this.floorGroups[1] || g0).add(sign);
    this.signMat = signMat;
  }

  _drawFurniture(f, states) {
    const { inst, items } = this.furniture[f];
    inst.begin();
    const c = new THREE.Color(), dark = new THREE.Color(0x46321f), black = new THREE.Color(0x26201c);
    for (const [, x, y, kind] of items) {
      const state = states.get(`${f},${x},${y}`) || 'intact';
      const [h, inset, base] = FURNITURE[kind] || [1.2, 0.1, 0x8c8c8c];
      if (state === 'destroyed') {
        inst.add(x, 0.08, y, 0.9, 0.16, 0.9, 0, 0, 0, black);
        continue;
      }
      if (state === 'toppled') continue;        // drawn lying on the floor (earthquake)
      c.set(base);
      if (state === 'damaged') c.lerp(dark, 0.45);
      if (state === 'burning') c.lerp(black, 0.6);
      const s = 1 - 2 * inset;
      inst.add(x, h / 2, y, s, h, s, 0, 0, 0, c);
      if (kind === 'chair') inst.add(x, h + 0.45, y - 0.24, 0.56, 0.9, 0.12, 0, 0, 0, c);
      if (state === 'destroyed' || state === 'burning') continue;
      // Small details: a computer on each desk, paper on printers, books.
      if (kind === 'desk') {
        inst.add(x, h + 0.3, y - 0.12, 0.5, 0.42, 0.05, 0, 0, 0, MONITOR);
        inst.add(x, h + 0.06, y - 0.06, 0.12, 0.12, 0.12, 0, 0, 0, MONITOR);
        inst.add(x, h + 0.02, y + 0.18, 0.42, 0.03, 0.14, 0, 0, 0, KEYBOARD);
      } else if (kind === 'reception_desk') {
        inst.add(x, h + 0.25, y, 0.45, 0.36, 0.05, 0, 0, 0, MONITOR);
      } else if (kind === 'printer') {
        inst.add(x, h + 0.04, y, 0.42, 0.06, 0.3, 0, 0, 0, PAPER);
      } else if (kind === 'bookshelf') {
        const k = Math.floor(hash(x, y, f) * BOOKS.length);
        inst.add(x, h * 0.35, y, s + 0.02, 0.32, s * 0.7, 0, 0, 0, BOOKS[k]);
        inst.add(x, h * 0.7, y, s + 0.02, 0.3, s * 0.7, 0, 0, 0, BOOKS[(k + 2) % BOOKS.length]);
      } else if (kind === 'conference_table') {
        inst.add(x, h + 0.01, y, s * 0.96, 0.02, s * 0.96, 0, 0, 0, TABLETOP);
      }
    }
    inst.end();
  }

  _buildCity() {
    const c = this.layout.city;
    const g = new THREE.Group();
    this.cityGroup = g;
    this.scene.add(g);
    const tex = windowTexture();
    const lit = litWindowTexture();
    const roofMat = new THREE.MeshStandardMaterial({ color: 0x5a5d63, roughness: 0.95 });
    this.cityBuildings = [];
    const details = [];
    for (const [x0, x1, y0, y1, h, hex] of c.buildings) {
      const w = x1 - x0, d = y1 - y0;
      const geo = new THREE.BoxGeometry(w, h, d);
      // Scale UVs so a window texture repeats once per 8 units and per storey (4 units).
      const uv = geo.attributes.uv;
      for (let face = 0; face < 6; face++) {
        const along = face < 2 ? d : w;
        for (let k = 0; k < 4; k++) {
          const i = face * 4 + k;
          uv.setXY(i, uv.getX(i) * along / 8, uv.getY(i) * h / 4);
        }
      }
      const wall = new THREE.MeshStandardMaterial({ color: hex, map: tex, roughness: 0.75, transparent: false,
        opacity: 1, emissive: 0xffe2b0, emissiveMap: lit, emissiveIntensity: 0 });
      const roof = roofMat.clone(); roof.transparent = false;
      const mesh = new THREE.Mesh(geo, [wall, wall, roof, roof, wall, wall]);
      mesh.position.set((x0 + x1) / 2, h / 2, (y0 + y1) / 2);
      mesh.castShadow = true; mesh.receiveShadow = true;
      g.add(mesh);
      this.cityBuildings.push({ mesh, mats: [wall, roof], box: new THREE.Box3().setFromObject(mesh) });
      details.push([x0, x1, y0, y1, h]);
    }
    // Roof parapets, rooftop plant (air conditioning, water tanks) and shop
    // awnings at street level make the blocks look less like plain boxes.
    const parapet = new Instances(new THREE.BoxGeometry(1, 1, 1),
      new THREE.MeshStandardMaterial({ color: 0x6c7078, roughness: 0.9 }), details.length * 4, {});
    const units = new Instances(new THREE.BoxGeometry(1, 1, 1),
      new THREE.MeshStandardMaterial({ color: 0xa3a8ae, roughness: 0.5, metalness: 0.4 }), details.length * 3, {});
    const tanks = new Instances(new THREE.CylinderGeometry(1, 1, 1, 12),
      new THREE.MeshStandardMaterial({ color: 0x7d8790, roughness: 0.5, metalness: 0.3 }), details.length, {});
    const awnings = new Instances(new THREE.BoxGeometry(1, 1, 1),
      new THREE.MeshStandardMaterial({ roughness: 0.8 }), details.length, { shadow: false });
    const AWN = [0x2f6f5a, 0x8c3a32, 0x2f4f7a, 0x9a7a2f, 0x4f4f57];
    details.forEach(([x0, x1, y0, y1, h], i) => {
      const w = x1 - x0, d = y1 - y0, cx = (x0 + x1) / 2, cz = (y0 + y1) / 2;
      // Remember which instances belong to this block, so they can be hidden
      // together with it when it is faded out of the way of the camera.
      const own = [];
      const put = (inst, ...a) => { const k = inst.add(...a); if (k >= 0) own.push([inst, k]); };
      put(parapet, cx, h + 0.45, y0 + 0.2, w, 0.9, 0.4);
      put(parapet, cx, h + 0.45, y1 - 0.2, w, 0.9, 0.4);
      put(parapet, x0 + 0.2, h + 0.45, cz, 0.4, 0.9, d);
      put(parapet, x1 - 0.2, h + 0.45, cz, 0.4, 0.9, d);
      const r = hash(i, 7);
      put(units, cx - w * 0.2, h + 0.8, cz + d * 0.15, 3.2, 1.6, 2.2);
      put(units, cx + w * 0.22, h + 0.6, cz - d * 0.2, 2.0, 1.2, 2.0);
      if (r > 0.4) put(tanks, cx + w * 0.15, h + 1.6, cz + d * 0.25, 1.4, 3.2, 1.4);
      put(awnings, cx, 3.6, cz, w + 1.2, 0.35, d + 1.2, 0, 0, 0, AWN[i % AWN.length]);
      this.cityBuildings[i].extras = own.map(([inst, k]) => {
        const m = new THREE.Matrix4(); inst.mesh.getMatrixAt(k, m); return [inst.mesh, k, m];
      });
    });
    parapet.end(); units.end(); tanks.end(); awnings.end();
    g.add(parapet.mesh, units.mesh, tanks.mesh, awnings.mesh);
    this._trees(g, c.trees);
    // Street lamps along the main and north streets.
    const lampPos = [];
    for (const [a, b] of [c.main_street, c.north_street])
      for (let x = c.bounds[0] + 6; x < c.bounds[1]; x += 16) {
        lampPos.push([x, a - c.sidewalk - 0.3]);
        lampPos.push([x + 8, b + c.sidewalk + 0.3]);
      }
    const poles = new Instances(new THREE.CylinderGeometry(0.12, 0.16, 7, 6),
      new THREE.MeshStandardMaterial({ color: 0x3b4048, metalness: 0.6, roughness: 0.4 }), lampPos.length, { shadow: false });
    const heads = new Instances(new THREE.SphereGeometry(0.42, 10, 8),
      new THREE.MeshStandardMaterial({ color: 0xfff2d0, emissive: 0xffd59a, emissiveIntensity: 0.05 }), lampPos.length, { shadow: false });
    for (const [x, y] of lampPos) { poles.add(x, 3.5, y); heads.add(x, 7.1, y); }
    poles.end(); heads.end();
    g.add(poles.mesh, heads.mesh);
    this.lampHeads = heads.mesh;
    this.lampPos = lampPos;
    // Parked cars are static, moving cars come from the state.
    this.parked = c.parked;
  }

  // =================================================================
  // DYNAMIC OBJECTS (people, vehicles, fire, smoke, water ...)
  // =================================================================
  // A wheelchair (dark) or an evacuation chair (yellow) under a seated person
  // at (x, y, z) facing heading h.
  _chair(x, y, z, h, evac) {
    const s = Math.sin(h), c = Math.cos(h);
    const at = (side, fwd) => [x + c * side + s * fwd, z - s * side + c * fwd];
    const frame = evac ? 0xf2b705 : 0x4a5058;
    const r = evac ? 0.32 : 0.62;
    for (const side of [-0.55, 0.55]) {
      const [wx, wz] = at(side, evac ? -0.45 : -0.15);
      this.wheels.add(wx, y + r, wz, 0.12, r, r, 0, h, 0);
    }
    if (!evac) for (const side of [-0.4, 0.4]) {               // small front castors
      const [wx, wz] = at(side, 0.75);
      this.wheels.add(wx, y + 0.18, wz, 0.08, 0.18, 0.18, 0, h, 0);
    }
    let [sx, sz] = at(0, 0.15);
    this.chairParts.add(sx, y + 1.0, sz, 1.0, 0.12, 0.95, 0, h, 0, frame);      // seat
    [sx, sz] = at(0, -0.42);
    this.chairParts.add(sx, y + 1.55, sz, 1.0, 1.1, 0.1, 0, h, 0, frame);       // back
    if (evac) {                                                                   // handles
      [sx, sz] = at(0, -0.62);
      this.chairParts.add(sx, y + 2.15, sz, 0.9, 0.08, 0.08, 0, h, 0, 0x333333);
    }
  }

  _buildDynamic() {
    const std = (o) => new THREE.MeshStandardMaterial({ roughness: 0.7, ...o });
    this.figs = new Figures(this.scene, 900);
    // Coloured disc under each occupant: shows their state (calm -> panicking,
    // not reacting yet, got out, rescued, can't move) now that they wear suits.
    this.discs = new Instances(new THREE.CircleGeometry(0.62, 24).rotateX(-Math.PI / 2),
      new THREE.MeshBasicMaterial({ transparent: true, opacity: 0.9, depthWrite: false, toneMapped: false,
        polygonOffset: true, polygonOffsetFactor: -8, polygonOffsetUnits: -32 }), 600, { shadow: false });
    this.rings = new Instances(new THREE.RingGeometry(0.55, 0.8, 24).rotateX(-Math.PI / 2),
      new THREE.MeshBasicMaterial({ side: THREE.DoubleSide, transparent: true, opacity: 0.95, depthWrite: false }),
      600, { shadow: false });
    this.phones = new Instances(new THREE.BoxGeometry(0.16, 0.3, 0.05),
      new THREE.MeshStandardMaterial({ color: 0xdcefff, emissive: 0x9fd0ff, emissiveIntensity: 0.9 }), 200, { shadow: false });
    this.stretchers = new Instances(new THREE.BoxGeometry(2.0, 0.12, 0.8), std({ color: 0xf2f2f2 }), 30);
    const boxGeo = new THREE.BoxGeometry(1, 1, 1);
    this.carBodies = new Instances(boxGeo, std({ metalness: 0.3, roughness: 0.45 }), 400);
    this.carCabins = new Instances(boxGeo, std({ metalness: 0.2, roughness: 0.25 }), 400);
    this.carWheels = new Instances(new THREE.CylinderGeometry(1, 1, 1, 12).rotateX(Math.PI / 2),
      std({ color: 0x1c1d20, roughness: 0.8 }), 1600, { shadow: false });
    this.carLights = new Instances(boxGeo, new THREE.MeshStandardMaterial({ color: 0xfff4d6, emissive: 0xfff0c8,
      emissiveIntensity: 1.2 }), 800, { shadow: false });
    this.carTail = new Instances(boxGeo, new THREE.MeshStandardMaterial({ color: 0xd8261c, emissive: 0xd8261c,
      emissiveIntensity: 0.9 }), 800, { shadow: false });
    this.char = new Instances(new THREE.PlaneGeometry(1, 1).rotateX(-Math.PI / 2),
      new THREE.MeshStandardMaterial({ roughness: 1, polygonOffset: true, polygonOffsetFactor: -2, polygonOffsetUnits: -8 }),
      3000, { shadow: false });
    this.char.mesh.receiveShadow = true;
    this.glow = new Instances(new THREE.PlaneGeometry(1, 1).rotateX(-Math.PI / 2),
      new THREE.MeshBasicMaterial({ color: 0xff5a1a, transparent: true, opacity: 0.85,
        blending: THREE.AdditiveBlending, depthWrite: false }), 3000, { shadow: false });
    this.posts = new Instances(new THREE.CylinderGeometry(0.08, 0.08, 2.1, 5), std({ color: 0x444444 }), 200, { shadow: false });
    this.barriers = new Instances(boxGeo, std({}), 40);
    // Floor darkening under smoke (multiplies the colour below it).
    this.smokeFloor = new Instances(new THREE.PlaneGeometry(1, 1).rotateX(-Math.PI / 2),
      new THREE.MeshBasicMaterial({ color: 0xffffff, transparent: true, blending: THREE.MultiplyBlending,
        premultipliedAlpha: true, depthWrite: false, polygonOffset: true, polygonOffsetFactor: -3,
        polygonOffsetUnits: -12 }), 3000, { shadow: false });
    this.ladderParts = new Instances(boxGeo, std({ metalness: 0.5, roughness: 0.4 }), 120);
    // Wheelchairs and evacuation chairs (wheels + seat/back frame), and the
    // yellow markers placed by deceased people left for the investigators.
    this.wheels = new Instances(new THREE.CylinderGeometry(1, 1, 1, 14).rotateZ(Math.PI / 2),
      std({ color: 0x222222, roughness: 0.6 }), 200);
    this.chairParts = new Instances(boxGeo, std({ roughness: 0.5, metalness: 0.3 }), 300);
    this.markers = new Instances(new THREE.ConeGeometry(0.35, 0.8, 4), std({ color: 0xffd21f, emissive: 0x6b5400 }), 60);
    this.followRing = new THREE.Mesh(new THREE.RingGeometry(0.8, 1.05, 32).rotateX(-Math.PI / 2),
      new THREE.MeshBasicMaterial({ color: 0xffffff, transparent: true, opacity: 0.9, depthWrite: false, side: THREE.DoubleSide }));
    this.followRing.visible = false;
    this.scene.add(this.followRing);
    // Heatmap tiles (one per grid cell), drawn just above the floor.
    this.heatTiles = new Instances(new THREE.PlaneGeometry(1, 1).rotateX(-Math.PI / 2),
      new THREE.MeshBasicMaterial({ transparent: true, opacity: 0.88, depthWrite: false, toneMapped: false,
        polygonOffset: true, polygonOffsetFactor: -10, polygonOffsetUnits: -40 }), 3000, { shadow: false });
    this.headParts = new Instances(new THREE.CylinderGeometry(1, 1, 1, 10),
      std({ metalness: 0.7, roughness: 0.3 }), 1200, { shadow: false });
    this.puddles = new Instances(new THREE.CircleGeometry(1, 28).rotateX(-Math.PI / 2),
      new THREE.MeshStandardMaterial({ transparent: true, opacity: 0.5, roughness: 0.05, metalness: 0.3,
        depthWrite: false, polygonOffset: true, polygonOffsetFactor: -6, polygonOffsetUnits: -24 }), 300,
      { shadow: false });
    this.layerTiles = new Instances(new THREE.PlaneGeometry(1, 1).rotateX(Math.PI / 2),
      new THREE.MeshBasicMaterial({ transparent: true, opacity: 0.32, depthWrite: false, side: THREE.DoubleSide }),
      3000, { shadow: false });
    // Hot smoke layer under the ceiling: a translucent volume from the layer's
    // lower edge up to the ceiling, so its depth can be seen at a glance.
    this.layerVol = new Instances(new THREE.BoxGeometry(1, 1, 1),
      new THREE.MeshBasicMaterial({ color: 0xffffff, transparent: true, opacity: 0.2, depthWrite: false }),
      3000, { shadow: false });
    this.layerVol.mesh.renderOrder = 4;
    // Earthquake: debris on the floors, falling objects, toppled furniture,
    // jammed doors and damaged stairs.
    this.debrisParts = new Instances(boxGeo, std({ roughness: 0.95 }), 4000);
    this.dyn = [this.carWheels, this.carLights, this.carTail, this.debrisParts, this.layerTiles, this.layerVol, this.heatTiles, this.discs, this.rings, this.phones, this.stretchers, this.carBodies, this.carCabins, this.char,
      this.glow, this.posts, this.barriers, this.smokeFloor, this.ladderParts, this.wheels,
      this.chairParts, this.markers];
    for (const o of this.dyn) this.scene.add(o.mesh);

    this.fireParticles = new Particles(9000, THREE.AdditiveBlending);
    this.halos = new Particles(800, THREE.AdditiveBlending);
    this.halos.points.renderOrder = 7;
    this.scene.add(this.halos.points);
    this.smokeParticles = new Particles(7000, THREE.NormalBlending, true, 'puff');
    this.flames = new Particles(5000, THREE.NormalBlending, true, 'flame');
    this.flames.points.renderOrder = 6;
    this.scene.add(this.flames.points);
    this.waterParticles = new Particles(7000, THREE.NormalBlending);
    this.steamParticles = new Particles(3000, THREE.NormalBlending);
    this.smokeParticles.points.renderOrder = 5;
    this.fireParticles.points.renderOrder = 6;
    for (const p of [this.fireParticles, this.smokeParticles, this.waterParticles, this.steamParticles])
      this.scene.add(p.points);

    const lineMat = new THREE.LineBasicMaterial({ color: 0xebc346 });
    this.hoseGeo = new THREE.BufferGeometry();
    this.hosePos = new Float32Array(6 * 400);
    this.hoseGeo.setAttribute('position', new THREE.BufferAttribute(this.hosePos, 3).setUsage(THREE.DynamicDrawUsage));
    this.hoses = new THREE.LineSegments(this.hoseGeo, lineMat);
    this.hoses.frustumCulled = false;
    this.scene.add(this.hoses);
    this.tapeGeo = new THREE.BufferGeometry();
    this.tapePos = new Float32Array(6 * 200);
    this.tapeGeo.setAttribute('position', new THREE.BufferAttribute(this.tapePos, 3));
    this.tape = new THREE.LineSegments(this.tapeGeo, new THREE.LineBasicMaterial({ color: 0xffd21e }));
    this.tape.frustumCulled = false;
    this.scene.add(this.tape);

    this.vehicleMeshes = [];
    this.policeMeshes = [];
  }

  _vehicle(kind) {
    const g = new THREE.Group();
    const std = (c, o = {}) => new THREE.MeshStandardMaterial({ color: c, roughness: 0.5, metalness: 0.2, ...o });
    const add = (geo, mat, x, y, z) => { const m = new THREE.Mesh(geo, mat); m.position.set(x, y, z); m.castShadow = true; m.receiveShadow = true; g.add(m); return m; };
    const B = (l, h, w) => new THREE.BoxGeometry(l, h, w);
    const wheels = std(0x1c1c1c, { roughness: 0.9 });
    let lights;
    if (kind === 'truck') {
      add(B(6.6, 2.3, 2.5), std(0xc81e1e), -0.4, 1.55, 0);
      add(B(1.8, 2.0, 2.5), std(0xb01818), 3.3, 1.45, 0);
      add(B(0.08, 0.9, 2.2), std(0x9fc4dd, { metalness: 0.6, roughness: 0.1 }), 4.22, 1.85, 0);
      add(B(5.2, 0.12, 0.12), std(0xd0d4da), -0.6, 2.9, 0.6);
      add(B(5.2, 0.12, 0.12), std(0xd0d4da), -0.6, 2.9, -0.6);
      for (let i = 0; i < 7; i++) add(B(0.08, 0.08, 1.2), std(0xd0d4da), -3 + i * 0.8, 2.9, 0);
      add(B(6.6, 0.25, 2.55), std(0xf2f2f2), -0.4, 1.1, 0);
      lights = [add(B(0.35, 0.25, 0.7), std(0xff2020, { emissive: 0xff2020 }), 3.3, 2.6, 0.5),
                add(B(0.35, 0.25, 0.7), std(0x2050ff, { emissive: 0x2050ff }), 3.3, 2.6, -0.5)];
    } else if (kind === 'rescue') {
      // Search & rescue truck: white with orange bands, equipment lockers.
      add(B(6.2, 2.5, 2.5), std(0xf1f2f4), -0.5, 1.65, 0);
      add(B(1.8, 2.0, 2.5), std(0xe9eaec), 3.2, 1.45, 0);
      add(B(0.08, 0.9, 2.2), std(0x9fc4dd, { metalness: 0.6, roughness: 0.1 }), 4.12, 1.85, 0);
      add(B(6.24, 0.35, 2.54), std(0xf07a14), -0.5, 1.25, 0);
      add(B(1.84, 0.3, 2.54), std(0xf07a14), 3.2, 1.05, 0);
      for (let i = 0; i < 3; i++) add(B(1.6, 1.3, 0.04), std(0xc9cdd3, { metalness: 0.5 }), -2.6 + i * 1.9, 2.0, 1.28);
      for (let i = 0; i < 3; i++) add(B(1.6, 1.3, 0.04), std(0xc9cdd3, { metalness: 0.5 }), -2.6 + i * 1.9, 2.0, -1.28);
      add(B(4.5, 0.15, 2.0), std(0x8a9098), -0.8, 2.98, 0);
      lights = [add(B(0.35, 0.25, 0.7), std(0xff8a10, { emissive: 0xff8a10 }), 3.2, 2.6, 0.5),
                add(B(0.35, 0.25, 0.7), std(0x2050ff, { emissive: 0x2050ff }), 3.2, 2.6, -0.5)];
    } else if (kind === 'ladder') {
      add(B(8.0, 2.2, 2.5), std(0xc81e1e), -0.6, 1.5, 0);
      add(B(1.9, 2.1, 2.5), std(0xb01818), 4.2, 1.5, 0);
      add(B(0.08, 0.9, 2.2), std(0x9fc4dd, { metalness: 0.6, roughness: 0.1 }), 5.17, 1.9, 0);
      add(B(8.0, 0.25, 2.55), std(0xf2f2f2), -0.6, 1.0, 0);
      const turn = add(new THREE.CylinderGeometry(1.0, 1.1, 0.7, 16), std(0x8a9098), 0, 2.95, 0);
      turn.castShadow = true;
      const out = new THREE.Group();
      for (const sx of [-2.6, 2.6]) for (const sz of [-1, 1]) {
        const leg = new THREE.Mesh(B(0.4, 0.3, 1.8), std(0xf0c020));
        leg.position.set(sx, 0.35, sz * 2.0);
        out.add(leg);
        const pad = new THREE.Mesh(B(0.7, 0.1, 0.7), std(0x333333));
        pad.position.set(sx, 0.05, sz * 2.9);
        out.add(pad);
      }
      g.add(out);
      g.userData.outriggers = out;
      lights = [add(B(0.35, 0.25, 0.7), std(0xff2020, { emissive: 0xff2020 }), 4.2, 2.7, 0.5),
                add(B(0.35, 0.25, 0.7), std(0x2050ff, { emissive: 0x2050ff }), 4.2, 2.7, -0.5)];
    } else if (kind === 'ambulance') {
      if (!this._ambSide) this._ambSide = ambulanceSideTexture();
      const side = std(0xffffff, { map: this._ambSide, roughness: 0.45 });
      const white = std(0xf2f3f5);
      const body = new THREE.Mesh(B(4.0, 2.5, 2.3), [white, white, white, white, side, side]);
      body.position.set(-0.6, 1.65, 0); body.castShadow = true; body.receiveShadow = true; g.add(body);
      add(B(1.4, 1.8, 2.2), std(0xe8e9ec), 2.1, 1.3, 0);
      add(B(0.08, 0.8, 2.0), std(0x9fc4dd, { metalness: 0.6, roughness: 0.1 }), 2.82, 1.6, 0);
      for (const z of [-1.11, 1.11]) add(B(0.9, 0.55, 0.04), std(0x2c3d4f, { metalness: 0.5, roughness: 0.15 }), 2.2, 1.75, z);
      add(B(1.45, 0.3, 2.24), std(0xd7ea1f), 2.1, 0.75, 0);
      add(B(1.2, 0.05, 0.35), std(0xd2282e), -0.6, 2.92, 0);
      add(B(0.35, 0.05, 1.2), std(0xd2282e), -0.6, 2.92, 0);
      lights = [add(B(0.3, 0.25, 0.6), std(0xff2020, { emissive: 0xff2020 }), 1.4, 2.95, 0.5),
                add(B(0.3, 0.25, 0.6), std(0x2050ff, { emissive: 0x2050ff }), 1.4, 2.95, -0.5)];
    } else {   // police car
      add(B(4.4, 0.9, 2.0), std(0xf0f0f4), 0, 0.8, 0);
      add(B(4.4, 0.25, 2.02), std(0x1a2a6c), 0, 0.55, 0);
      add(B(2.2, 0.7, 1.8), std(0x5c7894, { metalness: 0.5, roughness: 0.2 }), -0.2, 1.6, 0);
      lights = [add(B(0.3, 0.2, 0.55), std(0xff2020, { emissive: 0xff2020 }), -0.2, 2.05, 0.35),
                add(B(0.3, 0.2, 0.55), std(0x2050ff, { emissive: 0x2050ff }), -0.2, 2.05, -0.35)];
    }
    const wheelGeo = new THREE.CylinderGeometry(0.45, 0.45, 0.3, 12).rotateX(Math.PI / 2);
    const len = (kind === 'truck' || kind === 'rescue') ? 2.7 : kind === 'ladder' ? 3.4 : kind === 'ambulance' ? 1.8 : 1.4;
    const wid = kind === 'police' ? 0.95 : 1.2;
    for (const sx of [-len, len]) for (const sz of [-wid, wid]) add(wheelGeo, wheels, sx, 0.45, sz);
    g.userData.lights = lights;
    g.userData.kind = kind;
    this.scene.add(g);
    return g;
  }

  // ---------------------------------------------------------------------
  setState(state) {
    this.prevState = this.state;
    this.state = state;
    this.stateTime = performance.now();
  }

  _smooth(key, x, y, z, dt, snap = 5) {
    let d = this.display.get(key);
    if (!d || Math.abs(d.x - x) + Math.abs(d.z - z) > snap || Math.abs(d.y - y) > 6) {
      d = { x, y, z, seen: 0, h: d ? d.h : hash(key.length, key.charCodeAt(1) || 0) * 6.28, ph: 0, v: 0 };
      this.display.set(key, d);
    } else {
      const k = Math.min(1, dt * 10);
      const ox = d.x, oz = d.z;
      d.x += (x - d.x) * k; d.y += (y - d.y) * k; d.z += (z - d.z) * k;
      const mx = d.x - ox, mz = d.z - oz, dist = Math.hypot(mx, mz);
      d.v = dt > 0 ? dist / dt : 0;
      if (dist > 0.004) {
        const target = Math.atan2(mx, mz);
        let diff = target - d.h;
        diff = Math.atan2(Math.sin(diff), Math.cos(diff));
        d.h += diff * Math.min(1, dt * 9);
      }
      d.ph += dist * 2.4;                    // stride follows distance walked
    }
    d.seen = this.frame;
    d.key = key;
    return d;
  }

  _face(d, tx, tz, dt) {
    const target = Math.atan2(tx - d.x, tz - d.z);
    let diff = target - d.h;
    diff = Math.atan2(Math.sin(diff), Math.cos(diff));
    d.h += diff * Math.min(1, dt * 6);
  }

  // Draw a person from a smoothed display entry.
  _fig(d, o) {
    const moving = o.moving !== undefined ? o.moving : d.v > 0.25;
    let pose = o.pose || (moving ? 'walk' : 'idle');
    this.figs.add(d.x, d.y, d.z, d.h, { ...o, pose, phase: o.phase !== undefined ? o.phase : d.ph });
    if (o.pick) this.pickables.push({ key: o.pick, x: d.x, y: d.y + 1.6, z: d.z });
  }

  _label(text, cls, x, y, z) {
    if (!this.showLabels || this.attract) return;
    const v = this._v.set(x, y, z);
    const dist = this.camera.position.distanceTo(v);
    v.project(this.camera);
    if (v.z > 1 || v.x < -1.1 || v.x > 1.1 || v.y < -1.1 || v.y > 1.1) return;
    this.labelQueue.push({ text, cls, sx: (v.x + 1) / 2 * this.width, sy: (1 - v.y) / 2 * this.height,
      dist, prio: labelPriority(cls) });
  }

  // Smart labels: the most important labels are placed first; a label that
  // would overlap one already placed is moved up a little, and if there is
  // still no room it is left out. Less important labels fade with distance.
  _layoutLabels() {
    const q = this.labelQueue;
    if (!q || !q.length) return;
    q.sort((a, b) => b.prio - a.prio || a.dist - b.dist);
    // Keep labels out from under the toolbars and panels drawn on the view.
    if (!this._uiRects || this.frame % 30 === 0) {
      const base = this.canvas.getBoundingClientRect();
      this._uiRects = [];
      for (const el of this.canvas.parentElement.querySelectorAll('.overlay')) {
        if (el.offsetParent === null || el.id === 'toast') continue;
        for (const c of el.id === 'viewTools' ? el.querySelectorAll('.btn-group, .spacing') : [el]) {
          if (c.offsetParent === null) continue;
          const r = c.getBoundingClientRect();
          if (r.width && r.height) this._uiRects.push({ x0: r.left - base.left, x1: r.right - base.left,
            y0: r.top - base.top, y1: r.bottom - base.top });
        }
      }
    }
    const placed = [...this._uiRects];
    const free = (r) => placed.every(p => r.x1 < p.x0 || r.x0 > p.x1 || r.y1 < p.y0 || r.y0 > p.y1);
    for (const L of q) {
      const sign = L.cls.startsWith('sign');
      const w = L.text.length * (sign ? 7.6 : 6.6) + (sign ? 18 : 12), h = sign ? 21 : 18;
      let ok = null;
      for (const dy of [0, -(h + 2), h + 2, -2 * (h + 2)]) {
        const r = { x0: L.sx - w / 2 - 2, x1: L.sx + w / 2 + 2, y0: L.sy - h + dy - 2, y1: L.sy + dy + 2 };
        if (free(r)) { ok = { r, dy }; break; }
      }
      if (!ok) continue;
      // Fade minor labels that are far away; hide them when very far.
      let op = 1;
      if (L.prio < 4) {
        op = L.dist < 90 ? 1 : Math.max(0, 1 - (L.dist - 90) / 110);
        if (op < 0.25) continue;
      }
      placed.push(ok.r);
      this._placeLabel(L.text, L.cls, L.sx, L.sy + ok.dy, op);
    }
  }

  _placeLabel(text, cls, sx, sy, op) {
    let el = this.labelPool[this.labelUsed];
    if (!el) {
      el = document.createElement('div');
      this.labelLayer.appendChild(el);
      this.labelPool.push(el);
    }
    this.labelUsed++;
    if (el._t !== text) { el.textContent = text; el._t = text; }
    const c = 'lbl ' + cls;
    if (el._c !== c) { el.className = c; el._c = c; }
    el.style.display = '';
    el.style.opacity = op < 1 ? op.toFixed(2) : '';
    el.style.transform = `translate(${sx.toFixed(1)}px, ${sy.toFixed(1)}px) translate(-50%, -100%)`;
  }

  // Person under the mouse (occupant, firefighter or paramedic), or null.
  pickEntity(clientX, clientY) {
    const rect = this.canvas.getBoundingClientRect();
    const mx = clientX - rect.left, my = clientY - rect.top;
    let best = null, bestD = 28;
    const v = new THREE.Vector3();
    for (const p of this.pickables) {
      v.set(p.x, p.y, p.z).project(this.camera);
      if (v.z > 1) continue;
      const sx = (v.x + 1) / 2 * rect.width, sy = (1 - v.y) / 2 * rect.height;
      const d = Math.hypot(sx - mx, sy - my);
      if (d < bestD) { bestD = d; best = p.key; }
    }
    return best;
  }

  setFollow(key) {
    if (key && !this.follow) {
      // Remember the view before following, to fly back to it afterwards.
      this.savedView = { pos: this.camera.position.clone(), target: this.controls.target.clone() };
    }
    if (!key && this.follow && this.savedView) {
      this.flyTo = this.savedView;      // smooth return to the earlier view
      this.savedView = null;
    }
    this.follow = key;
    if (key) {
      this.flyTo = null;
      const d = this.display.get(key);
      if (d) {
        // Zoom in a little towards the person.
        const goal = new THREE.Vector3(d.x, d.y + 1.6, d.z);
        const off = this.camera.position.clone().sub(this.controls.target);
        if (off.length() > 45) off.setLength(45);
        this.controls.target.copy(goal);
        this.camera.position.copy(goal).add(off);
      }
    }
  }

  // Pick a building cell under the mouse (for placing the fire).
  pickCell(clientX, clientY) {
    if (!this.layout) return null;
    const rect = this.canvas.getBoundingClientRect();
    const ndc = new THREE.Vector2(((clientX - rect.left) / rect.width) * 2 - 1,
      -((clientY - rect.top) / rect.height) * 2 + 1);
    const ray = new THREE.Raycaster();
    ray.setFromCamera(ndc, this.camera);
    const L = this.layout;
    const top = this.activeFloor === null ? L.floors - 1 : this.activeFloor;
    for (let f = top; f >= 0; f--) {
      const plane = new THREE.Plane(new THREE.Vector3(0, 1, 0), -this.floorY(f));
      const hit = new THREE.Vector3();
      if (!ray.ray.intersectPlane(plane, hit)) continue;
      const x = Math.round(hit.x), y = Math.round(hit.z);
      if (x >= 0 && x < L.width && y >= 0 && y < L.height) return { floor: f, x, y };
      if (this.activeFloor !== null) break;
    }
    return null;
  }

  // =================================================================
  // FRAME
  // =================================================================
  render() {
    const now = performance.now();
    const dt = Math.min(0.1, (now - this._last) / 1000);
    this._last = now;
    this.time += dt;
    this.frame = (this.frame || 0) + 1;
    this._v = this._v || new THREE.Vector3();
    // Follow camera: keep the camera's offset, move with the person.
    if (this.follow) {
      const d = this.display.get(this.follow);
      if (d && this.frame - d.seen < 30) {
        const goal = new THREE.Vector3(d.x, d.y + 1.6, d.z);
        const delta = goal.sub(this.controls.target).multiplyScalar(Math.min(1, dt * 4));
        this.controls.target.add(delta);
        this.camera.position.add(delta);
      }
    }
    // Flying back to the earlier view after following someone.
    if (this.flyTo && !this.follow) {
      const k = Math.min(1, dt * (this.flyTo.speed || 4));
      this.camera.position.lerp(this.flyTo.pos, k);
      this.controls.target.lerp(this.flyTo.target, k);
      if (this.camera.position.distanceTo(this.flyTo.pos) < 0.2) {
        this.camera.position.copy(this.flyTo.pos);
        this.controls.target.copy(this.flyTo.target);
        this.flyTo = null;
      }
    }
    if (this.attract && this._wordmark) { this._editorialCamera(dt); this._editorialFog(); }
    if (this.tour && !this.follow && !this.flyTo) {
      // Guided tour: a slow orbit around the building.
      const tg = this.controls.target, cp = this.camera.position;
      const a = dt * (this.attract ? 0.045 : 0.12), dx = cp.x - tg.x, dz = cp.z - tg.z;
      cp.x = tg.x + dx * Math.cos(a) - dz * Math.sin(a);
      cp.z = tg.z + dx * Math.sin(a) + dz * Math.cos(a);
    }
    this.controls.update();
    this.labelUsed = 0;
    this.labelQueue = [];
    const st = this.state;
    if (st && this.layout) this._updateDynamic(st, dt);
    this._layoutLabels();
    for (let i = this.labelUsed; i < this.labelPool.length; i++) this.labelPool[i].style.display = 'none';
    this._ghostCity();
    this.sky.position.copy(this.camera.position);
    if (this.clouds) this.clouds.rotation.y += dt * 0.004;
    this.stars.position.copy(this.camera.position);
    // Earthquake: shake the view in proportion to the floor acceleration of
    // the floor being looked at (or the top floor in the all-floors view).
    let shook = null;
    if (st && st.quake && this.quakeShake && st.quake.g > 0.005 && !(st.replay && !st.running)) {
      const pfa = this.quakeShake;
      const g = this.activeFloor !== null && this.activeFloor !== undefined
        ? pfa[Math.min(pfa.length - 1, this.activeFloor)] : pfa[pfa.length - 1];
      const a = Math.min(1.1, 0.55 * g), w = this.time;
      shook = this.camera.position.clone();
      this.camera.position.x += a * (Math.sin(w * 23.1) + 0.5 * Math.sin(w * 37.7));
      this.camera.position.y += a * 0.4 * Math.sin(w * 29.3);
      this.camera.position.z += a * (Math.cos(w * 19.7) + 0.5 * Math.sin(w * 41.3));
    }
    if (this.attract && this.previewLight) {
      if (this.previewLight) this.previewLight.intensity = this.preview === 'fire'
        ? 260 * (0.75 + 0.25 * Math.sin(this.time * 17) * Math.sin(this.time * 7.3)) : 0;
    }
    // Heatmaps keep their exact legend colours: drawn without post-processing.
    const post = this.effects && this.composer && !(this.state && this.state.heatmap);
    for (const p of [this.fireParticles, this.smokeParticles, this.waterParticles, this.steamParticles, this.halos, this.flames]) {
      p.mat.uniforms.uLinear.value = post ? 1 : 0;
      p.mat.uniforms.uTime.value = this.time;
    }
    this.smokeParticles.mat.uniforms.uBoost.value = 1.7;
    if (post) {
      this.aoPass.enabled = this.quality === 'high';
      this.composer.render(dt);
      this._watchSpeed(now);
    } else {
      this.renderer.render(this.scene, this.camera);
    }
    if (shook) this.camera.position.copy(shook);
  }

  // If ambient occlusion makes the view slow on this computer, drop it
  // (bloom stays) and tell the app, so the frame rate stays usable.
  _watchSpeed(now) {
    if (this.quality !== 'high' || this.autoChecked) return;
    const ft = this._frameTimes;
    ft.push(now);
    if (ft.length < 90) return;
    const fps = (ft.length - 1) * 1000 / (ft[ft.length - 1] - ft[0]);
    this.autoChecked = true;
    if (fps < 24) {
      this.quality = 'medium';
      if (this.onQuality) this.onQuality('medium', fps);
    }
  }

  _ghostCity() {
    if (!this.cityBuildings || !this.showCity) return;
    const eye = this.camera.position, target = this.controls.target;
    const ray = new THREE.Ray(eye.clone(), target.clone().sub(eye).normalize());
    const dist = eye.distanceTo(target);
    const hit = new THREE.Vector3();
    for (const b of this.cityBuildings) {
      const p = ray.intersectBox(b.box, hit);
      const blocking = p && eye.distanceTo(hit) < dist;
      const o = blocking ? 0.22 : 1;
      if (b.mats[0].opacity !== o) {
        // Opaque blocks stay in the opaque pass (needed for the landing page
        // wordmark, which is drawn between the city and the office).
        for (const m of b.mats) { m.opacity = o; m.depthWrite = o === 1; m.transparent = o < 1; m.needsUpdate = true; }
        b.mesh.castShadow = o === 1;
        for (const [mesh, k, mat] of b.extras || []) {
          mesh.setMatrixAt(k, o === 1 ? mat : ZERO_MATRIX);
          mesh.instanceMatrix.needsUpdate = true;
        }
      }
    }
  }

  // Soft additive halos: fire glow, street lamps at night, flashing lights.
  _halos(t) {
    const H = this.halos;
    H.begin();
    if (this.effects) {
      const night = !!this.night, S = this.spacing;
      for (const c of (this.fireClusters || []).slice(0, 8)) {
        if (!this.floorVisible(c.f)) continue;
        const flick = 0.85 + 0.15 * Math.sin(t * 7 + c.x);
        const size = (5 + Math.sqrt(c.n) * 2.2) * flick;
        H.add(c.x / c.n, c.f * S + 1.6, c.y / c.n, 1.0, 0.45, 0.12, night ? 0.32 : 0.16, size);
      }
      if (night) {
        for (const [x, y] of this.lampPos || []) H.add(x, 7.1, y, 1.0, 0.78, 0.45, 0.22, 5.5);
      }
      const v = this._v3;
      for (const m of [...(this.vehicleMeshes || []), ...(this.policeMeshes || [])]) {
        if (!m || !m.visible || !m.userData.lights) continue;
        for (const l of m.userData.lights) {
          const e = l.material.emissiveIntensity;
          if (e < 1) continue;
          l.getWorldPosition(v);
          const c = l.material.emissive;
          H.add(v.x, v.y + 0.1, v.z, c.r, c.g, c.b, night ? 0.55 : 0.28, night ? 6 : 4);
        }
      }
    }
    H.end();
  }

  _updateDynamic(st, dt) {
    const L = this.layout, S = this.spacing, t = this.time;
    const vis = (l) => this.floorVisible(l);
    this.figs.begin();
    for (const o of this.dyn) o.begin();
    this.pickables = [];
    const col = new THREE.Color();
    const PANTS = [0x2f3542, 0x3a4252, 0x4b3f35, 0x253447, 0x55565c];

    // Particle buffers are filled from here on (earthquake dust, fire,
    // smoke, steam).
    this.fireParticles.begin(); this.smokeParticles.begin(); this.steamParticles.begin(); this.flames.begin();
    // ---- earthquake damage -------------------------------------------
    if (st.quake) this._quake(st.quake, st.t, vis, S);
    else this.quakeShake = null;

    // ---- furniture damage --------------------------------------------
    const fsig = JSON.stringify(st.furniture);
    if (fsig !== this._fsig) {
      this._fsig = fsig;
      const states = new Map(st.furniture.map(([f, x, y, s]) => [`${f},${x},${y}`, s]));
      for (let f = 0; f < L.floors; f++) this._drawFurniture(f, states);
    }
    // Lifts: normal service until the alarm or a lobby smoke detector, then
    // fire recall (non-stop to the recall floor), then parked with doors open
    // and out of service. A shunt trip (fire at the shaft) cuts the power.
    // Heatmap over the visible floors (flames and smoke are hidden so the
    // colours can be read).
    const heatOn = !!st.heatmap;
    // Flames always stay visible; only the smoke clouds are hidden so the
    // heatmap colours underneath can be read.
    for (const p of [this.fireParticles, this.halos]) p.points.visible = true;
    this.smokeParticles.points.visible = !heatOn;
    if (st.heatmap) {
      const col = new THREE.Color();
      for (const [f, x, y, v] of st.heatmap.cells) {
        if (!vis(f) || v <= 0) continue;
        heatColour(v, col);
        // Sit above the floor finish, wet patches and smoke-layer tiles.
        this.heatTiles.add(x, f * S + 0.2, y, 1, 1, 1, 0, 0, 0, col);
      }
    }
    // Site areas set up during the incident.
    const setup = st.site_state || { triage: false, holding: 0 };
    if (this.triageGroup) this.triageGroup.visible = !!setup.triage;
    if (this.holdingGroup) {
      this.holdingGroup.visible = setup.holding > 0;
      this.holdingScreens.scale.y = Math.max(0.03, setup.holding);
    }
    const lifts = st.lifts || { mode: 'normal', cars: [] };
    const lampLook = {
      'normal': [0x3fa9ff, 0.8, false],
      'recall': [0xffa020, 2.2, true],
      'recalled': [0xff2010, 2.0, false],
      'power cut': [0xff2010, 2.6, true],
      'firefighter': [0xff3a10, 2.4, false],
      'seismic': [0xff2010, 2.2, true],
    }[lifts.mode] || [0x3fa9ff, 0.8, false];
    for (const lamp of this.liftLamps || []) {
      lamp.material.emissive.setHex(lampLook[0]);
      lamp.material.emissiveIntensity = lampLook[2] && Math.floor(t * 2) % 2 ? 0.3 : lampLook[1];
    }
    const carState = new Map(lifts.cars.map(c => [c.x, c]));
    for (const car of this.liftCars || []) {
      const c = carState.get(car.x);
      if (!c) continue;
      const goalY = c.pos * S + 1.1;
      car.mesh.position.y += (goalY - car.mesh.position.y) * Math.min(1, dt * 8);
      car.mesh.visible = this.floorVisible(Math.round(c.pos));
      const lit = lifts.mode === 'power cut' ? 0.05 : 0.6;
      car.mesh.material.emissiveIntensity = lit;
    }
    for (const { floor, x, doors } of this.liftDoors || []) {
      const c = carState.get(x);
      const open = c && Math.abs(c.pos - floor) < 0.05 ? c.door : 0;
      for (const d of doors) {
        const goal = d.userData.closedX + (d.userData.openX - d.userData.closedX) * open;
        d.position.x += (goal - d.position.x) * Math.min(1, dt * 6);
      }
    }
    if (this.liftRoof) this.liftRoof.visible = this.activeFloor === null;

    // ---- occupants -------------------------------------------------------
    const towardBuilding = (d) => this._face(d, L.width / 2, L.height / 2, dt);
    const sosShown = [];
    for (const p of st.people) {
      const key = 'o' + p.id;
      const pants = PANTS[p.id % PANTS.length];
      if (p.out) {
        const d = this._smooth(key, p.x, 0, p.y, dt);
        if (p.rec) {   // recovered body under a white sheet, laid out in line
          d.h = 0;
          this._fig(d, { pose: 'lie', shirt: 0xe6e8ec, pants: 0xe6e8ec, skin: 0xe6e8ec, sleeve: 0xe6e8ec });
          continue;
        }
        const status = p.w ? 0xc6f432 : p.res ? 0xeb8c32 : 0x50aa6e;
        if (!p.mv && !p.ly) towardBuilding(d);
        this._fig(d, { pose: p.ly ? 'lie' : p.cv ? 'cover' : undefined, moving: !!p.mv && !p.cv, suit: dress(p), pick: key,
          vest: p.w ? 'warden' : undefined });
        this.discs.add(d.x, 0.06, d.z + (p.ly ? 0.3 : 0), 1, 1, 1, 0, 0, 0, status);
        if (p.tag) this.rings.add(d.x, 0.07, d.z, 1, 1, 1, 0, 0, 0, TAG_COLOUR[p.tag]);
        if (p.pat) this._label('+', 'plus', d.x, p.ly ? 1.3 : 3.9, d.z);
        continue;
      }
      if (!vis(p.l)) continue;
      const d = this._smooth(key, p.x, p.e * S, p.y, dt);
      if (p.pin && !p.dead) {
        // Trapped under debris: lying, with a piece of ceiling across them.
        this._fig(d, { pose: 'lie', suit: dress(p), pick: key });
        this.debrisParts.add(d.x + 0.3, d.y + 0.55, d.z + 0.6, 2.1, 0.22, 0.9, 0.15, 0.35, 0.1, 0x8d8a83);
        this.debrisParts.add(d.x - 0.4, d.y + 0.4, d.z + 1.2, 0.8, 0.5, 0.7, 0.4, 0.2, 0, 0x9d958a);
        this.discs.add(d.x, d.y + 0.085, d.z + 0.3, 1.3, 1, 1.3, 0, 0, 0, 0xeaaf32);
        this._label(p.fp >= 0 ? `FREEING ${Math.round(p.fp * 100)}%` : 'PINNED',
          p.fp >= 0 ? 'help' : 'sos', d.x, d.y + 2.2, d.z);
        continue;
      }
      if (p.dead || p.inc) {
        if (p.dead) {        // the deceased: suit greyed out, grey skin
          const a = attire(p.id), grey = (c) => new THREE.Color(c).lerp(new THREE.Color(0x4a4a52), 0.65);
          this._fig(d, { pose: 'lie', skin: 0x8a8a8a, pick: key,
            suit: { ...a, jacket: a.jacket !== null ? grey(a.jacket) : null, shirt: grey(a.shirt),
                    tie: a.tie !== null ? grey(a.tie) : null, trousers: grey(a.trousers) } });
        } else {
          this._fig(d, { pose: 'lie', suit: dress(p), pick: key });
          this.discs.add(d.x, d.y + 0.085, d.z + 0.3, 1.3, 1, 1.3, 0, 0, 0, 0xeaaf32);
        }
        if (p.mk) {          // left in place for the investigators: marker beside the body
          this.markers.add(d.x + 1.2, d.y + 0.4, d.z + 0.3);
          this._label('MARKED', 'marked', d.x + 1.2, d.y + 1.6, d.z + 0.3);
        } else {
          this._label(p.dead ? 'X' : '+', p.dead ? 'dead' : 'plus', d.x, d.y + 1.4, d.z);
        }
        continue;
      }
      let shirt = p.w ? new THREE.Color(0xc6f432) : panicColour(p.p);
      if (p.s === 'Waiting' && !p.w) shirt.lerp(new THREE.Color(0xa0a8b4), 0.6);
      if (p.wc) {
        // Wheelchair user (own wheelchair), or in an evacuation chair pushed
        // by a warden or firefighter (drawn just in front of the helper).
        let cx = d.x, cz = d.z;
        if (p.ch) { cx += Math.sin(d.h) * 1.15; cz += Math.cos(d.h) * 1.15; }
        const wave = p.s === 'Awaiting rescue';
        this.figs.add(cx, d.y, cz, d.h, { pose: 'sit', wave, phase: t * 3, suit: dress(p), pick: key });
        this.discs.add(cx, d.y + 0.085, cz, 1.2, 1, 1.2, 0, 0, 0, shirt);
        this.pickables.push({ key, x: cx, y: d.y + 1.4, z: cz });
        this._chair(cx, d.y, cz, d.h, !!p.ch);
        if (wave) this._label('SOS', 'sos', cx, d.y + 3.4, cz);
        else if (p.ch) this._label('EVAC CHAIR', 'chair', cx, d.y + 3.4, cz);
        continue;
      }
      // Taking cover: face into the room, away from the windows.
      if (p.cv) towardBuilding(d);
      const still = p.cv || ['Waiting', 'Hesitating', 'Congested', 'Trapped', 'Waiting for lift', 'Awaiting rescue',
        'Sheltering', 'Waiting for group', 'Frozen in place', 'Startled', 'Waiting - rescuer clearing the way',
        'Freeing a trapped colleague', 'Forcing the jammed door', 'Clearing debris',
        'First aid for an injured colleague'].includes(p.s);
      const pose = p.cv ? 'cover' : HELP_POSE[p.s] ? HELP_POSE[p.s] :
        (p.s === 'Frozen in place' || p.s === 'Startled') ? 'brace' :
        p.cr ? 'crawl' : (p.s === 'Awaiting rescue' || p.s === 'Sheltering') ? 'wave' : undefined;
      this._fig(d, { pose, moving: !still, run: p.s === 'Running' || p.p >= 0.45, suit: dress(p), pick: key,
        vest: p.w ? 'warden' : undefined,
        phase: pose === 'wave' ? t * 3 : (pose === 'force' || pose === 'lift') ? t * 5 + p.id : undefined });
      this.discs.add(d.x, d.y + 0.085, d.z, 1, 1, 1, 0, 0, 0, shirt);
      if (p.p >= 0.6 && p.s !== 'Waiting') {
        const pulse = 0.85 + 0.2 * Math.sin(t * 8 + p.id);
        this.rings.add(d.x, d.y + 0.09, d.z, pulse, 1, pulse, 0, 0, 0, 0xe63232);
      }
      let mark = HELP_LABEL[p.s] ? [HELP_LABEL[p.s], 'help'] :
        p.w ? (p.s === 'Sweeping' ? ['WARDEN', 'warden'] : null) :
        p.s === 'Disoriented' ? ['?', 'warn'] : p.s === 'Sheltering' ? ['SOS', 'sos'] :
        (p.s === 'Trapped' || p.s === 'Moving to shelter') ? ['!!', 'warn'] :
        p.s === 'Awaiting rescue' ? ['SOS', 'sos'] : p.s === 'Waiting for lift' ? ['LIFT?', 'lift'] :
        p.s === 'Waiting for group' ? ['GROUP', 'group'] : p.s === 'Following' ? ['FOLLOW', 'warn'] :
        p.cr ? ['CRAWLING', 'warn'] : p.p >= 0.6 ? ['!', 'warn'] : null;
      // One SOS per group of trapped people (not one over every head).
      if (mark && mark[0] === 'SOS') {
        if (sosShown.some(q => q[0] === p.l && Math.abs(q[1] - d.x) + Math.abs(q[2] - d.z) < 6)) mark = null;
        else sosShown.push([p.l, d.x, d.z]);
      }
      if (mark) this._label(mark[0], mark[1], d.x, d.y + (p.cr ? 1.8 : 3.9), d.z);
    }

    // ---- firefighters ------------------------------------------------------
    const tan = 0xd7af32, tanDark = 0x9c7e2c;
    for (const ff of st.crews) {
      const key = 'f' + ff.id;
      let d;
      if (ff.in) {
        if (!vis(ff.l)) continue;
        d = this._smooth(key, ff.x, ff.e * S, ff.y, dt);
      } else {
        d = this._smooth(key, ff.x, 0, ff.y, dt);
      }
      if (ff.il) continue;          // inside the firefighting lift car
      let pose;
      if (ff.spray) {
        const [f, cx, cy] = ff.spray;
        this._face(d, cx, cy, dt);
        pose = 'spray';
      } else if (ff.carry === 'chair') pose = 'push';
      else if (ff.carry) pose = 'carry';
      else if (ff.cv) pose = 'cover';
      if (ff.usar) {
        // Urban search & rescue: orange overalls, white helmet, no air tank.
        this._fig(d, { pose, run: ff.run, shirt: 0xf07a14, pants: 0xe0690f, sleeve: 0xf07a14,
          vest: undefined, pack: 'bag', gloves: 0x2b2b2b, boots: 0x161616, brim: true,
          hat: ff.role === 'command' ? 0xf5f5f5 : 0xf8f8f8, pick: key });
      } else {
        this._fig(d, { pose, run: ff.run, shirt: tan, pants: tanDark, sleeve: tan, vest: 'fire',
          pack: 'tank', gloves: 0x2b2b2b, boots: 0x161616, brim: true,
          hat: ROLE_HELMET[ff.role] || 0xc8281e, pick: key });
      }
      if (ff.carry && ff.carry !== 'chair') {
        const cd = { x: d.x, y: d.y, z: d.z, h: d.h };
        this.figs.add(cd.x, cd.y, cd.z, cd.h, { pose: 'carried', shirt: ff.carry === 'dead' ? 0x5a5a60 : 0xeaaf32,
          pants: 0x3a4252 });
      }
      let label = ff.cv ? null : ff.s === 'Entering' ? (ff.role === 'attack' ? 'HOSE' : ff.role === 'search' ? 'SEARCH' : null) : FF_LABEL[ff.s];
      if (ff.usar && label in USAR_LABEL) label = USAR_LABEL[label];
      if (label) this._label(label, 'role-' + ff.role, d.x, d.y + 4.0, d.z);
      if (ff.spray) this._water(d.x + Math.sin(d.h) * 0.9, d.y + 2.0, d.z + Math.cos(d.h) * 0.9, ff.spray, t);
    }

    // ---- paramedics -----------------------------------------------------------
    for (const pm of st.medics) {
      const key = 'm' + pm.id;
      const d = this._smooth(key, pm.x, 0, pm.y, dt);
      const treating = pm.s === 'Treating' || pm.s === 'Checking' || pm.s === 'Setting up';
      // Paramedic: dark green uniform, hi-vis jacket with chequered band,
      // white helmet, green gloves, red response bag.
      this._fig(d, { pose: pm.cv ? 'cover' : treating ? 'treat' : undefined,
        moving: MOVING_PM.has(pm.s) && !pm.cv, shirt: 0x1d5a38,
        sleeve: 0xd7ea1f, pants: 0x1a4a2f, vest: 'medic', hat: 0xf5f5f5, brim: true,
        gloves: 0x3cae5a, boots: 0x161616, pack: pm.str ? undefined : 'bag', pick: key });
      if (pm.str) {
        const sx = d.x - Math.sin(d.h) * 1.3, sz = d.z - Math.cos(d.h) * 1.3;
        this.stretchers.add(sx, 0.95, sz, 1, 1, 1, 0, d.h + Math.PI / 2, 0);
        this.figs.add(sx, 0.7, sz, d.h + Math.PI / 2 + Math.PI / 2, { pose: 'lie',
          shirt: pm.tag === 'RED' ? 0xeaaf32 : 0xeb8c32, pants: 0x3a4252 });
      }
      if (PM_LABEL[pm.s] && !pm.cv) this._label(PM_LABEL[pm.s], 'medic', d.x, 4.0, d.z);
    }

    // ---- vehicles ----------------------------------------------------------------
    const want = st.vehicles;
    while (this.vehicleMeshes.length < want.length) this.vehicleMeshes.push(null);
    const sirens = [];
    want.forEach((v, i) => {
      let m = this.vehicleMeshes[i];
      if (!m || m.userData.kind !== v.k) {
        if (m) this.scene.remove(m);
        m = this.vehicleMeshes[i] = this._vehicle(v.k);
      }
      const d = this._smooth('v' + i, v.x, 0, v.y, dt, 12);
      m.visible = true;
      m.position.set(d.x, 0, d.z);
      const target = -Math.atan2(v.hy, v.hx);
      let diff = target - m.rotation.y;
      diff = Math.atan2(Math.sin(diff), Math.cos(diff));
      m.rotation.y += diff * Math.min(1, dt * 8);
      const on = Math.floor(t * 4) % 2 === 0;
      m.userData.lights[0].material.emissiveIntensity = on ? 3 : 0.2;
      m.userData.lights[1].material.emissiveIntensity = on ? 0.2 : 3;
      sirens.push(m.position);
    });
    for (let i = want.length; i < this.vehicleMeshes.length; i++)
      if (this.vehicleMeshes[i]) this.vehicleMeshes[i].visible = false;

    // ---- aerial ladder truck ----------------------------------------------------
    this._ladder(st.ladder, dt, t);
    if (st.ladder) sirens.push(this.ladderMesh.position);

    // Flashing light pools at night: on the two emergency vehicles nearest the view centre.
    const tgt = this.controls.target;
    sirens.sort((a, b) => a.distanceTo(tgt) - b.distanceTo(tgt));
    this.sirenLights.forEach((l, i) => {
      const p = sirens[0];
      if (!this.night || !p) { l.intensity = 0; return; }
      const on = (Math.floor(t * 4) + i) % 2 === 0;
      l.position.set(p.x + (i ? 1 : -1), 3.4, p.z);
      l.intensity = on ? 90 : 0;
    });

    // ---- hoses ---------------------------------------------------------------------
    let hn = 0;
    for (const h of st.hoses) {
      for (let k = 0; k + 1 < h.length && hn < 400; k++) {
        const [ax, ay] = h[k], [bx, by] = h[k + 1];
        this.hosePos.set([ax, 0.12, ay, bx, 0.12, by], hn * 6);
        hn++;
      }
    }
    this.hoseGeo.setDrawRange(0, hn * 2);
    this.hoseGeo.attributes.position.needsUpdate = true;

    // ---- fire, char, smoke, steam ---------------------------------------------------
    const fp = this.fireParticles, sp = this.smokeParticles, wp = this.steamParticles;
    const burnt = st.burnt;
    for (let i = 0; i < burnt.length; i += 4) {
      const f = burnt[i];
      if (!vis(f)) continue;
      this.char.add(burnt[i + 1], f * S + 0.065, burnt[i + 2], 1, 1, 1, 0, 0, 0,
        burnt[i + 3] ? 0x34404e : 0x221e1b);
    }
    const fire = st.fire;
    const clusters = [];
    for (let i = 0; i < fire.length; i += 3) {
      const f = fire[i], x = fire[i + 1], y = fire[i + 2];
      if (!vis(f)) continue;
      const base = f * S;
      const flick = 0.85 + 0.15 * Math.sin(t * 9 + x * 2.1 + y * 1.3);
      this.glow.add(x, base + 0.08, y, 1.2 * flick, 1, 1.2 * flick);
      // A tall tongue of flame on every burning cell.
      {
        const ph = hash(x, y, f * 3 + 1), sz = 2.3 + ph * 1.6;
        this.flames.add(x + (ph - 0.5) * 0.4, base + sz * 0.42, y + (hash(y, x, f) - 0.5) * 0.4, 1, 1, 1, 0.95, sz);
      }
      for (let k = 0; k < 2; k++) {
        const ph = hash(x, y, f * 7 + k);
        const u = (t * (0.9 + ph * 0.5) + ph) % 1;
        const jx = (hash(x, y, k + 11) - 0.5) * 0.8 + Math.sin(t * 3 + ph * 6) * 0.12 * u;
        const jz = (hash(y, x, k + 13) - 0.5) * 0.8;
        const hgt = u * (2.6 + ph);
        const r = 1, g = 0.85 - u * 0.65, b = 0.35 - u * 0.33;
        fp.add(x + jx, base + 0.2 + hgt, y + jz, r, Math.max(0.12, g), Math.max(0.02, b),
          (1 - u) * 0.75, (1.7 - u * 0.9) * (0.9 + ph * 0.3));
      }
      let cl = clusters.find(c => c.f === f && Math.abs(c.x / c.n - x) < 8 && Math.abs(c.y / c.n - y) < 8);
      if (!cl) { cl = { f, x: 0, y: 0, n: 0 }; clusters.push(cl); }
      cl.x += x; cl.y += y; cl.n++;
    }
    clusters.sort((a, b) => b.n - a.n);
    this.fireClusters = clusters;
    // Large flames over the heart of each fire, and glowing embers rising.
    for (const c of clusters.slice(0, 6)) {
      const cx = c.x / c.n, cy = c.y / c.n, base = c.f * S;
      const big = Math.min(5, 1 + Math.floor(c.n / 10));
      const sz = Math.min(11, 3.6 + Math.sqrt(c.n) * 1.15);
      for (let k = 0; k < big; k++) {
        const a = hash(k, c.f, 21) * 6.283, r = Math.min(3.5, Math.sqrt(c.n) * 0.45) * hash(k, 5, c.f);
        const s2 = sz * (0.75 + 0.35 * hash(c.f, k, 9));
        this.flames.add(cx + Math.cos(a) * r, base + s2 * 0.42, cy + Math.sin(a) * r, 1, 1, 1, 0.9, s2);
      }
      const embers = Math.min(40, 8 + c.n);
      for (let k = 0; k < embers; k++) {
        const ph = hash(k, c.f, 33), u = (t * (0.25 + ph * 0.2) + ph) % 1;
        const sw = Math.sin(t * 2 + ph * 9) * 1.2 * u;
        fp.add(cx + (hash(k, 7, c.f) - 0.5) * 4 + sw, base + 1 + u * (10 + ph * 8), cy + (hash(7, k, c.f) - 0.5) * 4,
          1, 0.65 + 0.3 * (1 - u), 0.2, 0.9 * (1 - u), 0.22 + 0.12 * ph);
      }
    }
    // Smoke pouring out of the windows above each fire and rising over the roof.
    for (const c of clusters.slice(0, 4)) {
      const cx = c.x / c.n, cy = c.y / c.n;
      const dists = [cy, L.height - 1 - cy, cx, L.width - 1 - cx];
      const side = dists.indexOf(Math.min(...dists));
      const ox = side === 2 ? -0.8 : side === 3 ? L.width - 0.2 : cx;
      const oz = side === 0 ? -0.8 : side === 1 ? L.height - 0.2 : cy;
      const amount = Math.min(140, 20 + c.n * 2);
      for (let k = 0; k < amount; k++) {
        const ph = hash(k, c.f, 3);
        const u = (t * 0.07 * (0.8 + ph * 0.4) + ph) % 1;
        const rise = u * (34 + ph * 12);
        const out = Math.min(1, u * 6) * 2.5;
        const nx = side === 2 ? -out : side === 3 ? out : 0, nz = side === 0 ? -out : side === 1 ? out : 0;
        const wind = u * 14;
        const spread = (hash(k, 9, c.f) - 0.5) * (1.5 + u * 10);
        const shade = 0.12 + u * 0.26;
        sp.add(ox + nx + wind + (side < 2 ? spread : 0), c.f * S + S * 0.7 + rise,
          oz + nz + (side >= 2 ? spread : 0) - wind * 0.3,
          shade, shade * 0.97, shade * 0.95, (1 - u * u) * 0.8 * Math.min(1, 0.3 + c.n / 20), 5 + u * 18);
      }
    }
    this.fireLights.forEach((l, i) => {
      const c = clusters[i];
      if (!c) { l.intensity = 0; return; }
      l.position.set(c.x / c.n, c.f * S + 2.2, c.y / c.n);
      l.intensity = (30 + Math.min(220, c.n * 6)) * (0.85 + 0.15 * Math.sin(t * 11 + i)) * (this.night ? 1.6 : 1);
    });
    const smoke = st.smoke;
    const ceiling = S - 0.9;
    const dark = new THREE.Color();
    for (let i = 0; i < smoke.length; i += 4) {
      const f = smoke[i];
      if (!vis(f)) continue;
      const x = smoke[i + 1], y = smoke[i + 2], v = smoke[i + 3] / 100;
      const ph = hash(x, y, f);
      const drift = Math.sin(t * 0.4 + ph * 6.3) * 0.35;
      // Smoke layer: fills from the ceiling down to its lower edge, which
      // drops as the smoke thickens (reaches the floor at 60 %).
      const edge = ceiling * (1 - Math.min(1, v / 0.6));
      const depth = ceiling - edge;
      const shade = 0.36 - v * 0.2;
      sp.add(x + drift, f * S + ceiling - depth * 0.3, y + Math.cos(t * 0.3 + ph * 5) * 0.35,
        shade, shade, shade + 0.02, 0.08 + v * 0.32, 2.6 + v * 1.6);
      if (depth > 2.5) sp.add(x - drift, f * S + edge + depth * 0.35, y, shade * 0.9, shade * 0.9, shade * 0.9,
        0.08 + v * 0.3, 2.4 + v * 1.2);
      if (depth > 5.0) sp.add(x + drift * 0.5, f * S + edge + 0.8, y - drift, shade * 0.85, shade * 0.85,
        shade * 0.85, 0.1 + v * 0.3, 2.2 + v);
      // Lower edge of the layer: a faint sheet showing how far down it has come.
      if (v > 0.12 && !st.heatmap) this.layerTiles.add(x, f * S + edge + 0.05, y, 1, 1, 1, 0, 0, 0,
        dark.setRGB(0.2 + 0.1 * (1 - v), 0.2 + 0.1 * (1 - v), 0.22));
      if (v > 0.08 && !st.heatmap && depth > 0.3) {
        const g = 0.30 - 0.18 * v;
        this.layerVol.add(x, f * S + edge + depth / 2, y, 1, depth, 1, 0, 0, 0, dark.setRGB(g, g, g + 0.015));
      }
      // The floor gets darker under thick smoke (less light reaches it).
      const k = 1 - 0.45 * v;
      this.smokeFloor.add(x, f * S + 0.072, y, 1, 1, 1, 0, 0, 0, dark.setRGB(k, k, k * 1.02));
    }
    // Broken windows: flames lick out and up the facade, smoke pours out.
    // flame/smoke (0..1) follow the room's temperature: the facade stops
    // burning once the room behind it has burnt out or been put out.
    for (const [f, x, y, nx, ny, flame = 1, smoke = 1] of st.windows || []) {
      const ox = x + nx * 1.8, oy = y + ny * 1.8;
      const base = f * S + ceiling * 0.45;
      const nFlame = Math.round(5 * flame);
      for (let k = 0; k < nFlame; k++) {
        const ph = hash(x, y, k + 40);
        const u = (t * (0.7 + ph * 0.5) + ph) % 1;
        // Flames bend out of the window and then up the outside wall.
        const out = 0.4 + Math.min(u, 0.4) * 2.2;
        fp.add(ox + nx * out + (ph - 0.5) * 0.9 * (ny !== 0), base + u * 6.5,
          oy + ny * out + (hash(y, x, k) - 0.5) * 0.9 * (nx !== 0),
          1, 0.78 - u * 0.55, 0.32 - u * 0.3, (1 - u) * 0.6, (2.4 - u * 1.0) * (0.6 + 0.4 * flame));
        if (k < 2) {
          const fs = (4.5 + ph * 2.5) * (0.5 + 0.5 * flame);
          this.flames.add(ox + nx * 0.9, base + fs * 0.42, oy + ny * 0.9, 1, 1, 1, 0.9, fs);
        }
      }
      for (let k = 0; k < 2; k++) {
        const u = (t * 0.22 + hash(x, y, 7 + k)) % 1;
        sp.add(ox + nx * (2 + u * 4), base + 5 + u * 16, oy + ny * (2 + u * 4), 0.22, 0.22, 0.24,
          0.4 * (1 - u) * smoke, 4.5 + u * 7);
      }
    }
    const steam = st.steam;
    for (let i = 0; i < steam.length; i += 4) {
      const f = steam[i];
      if (!vis(f)) continue;
      const x = steam[i + 1], y = steam[i + 2], age = steam[i + 3];
      const fade = 1 - age / 12;
      for (let k = 0; k < 2; k++) {
        const rise = (t * 0.8 + k * 0.9 + x * 0.3) % 2.7;
        wp.add(x + 0.25 * Math.sin(t + k * 2 + y), f * S + 0.4 + rise, y, 0.93, 0.95, 0.97,
          0.5 * fade * (1 - rise / 2.7), 1.2 + rise * 0.6);
      }
    }
    fp.end(); sp.end(); wp.end(); this.flames.end();

    // ---- sprinklers ---------------------------------------------------------------
    // Every head is drawn under the ceiling: a drop pipe, a red glass bulb and
    // a deflector plate. When a head opens its bulb is gone and water hits
    // the deflector and spreads out in an umbrella of drops that widens as it
    // falls, a fine mist near the head, splashes and a wet patch on the floor.
    this.headParts.begin();
    this.puddles.begin();
    const all = st.heads_all || [];
    const open = new Set();
    const spr = st.sprinklers || [];
    for (let i = 0; i < spr.length; i += 3) open.add(`${spr[i]},${spr[i + 1]},${spr[i + 2]}`);
    // Heads hang at the top of the walls as drawn, so they read as the
    // ceiling whether walls are shown low (cut-away) or full height.
    const ceil = this.wallHeight + 0.15;
    for (let i = 0; i < all.length; i += 3) {
      const f = all[i];
      if (!vis(f) || (this.activeFloor !== null && f !== this.activeFloor && f > this.activeFloor)) continue;
      const hx = all[i + 1], hy = all[i + 2], top = f * S + ceil;
      const isOpen = open.has(`${f},${hx},${hy}`);
      this.headParts.add(hx, top + 0.3, hy, 0.06, 0.6, 0.06, 0, 0, 0, 0xb8bcc2);           // drop pipe
      this.headParts.add(hx, top - 0.02, hy, 0.3, 0.04, 0.3, 0, 0, 0, 0xd9dce0);           // deflector
      if (!isOpen) this.headParts.add(hx, top + 0.1, hy, 0.08, 0.18, 0.08, 0, 0, 0, 0xe0302a);  // glass bulb
      else this.headParts.add(hx, top + 0.1, hy, 0.05, 0.18, 0.05, 0, 0, 0, 0x6f8fb3);          // open: water
    }
    const wq = this.waterParticles;
    for (let i = 0; i < spr.length; i += 3) {
      const f = spr[i];
      if (!vis(f)) continue;
      const hx = spr[i + 1], hy = spr[i + 2], top = f * S + ceil - 0.06;
      const drop = top - f * S - 0.05;
      const R = 3.0;                                    // spray radius at the floor (cells)
      // Umbrella of water: the deflector throws drops outward, then they fall.
      // Each drop is drawn as a short streak (3 points along its path) so the
      // spray reads as a cone of falling water, not rain from the sky.
      for (let k = 0; k < 64; k++) {
        const ph = hash(hx * 7 + k, hy * 3 + k, f);
        const ang = ph * 6.283 + k * 0.6;
        const reach = R * (0.45 + 0.55 * (hash(k, hx, hy) ** 0.5));
        const u0 = (t * (1.3 + ph * 0.5) + ph) % 1;   // 0 at the head -> 1 at the floor
        for (let j = 0; j < 3; j++) {
          const u = Math.max(0, u0 - j * 0.035);
          const r = reach * Math.sqrt(u);
          wq.add(hx + Math.cos(ang) * r, top - drop * u * u, hy + Math.sin(ang) * r,
            0.42, 0.66, 0.95, (0.85 - j * 0.22) * (1 - 0.3 * u), 0.26 - j * 0.04);
        }
      }
      // Thin sheet of spray right under the deflector.
      for (let k = 0; k < 16; k++) {
        const ang = k * 0.3927 + t * 0.8;
        const u = (t * 2.4 + k * 0.137) % 1;
        const r = 0.2 + u * 0.9;
        wq.add(hx + Math.cos(ang) * r, top - 0.05 - u * u * 0.4, hy + Math.sin(ang) * r,
          0.6, 0.78, 1.0, 0.7 * (1 - u), 0.22);
      }
      // Faint mist inside the cone.
      for (let k = 0; k < 5; k++) {
        const ph = hash(hx + k * 13, hy, f + 9);
        const u = (t * 0.5 + ph) % 1;
        const ang = ph * 6.283;
        wq.add(hx + Math.cos(ang) * u * R * 0.6, top - 0.4 - u * drop * 0.7, hy + Math.sin(ang) * u * R * 0.6,
          0.85, 0.92, 1.0, 0.12 * (1 - u), 1.2 + u * 1.2);
      }
      // Splashes where the drops land, and the wet floor.
      for (let k = 0; k < 10; k++) {
        const ph = hash(hx * 5 + k, hy * 11, f + 3);
        const u = (t * 2.2 + ph) % 1;
        const ang = ph * 6.283 + t * 0.7, r = R * (0.3 + 0.7 * ph);
        wq.add(hx + Math.cos(ang) * r, f * S + 0.12 + u * 0.3, hy + Math.sin(ang) * r,
          0.7, 0.84, 1.0, 0.6 * (1 - u), 0.22);
      }
      this.puddles.add(hx, f * S + 0.078, hy, R * 1.05, 1, R * 1.05, 0, 0, 0, 0x3f6a96);
    }
    this.headParts.end();
    this.puddles.end();
    this.sprinklersOn = spr.length > 0;

    // ---- water streams (filled by _water) -----------------------------------
    this.waterParticles.end();
    this.waterParticles.begin();

    // ---- city: traffic, pedestrians, police --------------------------------
    if (this.showCity) {
      const allCars = st.cars.concat(this.parked);
      const cc = new THREE.Color(), glass = new THREE.Color(0x56708a);
      for (const [x, y, hx, hy, hex] of allCars) this._car(x, y, hx, hy, cc.set(hex), glass);
      if (this.attract) this._attractCity(t, cc, glass, PANTS);
      for (const [id, x, y, watching, hex, phone, moving, quake] of st.peds) {
        const d = this._smooth('p' + id, x, 0, y, dt, quake === 2 ? 7 : 4);
        if (watching && !quake) towardBuilding(d);
        const pose = quake === 1 ? 'cover' : quake === 3 ? 'brace' : watching && phone ? 'phone' : undefined;
        this._fig(d, { pose, moving: !!moving, shirt: hex, pants: PANTS[id % PANTS.length] });
        if (pose === 'phone') this.phones.add(d.x + Math.sin(d.h) * 0.75 + Math.cos(d.h) * 0.45, 3.0,
          d.z + Math.cos(d.h) * 0.75 - Math.sin(d.h) * 0.45, 1, 1, 1, 0, d.h, 0);
      }
      if (st.road_closed) this._police(t);
      else this.policeMeshes.forEach(m => { m.visible = false; });
      this.tape.visible = st.road_closed;
    } else {
      this.policeMeshes.forEach(m => { m.visible = false; });
      this.tape.visible = false;
    }

    // ---- signs -------------------------------------------------------------------
    const site = L.site;
    for (const [x, y] of site.assembly) this._label('ASSEMBLY POINT', 'sign assembly', x, 4.4, y);
    this.assemblyPos = site.assembly;
    const ss = st.site_state || { triage: false, holding: 0 };
    if (ss.triage) this._label('TRIAGE', 'sign triage', site.triage[0], 4.4, site.triage[1]);
    if (ss.holding > 0) {
      this._label(ss.holding < 1 ? 'SCREENS GOING UP' : 'DECEASED (SCREENED AREA)', 'sign casualty',
        site.casualty_rect[1], 3.6, (site.casualty_rect[2] + site.casualty_rect[3]) / 2);
    }
    if (this.activeFloor !== null) {
      for (const [f, x, y, name] of L.rooms) if (f === this.activeFloor) this._label(name, 'room', x, f * S + 0.6, y);

    }
    for (const lift of L.elevators || []) {
      if (!vis(lift.floor) || (this.activeFloor !== null && lift.floor !== this.activeFloor)) continue;
      const ls = st.lifts || { mode: 'normal', recall_floor: 0 };
      let text = 'LIFTS: IN SERVICE', cls = 'sign liftsign';
      if (ls.mode === 'recall') { text = 'LIFTS: FIRE RECALL'; cls = 'sign recall'; }
      else if (ls.mode === 'recalled') {
        text = lift.floor === ls.recall_floor ? 'LIFTS: RECALLED HERE, OUT OF SERVICE' : 'LIFTS: OUT OF SERVICE';
        cls = 'sign blocked';
      } else if (ls.mode === 'power cut') {
        text = ls.status && ls.status.startsWith('power failure') ? 'LIFTS: NO POWER' : 'LIFTS: POWER CUT';
        cls = 'sign blocked';
      } else if (ls.mode === 'firefighter') { text = 'LIFTS: FIREFIGHTER SERVICE'; cls = 'sign recall'; }
      else if (ls.mode === 'seismic') { text = 'LIFTS: SEISMIC STOP - DO NOT USE'; cls = 'sign blocked'; }
      this._label(text, cls, 14.5, lift.floor * S + 3.7, 10.8);
    }
    for (const [f, x, y] of st.propped || []) {
      if (!vis(f) || (this.activeFloor !== null && f !== this.activeFloor)) continue;
      this._label('DOOR WEDGED', 'sign propped', x + 0.5, f * S + 3.0, y);
    }
    if (st.power_out) {      // emergency lighting: lit green exit signs at the stairs
      const L = this.layout;
      for (let f = 0; f < L.floors; f++) {
        if (!vis(f) || (this.activeFloor !== null && f !== this.activeFloor)) continue;
        for (const core of L.stair_cores) {
          this._label('EXIT', 'sign exitsign', (core.west_x + core.east_x) / 2, f * S + 3.2, 13.5);
        }
      }
    }
    for (const c of (st.lifts && st.lifts.cars) || []) {
      if (c.ff) {
        const f = Math.round(c.pos);
        if (vis(f) && (this.activeFloor === null || f === this.activeFloor)) {
          this._label(`${c.ff} firefighter${c.ff > 1 ? 's' : ''}`, 'sign recall', c.x, c.pos * S + 2.6, 10.3);
        }
      }
      if (!c.n) continue;
      const f = Math.round(c.pos);
      if (!vis(f) || (this.activeFloor !== null && f !== this.activeFloor)) continue;
      this._label(c.stuck ? `STUCK: ${c.n} inside` : `${c.n} inside`, c.stuck ? 'sign blocked' : 'sign liftsign',
        c.x, c.pos * S + 2.6, 10.3);
    }
    for (const b of L.blocked) {
      const [side, kind] = b.split('_');
      if (kind === 'exit') this._label('EXIT BLOCKED', 'sign blocked', side === 'west' ? 0 : L.width - 1, 4.2, 11.5);
      else {
        const core = L.stair_cores[side === 'west' ? 0 : 1];
        for (let f = 0; f < L.floors; f++) if (vis(f))
          this._label('STAIR BLOCKED', 'sign blocked', (core.west_x + core.east_x) / 2, f * S + 3.2, 13);
      }
    }

    // ---- doors closed by people sheltering ---------------------------------
    const doors = st.doors || [];
    for (let i = 0; i < doors.length; i += 3) {
      const f = doors[i];
      if (!vis(f)) continue;
      this.barriers.add(doors[i + 1], f * S + 1.15, doors[i + 2], 0.9, 2.3, 0.9, 0, 0, 0, 0x8a5a32);
    }

    // ---- followed person: ring under them ------------------------------------
    const fd = this.follow ? this.display.get(this.follow) : null;
    if (fd && fd.seen === this.frame) {
      this.followRing.visible = true;
      const pulse = 1 + 0.12 * Math.sin(t * 5);
      this.followRing.position.set(fd.x, fd.y + 0.08, fd.z);
      this.followRing.scale.set(pulse, 1, pulse);
    } else this.followRing.visible = false;

    this.figs.end();
    for (const o of this.dyn) o.end();
    this._halos(t);

    // Forget smoothed positions not seen for a while.
    if (this.frame % 120 === 0) {
      for (const [k, d] of this.display) if (this.frame - d.seen > 240) this.display.delete(k);
    }
  }

  // Earthquake: debris, falling objects, toppled furniture, jammed doors,
  // damaged stairs and dust. Everything is derived from the server state.
  _quake(q, now, vis, S) {
    const D = this.debrisParts;
    const ceil = this.wallHeight + 0.15;
    const TILE = 0xd8d4cc, GRID = 0xb9b6b0, CONC = 0x8f8b84, DARK = 0x6f6a63, TUBE = 0xf4f6f8;
    // Debris lying on the floors.
    const dq = q.debris;
    for (let i = 0; i < dq.length; i += 4) {
      const f = dq[i], x = dq[i + 1], y = dq[i + 2], k = dq[i + 3];
      if (!vis(f)) continue;
      const base = f * S + 0.06, h1 = hash(x, y, f), h2 = hash(y, x, f + 5);
      // fallen ceiling tiles (always)
      D.add(x + (h1 - 0.5) * 0.4, base + 0.03, y + (h2 - 0.5) * 0.4, 0.62, 0.05, 0.62, 0, h1 * 3, 0.06, TILE);
      if (k >= 1) {     // rubble: broken grid, a light tube, chunks
        D.add(x + (h2 - 0.5) * 0.5, base + 0.09, y - 0.2, 0.9, 0.06, 0.08, 0, h2 * 3, 0, GRID);
        D.add(x - 0.15, base + 0.1, y + (h1 - 0.5) * 0.5, 0.95, 0.09, 0.14, 0, h1 * 6, 0, TUBE);
        D.add(x + 0.25, base + 0.14, y + 0.2, 0.3, 0.22, 0.26, h1, h2 * 2, 0, CONC);
      }
      if (k >= 2) {     // blocked: a heap you cannot get over
        D.add(x, base + 0.35, y, 0.95, 0.7, 0.85, 0.12 * (h1 - 0.5), h2 * 3, 0.1, DARK);
        D.add(x + 0.25, base + 0.85, y - 0.1, 0.6, 0.45, 0.55, 0.3, h1 * 3, 0.2, CONC);
        D.add(x - 0.3, base + 0.75, y + 0.2, 0.7, 0.12, 0.6, 0.5, h2 * 2, -0.3, TILE);
      }
    }
    // Toppled bookshelves / cabinets lying across the next cell.
    for (const [f, fx, fy, tx, ty] of q.toppled) {
      if (!vis(f)) continue;
      const cx = (fx + tx) / 2, cy = (fy + ty) / 2, horiz = fx !== tx;
      D.add(cx, f * S + 0.32, cy, horiz ? 1.9 : 0.8, 0.55, horiz ? 0.8 : 1.9, 0, 0, 0, 0x6d4a2e);
      D.add(cx + 0.1, f * S + 0.66, cy - 0.1, 0.5, 0.18, 0.35, 0.2, 0.4, 0, 0xc9b48a);   // spilled files
    }
    // Jammed doors: door leaf stuck, red cross tape. While occupants work on
    // it the door rattles and the label shows their progress.
    const work = new Map((q.work || []).map(w => [`${w[0]},${w[1]},${w[2]}`, w]));
    const jq = q.jammed;
    for (let i = 0; i < jq.length; i += 3) {
      const f = jq[i], x = jq[i + 1], y = jq[i + 2];
      if (!vis(f)) continue;
      const b = f * S, w = work.get(`${f},${x},${y}`);
      const rattle = w ? 0.06 * Math.sin(now * 14 + x) : 0;
      D.add(x + rattle, b + 1.4, y, 0.95, 2.8, 0.18, 0, 0, 0.06 + rattle, 0x7b5a3c);
      D.add(x, b + 1.5, y, 1.25, 0.16, 0.24, 0, 0, 0.75, 0xd9302a);
      D.add(x, b + 1.5, y, 1.25, 0.16, 0.24, 0, 0, -0.75, 0xd9302a);
      if (w) this._label(`${w[4] === 2 ? 'BREAKING DOOR' : 'FORCING'} ${Math.round(w[3] * 100)}%`,
        'help', x, b + 3.4, y);
      else this._label('JAMMED', 'warn', x, b + 3.4, y);
    }
    // Damaged stair flights: broken steps and rubble.
    const cq = q.collapsed;
    for (let i = 0; i < cq.length; i += 4) {
      const f = cq[i], x = cq[i + 1], y = cq[i + 2], e = cq[i + 3];
      if (!vis(f)) continue;
      const h = hash(x, y, 9);
      D.add(x, e * S + 0.4, y, 0.95, 0.8, 0.95, 0.4 * (h - 0.5), h * 2, 0.3, DARK);
      D.add(x + 0.2, e * S + 0.9, y, 0.5, 0.4, 0.5, 0.6, h, 0, CONC);
      if (i === 0) this._label('STAIR DAMAGED', 'warn', x, e * S + 3.0, y);
    }
    // Objects falling now, and the dust they raise.
    const sp = this.smokeParticles;
    for (const [f, x, y, kind, t0] of q.falling) {
      if (!vis(f)) continue;
      const age = now - t0 + 0.45;              // landed at t0: the fall started ~0.45 s earlier
      const top = f * S + ceil, floor = f * S + 0.1;
      if (age < 0.45 && kind !== 'shelf') {
        const u = age / 0.45, y3 = top - (top - floor) * u * u;
        if (kind === 'tiles') D.add(x, y3, y, 0.62, 0.05, 0.62, u * 1.2, u * 2, u, TILE);
        else if (kind === 'fixture') D.add(x, y3, y, 1.0, 0.12, 0.3, u * 0.8, 0.3, u * 0.5, TUBE);
        else D.add(x, y3, y, 0.8, 0.5, 0.7, u * 1.5, u, u * 0.7, CONC);
      }
      const dust = Math.max(0, age - 0.4);
      if (dust > 0 && dust < 1.6) {
        const n = kind === 'tiles' ? 4 : 8;
        for (let k = 0; k < n; k++) {
          const ph = hash(x * 3 + k, y, f), a = ph * 6.283;
          const r = 0.3 + dust * (0.8 + ph);
          sp.add(x + Math.cos(a) * r, floor + 0.3 + dust * 0.9 * ph, y + Math.sin(a) * r,
            0.78, 0.75, 0.7, 0.45 * (1 - dust / 1.6), 1.6 + dust * 2.2);
        }
      }
    }
    // Plaster dust drifting down from the ceilings while it shakes.
    if (q.g > 0.04) {
      for (let f = 0; f < q.pfa.length; f++) {
        if (!vis(f)) continue;
        const n = Math.min(40, Math.round(q.pfa[f] * 30));
        for (let k = 0; k < n; k++) {
          const ph = hash(k, f, 77), x = 2 + ph * 26, y = 1 + hash(f, k, 3) * 21;
          const u = (now * 0.6 + ph * 3) % 1;
          sp.add(x, f * S + ceil - u * (ceil - 0.3), y, 0.85, 0.82, 0.78, 0.25 * (1 - u), 0.6);
        }
      }
    }
    this.quakeShake = q.g > 0.005 ? q.pfa : null;
  }

  // One car: body, cabin, four wheels, head- and tail-lights.
  _car(x, y, hx, hy, colour, glass) {
    const ang = -Math.atan2(hy, hx);
    const hl = Math.hypot(hx, hy) || 1, fx = hx / hl, fy = hy / hl;
    this.carBodies.add(x, 0.8, y, 4.4, 0.95, 2.0, 0, ang, 0, colour);
    this.carCabins.add(x - fx * 0.3, 1.6, y - fy * 0.3, 2.3, 0.7, 1.8, 0, ang, 0, glass);
    for (const a of [-1.45, 1.45]) for (const b of [-0.95, 0.95])
      this.carWheels.add(x + fx * a - fy * b, 0.42, y + fy * a + fx * b, 0.42, 0.28, 0.42, 0, ang, 0);
    for (const b of [-0.65, 0.65]) {
      this.carLights.add(x + fx * 2.21 - fy * b, 0.85, y + fy * 2.21 + fx * b, 0.06, 0.18, 0.36, 0, ang, 0);
      this.carTail.add(x - fx * 2.21 - fy * b, 0.9, y - fy * 2.21 + fx * b, 0.06, 0.16, 0.36, 0, ang, 0);
    }
  }

  // Landing page: a calm, busy city - traffic on every street, people
  // walking along the sidewalks, joggers and small groups chatting in the
  // park. Decoration only; nothing here comes from the simulation.
  _attractCity(t, cc, glass, PANTS) {
    const c = this.layout.city, [X0, X1, Y0, Y1] = c.bounds, SW = c.sidewalk;
    const CARS = [0x3c5aa0, 0xaa2828, 0xdcdce1, 0x28282e, 0x787d84, 0xc8a028, 0x287a5a, 0x6e468c, 0xe67828];
    const SHIRTS = [0x4650a0, 0x963c3c, 0x3c785a, 0xc8b45a, 0x5a5a64, 0xa06ea0, 0xe6e6e6, 0x323240, 0xb4784a];
    let id = 0;
    const lane = (from, to, fixed, horizontal, dir, n, speed, off) => {
      const span = to - from;
      for (let k = 0; k < n; k++) {
        const u = ((t * speed + off + k * span / n + hash(k, off | 0) * 6) % span + span) % span;
        const p = dir > 0 ? from + u : to - u;
        const col = cc.set(CARS[(k + (off | 0)) % CARS.length]);
        if (horizontal) this._car(p, fixed, dir, 0, col, glass);
        else this._car(fixed, p, 0, dir, col, glass);
      }
    };
    for (const [a, b] of [c.main_street, c.north_street]) {
      lane(X0, X1, a + (b - a) * 0.27, true, 1, 9, 9.5, a);
      lane(X0, X1, a + (b - a) * 0.73, true, -1, 9, 8.5, b + 3);
    }
    for (const [a, b] of [c.west_avenue, c.east_avenue]) {
      lane(Y0, Y1, a + (b - a) * 0.73, false, 1, 6, 8, a + 5);
      lane(Y0, Y1, a + (b - a) * 0.27, false, -1, 6, 9, b + 1);
    }
    const walker = (x, z, h, phase, k, pose) => {
      this._fig({ x, y: 0, z, h, v: 1, ph: phase }, { pose, moving: pose === 'walk',
        shirt: SHIRTS[k % SHIRTS.length], pants: PANTS[k % PANTS.length] });
    };
    // Sidewalks along the two streets.
    for (const [a, b] of [c.main_street, c.north_street]) {
      for (const [z, dir] of [[a - SW * 0.35, 1], [a - SW * 0.7, -1], [b + SW * 0.35, -1], [b + SW * 0.7, 1]]) {
        const span = 200, from = -80;
        for (let k = 0; k < 5; k++) {
          const sp = 2.1 + hash(k, z | 0) * 0.9;
          const u = ((t * sp + k * span / 5 + hash(z | 0, k) * 9) % span + span) % span;
          const x = dir > 0 ? from + u : from + span - u;
          walker(x, z, dir > 0 ? Math.PI / 2 : -Math.PI / 2, t * sp * 2.4 + k, id++, 'walk');
        }
      }
    }
    // Joggers on the park paths and small groups chatting.
    const [px0, px1, py0, py1] = c.park, pmx = (px0 + px1) / 2, pmy = (py0 + py1) / 2;
    for (let k = 0; k < 4; k++) {
      const span = px1 - px0, u = (t * 3.6 + k * span / 4) % span;
      walker(px0 + u, pmy + (k % 2 ? 0.35 : -0.35), Math.PI / 2, t * 3.6 * 2.4 + k, id++, 'walk');
    }
    for (const [gx, gz] of [[pmx - 16, pmy + 4], [pmx + 14, pmy - 5], [pmx + 26, pmy + 5]]) {
      for (let k = 0; k < 3; k++) {
        const a = k * 2.1 + gx;
        walker(gx + Math.cos(a) * 0.9, gz + Math.sin(a) * 0.9, Math.atan2(-Math.cos(a), -Math.sin(a)), 0, id++, 'idle');
      }
    }
  }

  // Landing page mode ("editorial"): the office stands alone in a dark
  // street that fades into black, with a giant serif wordmark behind it; the
  // camera sways slowly. Traffic and pedestrians keep moving. Decoration only.
  setAttract(on) {
    this.attract = on;
    this.tour = false;
    if (this.cityGroup) this.cityGroup.visible = on ? true : this.showCity !== false;
    if (this.landBeyond) this.landBeyond.visible = true;
    this.sky.visible = !on;
    if (this.clouds) this.clouds.visible = !on;
    if (this.stars) this.stars.visible = !on && this.night;
    if (!this._wordmark) this._buildWordmark();
    if (!this.previewLight) { this.previewLight = new THREE.PointLight(0xff6a2a, 0, 26, 1.6); this.scene.add(this.previewLight); }
    this._wordmark.visible = on;
    this.scene.background = on ? new THREE.Color(0x0b0b0c) : null;
    if (this._fogRange === undefined) this._fogRange = [this.scene.fog.near, this.scene.fog.far];
    this.scene.fog.near = on ? 90 : this._fogRange[0];
    this.scene.fog.far = on ? 260 : this._fogRange[1];
    if (on) {
      this.flyTo = null; this.follow = null; this._editorialCamera(0);
      this.renderer.toneMappingExposure = 0.85;           // a little moodier than the normal view
    }
  }

  // Fog colour must follow the dark backdrop (setSky changes it).
  _editorialFog() { if (this.attract) this.scene.fog.color.set(0x0b0b0c); }

  _buildWordmark() {
    const word = 'EVACUATION', W = 4096, H = 900;
    const font = '900 700px "Arial Black", "Segoe UI Black", "Helvetica Neue", Arial, sans-serif';
    const fit = (g) => { g.font = font; g.textAlign = 'center'; g.textBaseline = 'alphabetic'; };
    // Solid letters, drawn behind the office (after the ground and the city).
    const solid = canvasTexture(W, H, (g, w, h) => {
      g.clearRect(0, 0, w, h); fit(g);
      g.fillStyle = '#f2ede4';
      g.fillText(word, w / 2, h * 0.84, w * 0.97);
    }, { repeat: false });
    const m = new THREE.Mesh(new THREE.PlaneGeometry(1, 1), new THREE.MeshBasicMaterial({ map: solid, alphaTest: 0.4,
      fog: false, toneMapped: false, depthWrite: false, depthTest: false }));
    m.renderOrder = -1;
    // Thin outline of the same letters drawn over everything, so the word
    // stays readable where the building covers it.
    const line = canvasTexture(W, H, (g, w, h) => {
      g.clearRect(0, 0, w, h); fit(g);
      g.strokeStyle = 'rgba(242,237,228,0.9)'; g.lineWidth = 6; g.lineJoin = 'round';
      g.strokeText(word, w / 2, h * 0.84, w * 0.97);
    }, { repeat: false });
    const o = new THREE.Mesh(new THREE.PlaneGeometry(1, 1), new THREE.MeshBasicMaterial({ map: line, transparent: true,
      opacity: 0.55, fog: false, toneMapped: false, depthWrite: false, depthTest: false }));
    o.renderOrder = 20;
    m.add(o);
    // Ground and city blocks are drawn first, then the word, then the office,
    // people, trees and cars.
    if (this.groundGroup) this.groundGroup.traverse(n => { if (n.isMesh) n.renderOrder = -2; });
    if (this.cityGroup) this.cityGroup.traverse(n => { if (n.isMesh) n.renderOrder = -2; });
    m.visible = false;
    this.scene.add(m);
    this._wordmark = m;
  }

  // Slow sway in front of the office; the wordmark stays behind it.
  _editorialCamera(dt) {
    const L = this.layout, T = new THREE.Vector3(L.width / 2, 9, L.height / 2);
    this._edT = (this._edT || 0) + dt;
    // From above the main street, looking up the block at the office.
    const ang = 1.12 + 0.07 * Math.sin(this._edT * 0.11), R = 86;
    let shake = 0;
    if (this.preview === 'quake') shake = 0.5;
    this.camera.position.set(T.x + Math.sin(ang) * R + shake * Math.sin(this.time * 31),
      34 + shake * 0.5 * Math.sin(this.time * 27), T.z + Math.cos(ang) * R);
    this.controls.target.copy(T);
    this.camera.lookAt(T);
    // Wordmark: a camera-facing plane 34 units behind the building.
    const dir = new THREE.Vector3().subVectors(T, this.camera.position).normalize();
    const dist = this.camera.position.distanceTo(T) + 34;
    const visH = 2 * dist * Math.tan(THREE.MathUtils.degToRad(this.camera.fov / 2));
    const w = visH * this.camera.aspect * 1.02;
    const wm = this._wordmark;
    wm.position.copy(this.camera.position).addScaledVector(dir, dist);
    wm.position.y += visH * 0.02;
    wm.quaternion.copy(this.camera.quaternion);
    wm.scale.set(w, w * 900 / 4096, 1);
  }

  _buildDiorama() {
    const c = this.layout.city, [X0, X1, Y0, Y1] = c.bounds;
    const g = new THREE.Group();
    const box = new THREE.BoxGeometry(1, 1, 1);
    const w = X1 - X0, d = Y1 - Y0, mx = (X0 + X1) / 2, mz = (Y0 + Y1) / 2;
    const layers = [[0.0, 1.2, 0x5f8f4e], [1.2, 6, 0x7a5a3c], [6, 11, 0x5e4630], [11, 16, 0x3f3a36]];
    for (const [top, bot, col] of layers) {
      const m = new THREE.Mesh(box, new THREE.MeshStandardMaterial({ color: col, roughness: 1 }));
      const inset = bot > 6 ? (bot - 6) * 0.35 : 0;
      m.scale.set(w - inset * 2, bot - top, d - inset * 2);
      m.position.set(mx, -0.06 - (top + bot) / 2, mz);
      g.add(m);
    }
    // A few stones in the soil, for texture.
    const stones = new Instances(new THREE.IcosahedronGeometry(1, 0),
      new THREE.MeshStandardMaterial({ color: 0x8a8278, roughness: 1, flatShading: true }), 120, { shadow: false });
    for (let i = 0; i < 120; i++) {
      const side = i % 4, u = hash(i, 3), y = -2 - hash(i, 7) * 9, r = 0.5 + hash(7, i) * 1.4;
      const x = side < 2 ? X0 + u * w : (side === 2 ? X0 - 0.1 : X1 + 0.1);
      const z = side < 2 ? (side === 0 ? Y0 - 0.1 : Y1 + 0.1) : Y0 + u * d;
      stones.add(x, y, z, r, r * 0.7, r, hash(i, 1) * 3, hash(i, 2) * 3, 0);
    }
    stones.end();
    g.add(stones.mesh);
    g.visible = false;
    this.scene.add(g);
    this.diorama = g;
    this._dioramaBg = canvasTexture(16, 512, (cg, cw, ch) => {
      const gr = cg.createLinearGradient(0, 0, 0, ch);
      gr.addColorStop(0, '#0b1018'); gr.addColorStop(0.55, '#151d2a'); gr.addColorStop(1, '#202a38');
      cg.fillStyle = gr; cg.fillRect(0, 0, cw, ch);
    }, { repeat: false });
    this._dioramaBg.colorSpace = THREE.SRGBColorSpace;
    // Light that flickers in the 3rd-floor pantry when the fire marker is hovered.
    this.previewLight = new THREE.PointLight(0xff6a2a, 0, 26, 1.6);
    this.scene.add(this.previewLight);
  }

  // Backdrop colour follows the time-lapse sky.
  setDioramaBackdrop(top, mid, bottom) {
    if (!this._dioramaBg) return;
    const cv = this._dioramaBg.image, cg = cv.getContext('2d');
    const gr = cg.createLinearGradient(0, 0, 0, cv.height);
    gr.addColorStop(0, top); gr.addColorStop(0.55, mid); gr.addColorStop(1, bottom);
    cg.fillStyle = gr; cg.fillRect(0, 0, cv.width, cv.height);
    this._dioramaBg.needsUpdate = true;
  }

  // Hover previews on the landing page: 'fire' lights up the pantry,
  // 'quake' shakes the diorama. null = off.
  setPreview(kind, pos) {
    const was = !!this.preview;
    this.preview = kind;
    if (pos && this.previewLight) this.previewLight.position.set(pos[0], pos[1], pos[2]);
  }

  // World point -> screen pixels (for markers drawn in HTML). null if behind.
  project(x, y, z) {
    const v = this._v.set(x, y, z).project(this.camera);
    if (v.z > 1) return null;
    return [(v.x + 1) / 2 * this.width, (1 - v.y) / 2 * this.height];
  }

  _ladder(L, dt, t) {
    if (!this.ladderMesh) {
      this.ladderMesh = this._vehicle('ladder');
      this.ladderMesh.visible = false;
    }
    const m = this.ladderMesh;
    if (!L) { m.visible = false; return; }
    m.visible = true;
    const d = this._smooth('ladder', L.x, 0, L.y, dt, 12);
    m.position.set(d.x, 0, d.z);
    const target = -Math.atan2(L.hy, L.hx);
    let diff = target - m.rotation.y;
    diff = Math.atan2(Math.sin(diff), Math.cos(diff));
    m.rotation.y += diff * Math.min(1, dt * 6);
    const lights = m.userData.lights;
    const flash = L.on || L.moving;
    const on = Math.floor(t * 4) % 2 === 0;
    lights[0].material.emissiveIntensity = flash ? (on ? 3 : 0.2) : 0.6;
    lights[1].material.emissiveIntensity = flash ? (on ? 0.2 : 3) : 0.6;
    m.userData.outriggers.visible = ['setup', 'raising', 'climbing', 'helping', 'descending', 'lowering', 'ready'].includes(L.phase);

    // Ladder: from the turntable to the window (or lying on the truck).
    const S = this.spacing;
    const base = new THREE.Vector3(d.x, 3.3, d.z);
    let dir, len;
    let top = null;
    if (L.window && L.ext > 0) {
      const [f, wx, wy] = L.window;
      const W = this.layout.width, H = this.layout.height;
      const ox = wx === 0 ? -0.7 : wx === W - 1 ? W - 0.3 : wx;
      const oz = wy === 0 ? -0.7 : wy === H - 1 ? H - 0.3 : wy;
      top = new THREE.Vector3(ox, f * S + 2.4, oz);
      const full = top.clone().sub(base);
      const lenFull = full.length();
      // Rise from lying flat to pointing at the window while extending.
      const flat = new THREE.Vector3(full.x, 0, full.z).normalize();
      dir = flat.clone().lerp(full.clone().normalize(), Math.min(1, L.ext * 1.6)).normalize();
      len = 6 + (lenFull - 6) * L.ext;
    } else {
      const h = m.rotation.y;
      dir = new THREE.Vector3(-Math.cos(h), 0, Math.sin(h));
      len = 6;
    }
    const q = new THREE.Quaternion().setFromUnitVectors(new THREE.Vector3(0, 0, 1), dir);
    const side = new THREE.Vector3(1, 0, 0).applyQuaternion(q);
    const lp = this.ladderParts;
    const e = new THREE.Euler().setFromQuaternion(q);
    for (const s of [-0.5, 0.5]) {
      const c = base.clone().addScaledVector(dir, len / 2).addScaledVector(side, s);
      lp.add(c.x, c.y, c.z, 0.12, 0.16, len, e.x, e.y, e.z, 0xd8dce2);
    }
    for (let k = 0.6; k < len; k += 0.8) {
      const c = base.clone().addScaledVector(dir, k);
      lp.add(c.x, c.y, c.z, 1.0, 0.07, 0.07, e.x, e.y, e.z, 0xbfc5cc);
    }
    // Climber and the person being brought down.
    const along = (u) => base.clone().addScaledVector(dir, len * u).addScaledVector(dir.clone().cross(side).normalize(), -0.4);
    const heading = Math.atan2(dir.x, dir.z);
    if (L.climber !== null && L.climber !== undefined) {
      const p = along(Math.min(0.97, L.climber));
      this.figs.add(p.x, p.y - 1.2, p.z, heading, { pose: 'climb', phase: L.climber * 40, shirt: 0xd7af32,
        pants: 0x9c7e2c, hat: 0xc8281e, vest: 'fire', pack: 'tank', gloves: 0x2b2b2b, brim: true, seed: 0.3 });
      if (L.phase === 'climbing' || L.phase === 'descending' || L.phase === 'helping')
        this._label(L.phase === 'helping' ? 'AT WINDOW' : 'LADDER', 'role-attack', p.x, p.y + 3.0, p.z);
    }
    if (L.victim !== null && L.victim !== undefined) {
      const p = along(Math.min(0.97, L.victim + 0.08));
      this.figs.add(p.x, p.y - 1.2, p.z, heading, { pose: 'climb', phase: L.victim * 40 + 1, shirt: 0xeb8c32 });
    }
    // Operator at the turntable.
    const op = { x: d.x + Math.cos(m.rotation.y) * -2.6, z: d.z - Math.sin(m.rotation.y) * -2.6 };
    this.figs.add(op.x, 0, op.z, heading, { shirt: 0xd7af32, pants: 0x9c7e2c, hat: 0xc8281e,
      vest: 'fire', gloves: 0x2b2b2b, brim: true, seed: 0.7 });
    if (L.phase !== 'staged' && L.phase !== 'en route')
      this._label('LADDER: ' + L.status, 'sign ladder', d.x, 6.5, d.z);
  }

  _water(x, y, z, cell, t) {
    const [f, cx, cy] = cell;
    if (!this.floorVisible(f)) return;
    const S = this.spacing;
    const tx = cx, ty = f * S + 0.7, tz = cy;
    const dist = Math.hypot(tx - x, tz - z);
    const apex = Math.max(y, ty) + 0.6 + dist * 0.12;
    const wp = this.waterParticles;
    const P = (u) => {
      const a = (1 - u) * (1 - u), b = 2 * (1 - u) * u, c = u * u;
      return [a * x + b * (x + tx) / 2 + c * tx, a * y + b * apex + c * ty, a * z + b * (z + tz) / 2 + c * tz];
    };
    for (let i = 0; i < 34; i++) {
      const u = (t * 1.6 + i / 34) % 1;
      const [px, py, pz] = P(u);
      const j = (hash(i, 7) - 0.5) * 0.25 * u;
      wp.add(px + j, py + j, pz - j, 0.78, 0.9, 1.0, 0.9, 0.6 + u * 0.35);
      wp.add(px - j * 2, py + 0.1, pz + j, 0.62, 0.8, 1.0, 0.55, 0.9 + u * 0.4);
    }
    for (let i = 0; i < 10; i++) {
      const ang = i * 0.63 + t * 5, rad = 0.3 + ((t * 3 + i * 0.37) % 1) * 1.1;
      wp.add(tx + Math.cos(ang) * rad, ty + Math.abs(Math.sin(ang * 1.3)) * 0.8, tz + Math.sin(ang) * rad,
        0.88, 0.95, 1.0, 0.75, 0.55);
    }
  }

  _police(t) {
    const c = this.layout.city;
    const [y0, y1] = c.main_street;
    // Barriers and a police car at each closure point.
    const red = new THREE.Color(0xe63c32), white = new THREE.Color(0xf0f0f0);
    c.closure.forEach((x, i) => {
      for (let j = 0; j < 4; j++) {
        this.barriers.add(x, 0.6, y0 + 0.8 + j * 1.5, 0.35, 1.0, 1.3, 0, 0, 0, j % 2 ? red : white);
      }
      let m = this.policeMeshes[i];
      if (!m) m = this.policeMeshes[i] = this._vehicle('police');
      m.visible = true;
      m.position.set(x + (i === 0 ? -3.5 : 3.5), 0, y0 + 2.0);
      m.rotation.y = -Math.PI / 2;
      const on = Math.floor(t * 5) % 2 === 0;
      m.userData.lights[0].material.emissiveIntensity = on ? 3 : 0.2;
      m.userData.lights[1].material.emissiveIntensity = on ? 0.2 : 3;
    });
    // Cordon tape on posts.
    const [x0, x1, ya, yb] = c.cordon;
    const segs = [[[x0, ya], [x0, yb]], [[x1, ya], [x1, yb]], [[x0, ya], [x1, ya]],
      [[x0, yb], [-24, yb]], [[40, yb], [x1, yb]]];
    let n = 0;
    for (const [[ax, ay], [bx, by]] of segs) {
      const len = Math.hypot(bx - ax, by - ay), k = Math.max(1, Math.floor(len / 8));
      for (let i = 0; i <= k; i++) {
        const px = ax + (bx - ax) * i / k, py = ay + (by - ay) * i / k;
        this.posts.add(px, 1.05, py);
      }
      if (n < 200) { this.tapePos.set([ax, 2.0, ay, bx, 2.0, by], n * 6); n++; }
    }
    this.tapeGeo.setDrawRange(0, n * 2);
    this.tapeGeo.attributes.position.needsUpdate = true;
  }
}