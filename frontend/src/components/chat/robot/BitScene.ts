// Cena three.js do "Bit", o robô do laboratório. Independente de React: o componente
// BitGreeter cria, alimenta (ponteiro, foco, falas) e descarta esta classe.

import * as THREE from "three";
import { RoomEnvironment } from "three/examples/jsm/environments/RoomEnvironment.js";
import { RoundedBoxGeometry } from "three/examples/jsm/geometries/RoundedBoxGeometry.js";

export type Expression = "neutral" | "happy" | "surprised" | "sleepy" | "thinking";

/** Ponto de interesse em coordenadas de tela (clientX/clientY). */
export interface Focus {
  x: number;
  y: number;
  /** Aponta com o braço. */
  point?: boolean;
  /** Desliza na direção do ponto. */
  glide?: boolean;
}

const TAU = Math.PI * 2;
const FOV = 28;
const EYE_Y = 0.58;
const clamp = (v: number, a: number, b: number) => Math.min(b, Math.max(a, v));
const damp = (a: number, b: number, k: number, dt: number) => a + (b - a) * (1 - Math.exp(-k * dt));
const easeInOut = (p: number) => (p < 0.5 ? 4 * p * p * p : 1 - Math.pow(-2 * p + 2, 3) / 2);

interface Palette {
  body: string;
  trim: string;
  visor: string;
  glow: string;
  accent: string;
}

function readPalette(): Palette {
  const dark = document.documentElement.dataset.theme === "dark";
  const accent = getComputedStyle(document.documentElement).getPropertyValue("--accent").trim() || "#0e7c86";
  return dark
    ? { body: "#d6d9de", trim: "#4b4d55", visor: "#0c0e11", glow: "#6fe3ec", accent }
    : { body: "#eceef1", trim: "#3f4148", visor: "#14161a", glow: "#5cd0da", accent };
}

function shadowTexture(): THREE.CanvasTexture {
  const c = document.createElement("canvas");
  c.width = c.height = 128;
  const g = c.getContext("2d")!;
  const grad = g.createRadialGradient(64, 64, 0, 64, 64, 64);
  grad.addColorStop(0, "rgba(0,0,0,0.55)");
  grad.addColorStop(0.55, "rgba(0,0,0,0.18)");
  grad.addColorStop(1, "rgba(0,0,0,0)");
  g.fillStyle = grad;
  g.fillRect(0, 0, 128, 128);
  const t = new THREE.CanvasTexture(c);
  t.colorSpace = THREE.SRGBColorSpace;
  return t;
}

/** Posições (px, relativas ao canvas) para ancorar o balão de fala. */
export interface FrameInfo {
  head: { x: number; y: number };
  top: { x: number; y: number };
  headHalf: number;
  /** "side": robô grande e balão ao lado; "top": palco estreito, balão acima da antena. */
  mode: "side" | "top";
  width: number;
  height: number;
}

export class BitScene {
  readonly canvas: HTMLCanvasElement;
  onFrame?: (f: FrameInfo) => void;

  private renderer: THREE.WebGLRenderer;
  private scene = new THREE.Scene();
  private camera = new THREE.PerspectiveCamera(FOV, 1, 0.1, 60);
  private envTexture: THREE.Texture;
  private reduced: boolean;
  private raf = 0;
  private running = false;
  private lastT = 0;
  private width = 1;
  private height = 1;
  private rect = { left: 0, top: 0 };
  private limit = 2;
  private mode: FrameInfo["mode"] = "side";
  private pxPerUnit = 60;

  // Esqueleto
  private root = new THREE.Group();
  private bob = new THREE.Group();
  private head = new THREE.Group();
  private eyes = new THREE.Group();
  private armL = new THREE.Group();
  private armR = new THREE.Group();
  private eyeL!: THREE.Mesh;
  private eyeR!: THREE.Mesh;
  private happyL!: THREE.Mesh;
  private happyR!: THREE.Mesh;
  private smile!: THREE.Mesh;
  private mouthO!: THREE.Mesh;
  private bars: THREE.Mesh[] = [];
  private shadow!: THREE.Mesh;
  private pickables: THREE.Object3D[] = [];
  private mats!: {
    body: THREE.MeshPhysicalMaterial;
    trim: THREE.MeshStandardMaterial;
    visor: THREE.MeshPhysicalMaterial;
    accent: THREE.MeshStandardMaterial;
    glow: THREE.MeshBasicMaterial;
    bulb: THREE.MeshBasicMaterial;
    shadow: THREE.MeshBasicMaterial;
  };
  private glowColor = new THREE.Color();
  private white = new THREE.Color("#ffffff");

  // Estado
  private pointer: { x: number; y: number; t: number } | null = null;
  private focus: Focus | null = null;
  private expression: Expression = "neutral";
  private talking = false;
  private waveUntil = 0;
  private spinStart = -1;
  private nod = 0;
  private blinkAt = 1.5;
  private blinkStart = -1;
  private yaw = 0;
  private pitch = 0;
  private x = 0;
  private vx = 0;
  private armLz = -0.12;
  private armRz = 0.12;
  private armLx = 0;
  private armRx = 0;
  private eyeOX = 0;
  private eyeOY = 0;
  private saccade = { x: 0, y: 0, next: 0 };
  private time = 0;

  // Auxiliares reutilizados (evita alocação por quadro)
  private ray = new THREE.Raycaster();
  private ndc = new THREE.Vector2();
  private plane = new THREE.Plane(new THREE.Vector3(0, 0, 1), 0);
  private v = new THREE.Vector3();
  private topLocal = new THREE.Vector3(0, 1.62, 0);
  private headLocal = new THREE.Vector3(0, 0.54, 0);

  constructor(host: HTMLElement, opts: { reducedMotion: boolean }) {
    this.reduced = opts.reducedMotion;
    // Lança se o WebGL não estiver disponível: o chamador mostra o fallback.
    this.renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, powerPreference: "low-power" });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    this.renderer.setClearColor(0x000000, 0);
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.05;
    this.canvas = this.renderer.domElement;
    this.canvas.className = "block size-full";
    this.canvas.setAttribute("aria-hidden", "true");
    host.appendChild(this.canvas);

    const pmrem = new THREE.PMREMGenerator(this.renderer);
    const room = new RoomEnvironment();
    this.envTexture = pmrem.fromScene(room, 0.04).texture;
    room.dispose();
    pmrem.dispose();
    this.scene.environment = this.envTexture;
    this.scene.environmentIntensity = 0.6;

    this.scene.add(new THREE.HemisphereLight(0xffffff, 0x8a8f98, 1.1));
    const key = new THREE.DirectionalLight(0xffffff, 2.1);
    key.position.set(3, 5, 6);
    this.scene.add(key);
    const rim = new THREE.DirectionalLight(0x7fe6ef, 1.4);
    rim.position.set(-4, 2.5, -3);
    this.scene.add(rim);

    this.build(readPalette());
    this.resize();
  }

  // ---------------------------------------------------------------- construção

  private build(p: Palette) {
    this.mats = {
      body: new THREE.MeshPhysicalMaterial({ color: p.body, roughness: 0.36, metalness: 0, clearcoat: 0.7, clearcoatRoughness: 0.22 }),
      trim: new THREE.MeshStandardMaterial({ color: p.trim, roughness: 0.45, metalness: 0.25 }),
      visor: new THREE.MeshPhysicalMaterial({ color: p.visor, roughness: 0.16, metalness: 0.1, clearcoat: 1, clearcoatRoughness: 0.06 }),
      accent: new THREE.MeshStandardMaterial({ color: p.accent, roughness: 0.38, metalness: 0.1 }),
      glow: new THREE.MeshBasicMaterial({ color: p.glow, toneMapped: false }),
      bulb: new THREE.MeshBasicMaterial({ color: p.glow, toneMapped: false }),
      shadow: new THREE.MeshBasicMaterial({ map: shadowTexture(), transparent: true, depthWrite: false, opacity: 0.32 }),
    };
    this.glowColor.set(p.glow);
    const m = this.mats;
    const mesh = (geo: THREE.BufferGeometry, mat: THREE.Material, parent: THREE.Object3D, x = 0, y = 0, z = 0, pick = false) => {
      const o = new THREE.Mesh(geo, mat);
      o.position.set(x, y, z);
      parent.add(o);
      if (pick) this.pickables.push(o);
      return o;
    };
    const rb = (w: number, h: number, d: number, r: number) => new RoundedBoxGeometry(w, h, d, 5, r);

    this.scene.add(this.root);
    this.root.add(this.bob);

    // Corpo, painel do peito (equalizador) e base de flutuação
    mesh(rb(1.2, 1.0, 0.92, 0.3), m.body, this.bob, 0, 0, 0, true);
    mesh(rb(0.62, 0.36, 0.08, 0.1), m.visor, this.bob, 0, 0.04, 0.46);
    const barGeo = new THREE.BoxGeometry(0.07, 0.2, 0.03);
    for (let i = 0; i < 3; i++) this.bars.push(mesh(barGeo, m.glow, this.bob, (i - 1) * 0.14, 0.04, 0.505));
    mesh(new THREE.CylinderGeometry(0.42, 0.33, 0.14, 40), m.trim, this.bob, 0, -0.55, 0);
    mesh(new THREE.CylinderGeometry(0.25, 0.25, 0.02, 40), m.glow, this.bob, 0, -0.63, 0);
    mesh(new THREE.CylinderGeometry(0.13, 0.16, 0.16, 24), m.trim, this.bob, 0, 0.56, 0);

    // Cabeça (pivô no pescoço)
    this.head.position.y = 0.6;
    this.head.rotation.order = "YXZ";
    this.bob.add(this.head);
    mesh(rb(1.56, 1.04, 1.0, 0.34), m.body, this.head, 0, 0.54, 0, true);
    mesh(rb(1.26, 0.7, 0.12, 0.22), m.visor, this.head, 0, 0.54, 0.47, true);

    this.eyes.position.set(0, EYE_Y, 0.535);
    this.head.add(this.eyes);
    const eyeGeo = new THREE.CapsuleGeometry(0.068, 0.11, 6, 16);
    this.eyeL = mesh(eyeGeo, m.glow, this.eyes, -0.26);
    this.eyeR = mesh(eyeGeo, m.glow, this.eyes, 0.26);
    const happyGeo = new THREE.TorusGeometry(0.08, 0.024, 8, 24, Math.PI);
    this.happyL = mesh(happyGeo, m.glow, this.eyes, -0.26, -0.03);
    this.happyR = mesh(happyGeo, m.glow, this.eyes, 0.26, -0.03);
    for (const o of [this.eyeL, this.eyeR, this.happyL, this.happyR]) o.scale.z = 0.4;

    this.smile = mesh(new THREE.TorusGeometry(0.07, 0.017, 8, 24, Math.PI), m.glow, this.head, 0, 0.4, 0.535);
    this.smile.rotation.z = Math.PI;
    this.mouthO = mesh(new THREE.TorusGeometry(0.045, 0.016, 8, 20), m.glow, this.head, 0, 0.36, 0.535);

    const earGeo = new THREE.CylinderGeometry(0.15, 0.15, 0.12, 28);
    const capGeo = new THREE.CylinderGeometry(0.085, 0.085, 0.13, 24);
    for (const s of [-1, 1]) {
      mesh(earGeo, m.trim, this.head, s * 0.82, 0.54, 0).rotation.z = Math.PI / 2;
      mesh(capGeo, m.accent, this.head, s * 0.845, 0.54, 0).rotation.z = Math.PI / 2;
    }
    mesh(new THREE.CylinderGeometry(0.022, 0.022, 0.34, 12), m.trim, this.head, 0, 1.22, 0);
    mesh(new THREE.SphereGeometry(0.085, 24, 16), m.bulb, this.head, 0, 1.43, 0);

    // Braços (pivô no ombro; o braço pende ao longo de -Y)
    const shoulderGeo = new THREE.SphereGeometry(0.15, 24, 16);
    const armGeo = new THREE.CapsuleGeometry(0.1, 0.36, 6, 16);
    const handGeo = new THREE.SphereGeometry(0.13, 24, 16);
    for (const [arm, s] of [
      [this.armL, -1],
      [this.armR, 1],
    ] as const) {
      arm.position.set(s * 0.7, 0.24, 0);
      this.bob.add(arm);
      mesh(shoulderGeo, m.accent, arm);
      mesh(armGeo, m.body, arm, 0, -0.3, 0, true);
      mesh(handGeo, m.trim, arm, 0, -0.6, 0, true);
    }

    // Sombra de contato (fica no chão, não flutua)
    this.shadow = new THREE.Mesh(new THREE.PlaneGeometry(1.9, 1.9), m.shadow);
    this.shadow.rotation.x = -Math.PI / 2;
    this.shadow.position.y = -0.98;
    this.scene.add(this.shadow);
  }

  /** Relê as cores do tema atual (claro/escuro). */
  setPalette() {
    const p = readPalette();
    this.mats.body.color.set(p.body);
    this.mats.trim.color.set(p.trim);
    this.mats.visor.color.set(p.visor);
    this.mats.accent.color.set(p.accent);
    this.mats.glow.color.set(p.glow);
    this.glowColor.set(p.glow);
  }

  // ---------------------------------------------------------------- API pública

  setPointer(x: number, y: number) {
    this.pointer = { x, y, t: this.time };
  }

  setFocus(f: Focus | null) {
    this.focus = f;
  }

  setExpression(e: Expression) {
    this.expression = e;
  }

  setTalking(on: boolean) {
    this.talking = on;
  }

  wave(seconds = 2.2) {
    this.waveUntil = this.time + seconds;
  }

  spin() {
    if (this.reduced || this.spinStart >= 0) return;
    this.spinStart = this.time;
  }

  /** Pequeno aceno de cabeça (ex.: a cada tecla digitada). */
  nudge() {
    this.nod = Math.min(1, this.nod + 0.45);
  }

  hit(clientX: number, clientY: number): boolean {
    this.toNdc(clientX, clientY);
    this.ray.setFromCamera(this.ndc, this.camera);
    return this.ray.intersectObjects(this.pickables, false).length > 0;
  }

  resize() {
    const host = this.canvas.parentElement;
    if (!host) return;
    const r = host.getBoundingClientRect();
    this.width = Math.max(1, r.width);
    this.height = Math.max(1, r.height);
    this.renderer.setSize(this.width, this.height, false);
    const aspect = this.width / this.height;
    this.camera.aspect = aspect;
    // Palco largo: enquadramento justo (robô grande, balão ao lado).
    // Palco estreito: mais espaço acima da antena para o balão.
    this.mode = this.width >= 560 ? "side" : "top";
    const half = this.mode === "side" ? 1.95 : 2.5;
    const centerY = this.mode === "side" ? 0.75 : 1.3;
    const vHalf = Math.tan(THREE.MathUtils.degToRad(FOV / 2));
    // Afasta a câmera se for preciso para o robô (com o braço erguido) caber na largura.
    const dist = Math.max(half / vHalf, 1.55 / (vHalf * aspect));
    this.camera.position.set(0, centerY + 0.35, dist);
    this.camera.lookAt(0, centerY, 0);
    this.camera.updateProjectionMatrix();
    this.limit = clamp(vHalf * dist * aspect - 1.45, 0, 3.4);
    this.pxPerUnit = this.height / (2 * vHalf * dist);
    if (!this.running) this.renderOnce();
  }

  start() {
    if (this.running) return;
    this.running = true;
    this.lastT = performance.now() / 1000;
    this.raf = requestAnimationFrame(this.frame);
  }

  stop() {
    this.running = false;
    cancelAnimationFrame(this.raf);
  }

  dispose() {
    this.stop();
    const geos = new Set<THREE.BufferGeometry>();
    const mats = new Set<THREE.Material>();
    this.scene.traverse((o) => {
      if (o instanceof THREE.Mesh) {
        geos.add(o.geometry);
        mats.add(o.material as THREE.Material);
      }
    });
    geos.forEach((g) => g.dispose());
    mats.forEach((mt) => mt.dispose());
    this.mats.shadow.map?.dispose();
    this.envTexture.dispose();
    this.renderer.dispose();
    this.renderer.forceContextLoss();
    this.canvas.remove();
  }

  // ---------------------------------------------------------------- quadro a quadro

  private frame = (ms: number) => {
    if (!this.running) return;
    this.raf = requestAnimationFrame(this.frame);
    const t = ms / 1000;
    const dt = clamp(t - this.lastT, 0, 0.05);
    this.lastT = t;
    this.update(dt);
    this.renderer.render(this.scene, this.camera);
  };

  private renderOnce() {
    this.update(0);
    this.renderer.render(this.scene, this.camera);
  }

  private toNdc(cx: number, cy: number) {
    this.ndc.set(((cx - this.rect.left) / this.width) * 2 - 1, -((cy - this.rect.top) / this.height) * 2 + 1);
  }

  /** Projeta um ponto de tela num plano z constante do mundo. */
  private screenToWorld(cx: number, cy: number, z: number, out: THREE.Vector3): THREE.Vector3 | null {
    this.toNdc(cx, cy);
    this.ray.setFromCamera(this.ndc, this.camera);
    this.plane.constant = -z;
    return this.ray.ray.intersectPlane(this.plane, out);
  }

  private toCanvas(v: THREE.Vector3) {
    v.project(this.camera);
    return { x: ((v.x + 1) / 2) * this.width, y: ((1 - v.y) / 2) * this.height };
  }

  private update(dt: number) {
    this.time += dt;
    const t = this.time;
    const motion = this.reduced ? 0 : 1;
    const r = this.canvas.getBoundingClientRect();
    this.rect.left = r.left;
    this.rect.top = r.top;
    const expr = this.expression;
    const sleepy = expr === "sleepy";

    // --- Para onde olhar: elemento em foco > ponteiro recente > olhar vago para o usuário
    let lx: number | null = null;
    let ly = 0;
    if (this.focus) {
      lx = this.focus.x;
      ly = this.focus.y;
    } else if (this.pointer && t - this.pointer.t < 4) {
      lx = this.pointer.x;
      ly = this.pointer.y;
    }
    let tYaw: number;
    let tPitch: number;
    const headY = 1.2 + this.bob.position.y;
    if (lx !== null && this.screenToWorld(lx, ly, 2.6, this.v)) {
      const dx = this.v.x - this.x;
      tYaw = clamp(Math.atan2(dx, 2.6), -0.85, 0.85);
      tPitch = clamp(Math.atan2(this.v.y - headY, Math.hypot(dx, 2.6)), -0.5, 0.42);
    } else {
      if (t > this.saccade.next) {
        this.saccade = { x: (Math.random() - 0.5) * 0.5, y: (Math.random() - 0.4) * 0.22, next: t + 1.4 + Math.random() * 2.6 };
      }
      tYaw = this.saccade.x * (motion || 0.3);
      tPitch = this.saccade.y * (motion || 0.3);
    }
    if (sleepy) {
      tYaw *= 0.2;
      tPitch = -0.3;
    } else if (expr === "thinking") {
      tPitch += 0.14;
    }
    this.yaw = damp(this.yaw, tYaw, 6, dt);
    this.pitch = damp(this.pitch, tPitch, 6, dt);
    this.nod = damp(this.nod, 0, 9, dt);
    const roll = (this.focus ? -this.yaw * 0.18 : 0) + Math.sin(t * 0.9) * 0.03 * motion;
    this.head.rotation.set(-this.pitch + this.nod * 0.22, this.yaw * 0.7, roll);

    // --- Deslizar na direção do foco e inclinar com a velocidade
    let tx = 0;
    if (this.focus?.glide && motion && this.screenToWorld(this.focus.x, this.focus.y, 0, this.v)) {
      tx = clamp(this.v.x * 0.6, -this.limit, this.limit);
    }
    const prevX = this.x;
    this.x = damp(this.x, tx, 2.2, dt);
    this.vx = dt > 0 ? damp(this.vx, (this.x - prevX) / dt, 8, dt) : 0;
    this.root.position.x = this.x;
    this.root.rotation.z = clamp(-this.vx * 0.07, -0.2, 0.2);

    // --- Flutuar e girar
    let y = Math.sin(t * (sleepy ? 0.9 : 1.8)) * 0.07 * motion;
    let spin = 0;
    if (this.spinStart >= 0) {
      const p = (t - this.spinStart) / 1.0;
      if (p >= 1) this.spinStart = -1;
      else {
        spin = easeInOut(p) * TAU;
        y += Math.sin(p * Math.PI) * 0.5;
      }
    }
    this.bob.position.y = y;
    this.root.rotation.y = spin + this.yaw * 0.3;
    const s = 1 - y * 0.55;
    this.shadow.position.x = this.x;
    this.shadow.scale.set(s, s, 1);
    this.mats.shadow.opacity = 0.34 * s;

    // --- Braços: acenar > apontar > balanço leve
    let tl = -0.12 - Math.sin(t * 1.8) * 0.04 * motion;
    let tr = 0.12 + Math.sin(t * 1.8) * 0.04 * motion;
    let txl = 0;
    let txr = 0;
    if (t < this.waveUntil) {
      tr = 2.55 + Math.sin(t * 11) * 0.38 * motion;
    }
    if (this.focus?.point) {
      const side = this.focus.x - this.rect.left < this.toCanvas(this.v.set(this.x, 0.3 + y, 0)).x ? -1 : 1;
      const sh = this.toCanvas(this.v.set(this.x + side * 0.7, 0.24 + y, 0));
      const dx = this.focus.x - this.rect.left - sh.x;
      const dy = -(this.focus.y - this.rect.top - sh.y);
      const th = Math.atan2(dx, -dy);
      if (side > 0 && t >= this.waveUntil) {
        tr = clamp(th, 0.35, 2.7);
        txr = -0.45;
      } else if (side < 0) {
        tl = clamp(th, -2.7, -0.35);
        txl = -0.45;
      }
    }
    this.armLz = damp(this.armLz, tl, 9, dt);
    this.armRz = damp(this.armRz, tr, 9, dt);
    this.armLx = damp(this.armLx, txl, 9, dt);
    this.armRx = damp(this.armRx, txr, 9, dt);
    this.armL.rotation.set(this.armLx, 0, this.armLz);
    this.armR.rotation.set(this.armRx, 0, this.armRz);

    // --- Rosto: piscar, expressões, boca falando
    if (t > this.blinkAt) {
      this.blinkStart = t;
      this.blinkAt = t + 2.2 + Math.random() * 3.4;
    }
    let blink = 1;
    if (this.blinkStart >= 0) {
      const p = (t - this.blinkStart) / 0.16;
      if (p >= 1) this.blinkStart = -1;
      else blink = 1 - Math.sin(p * Math.PI) * 0.92;
    }
    const happy = expr === "happy";
    this.eyeL.visible = this.eyeR.visible = !happy;
    this.happyL.visible = this.happyR.visible = happy;
    const ey = sleepy ? 0.12 : expr === "surprised" ? 1.25 : 1;
    const ex = expr === "surprised" ? 1.2 : 1;
    this.eyeL.scale.set(ex, ey * blink, 0.4);
    this.eyeR.scale.set(ex, ey * blink, 0.4);
    const thinking = expr === "thinking";
    this.eyeOX = damp(this.eyeOX, clamp(this.yaw * 0.1, -0.06, 0.06) + (thinking ? 0.05 : 0), 10, dt);
    this.eyeOY = damp(this.eyeOY, clamp(this.pitch * 0.09, -0.045, 0.045) + (thinking ? 0.04 : 0), 10, dt);
    this.eyes.position.x = this.eyeOX;
    this.eyes.position.y = EYE_Y + this.eyeOY;

    this.smile.visible = expr !== "surprised";
    this.mouthO.visible = expr === "surprised";
    const talk = this.talking ? Math.abs(Math.sin(t * 17)) * motion : 0;
    this.smile.scale.set(1 + talk * 0.15, (sleepy ? 0.45 : happy ? 1.25 : 1) + talk * 1.1, 1);

    const pulse = (Math.sin(t * (this.talking ? 9 : 2.4)) + 1) / 2;
    this.mats.bulb.color.copy(this.glowColor).lerp(this.white, sleepy ? 0 : pulse * 0.45);
    this.bars.forEach((b, i) => {
      const h = this.talking ? 0.35 + Math.abs(Math.sin(t * (9 + i * 3.1) + i)) * 0.9 : 0.5 + Math.sin(t * 2 + i * 0.9) * 0.18 * motion;
      b.scale.y = damp(b.scale.y, sleepy ? 0.15 : h, 14, dt);
    });

    // --- Âncoras do balão de fala
    if (this.onFrame) {
      this.head.updateWorldMatrix(true, false);
      const head = this.toCanvas(this.head.localToWorld(this.v.copy(this.headLocal)));
      const top = this.toCanvas(this.head.localToWorld(this.v.copy(this.topLocal)));
      this.onFrame({ head, top, headHalf: 0.85 * this.pxPerUnit, mode: this.mode, width: this.width, height: this.height });
    }
  }
}
