import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { WebGPURenderer, MeshBasicNodeMaterial } from "three/webgpu";
import {
  texture, uniform, instancedArray, instanceIndex, positionLocal, normalLocal,
  varying, compute,
  float, vec2, vec3, vec4,
  Fn, abs, step, clamp, mix, fract, dot, normalize, smoothstep, floor, mod, If, sin, cos, min, max,
  atomicAdd, atomicLoad, atomicStore, uint, int, Loop, select, cross
} from "three/tsl";
import { gsap } from "gsap";
import { Pane } from "tweakpane";

import videoSource from "../video/output1.mp4";


const STATES = {
  LOADING: "LOADING",
  DEFAULT: "DEFAULT",
  ANIMATING: "ANIMATING",
  COLLAPSED: "COLLAPSED",
  REVERSING: "REVERSING",
};

const BUTTON_STATES = {
  [ STATES.LOADING ]: () => ({ title: "LOADING...", disabled: true }),
  [ STATES.DEFAULT ]: (manual) => ({
    title: manual ? "CLICK ON THE PLANE" : "START EFFECT",
    disabled: manual,
  }),
  [ STATES.COLLAPSED ]: () => ({ title: "BACK TO PLANE", disabled: false }),
  [ STATES.ANIMATING ]: () => ({ title: "ANIMATING...", disabled: true }),
  [ STATES.REVERSING ]: () => ({ title: "RESTORING...", disabled: true }),
};


function debounce (func, wait) {
  let timeout;
  return (...args) => {
    clearTimeout(timeout);
    timeout = setTimeout(() => func.apply(this, args), wait);
  };
}


class PixelVoxelDrop {
  constructor() {
    this.params = this.initializeParams();
    this.settings = this.initializeSettings();
    this.gridInfo = this.initializeGridInfo();
    this.state = STATES.LOADING;
    this.actionButton = null;
    this.video = null;
    this.videoTexture = null;
    this.raycaster = new THREE.Raycaster();
    this.pointer = new THREE.Vector2();

    this.posBuffer = null;
    this.velBuffer = null;
    this.stateBuffer = null;
    this.homeBuffer = null;
    this.angVelBuffer = null;
    this.blastIdBuffer = null;
    this.computeUpdate = null;
    this.computeUniforms = null;
    this.lastTime = performance.now();

    this.cellCountBuffer = null;
    this.cellIndicesBuffer = null;
    this.axis0Buffer = null;
    this.axis1Buffer = null;
    this.posSnapshotBuffer = null;
    this.reverseProgressValue = 0.0;
    this.reverseFinalDispatched = false;
    this.reverseStartVoxelate = 0.0;
    this.computeSnapshotPos = null;
    this.computeClearGrid = null;
    this.computeBuildGrid = null;
    this.computeCollision = null;
    this.collisionTableSize = 0;
    this.collisionBucketCapacity = 8;
    this.isComputing = false;

    this.onWindowResize = this.onWindowResize.bind(this);
    this.rebuildVoxels = debounce(this.rebuildVoxels.bind(this), 300);
    this.onPointerDown = this.onPointerDown.bind(this);
    this.animate = this.animate.bind(this);

    this.init();
  }

  initializeParams () {
    return {
      gridCols: 1000,
      gridSpacing: 1,
      gridCount: "0",
      baseDuration: 1.5,
      usePixelate: false,
      useRGBShift: false,
      organicMode: false,
      effectSpread: 0.0,
      effectDepth: 1.0,
      highlightColor: "#f2f2f2",
      highlightIntensity: 0.0,
      dropDelay: 0.0,
      gravityScale: 1.0,
      bounciness: 0.5,
      scatterRange: 2.0,
      reverseDur: 1.5,
      manualMode: false,
      mouseBlast: false,

      collisionEnabled: true,
      collisionSubsteps: 2,
      collisionRippleSubsteps: 1,
      collisionIterations: 1,
      collisionGap: 0.1,
      collisionStiffness: 1.0,
      collisionFriction: 0.9,
      collisionRestitution: 0.8,
    };
  }

  initializeSettings () {
    return {
      playbackRate: 1.0,
      fitMargin: 0.55,
      gridOffsetY: 0,
      gravityY: 0,
      baseDamping: 1.4,
    };
  }

  initializeGridInfo () {
    return { cols: 0, rows: 0, count: 0, width: 0, height: 0, cellSize: 0, spacing: 0 };
  }

  // ==========================================================================
  // INITIALIZATION & SETUP
  // ==========================================================================

  async init () {
    const adapter = navigator.gpu ? await navigator.gpu.requestAdapter().catch(() => null) : null;
    if (!adapter) {
      const msg = document.createElement("div");
      msg.textContent = "This demo needs WebGPU. Please open it in a recent Chrome, Edge, or Safari.";
      msg.style.cssText = "position:fixed;inset:0;display:grid;place-items:center;font:16px/1.6 sans-serif;color:#222;background:#f2f2f2;padding:24px;text-align:center;";
      document.body.appendChild(msg);
      return;
    }
    await this.setupThree();
    this.setupVideo();
    this.setupGUI();
    this.setupEventListeners();
    this.animate();
  }

  async setupThree () {
    this.scene = new THREE.Scene();
    this.camera = new THREE.PerspectiveCamera(60, window.innerWidth / window.innerHeight, 0.01, 1000);
    this.camera.position.set(0, 10, 20);
    this.renderer = new WebGPURenderer({ alpha: true, antialias: false });
    await this.renderer.init();
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    this.renderer.setSize(window.innerWidth, window.innerHeight);
    document.body.appendChild(this.renderer.domElement);
    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.05;
    this.controls.zoomSpeed = 1.5;
    this.controls.maxPolarAngle = Math.PI;
    this.controls.maxDistance = 80;
  }


  setupVideo () {
    this.video = document.createElement("video");
    this.video.src = videoSource;
    this.video.muted = true;
    this.video.loop = true;
    this.video.crossOrigin = "anonymous";
    this.video.playsInline = true;
    this.video.playbackRate = this.settings.playbackRate;
    this.video.setAttribute("playsinline", "");
    this.video.style.display = "none";
    document.body.appendChild(this.video);

    this.video.addEventListener("loadeddata", () => this.onVideoReady(), { once: true });
    this.video.load();
  }

  setupGUI () {
    if (this.pane) this.pane.dispose();
    this.pane = new Pane();
    this.paneFolders = {};

    const fGrid = this.pane.addFolder({ title: "Box" });
    fGrid.addBinding(this.params, "gridCols", { label: "Column", min: 50, max: 1350, step: 1 }).on("change", this.rebuildVoxels);
    fGrid.addBinding(this.params, "gridSpacing", { label: "Space", min: 1.0, max: 2.0, step: 0.1 }).on("change", this.rebuildVoxels);
    fGrid.addBinding(this.params, "gridCount", { readonly: true, label: "Count" });
    this.paneFolders.grid = fGrid;

    const fVisual = this.pane.addFolder({ title: "Visual" });
    fVisual.addBinding(this.params, "baseDuration", { label: "Duration", min: 0.5, max: 5.0, step: 0.1 });
    fVisual.addBinding(this.params, "organicMode", { label: "Organic" }).on("change", (e) => {
      this.updateUniform("uOrganicMode", e.value ? 1.0 : 0.0);
    });
    fVisual.addBinding(this.params, "usePixelate", { label: "Pixelate" }).on("change", (e) => this.updateUniform("uUsePixelate", e.value ? 1.0 : 0.0));
    fVisual.addBinding(this.params, "useRGBShift", { label: "RGBShift" }).on("change", (e) => this.updateUniform("uUseRGBShift", e.value ? 1.0 : 0.0));
    fVisual.addBinding(this.params, "effectSpread", { label: "Spread", min: 0.0, max: 0.5, step: 0.05 }).on("change", (e) => this.updateUniform("uEffectSpread", e.value));
    fVisual.addBinding(this.params, "effectDepth", { label: "Depth", min: 1.0, max: 3.0, step: 0.05 }).on("change", (e) => this.updateUniform("uEffectDepth", e.value));
    fVisual.addBinding(this.params, "highlightColor", { label: "Color" }).on("change", (e) => {
      if (this.mesh) this.tslUniforms.uHighlightColor.value.set(e.value);
    });
    fVisual
      .addBinding(this.params, "highlightIntensity", { label: "ColorInt", min: 0.0, max: 1.0, step: 0.05 })
      .on("change", (e) => this.updateUniform("uHighlightIntensity", e.value));
    this.paneFolders.visual = fVisual;

    const fPhysics = this.pane.addFolder({ title: "Physics" });
    fPhysics.addBinding(this.params, "dropDelay", { label: "DropDelay", min: 0, max: 2, step: 0.05 }).on("change", (ev) => {
      if (this.computeUniforms?.uDropDelay) {
        this.computeUniforms.uDropDelay.value = Math.max(0, ev.value);
      }
    });
    fPhysics.addBinding(this.params, "gravityScale", { label: "Gravity", min: 0.0, max: 5.0, step: 0.05, });
    fPhysics.addBinding(this.params, "bounciness", { label: "Bounciness", min: 0.0, max: 1.0, step: 0.05 }).on("change", (ev) => {
      if (this.computeUniforms?.uBounciness) {
        this.computeUniforms.uBounciness.value = THREE.MathUtils.clamp(ev.value, 0, 1);
      }
    });
    fPhysics.addBinding(this.params, "scatterRange", { label: "ScatterRange", min: 0.1, max: 10.0, step: 0.05 }).on("change", (ev) => {
      if (this.computeUniforms?.uScatterRange) {
        this.computeUniforms.uScatterRange.value = Math.max(0, ev.value);
      }
    });
    fPhysics.addBinding(this.params, "reverseDur", { label: "ReverseDur", min: 0.5, max: 4.0, step: 0.1 });
    fPhysics.addBinding(this.params, "collisionEnabled", { label: "Collision" });
    fPhysics.addBinding(this.params, "collisionSubsteps", { label: "ColSubsteps", min: 1, max: 6, step: 1 });
    fPhysics.addBinding(this.params, "collisionRippleSubsteps", { label: "ColRippleSteps", min: 1, max: 6, step: 1 });
    fPhysics.addBinding(this.params, "collisionIterations", { label: "ColIter", min: 1, max: 3, step: 1 });
    fPhysics.addBinding(this.params, "collisionGap", { label: "ColGap", min: 0.0, max: 0.2, step: 0.01 });
    fPhysics.addBinding(this.params, "collisionStiffness", { label: "ColStiff", min: 0.0, max: 1.0, step: 0.1 });
    fPhysics.addBinding(this.params, "collisionFriction", { label: "ColFriction", min: 0.0, max: 1.0, step: 0.1 });
    fPhysics.addBinding(this.params, "collisionRestitution", { label: "ColBounce", min: 0.0, max: 1.0, step: 0.1 });
    this.paneFolders.physics = fPhysics;

    const fControls = this.pane.addFolder({ title: "Controls" });
    fControls.addBinding(this.params, "manualMode", { label: "Manual" }).on("change", () => this.refreshUIState());
    fControls.addBinding(this.params, "mouseBlast", { label: "MouseBlast" });
    this.paneFolders.controls = fControls;

    this.actionButton = this.pane.addButton({
      title: BUTTON_STATES[ STATES.LOADING ]().title,
      disabled: BUTTON_STATES[ STATES.LOADING ]().disabled,
    });
    this.actionButton.on("click", () => this.handleMainAction());

    this.refreshUIState();
  }

  setupEventListeners () {
    this.renderer.domElement.addEventListener("pointerdown", this.onPointerDown);
    window.addEventListener("resize", this.onWindowResize);
  }

  // ==========================================================================
  // SCENE BUILDING
  // ==========================================================================

  onVideoReady () {
    if (this.buildScene()) {
      this.video
        .play()
        .then(() => {
          this.video.pause();
          this.video.currentTime = 0;
          this.adjustCameraPosition();
          this.fadeOutLoadingScreen();
          this.changeState(STATES.DEFAULT);
        })
        .catch((e) => console.warn("Autoplay blocked", e));
    }
  }

  rebuildVoxels () {
    if (this.state === STATES.ANIMATING || this.state === STATES.REVERSING) return;

    if (this.buildScene()) {
      this.adjustCameraPosition();
      this.changeState(STATES.DEFAULT);
      this.refreshUIState();
    }
  }


  buildScene () {
    if (!this.video.videoWidth) return false;

    this.calculateGridMetrics();
    this.setupComputeBuffersAndShader();
    this.createPixelVoxelMesh();
    if (this.tslUniforms && this.tslUniforms.uVoxelateProgress) {
      this.tslUniforms.uVoxelateProgress.value = 0.0;
    }

    return true;
  }

  calculateGridMetrics () {
    const { videoWidth, videoHeight } = this.video;
    const aspect = videoWidth / videoHeight;
    const MAX_COUNT = 1100000;
    let cols = this.params.gridCols;
    if (cols * Math.round(cols / aspect) > MAX_COUNT) {
      cols = Math.max(50, Math.floor(Math.sqrt(MAX_COUNT * aspect)));
    }
    const rows = Math.round(cols / aspect);

    const distance = 25;
    const vFovRad = THREE.MathUtils.degToRad(this.camera.fov);
    const visibleHeight = 2 * Math.tan(vFovRad / 2) * distance;
    const visibleWidth = visibleHeight * this.camera.aspect;

    let baseCellSize = (visibleWidth * this.settings.fitMargin) / cols;
    if (baseCellSize * rows > visibleHeight * this.settings.fitMargin) {
      baseCellSize = (visibleHeight * this.settings.fitMargin) / rows;
    }

    const spacing = baseCellSize * this.params.gridSpacing;

    this.gridInfo = {
      cols,
      rows,
      count: cols * rows,
      cellSize: baseCellSize,
      spacing,
      width: cols * spacing,
      height: rows * spacing,
    };

    this.params.gridCount = this.gridInfo.count;
    this.settings.gridOffsetY = this.gridInfo.height;
    this.settings.gravityY = -(this.gridInfo.height * 5.0);
  }


  setupComputeBuffersAndShader () {
    const { count, cols, rows, spacing, cellSize, width, height } = this.gridInfo;

    const posArray = new Float32Array(count * 3);
    const velArray = new Float32Array(count * 3);
    const stateArray = new Float32Array(count * 3);
    const homeArray = new Float32Array(count * 3);
    const rotArray = new Float32Array(count * 3);
    const angVelArray = new Float32Array(count * 3);

    const blastIdArray = new Float32Array(count);

    const startX = -width * 0.5 + spacing * 0.5;
    const startY = -height * 0.5 + spacing * 0.5 + this.settings.gridOffsetY;


    for (let i = 0; i < count; i++) {
      const col = i % cols;
      const row = Math.floor(i / cols);
      const x = startX + col * spacing;
      const y = startY + row * spacing;

      posArray[ i * 3 ] = x;
      posArray[ i * 3 + 1 ] = y;
      posArray[ i * 3 + 2 ] = 0;

      homeArray[ i * 3 ] = x;
      homeArray[ i * 3 + 1 ] = y;
      homeArray[ i * 3 + 2 ] = 0;

      velArray[ i * 3 ] = 0;
      velArray[ i * 3 + 1 ] = 0;
      velArray[ i * 3 + 2 ] = 0;

      rotArray[ i * 3 ] = 0;
      rotArray[ i * 3 + 1 ] = 0;
      rotArray[ i * 3 + 2 ] = 0;

      angVelArray[ i * 3 ] = 0;
      angVelArray[ i * 3 + 1 ] = 0;
      angVelArray[ i * 3 + 2 ] = 0;

      stateArray[ i * 3 ] = 0.0;
      stateArray[ i * 3 + 1 ] = Math.random();
      stateArray[ i * 3 + 2 ] = 0.0;

    }

    this.posBuffer = instancedArray(posArray, "vec3");
    this.velBuffer = instancedArray(velArray, "vec3");
    this.stateBuffer = instancedArray(stateArray, "vec3");
    this.homeBuffer = instancedArray(homeArray, "vec3");
    this.rotBuffer = instancedArray(rotArray, "vec3");
    this.angVelBuffer = instancedArray(angVelArray, "vec3");
    this.blastIdBuffer = instancedArray(blastIdArray, "float");

    this.computeUniforms = {
      uDt: uniform(0.016),
      uGravityY: uniform(this.settings.gravityY),
      uBaseDamping: uniform(this.settings.baseDamping),
      uHalfSize: uniform(cellSize * 0.5),
      uForce: uniform(spacing * 1.0),
      uIsAnimating: uniform(0.0),
      uDropDelay: uniform(this.params.dropDelay),
      uBounciness: uniform(this.params.bounciness),
      uScatterRange: uniform(this.params.scatterRange),
      uGridWidth: uniform(width),
      uGridHeight: uniform(height),
      uIsReversing: uniform(0.0),
      uReverseProgress: uniform(0.0),
      uReverseStagger: uniform(0.75),
      uBlastPos: uniform(new THREE.Vector3(0, 0, 0)),
      uBlastRadius: uniform(width * 0.45),
      uBlastStrength: uniform(width * 1.1),
      uBlastId: uniform(0.0),
      uCollisionEnabled: uniform(this.params.collisionEnabled ? 1.0 : 0.0),
      uCollisionGap: uniform(this.params.collisionGap),
      uCollisionStiffness: uniform(this.params.collisionStiffness),
      uCollisionFriction: uniform(this.params.collisionFriction),
      uCollisionRestitution: uniform(this.params.collisionRestitution),
    };

    const posStorage = this.posBuffer.element(instanceIndex);
    const velStorage = this.velBuffer.element(instanceIndex);
    const stateStorage = this.stateBuffer.element(instanceIndex);
    const rotStorage = this.rotBuffer.element(instanceIndex);
    const angVelStorage = this.angVelBuffer.element(instanceIndex);

    const computeFn = Fn(() => {
      const idx = float(instanceIndex);
      const col = mod(idx, this.tslUniforms.uGridDims.x);
      const row = floor(idx.div(this.tslUniforms.uGridDims.x));
      const u = col.add(float(0.5)).div(this.tslUniforms.uGridDims.x);
      const v = row.add(float(0.5)).div(this.tslUniforms.uGridDims.y);

      const gridAspect = this.tslUniforms.uGridDims.x.div(this.tslUniforms.uGridDims.y);
      const dx = u.sub(this.tslUniforms.uRippleCenter.x).mul(gridAspect);
      const dy = v.sub(this.tslUniforms.uRippleCenter.y);
      const dist = dx.mul(dx).add(dy.mul(dy)).sqrt();

      const dotVal = idx.mul(float(12.9898)).add(float(123.456).mul(float(78.233)));
      const rnd = fract(sin(dotVal).mul(float(43758.5453123)));
      const rawNoiseOffset = rnd.sub(float(0.5)).mul(float(0.2));
      const organicFactor = this.tslUniforms.uOrganicMode;
      const noiseOffset = rawNoiseOffset.mul(organicFactor);
      const adjustedDist = dist.add(noiseOffset).max(float(0.0));

      const threshold = adjustedDist.add(this.tslUniforms.uEffectSpread.mul(float(0.98)));

      const pos = posStorage.toVar();
      const vel = velStorage.toVar();
      const st = stateStorage.toVar();
      const rot = rotStorage.toVar();
      const angVel = angVelStorage.toVar();

      const dt = this.computeUniforms.uDt;
      const isAnimating = this.computeUniforms.uIsAnimating.greaterThan(float(0.5));
      const dropDelay = this.computeUniforms.uDropDelay.max(float(0.0));
      const bounciness = clamp(this.computeUniforms.uBounciness, float(0.0), float(1.0));
      const scatterRange = this.computeUniforms.uScatterRange.max(float(0.0));

      const isIdle = st.x.lessThan(float(0.5));
      const hitByRipple = this.tslUniforms.uVoxelateProgress.greaterThan(threshold);
      const startedWaiting = st.z.greaterThan(float(0.0));
      const hasTriggered = startedWaiting.or(isAnimating.and(hitByRipple));

      If(isIdle.and(hasTriggered), () => {
        st.z.assign(st.z.add(dt));
      });

      const sBase = st.y.mul(float(127.1)).add(idx.mul(float(0.1031)));
      const r1 = fract(sin(sBase.add(float(11.3))).mul(float(43758.5453123)));
      const r2 = fract(sin(sBase.add(float(27.7))).mul(float(24634.6345123)));
      const r3 = fract(sin(sBase.add(float(43.9))).mul(float(65432.1234567)));

      const scatterScale = this.computeUniforms.uGridWidth.mul(scatterRange).mul(float(0.5));
      const shouldDrop = isIdle.and(hasTriggered).and(st.z.greaterThanEqual(dropDelay));

      If(shouldDrop, () => {
        st.x.assign(float(1.0));
        st.z.assign(float(0.0));
        vel.assign(
          vec3(
            r1.sub(float(0.5)).mul(float(2.0)).mul(scatterScale).mul(float(0.5)),
            r2.sub(float(0.5)).mul(this.computeUniforms.uForce),
            r3.sub(float(0.5)).mul(float(2.0)).mul(scatterScale).mul(float(0.5))
          )
        );
        angVel.assign(
          vec3(
            r1.sub(float(0.5)).mul(float(8.0)),
            r2.sub(float(0.5)).mul(float(8.0)),
            r3.sub(float(0.5)).mul(float(8.0))
          )
        );
      });

      If(st.x.greaterThan(float(0.5)).and(st.x.lessThan(float(1.5))), () => {
        st.z.assign(st.z.add(dt));
        const floorY = this.computeUniforms.uHalfSize;

        const nA = fract(sin(st.y.mul(float(173.7)).add(idx.mul(float(0.1973)))).mul(float(43758.5453123)));
        const nB = fract(sin(st.y.mul(float(311.3)).add(idx.mul(float(0.2719)))).mul(float(24634.6345123)));
        const nC = fract(sin(st.y.mul(float(467.9)).add(idx.mul(float(0.3593)))).mul(float(65432.1234567)));

        const heightAboveFloor = pos.y.sub(floorY).max(float(0.0));
        const airWeight = smoothstep(float(0.0), this.computeUniforms.uGridHeight.mul(float(0.2)), heightAboveFloor);
        const airFlutter = scatterScale.mul(float(0.5)).mul(dt).mul(airWeight);

        vel.x.assign(vel.x.add(nB.sub(float(0.5)).mul(float(2.0)).mul(airFlutter)));
        vel.z.assign(vel.z.add(nC.sub(float(0.5)).mul(float(2.0)).mul(airFlutter)));

        vel.y.assign(vel.y.add(this.computeUniforms.uGravityY.mul(dt)));

        const dampJitter = mix(float(0.1), float(0.95), nA);
        const dampAmount = clamp(
          this.computeUniforms.uBaseDamping.mul(dampJitter).mul(dt),
          float(0.0),
          float(0.95)
        );
        vel.assign(vel.mul(float(1.0).sub(dampAmount)));

        pos.assign(pos.add(vel.mul(dt)));

        angVel.x.assign(angVel.x.add(vel.z.mul(float(0.6)).mul(dt)));
        angVel.z.assign(angVel.z.sub(vel.x.mul(float(0.6)).mul(dt)));
        angVel.assign(angVel.mul(float(1.0).sub(clamp(dt.mul(float(1.8)), float(0.0), float(0.85)))));
        rot.assign(rot.add(angVel.mul(dt)));

        If(pos.y.lessThan(floorY), () => {
          pos.y.assign(floorY);

          const bounceJitter = mix(float(0.8), float(3.5), nA);
          const effectiveRestitution = clamp(
            bounciness.mul(float(0.82)).mul(bounceJitter),
            float(0.0),
            float(1.0)
          );
          vel.y.assign(vel.y.negate().mul(effectiveRestitution));

          const bounceKick = scatterScale.mul(float(0.06));
          vel.x.assign(vel.x.add(nA.sub(float(0.5)).mul(float(2.0)).mul(bounceKick)).mul(float(0.15)));
          vel.z.assign(vel.z.add(nB.sub(float(0.5)).mul(float(2.0)).mul(bounceKick)).mul(float(0.15)));

          angVel.x.assign(angVel.x.add(nA.sub(float(0.5)).mul(float(10.0)).mul(effectiveRestitution)));
          angVel.y.assign(angVel.y.add(nB.sub(float(0.5)).mul(float(8.0)).mul(effectiveRestitution)));
          angVel.z.assign(angVel.z.add(nC.sub(float(0.5)).mul(float(10.0)).mul(effectiveRestitution)));
        });

        const nearFloorSoft = pos.y.lessThanEqual(floorY.add(float(0.25)));
        If(nearFloorSoft, () => {
          const alignRate = clamp(dt.mul(float(10.0)), float(0.0), float(1.0));
          rot.x.assign(mix(rot.x, float(0.0), alignRate));
          rot.z.assign(mix(rot.z, float(0.0), alignRate));
          angVel.assign(angVel.mul(float(1.0).sub(clamp(dt.mul(float(12.0)), float(0.0), float(0.95)))));
        });

        const stopSpeed = this.computeUniforms.uGridHeight.mul(float(0.5));
        const nearFloor = pos.y.lessThanEqual(floorY.add(float(0.02)));
        const speedSq = vel.x.mul(vel.x).add(vel.y.mul(vel.y)).add(vel.z.mul(vel.z));

        If(nearFloor.and(speedSq.lessThan(stopSpeed.mul(stopSpeed))), () => {
          pos.y.assign(floorY);
          rot.x.assign(float(0.0));
          rot.z.assign(float(0.0));
          vel.assign(vec3(float(0.0), float(0.0), float(0.0)));
          angVel.assign(vec3(float(0.0), float(0.0), float(0.0)));
          st.x.assign(float(2.0));
        });
      });

      const isReversing = this.computeUniforms.uIsReversing.greaterThan(float(0.5));
      If(isReversing, () => {
        const homePos = this.homeBuffer.element(instanceIndex);

        const staggerSeed = fract(
          sin(st.y.mul(float(211.7)).add(idx.mul(float(0.1618)))).mul(float(43758.5453123))
        );
        const staggerAmount = clamp(this.computeUniforms.uReverseStagger, float(0.0), float(0.95));
        const delayOffset = staggerSeed.mul(staggerAmount);
        const span = max(float(0.05), float(1.0).sub(staggerAmount));

        const rawT = this.computeUniforms.uReverseProgress.sub(delayOffset).div(span);
        const t = clamp(rawT, float(0.0), float(1.0));
        const easedT = t.mul(t).mul(float(3.0).sub(float(2.0).mul(t)));

        const startPos = this.posSnapshotBuffer.element(instanceIndex);
        pos.assign(mix(startPos, homePos, easedT));
        rot.assign(mix(rot, vec3(float(0.0), float(0.0), float(0.0)), easedT));
        vel.assign(vec3(float(0.0), float(0.0), float(0.0)));
        angVel.assign(vec3(float(0.0), float(0.0), float(0.0)));

        If(t.greaterThanEqual(float(0.999)), () => {
          pos.assign(homePos);
          rot.assign(vec3(float(0.0), float(0.0), float(0.0)));
          st.x.assign(float(0.0));
          st.z.assign(float(0.0));
        });
      });

      const blastIdStorage = this.blastIdBuffer.element(instanceIndex);
      const lastBlastId = blastIdStorage.toVar();
      const blastId = this.computeUniforms.uBlastId;
      const blastPos = this.computeUniforms.uBlastPos;
      const blastRadius = max(this.computeUniforms.uBlastRadius, float(0.001));
      const blastStrength = this.computeUniforms.uBlastStrength;

      const hasNewBlast = blastId.greaterThan(float(0.5)).and(lastBlastId.notEqual(blastId));

      If(hasNewBlast, () => {
        lastBlastId.assign(blastId);

        const dx = pos.x.sub(blastPos.x);
        const dz = pos.z.sub(blastPos.z);
        const radialDist = dx.mul(dx).add(dz.mul(dz)).sqrt();

        If(radialDist.lessThan(blastRadius), () => {
          const falloff = float(1.0).sub(smoothstep(float(0.0), blastRadius, radialDist));
          const safeDist = max(radialDist, float(0.0001));
          const dirX = dx.div(safeDist);
          const dirZ = dz.div(safeDist);

          const jitter = fract(sin(st.y.mul(float(91.7)).add(idx.mul(float(0.137)))).mul(float(43758.5453123)));
          const powerScale = mix(float(0.75), float(1.25), jitter);

          const radialDir = normalize(vec3(dirX, float(0.22), dirZ));
          const impulse = radialDir.mul(blastStrength).mul(falloff).mul(powerScale);

          vel.assign(vel.add(impulse));
          angVel.assign(
            angVel.add(
              vec3(
                jitter.sub(float(0.5)).mul(float(18.0)).mul(falloff),
                r1.sub(float(0.5)).mul(float(14.0)).mul(falloff),
                r2.sub(float(0.5)).mul(float(18.0)).mul(falloff)
              )
            )
          );
          st.x.assign(float(1.0));
          st.z.assign(float(0.0));
        });
      });

      blastIdStorage.assign(lastBlastId);

      posStorage.assign(pos);
      velStorage.assign(vel);
      rotStorage.assign(rot);
      angVelStorage.assign(angVel);
      stateStorage.assign(st);
    });

    this.computeUpdate = computeFn().compute(count);
    this.setupCollisionPasses(count, cellSize);
  }


  setupCollisionPasses (count, cellSize) {
    const tableSize = Math.min(
      1048576,
      Math.max(65536, 1 << Math.ceil(Math.log2(Math.max(2, count * 0.5))))
    );
    const capacity = this.collisionBucketCapacity;
    this.collisionTableSize = tableSize;

    this.cellCountBuffer = instancedArray(new Uint32Array(tableSize), "uint").toAtomic();
    this.cellIndicesBuffer = instancedArray(new Uint32Array(tableSize * capacity), "uint");
    this.axis0Buffer = instancedArray(new Float32Array(count * 3), "vec3");
    this.axis1Buffer = instancedArray(new Float32Array(count * 3), "vec3");
    this.posSnapshotBuffer = instancedArray(new Float32Array(count * 3), "vec3");

    const hashCellSize = cellSize * 1.38;
    const maxPairDistance = cellSize * 1.30;

    const cellCoords = (pos) => ({
      x: int(floor(pos.x.div(float(hashCellSize)))),
      y: int(floor(pos.y.div(float(hashCellSize)))),
      z: int(floor(pos.z.div(float(hashCellSize)))),
    });

    const hashCell = (x, y, z) => {
      const h = uint(x).mul(uint(73856093))
        .bitXor(uint(y).mul(uint(19349663)))
        .bitXor(uint(z).mul(uint(83492791)))
        .toVar();
      h.assign(h.bitXor(h.shiftRight(uint(13))));
      return h.bitAnd(uint(tableSize - 1));
    };

    const clearFn = Fn(() => {
      atomicStore(this.cellCountBuffer.element(instanceIndex), uint(0));
    });
    this.computeClearGrid = clearFn().compute(tableSize);

    const buildFn = Fn(() => {
      const st = this.stateBuffer.element(instanceIndex).toVar();

      If(st.x.greaterThan(float(0.5)), () => {
        const pos = this.posBuffer.element(instanceIndex).toVar();
        const rot = this.rotBuffer.element(instanceIndex).toVar();

        const cx = cos(rot.x);
        const sx = sin(rot.x);
        const cy = cos(rot.y);
        const sy = sin(rot.y);
        const cz = cos(rot.z);
        const sz = sin(rot.z);

        const axis0 = vec3(
          cy.mul(cz),
          cy.mul(sz),
          sy.negate()
        );
        const axis1 = vec3(
          sx.mul(sy).mul(cz).sub(cx.mul(sz)),
          sx.mul(sy).mul(sz).add(cx.mul(cz)),
          sx.mul(cy)
        );

        this.axis0Buffer.element(instanceIndex).assign(axis0);
        this.axis1Buffer.element(instanceIndex).assign(axis1);

        const cell = cellCoords(pos);
        const bucket = hashCell(cell.x, cell.y, cell.z);
        const slot = atomicAdd(this.cellCountBuffer.element(bucket), uint(1));

        If(slot.lessThan(uint(capacity)), () => {
          this.cellIndicesBuffer
            .element(bucket.mul(uint(capacity)).add(slot))
            .assign(instanceIndex);
        });
      });
    });
    this.computeBuildGrid = buildFn().compute(count);

    const collisionFn = Fn(() => {
      const posStorage = this.posBuffer.element(instanceIndex);
      const velStorage = this.velBuffer.element(instanceIndex);
      const stateStorage = this.stateBuffer.element(instanceIndex);
      const angVelStorage = this.angVelBuffer.element(instanceIndex);

      const pos = posStorage.toVar();
      const vel = velStorage.toVar();
      const st = stateStorage.toVar();
      const angVel = angVelStorage.toVar();

      If(st.x.greaterThan(float(0.5)), () => {
        const axis0 = this.axis0Buffer.element(instanceIndex).toVar();
        const axis1 = this.axis1Buffer.element(instanceIndex).toVar();
        const axis2 = cross(axis0, axis1).toVar();

        const correction = vec3(float(0.0), float(0.0), float(0.0)).toVar();
        const velocityDelta = vec3(float(0.0), float(0.0), float(0.0)).toVar();
        const angularDelta = vec3(float(0.0), float(0.0), float(0.0)).toVar();
        const contactCount = float(0.0).toVar();
        const hasSupport = float(0.0).toVar();

        const baseCell = cellCoords(pos);
        const gap = this.computeUniforms.uCollisionGap.mul(float(cellSize));
        const maxDist = float(maxPairDistance);

        Loop({ type: "int", start: int(-1), end: int(1), condition: "<=", name: "dx" }, ({ dx }) => {
          Loop({ type: "int", start: int(-1), end: int(1), condition: "<=", name: "dy" }, ({ dy }) => {
            Loop({ type: "int", start: int(-1), end: int(1), condition: "<=", name: "dz" }, ({ dz }) => {
              const bucket = hashCell(
                baseCell.x.add(dx),
                baseCell.y.add(dy),
                baseCell.z.add(dz)
              );
              const storedCount = atomicLoad(this.cellCountBuffer.element(bucket)).toVar();
              const entryLimit = min(storedCount, uint(capacity)).toVar();

              Loop({ type: "uint", start: uint(0), end: entryLimit, condition: "<", name: "entry" }, ({ entry }) => {
                const otherIndex = this.cellIndicesBuffer
                  .element(bucket.mul(uint(capacity)).add(entry))
                  .toVar();

                If(otherIndex.notEqual(instanceIndex), () => {
                  const otherState = this.stateBuffer.element(otherIndex).toVar();

                  If(otherState.x.greaterThan(float(0.5)), () => {
                    const otherPos = this.posBuffer.element(otherIndex).toVar();
                    const delta = pos.sub(otherPos).toVar();
                    const distSq = dot(delta, delta).toVar();

                    If(distSq.lessThan(maxDist.mul(maxDist)), () => {
                      If(distSq.lessThan(float(0.0000000001)), () => {
                        const sign = mod(float(instanceIndex), float(2.0))
                          .mul(float(2.0))
                          .sub(float(1.0));
                        delta.assign(vec3(sign.mul(float(cellSize * 0.01)), float(0.0), float(0.0)));
                        distSq.assign(float(cellSize * cellSize * 0.0001));
                      });

                      const dist = distSq.sqrt().toVar();
                      const normal = delta.div(dist).toVar();

                      const otherAxis0 = this.axis0Buffer.element(otherIndex).toVar();
                      const otherAxis1 = this.axis1Buffer.element(otherIndex).toVar();
                      const otherAxis2 = cross(otherAxis0, otherAxis1).toVar();

                      const halfSize = float(cellSize * 0.5);
                      const supportSelf = halfSize.mul(
                        abs(dot(normal, axis0))
                          .add(abs(dot(normal, axis1)))
                          .add(abs(dot(normal, axis2)))
                      ).toVar();
                      const supportOther = halfSize.mul(
                        abs(dot(normal, otherAxis0))
                          .add(abs(dot(normal, otherAxis1)))
                          .add(abs(dot(normal, otherAxis2)))
                      ).toVar();

                      const penetration = supportSelf
                        .add(supportOther)
                        .add(gap)
                        .sub(dist)
                        .toVar();

                      If(penetration.greaterThan(float(0.0)), () => {
                        const selfWeight = select(st.x.lessThan(float(1.5)), float(1.0), float(0.35));
                        const otherWeight = select(otherState.x.lessThan(float(1.5)), float(1.0), float(0.35));
                        const share = selfWeight.div(selfWeight.add(otherWeight));

                        correction.assign(
                          correction.add(normal.mul(penetration).mul(share))
                        );

                        const otherVel = this.velBuffer.element(otherIndex).toVar();
                        const relVel = vel.sub(otherVel).toVar();
                        const normalSpeed = dot(relVel, normal).toVar();
                        const impulse = vec3(float(0.0), float(0.0), float(0.0)).toVar();

                        If(normalSpeed.lessThan(float(0.0)), () => {
                          impulse.assign(
                            impulse.add(
                              normal
                                .mul(normalSpeed.negate())
                                .mul(float(1.0).add(this.computeUniforms.uCollisionRestitution))
                                .mul(share)
                            )
                          );
                        });

                        const tangentVel = relVel.sub(normal.mul(normalSpeed)).toVar();
                        impulse.assign(
                          impulse.sub(
                            tangentVel
                              .mul(this.computeUniforms.uCollisionFriction)
                              .mul(share)
                          )
                        );

                        velocityDelta.assign(velocityDelta.add(impulse));

                        const contactOffset = normal.mul(supportSelf.negate());
                        angularDelta.assign(
                          angularDelta.add(
                            cross(contactOffset, impulse).mul(float(1.2 / cellSize))
                          )
                        );

                        contactCount.assign(contactCount.add(float(1.0)));

                        const otherGrounded = otherState.x.greaterThan(float(1.5))
                          .or(otherPos.y.lessThanEqual(this.computeUniforms.uHalfSize.add(float(cellSize * 0.5))));
                        If(normal.y.greaterThan(float(0.55)).and(otherGrounded), () => {
                          hasSupport.assign(float(1.0));
                        });
                      });
                    });
                  });
                });
              });
            });
          });
        });

        const contactScale = float(1.0).div(max(float(1.0), contactCount).sqrt());
        correction.assign(correction.mul(contactScale));
        velocityDelta.assign(velocityDelta.mul(contactScale));
        angularDelta.assign(angularDelta.mul(contactScale));

        const correctionLength = dot(correction, correction).sqrt().toVar();
        const maxCorrection = float(cellSize * 0.5);
        If(correctionLength.greaterThan(maxCorrection), () => {
          correction.assign(correction.mul(maxCorrection).div(correctionLength));
        });

        const velocityDeltaLength = dot(velocityDelta, velocityDelta).sqrt().toVar();
        const maxVelocityDelta = this.computeUniforms.uGridHeight.mul(float(0.75));
        If(velocityDeltaLength.greaterThan(maxVelocityDelta), () => {
          velocityDelta.assign(velocityDelta.mul(maxVelocityDelta).div(velocityDeltaLength));
        });

        const angularDeltaLength = dot(angularDelta, angularDelta).sqrt().toVar();
        const maxAngularDelta = float(8.0);
        If(angularDeltaLength.greaterThan(maxAngularDelta), () => {
          angularDelta.assign(angularDelta.mul(maxAngularDelta).div(angularDeltaLength));
        });

        const stiffness = clamp(this.computeUniforms.uCollisionStiffness, float(0.0), float(1.0));
        pos.assign(pos.add(correction.mul(stiffness)));
        vel.assign(vel.add(velocityDelta.mul(stiffness)));
        angVel.assign(angVel.add(angularDelta.mul(stiffness)));

        If(st.x.greaterThan(float(1.5)).and(correction.y.greaterThan(float(cellSize * 0.08))), () => {
          st.x.assign(float(1.0));
          vel.y.assign(max(vel.y, float(0.0)));
        });

        If(pos.y.lessThan(this.computeUniforms.uHalfSize), () => {
          pos.y.assign(this.computeUniforms.uHalfSize);
          If(vel.y.lessThan(float(0.0)), () => {
            vel.y.assign(float(0.0));
          });
        });

        posStorage.assign(pos);
        velStorage.assign(vel);
        angVelStorage.assign(angVel);
        stateStorage.assign(st);
      });
    });
    this.computeCollision = collisionFn().compute(count);

    const snapshotFn = Fn(() => {
      this.posSnapshotBuffer.element(instanceIndex).assign(this.posBuffer.element(instanceIndex));
    });
    this.computeSnapshotPos = snapshotFn().compute(count);
  }


  createPixelVoxelMesh () {
    if (this.geometry) this.geometry.dispose();
    if (this.videoTexture) this.videoTexture.dispose();

    this.geometry = new THREE.BoxGeometry(
      this.gridInfo.cellSize,
      this.gridInfo.cellSize,
      this.gridInfo.cellSize
    );

    const { count, cols, rows } = this.gridInfo;

    this.videoTexture = new THREE.VideoTexture(this.video);
    this.videoTexture.colorSpace = THREE.SRGBColorSpace;
    this.videoTexture.minFilter = THREE.NearestFilter;
    this.videoTexture.magFilter = THREE.NearestFilter;

    this.tslUniforms = {
      uGridDims: uniform(new THREE.Vector2(cols, rows)),
      uCubeSize: uniform(new THREE.Vector2(this.gridInfo.cellSize, this.gridInfo.cellSize)),
      uVoxelateProgress: uniform(0),
      uRippleCenter: uniform(new THREE.Vector2(0.5, 0.5)),
      uEffectSpread: uniform(this.params.effectSpread),
      uEffectDepth: uniform(this.params.effectDepth),
      uOrganicMode: uniform(this.params.organicMode ? 1 : 0),
      uUsePixelate: uniform(this.params.usePixelate ? 1 : 0),
      uUseRGBShift: uniform(this.params.useRGBShift ? 1 : 0),
      uHighlightColor: uniform(new THREE.Color(this.params.highlightColor)),
      uHighlightIntensity: uniform(this.params.highlightIntensity),
    };

    const videoTexNode = texture(this.videoTexture);

    const vUvNode = varying(vec2(0, 0), "vUv");
    const vNormalNode = varying(vec3(0, 0, 1), "vNormal");
    const vHighlightNode = varying(float(0), "vHighlightStrength");
    const vGlitchNode = varying(float(0), "vGlitchStrength");

    const randomFn = Fn(([ st ]) => {
      const d = dot(st, vec2(float(12.9898), float(78.233)));
      const s = d.sin().mul(float(43758.5453123));
      return fract(s);
    });

    const elasticOutFn = Fn(([ t, p, damp ]) => {
      const tClamped = clamp(t, float(0.0), float(1.0));
      const powTerm = float(2.0).pow(damp.mul(tClamped).mul(float(-1.0)));
      const sinTerm = tClamped.sub(p.div(float(4.0))).mul(float(2.0).mul(float(3.14159265)).div(p)).sin();
      return powTerm.mul(sinTerm).add(float(1.0));
    });

    const positionNode = Fn(() => {
      const instanceId = float(instanceIndex);
      const col = mod(instanceId, this.tslUniforms.uGridDims.x);
      const row = floor(instanceId.div(this.tslUniforms.uGridDims.x));
      const uvStep = vec2(
        float(1.0).div(this.tslUniforms.uGridDims.x),
        float(1.0).div(this.tslUniforms.uGridDims.y)
      );
      const baseUv = vec2(col, row).mul(uvStep);
      const centerUv = baseUv.add(uvStep.mul(float(0.5)));

      const gridAspect = this.tslUniforms.uGridDims.x.div(this.tslUniforms.uGridDims.y);
      const aspectVec = vec2(gridAspect, float(1.0));
      const distFromCenter = centerUv
        .mul(aspectVec)
        .sub(this.tslUniforms.uRippleCenter.mul(aspectVec))
        .length();

      const rndPhase = randomFn(vec2(instanceId, float(123.456)));
      const rndBounce = randomFn(vec2(instanceId, float(987.654)));

      const noisyDist = float(0.0).max(distFromCenter.add(rndPhase.sub(float(0.5)).mul(float(0.3))));
      const progressOrganic = clamp(
        this.tslUniforms.uVoxelateProgress.sub(noisyDist).div(this.tslUniforms.uEffectSpread),
        float(0.0),
        float(1.0)
      );

      const suppression = float(1.0).sub(smoothstep(float(0.0), float(0.05), noisyDist));
      const currentDamp = mix(float(6.0), float(2.0), suppression);

      const pVal = float(0.2).add(rndPhase.mul(float(0.2)));
      let valOrganic = elasticOutFn(progressOrganic, pVal, currentDamp);
      const bounceDiff = float(0.0).max(valOrganic.sub(float(1.0)));
      valOrganic = valOrganic.add(bounceDiff.mul(this.tslUniforms.uEffectDepth.add(rndBounce.mul(float(1.1)))));

      const highlightOrganic = step(float(0.01), bounceDiff)
        .mul(smoothstep(float(0.0), float(0.35), float(1.0).sub(progressOrganic)))
        .mul(float(0.5).add(rndPhase.mul(float(0.5))));

      const progressSmooth = smoothstep(
        distFromCenter,
        distFromCenter.add(this.tslUniforms.uEffectSpread),
        this.tslUniforms.uVoxelateProgress
      );
      const valSmoothBounce = progressSmooth.mul(float(3.14159265)).sin().mul(step(progressSmooth, float(0.99)));
      const valSmooth = progressSmooth.add(valSmoothBounce.mul(this.tslUniforms.uEffectDepth));
      const highlightSmooth = valSmoothBounce;

      const finalScaleVal = mix(valSmooth, valOrganic, this.tslUniforms.uOrganicMode);
      const vHighlight = mix(highlightSmooth, highlightOrganic, this.tslUniforms.uOrganicMode);

      const nMask = step(float(0.5), abs(normalLocal));
      const faceCoords = positionLocal.zy
        .mul(nMask.x)
        .add(positionLocal.xz.mul(nMask.y))
        .add(positionLocal.xy.mul(nMask.z));
      const localRatio = clamp(faceCoords.div(this.tslUniforms.uCubeSize.x).add(float(0.5)), float(0.0), float(1.0));
      const smoothUv = baseUv.add(localRatio.mul(uvStep));

      const effectiveProgress = mix(progressSmooth, progressOrganic, this.tslUniforms.uOrganicMode);
      const pixelPhase = smoothstep(float(0.0), float(0.9), effectiveProgress);
      const glitchIntensity = pixelPhase.mul(float(3.14159265)).sin().pow(float(0.5));

      const noiseOffset = vec2(
        randomFn(vec2(instanceId.add(pixelPhase.mul(float(100.0))), float(0.0))),
        randomFn(vec2(instanceId.add(pixelPhase.mul(float(100.0))), float(1.0)))
      ).sub(vec2(float(0.5), float(0.5)));

      const pixelateUv = mix(smoothUv, centerUv, pixelPhase).add(
        noiseOffset.mul(glitchIntensity).mul(float(0.3))
      );

      const finalUv = mix(smoothUv, pixelateUv, this.tslUniforms.uUsePixelate);
      const finalGlitch = glitchIntensity.mul(this.tslUniforms.uUseRGBShift);

      vUvNode.assign(finalUv);
      vGlitchNode.assign(finalGlitch);
      vHighlightNode.assign(vHighlight);

      const instancePos = this.posBuffer ? this.posBuffer.element(instanceIndex) : vec3(0.0);
      const instanceRot = this.rotBuffer ? this.rotBuffer.element(instanceIndex) : vec3(0.0);

      const baseDepth = float(0.05);
      const currentDepth = baseDepth.add(float(1.0).sub(baseDepth).mul(finalScaleVal));

      let scaledPos = positionLocal;
      scaledPos = vec3(scaledPos.x, scaledPos.y, scaledPos.z.mul(currentDepth));

      const rotateEulerXYZ = (v, r) => {
        const cx = cos(r.x);
        const sx = sin(r.x);
        const cy = cos(r.y);
        const sy = sin(r.y);
        const cz = cos(r.z);
        const sz = sin(r.z);

        const x1 = v.x;
        const y1 = v.y.mul(cx).sub(v.z.mul(sx));
        const z1 = v.y.mul(sx).add(v.z.mul(cx));

        const x2 = x1.mul(cy).add(z1.mul(sy));
        const y2 = y1;
        const z2 = z1.mul(cy).sub(x1.mul(sy));

        const x3 = x2.mul(cz).sub(y2.mul(sz));
        const y3 = x2.mul(sz).add(y2.mul(cz));
        const z3 = z2;

        return vec3(x3, y3, z3);
      };

      const rotatedPos = rotateEulerXYZ(scaledPos, instanceRot);
      const rotatedNormal = normalize(rotateEulerXYZ(normalLocal, instanceRot));

      const finalPos = rotatedPos.add(instancePos);
      vNormalNode.assign(rotatedNormal);

      return finalPos;

    })();

    const colorNode = Fn(() => {
      const shift = vGlitchNode.mul(float(0.075));
      const r = videoTexNode.sample(vUvNode.add(vec2(shift, float(0.0)))).r;
      const g = videoTexNode.sample(vUvNode).g;
      const b = videoTexNode.sample(vUvNode.sub(vec2(shift, float(0.0)))).b;
      const texColor = vec4(r, g, b, float(1.0));

      const LIGHT_DIR = vec3(float(0.8), float(0.85), float(1.0));
      const normLightDir = normalize(LIGHT_DIR);
      const diff = float(0.0).max(vNormalNode.dot(normLightDir));
      const ambient = vec3(float(0.95));
      const diffuse = vec3(float(0.1)).mul(diff);
      const lighting = ambient.add(diffuse);
      let finalColor = texColor.rgb.mul(lighting);
      const effectIntensity = vHighlightNode.mul(this.tslUniforms.uHighlightIntensity);
      finalColor = mix(finalColor, this.tslUniforms.uHighlightColor, effectIntensity);
      return vec4(finalColor, texColor.a);
    })();

    const material = new MeshBasicNodeMaterial();
    material.positionNode = positionNode;
    material.colorNode = colorNode;
    material.side = THREE.DoubleSide;

    if (this.mesh) {
      this.scene.remove(this.mesh);
      this.mesh.geometry.dispose();
    }
    this.mesh = new THREE.Mesh(this.geometry, material);
    this.mesh.count = count;
    this.mesh.frustumCulled = false;
    this.scene.add(this.mesh);
  }

  // ==========================================================================
  // ANIMATION LOOP
  // ==========================================================================

  async animate () {

    requestAnimationFrame(this.animate);

    const now = performance.now();
    const dt = Math.min((now - this.lastTime) / 1000, 0.05);
    this.lastTime = now;

    if (this.controls) this.controls.update();

    if (!this.isComputing && this.computeUniforms && this.computeUpdate) {
      this.isComputing = true;
      try {
        if (this.state === STATES.REVERSING) {
          const duration = Math.max(0.1, this.params.reverseDur);
          this.reverseProgressValue = Math.min(1.0, this.reverseProgressValue + dt / duration);
          const rp = this.reverseProgressValue;
          const eased = rp < 0.5 ? 2 * rp * rp : 1 - Math.pow(-2 * rp + 2, 2) / 2;
          this.computeUniforms.uReverseProgress.value = eased;
          if (this.tslUniforms?.uVoxelateProgress) {
            this.tslUniforms.uVoxelateProgress.value = this.reverseStartVoxelate * (1.0 - eased);
          }
          this.computeUniforms.uIsReversing.value = 1.0;
          await this.renderer.compute(this.computeUpdate);
          if (this.reverseProgressValue >= 1.0) {
            if (this.reverseFinalDispatched) {
              this.computeUniforms.uIsReversing.value = 0.0;
              this.changeState(STATES.DEFAULT);
            } else {
              this.reverseFinalDispatched = true;
            }
          }
        } else {
          this.computeUniforms.uIsReversing.value = 0.0;
          const gScale = Math.max(0.0, this.params.gravityScale);
          this.computeUniforms.uGravityY.value = this.settings.gravityY * gScale;
          this.computeUniforms.uBaseDamping.value = this.settings.baseDamping;
          this.computeUniforms.uDropDelay.value = Math.max(0, this.params.dropDelay);
          this.computeUniforms.uBounciness.value = THREE.MathUtils.clamp(this.params.bounciness, 0, 1);
          this.computeUniforms.uScatterRange.value = Math.max(0, this.params.scatterRange);
          this.computeUniforms.uIsAnimating.value =
            (this.state === STATES.ANIMATING || this.state === STATES.COLLAPSED) ? 1.0 : 0.0;
          this.computeUniforms.uCollisionEnabled.value = this.params.collisionEnabled ? 1.0 : 0.0;
          this.computeUniforms.uCollisionGap.value = Math.max(0, this.params.collisionGap);
          this.computeUniforms.uCollisionStiffness.value = THREE.MathUtils.clamp(this.params.collisionStiffness, 0, 1);
          this.computeUniforms.uCollisionFriction.value = Math.max(0, this.params.collisionFriction);
          this.computeUniforms.uCollisionRestitution.value = Math.max(0, this.params.collisionRestitution);

          const useCollision = this.params.collisionEnabled
            && (this.state === STATES.ANIMATING || this.state === STATES.COLLAPSED)
            && this.computeClearGrid
            && this.computeBuildGrid
            && this.computeCollision;
          let substeps = useCollision
            ? THREE.MathUtils.clamp(Math.round(this.params.collisionSubsteps), 1, 6)
            : 1;
          if (useCollision && this.state === STATES.ANIMATING) {
            substeps = Math.min(
              substeps,
              THREE.MathUtils.clamp(Math.round(this.params.collisionRippleSubsteps), 1, 6)
            );
          }
          const iterations = useCollision
            ? THREE.MathUtils.clamp(Math.round(this.params.collisionIterations), 1, 3)
            : 0;

          this.computeUniforms.uDt.value = dt / substeps;

          for (let substep = 0; substep < substeps; substep++) {
            await this.renderer.compute(this.computeUpdate);

            for (let iteration = 0; iteration < iterations; iteration++) {
              await this.renderer.compute(this.computeClearGrid);
              await this.renderer.compute(this.computeBuildGrid);
              await this.renderer.compute(this.computeCollision);
            }
          }
        }
      } catch (e) {
        console.error("computeUpdate error:", e);
      } finally {
        this.isComputing = false;
      }
    }

    if (this.renderer && this.scene && this.camera) {
      try {
        this.renderer.render(this.scene, this.camera);
      } catch (e) {}
    }
  }

  // ==========================================================================
  // STATE & SEQUENCING
  // ==========================================================================

  changeState (newState) {
    this.state = newState;
    this.refreshUIState();
  }

  handleMainAction () {
    if (this.state === STATES.COLLAPSED) {
      this.startReverseSequence();
    } else if (this.state === STATES.DEFAULT && !this.params.manualMode) {
      const u = Math.random();
      const v = Math.random();
      this.startCollapseSequence(u, v);
    }
  }

  startCollapseSequence (u, v) {
    if (this.state !== STATES.DEFAULT) return;
    gsap.killTweensOf(this.tslUniforms.uVoxelateProgress);
    if (this.tslUniforms && this.tslUniforms.uVoxelateProgress) this.tslUniforms.uVoxelateProgress.value = 0.0;

    this.changeState(STATES.ANIMATING);
    this.tslUniforms.uRippleCenter.value.set(u, v);

    const aspect = this.gridInfo.cols / this.gridInfo.rows;
    const centerX = u * aspect;
    const centerY = v;
    const corners = [
      { x: 0, y: 0 },
      { x: aspect, y: 0 },
      { x: 0, y: 1 },
      { x: aspect, y: 1 },
    ];
    const maxDist = Math.max(...corners.map((c) => Math.hypot(c.x - centerX, c.y - centerY)));
    const targetVal = maxDist + this.params.effectSpread + 0.1;

    const duration = this.params.baseDuration * targetVal;
    gsap.to(this.tslUniforms.uVoxelateProgress, {
      value: targetVal,
      duration: duration,
      ease: "none",
      onComplete: () => this.changeState(STATES.COLLAPSED),
    });
  }

  startReverseSequence () {
    if (this.state !== STATES.COLLAPSED) return;
    this.changeState(STATES.REVERSING);

    if (this.reverseTween) {
      this.reverseTween.kill();
      this.reverseTween = null;
    }

    this.reverseProgressValue = 0.0;
    this.reverseFinalDispatched = false;
    this.reverseStartVoxelate = this.tslUniforms?.uVoxelateProgress?.value ?? 0.0;
    if (this.computeUniforms?.uReverseProgress) {
      this.computeUniforms.uReverseProgress.value = 0.0;
    }
    if (this.computeUniforms?.uIsReversing) {
      this.computeUniforms.uIsReversing.value = 1.0;
    }
    if (this.computeSnapshotPos) {
      this.renderer.compute(this.computeSnapshotPos);
    }
  }

  // ==========================================================================
  // INTERACTIONS
  // ==========================================================================

  onPointerDown (event) {
    if (!this.mesh) return;
    this.updatePointer(event);
    this.raycaster.setFromCamera(this.pointer, this.camera);


    if (this.state === STATES.DEFAULT && this.params.manualMode) {
      const plane = new THREE.Plane(new THREE.Vector3(0, 0, 1), 0);
      const intersectPt = new THREE.Vector3();
      const hit = this.raycaster.ray.intersectPlane(plane, intersectPt);
      if (!hit) return;

      const { width, height, spacing, cols, rows } = this.gridInfo;
      const halfW = width * 0.5;
      const halfH = height * 0.5;

      const minX = -halfW;
      const maxX = halfW;
      const minY = this.settings.gridOffsetY - halfH;
      const maxY = this.settings.gridOffsetY + halfH;

      if (intersectPt.x < minX || intersectPt.x > maxX || intersectPt.y < minY || intersectPt.y > maxY) {
        return;
      }

      const startX = -width * 0.5 + spacing * 0.5;
      const startY = -height * 0.5 + spacing * 0.5 + this.settings.gridOffsetY;

      const col = Math.floor((intersectPt.x - startX) / spacing + 0.5);
      const row = Math.floor((intersectPt.y - startY) / spacing + 0.5);

      if (col < 0 || col >= cols || row < 0 || row >= rows) return;

      const u = (col + 0.5) / cols;
      const v = (row + 0.5) / rows;

      this.startCollapseSequence(u, v);
      return;
    }

    if (this.state === STATES.COLLAPSED && this.params.mouseBlast && this.computeUniforms) {
      const floorY = this.computeUniforms.uHalfSize ? this.computeUniforms.uHalfSize.value : 0;
      const plane = new THREE.Plane(new THREE.Vector3(0, 1, 0), -floorY);
      const intersectPt = new THREE.Vector3();
      const hit = this.raycaster.ray.intersectPlane(plane, intersectPt);
      if (!hit) return;

      this.computeUniforms.uBlastPos.value.copy(intersectPt);
      this.computeUniforms.uBlastRadius.value = this.gridInfo.width * 0.25;
      this.computeUniforms.uBlastStrength.value = this.gridInfo.width * 0.8;
      this.computeUniforms.uBlastId.value += 1.0;
      return;
    }
  }

  updatePointer (event) {
    this.pointer.x = (event.clientX / window.innerWidth) * 2 - 1;
    this.pointer.y = -(event.clientY / window.innerHeight) * 2 + 1;
  }

  // ==========================================================================
  // UTILITIES
  // ==========================================================================

  updateUniform (key, value) {
    const u = this.tslUniforms?.[ key ];
    if (u) {
      if (value && (value.isColor || value.isVector2)) u.value.copy(value);
      else u.value = value;
    }
  }


  adjustCameraPosition () {
    const vFovRad = THREE.MathUtils.degToRad(this.camera.fov);
    const distForWidth = this.gridInfo.width / this.camera.aspect / (2 * Math.tan(vFovRad / 2));
    const distForHeight = this.gridInfo.height / (2 * Math.tan(vFovRad / 2));

    const baseOffset = Math.max(distForWidth, distForHeight) / this.settings.fitMargin;

    const targetY = this.settings.gridOffsetY;
    const targetZ = baseOffset;

    this.camera.position.set(0, targetY, targetZ);
    this.camera.lookAt(0, targetY, 0);
    this.controls.target.set(0, targetY, 0);
    this.controls.update();
  }


  fadeOutLoadingScreen () {
    const overlay = document.querySelector("#loading-overlay");
    if (overlay) {
      gsap.to(overlay, {
        autoAlpha: 0,
        duration: 1.2,
        ease: "power4.inOut",
        onStart: () => this.video.play(),
        onComplete: () => (overlay.style.display = "none"),
      });
    }
  }

  refreshUIState () {
    if (!this.actionButton) return;
    const { state } = this;
    const { manualMode } = this.params;
    const isDefault = state === STATES.DEFAULT;
    const isCollapsed = state === STATES.COLLAPSED;

    this.paneFolders.grid.disabled = !isDefault;
    this.paneFolders.visual.disabled = !isDefault;
    this.paneFolders.controls.disabled = false;
    this.paneFolders.physics.disabled = !(isDefault || isCollapsed);

    const getConfig = BUTTON_STATES[ state ] || BUTTON_STATES[ STATES.LOADING ];
    const { title, disabled } = getConfig(manualMode);
    this.actionButton.title = title;
    this.actionButton.disabled = disabled;
  }

  onWindowResize () {
    this.camera.aspect = window.innerWidth / window.innerHeight;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(window.innerWidth, window.innerHeight);
    this.rebuildVoxels();
  }
}

window.addEventListener("load", () => new PixelVoxelDrop());
