# Pixel-Voxel-Drop — GPU Physics Edition


![Image Title](cover.jpg)

[Demo](https://app.1kkaku.com/pixel-voxel-drop-gpu-physics/)

A video plane dissolves into voxels through a ripple, falls, piles up, and restores.
This edition replaces the Rapier rigid-body simulation of the original
[Pixel-Voxel-Drop](https://tympanus.net/codrops/2026/01/05/how-to-create-a-pixel-to-voxel-video-drop-effect-with-three-js-and-rapier/)
with GPU physics: up to about one million voxels, each colliding with its
neighbours as an individual body, computed entirely in WebGPU compute shaders
(Three.js TSL).


## Installation

Install dependencies:

```
npm install
```

Local server:

```
npm run dev
```

Build:

```
npm run build
```

## How it works

- Each voxel holds position, velocity, rotation and angular velocity in GPU
  storage buffers (structure of arrays). The CPU never touches individual voxels.
- Gravity, damping, air flutter, floor bounce and the click blast integrate
  every voxel on the GPU.
- Collision is position-based (PBD-style): a spatial hash finds neighbours,
  and each voxel measures overlap by the cube's support extent along the
  centre line — accounting for rotation, not a sphere proxy — then pushes
  itself out, cancels approaching velocity, and applies friction and a small
  torque. Stopped voxels keep solving every substep; that continuous pushing
  is what makes the pile pack densely.
- This is not a rigid-body engine: there are no colliders, contact manifolds
  or force balance. Exact rigid-body physics (XPBD) tops out around tens of
  thousands of rotating cubes on a typical PC; this trades exactness for
  count, keeping each voxel readable as an individual among a million.

## Controls (Tweakpane)

### Box
- **Column** — voxels across. Rows follow the video aspect ratio.
  Opens at Column 1000 (562,500 voxels at 16:9); raise it toward 1350
  for a million.
- **Space** — spacing between voxels (1.0 = touching). Wider spacing makes
  the sheet airier and the pile looser.
- **Count** — total voxels (Column × rows). At 16:9, Column 1350 gives
  1,024,650 voxels. This is the real number of simulated and drawn voxels.

### Visual
- **Duration** — seconds for the ripple to cross the plane and voxelise it.
- **Organic** — elastic, bouncing voxelisation instead of the smooth sweep.
- **Pixelate** — pixelate the video texture as the ripple passes.
- **RGBShift** — RGB channel shift (glitch) along the ripple front.
- **Spread** — width of the ripple front; how gradually voxels turn.
- **Depth** — how far voxels push out toward the camera while turning.
- **Color / ColorInt** — highlight colour blended in at the ripple front,
  and its intensity (0 = off).

### Physics
- **DropDelay** — delay before a voxel starts falling after the ripple hits it.
- **Gravity** — gravity strength.
- **Bounciness** — floor bounce.
- **ScatterRange** — how widely voxels scatter when they drop.
- **ReverseDur** — seconds for the restoration. Under heavy load the
  restoration slows down instead of skipping its stagger.

### Collision
- **Collision** — toggle voxel-vs-voxel collision. Off = plain particles.
- **ColSubsteps** — how many times per frame the fall-and-collide step
  repeats. More = less interpenetration, heavier. Default 2.
- **ColRippleSteps** — substep cap during the ripple, the heaviest phase.
  Default 1; full ColSubsteps resume after collapse so the pile repacks.
- **ColIter** — extra collision-only iterations per substep. Default 1.
- **ColGap** — gap kept between voxels, as a fraction of the voxel edge.
- **ColStiff** — how strongly overlap is pushed out.
- **ColFriction** — tangential friction between voxels.
- **ColBounce** — bounce between voxels.

### Controls
- **Manual** — click on the plane to voxelise by hand instead of the
  automatic ripple.
- **MouseBlast** — click blast after collapse, on/off.


## Performance notes

About one million voxels is heavy by design. Lower Column if your GPU
struggles; raise ColSubsteps when the count is lower for denser packing.

Requires a browser with WebGPU (recent Chrome / Edge, Safari 26+).


## Credits

- Shibuya Crossing Video from [pexels.com](https://www.pexels.com/video/timelapse-of-shibuya-crossing-in-tokyo-at-night-32173699/)

## Misc

- Follow 1kkaku / Junichi Kasahara: [X](https://x.com/1kkaku0608), [Instagram](https://www.instagram.com/kasahara_junichi_1kkaku/)

## License

- [MIT](LICENSE)
