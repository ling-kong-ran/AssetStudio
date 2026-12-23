// WebGPU gas solver and lit-flipbook bake.
export { openDevice, Kernels, KERNELS, SimError, readTexture } from "./gpu";
export { GasSolver } from "./solver";
export { FlipbookBaker, type RawFrame } from "./bake";
export { pack, verify, layout, type Atlases, type Sidecar } from "./pack";
export { shade, shadeStrip, blackbody } from "./shade";
export { encodePng } from "./png";
export { PRESETS, gridOf, packParams, SIGMA, LIFT, type Preset } from "./params";
export { runPreset, type RunOptions, type FrameStats } from "./run";
export { recordGas, type GasJob } from "./recording";
