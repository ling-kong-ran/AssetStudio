/** Scene-space position of the animated fixture, in metres. */
export function previewAnchorAt(frame: number) {
  const phase = (frame / 120) * Math.PI * 2;
  return {
    x: Math.sin(phase) * 2.15,
    y: 0.55 + Math.sin(phase * 2) * 0.18,
    z: Math.cos(phase) * 0.92 - 1.35,
  };
}
