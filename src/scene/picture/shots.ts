import type * as THREE from "three";
import type { CameraTrack, Shot } from "../../types";
import { SENSOR } from "../lens";
import type { Lens } from "./finish";

/** The camera of one frame of a scene. */
export interface ShotCamera {
  position: readonly number[];
  /** A quaternion [x, y, z, w] that looks along -z. */
  rotation: readonly number[];
  /** Degrees from the lower to the upper edge of the picture. */
  fov: number;
  lens: Lens;
}

export function cameraAt(track: CameraTrack, shots: readonly Shot[], frame: number): ShotCamera {
  const at = Math.min(track.frames - 1, Math.max(0, Math.round(frame)));
  const seen = track.shots.find(({ from, to }) => at >= from && at <= to);
  const { sensor = SENSOR } = shots.find(({ id }) => id === seen?.id)?.lens ?? {};
  return {
    position: track.position.slice(at * 3, at * 3 + 3), rotation: track.rotation.slice(at * 4, at * 4 + 4), fov: track.fov[at],
    lens: { focus: track.focus[at], fStop: seen?.fStop ?? null, sensor },
  };
}

/** Nearest and farthest thing that is drawn: near enough for a lens close to small things, far enough for a landscape. */
export const clipOf = (focus: number) => ({ near: Math.min(0.1, Math.max(0.005, focus / 100)), far: 4000 });

export function putCamera(camera: THREE.PerspectiveCamera, shot: ShotCamera) {
  camera.position.fromArray(shot.position);
  camera.quaternion.fromArray(shot.rotation);
  Object.assign(camera, { fov: shot.fov, ...clipOf(shot.lens.focus) });
  camera.updateProjectionMatrix();
  camera.updateMatrixWorld();
}
