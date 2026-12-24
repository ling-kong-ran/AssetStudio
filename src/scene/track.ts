import { Quaternion, Vector3 } from "three";
import type { CameraTrack, Pose } from "../types";

/** The camera of one frame as a place and what it looks at. */
export function poseAt(track: CameraTrack, frame: number): Pose {
  const position = new Vector3().fromArray(track.position, frame * 3);
  const target = new Vector3(0, 0, -track.focus[frame]).applyQuaternion(new Quaternion().fromArray(track.rotation, frame * 4)).add(position);
  return rounded({ position: position.toArray(), target: target.toArray() });
}

/** Millimetres are exact enough for a place that a person reads. */
export function rounded<P extends Pose>(pose: P): P {
  const plain = (at: Pose["position"]) => at.map((v) => Number(v.toFixed(3))) as Pose["position"];
  return { ...pose, position: plain(pose.position), target: plain(pose.target) };
}
