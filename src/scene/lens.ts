/** Height of a full frame. A lens is given as if in front of it unless a shot says otherwise. */
export const SENSOR = 24;

/** The angle from the lower to the upper edge of the picture, in degrees. */
export const fovOf = (mm: number, sensor = SENSOR) => (2 * Math.atan(sensor / 2 / mm) * 180) / Math.PI;
export const mmOf = (fov: number, sensor = SENSOR) => sensor / 2 / Math.tan((fov * Math.PI) / 360);
