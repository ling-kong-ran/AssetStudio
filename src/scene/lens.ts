/** Height of a full frame. A lens is given as if in front of it unless a shot says otherwise. */
export const SENSOR = 24;

/** The lens for an angle from the lower to the upper edge of the picture, in degrees. */
export const mmOf = (fov: number, sensor = SENSOR) => sensor / 2 / Math.tan((fov * Math.PI) / 360);
