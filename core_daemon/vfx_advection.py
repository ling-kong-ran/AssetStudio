"""Bounded, seekable particle simulation in design radii. See src/vfxAdvection.ts.

Each particle has its own age. Integrate from birth so that seeking or dropping
frames cannot change trajectories. Birth and death are invisible at a loop seam.
"""

from math import atan2, cos, exp, floor, hypot, sin, sqrt, tau

from .vfx_motion import CATALOG, ease

DEFAULTS = CATALOG["emitter"]
LIMITS = CATALOG["emitterLimits"]


def validate(emitter):
    def scalar(value, low, high):
        if type(value) not in (int, float) or not low <= value <= high:
            raise ValueError(f"发射器参数须在 {low} 至 {high} 之间")

    def vector(value, limit):
        if not isinstance(value, list) or len(value) != 3:
            raise ValueError("发射器需要三维向量")
        for v in value:
            scalar(v, -limit, limit)

    if not isinstance(emitter, dict) or emitter.keys() - DEFAULTS.keys():
        raise ValueError("未知发射器参数")
    if type(emitter.get("contain", False)) is not bool:
        raise ValueError("发射器范围开关无效")
    if "followStream" in emitter and (not isinstance(emitter["followStream"], str)
                                      or emitter["followStream"] not in {f"form{i}" for i in range(10)}):
        raise ValueError("发射器参数无效")
    if emitter.get("mode", "flow") not in ("flow", "burst", "trail"):
        raise ValueError("未知发射模式")
    if type(emitter.get("maxBounces", 4)) is not int:
        raise ValueError("最大反弹次数须为整数")
    path = emitter.get("path", DEFAULTS["path"])
    if not isinstance(path, list) or not 1 <= len(path) <= 8:
        raise ValueError("发射曲线需要 1 至 8 个控制点")
    for point in path:
        vector(point, 4)
    for key, limit in [("velocity", 8), ("acceleration", 24)]:
        if key in emitter:
            vector(emitter[key], limit)
    for key, bounds in LIMITS.items():
        if key in emitter:
            scalar(emitter[key], *bounds)


def guide(points, u, closed):
    """Catmull-Rom interpolation. Open guides include both authored endpoints."""
    n = len(points)
    if n == 1:
        return points[0]
    q = (u % 1) * n if closed else max(0, min(u, 1)) * (n - 1)
    i = floor(q)
    t = q - i
    points4 = [
        points[k % n if closed else max(0, min(n - 1, k))] for k in range(i - 1, i + 3)
    ]
    return [
        b
        + 0.5
        * t
        * (c - a + t * (2 * a - 5 * b + 4 * c - d + t * (3 * (b - c) + d - a)))
        for a, b, c, d in zip(*points4)
    ]


def integrate(position, velocity, field, duration, seed):
    """Midpoint force sample, split exponential drag and exact planar rotation.

    The spatial acceleration has zero divergence. Each component is independent
    of its own axis. The field is shared, not independent noise on each path.
    """
    x, y, z = position
    vx, vy, vz = velocity
    ax, ay, az = field["acceleration"]
    jitter, bounce = field["turbulence"], field["bounce"]
    # Always solve the same 30 Hz intervals. A fractional seek only samples
    # part of the last interval; it never moves the earlier collision times.
    steps = int(duration * 30 + 0.999999999)
    dt = 1 / 30
    rebounds = 0
    resting = False
    decay = exp(-field["drag"] * dt * 0.5)
    angle = field["swirl"] * dt * 0.5
    c, s = cos(angle) * decay, sin(angle) * decay
    phase = tau * ((seed * 0.61803398875) % 1)
    for step in range(steps):
        u, v, w = c * vx - s * vz, decay * vy, s * vx + c * vz
        u += ax * dt
        v += ay * dt
        w += az * dt
        if jitter:
            a, b, h = (
                5 * (x + vx * dt * 0.5),
                5 * (y + vy * dt * 0.5),
                5 * (z + vz * dt * 0.5),
            )
            q = phase + (step + 0.5) * dt * 2.6
            u += jitter * dt * (sin(b - q) + 0.47 * cos(2.3 * h + q))
            v += jitter * dt * (sin(h + q) + 0.47 * cos(2.3 * a - q))
            w += jitter * dt * (sin(a - q) + 0.47 * cos(2.3 * b + q))
        nx, ny, nz = c * u - s * w, decay * v, s * u + c * w
        span = min(dt, duration - step * dt)
        if span < dt:
            f = span / dt
            nx, ny, nz = vx + f * (nx - vx), vy + f * (ny - vy), vz + f * (nz - vz)
        x += (vx + nx) * span * 0.5
        z += (vz + nz) * span * 0.5
        vx, vz = nx, nz
        if resting:
            continue
        end_y = y + (vy + ny) * span * 0.5
        if end_y > 1e-12 or ny > 0:
            y, vy = max(0, end_y), ny
            continue
        # Solve the substep's quadratic for the descending contact. Reflect
        # only the speed at that instant, then advance the remaining fraction.
        gravity = (ny - vy) / span
        impact = sqrt(max(0, vy * vy - 2 * gravity * y))
        hit = (
            2 * y / max(1e-12, impact - vy)
            if vy <= 0
            else (vy + impact) / max(1e-12, -gravity)
        )
        after = max(0, span - hit)
        lift = impact * bounce
        vx, vz = vx * 0.81, vz * 0.81
        if rebounds >= field["maxBounces"] or lift < max(0.03, -gravity * dt * 0.55):
            y = vy = 0
            resting = True
        else:
            rebounds += 1
            y = max(0, after * (lift + 0.5 * gravity * after))
            vy = lift + gravity * after
    return x, y, z, vx, vy, vz


def pose(layer, d, i, n, t, phase, spin, size, lift, event_phase):
    source = layer.get("emitter", {})
    mode = source.get("mode", "flow")
    trail = mode == "trail"
    field = {**DEFAULTS, **(CATALOG["trailDefaults"] if trail else {}), **source}
    seed = d["seed"] + int(layer["id"][4:]) * 907
    # Low-discrepancy birth phases remain unchanged when count keys add particles.
    j = (seed * 0.41421356237 + i * 0.754877666) % 1
    r = (seed * 0.732050808 + i * 0.569840291) % 1
    b = (seed * 0.382 + i * 0.438579021) % 1
    u = i / max(1, n - 1)
    angle = tau * ((seed * 0.61803398875 + i * 0.38196601125) % 1)
    gain = 1
    if mode == "burst":
        event = d.get("event", 0) / d["frames"]
        age = (phase - event_phase) / (1 - event)
        age = (age - 0.055 * j) / (0.76 + 0.24 * r)
        gain = 1 - ease(0.89, 1, t)
        if t < event or age <= 0 or age >= 1:
            return (0,) * 7
    elif trail:
        age = u
        u = phase - field["lag"] * age
        if not d["loop"]:
            gain = ease(0, 0.05, u) * (1 - ease(1, 1.05, u))
    else:
        age = (phase + j) % 1
    if not trail:
        gain *= ease(0, 0.045, age)
    gain *= (1 - ease(0.56, 1, age)) ** 0.6
    x, y, z = guide(field["path"], u, trail and d["loop"])
    start = x, max(0, y), z
    if layer["layout"] == "radial":
        angle, radius = tau * i / n, field["radius"]
    else:
        radius = field["radius"] * sqrt(b)
    if trail:
        radius *= age
    x += radius * cos(angle)
    z += radius * sin(angle)
    vx, vy, vz = field["velocity"]
    spread = field["spread"] * (0.52 + 0.72 * r)
    up = 2 * b - 1
    horizontal = spread * sqrt(1 - up * up)
    vx += horizontal * cos(angle)
    vy += up * spread
    vz += horizontal * sin(angle)
    x, y, z, vx, vy, vz = integrate(
        (x, max(0, y), z), (vx, vy, vz), field, age * field["life"], seed
    )
    fit = field["fit"]
    if field["contain"]:
        # Limit displacement *from the guide*, preserving its shape and the
        # relationship between different layers emitted along the same path.
        a, b0, c = start
        dx, dy, dz = x - a, y - b0, z - c
        remaining = max(1e-6, 1 / (fit * fit) - a * a - c * c)
        dot = a * dx + c * dz
        radial = (dot + sqrt(dot * dot + remaining * (dx * dx + dz * dz))) / remaining
        if radial > 0.75:
            # Smooth transition to the domain boundary with no hard stops.
            k = (1 - 0.25 * exp(-4 * (radial - 0.75))) / radial
            x, z = a + k * dx, c + k * dz
            vx, vz = k * vx, k * vz
        # A ceiling constrains ascent only. The ground stays at zero even if
        # a particle hits the radial boundary before it starts descending.
        headroom = max(1e-6, 1.78 / fit - b0)
        if dy > 0.75 * headroom:
            slope = exp(-4 * (dy / headroom - 0.75))
            y = b0 + headroom * (1 - 0.25 * slope)
            vy *= slope
    if trail:
        ahead = guide(field["path"], u + 0.001, d["loop"])
        previous = guide(field["path"], u - 0.001, d["loop"])
        # The trail particles sample successively older birth points. The
        # forward tangent is the path derivative minus displacement per lag.
        lag = max(0.01, field["lag"])
        vx = (ahead[0] - previous[0]) * 500 - vx * field["life"] / lag
        vy = (ahead[1] - previous[1]) * 500 - vy * field["life"] / lag
        vz = (ahead[2] - previous[2]) * 500 - vz * field["life"] / lag
    width = size * (0.58 + 0.64 * r)
    stretch = field["stretch"]
    if trail and n > 1:
        # A long chord cuts through bends. Limit overlap to neighbouring knots.
        stretch = min(stretch, 1.65 * field["lag"] / (n - 1))
    length = width + min(2, hypot(vx, vy, vz) * stretch * fit)
    azimuth = atan2(-vz, vx) if abs(vx) + abs(vz) > 1e-9 else 0
    heading = (
        spin - atan2(hypot(vx, vz), vy) if abs(vx) + abs(vy) + abs(vz) > 1e-9 else spin
    )
    return (
        x * fit,
        y * fit + lift,
        z * fit,
        heading,
        width * gain,
        length * gain,
        azimuth,
    )
