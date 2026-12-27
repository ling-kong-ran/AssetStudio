"""What the solver of a graphics card would hand over, made up by a test."""

import numpy as np

from core_daemon.vfx import gas


def recorded(run, value, second=None, flow=None):
    """`value` and `second`: a picture [z, y, x] that stays the same, or one for each. `flow`: m/s, the same everywhere, or [picture, z, y, x, 3]."""
    count = run["physics"]["frames"] + run["physics"]["overlap"]
    x, y, z = run["grid"]

    def all_of(taken):
        return None if taken is None else np.broadcast_to(np.asarray(taken, "<u2"), (count, z, y, x)).copy()

    way = np.broadcast_to(np.asarray((0, 0, 0) if flow is None else flow, "<f4"), (count, z // 2, y // 2, x // 2, 3)).copy()
    return gas.Recording(all_of(value), all_of(second), way)
