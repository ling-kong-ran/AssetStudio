"""Choose a local ray tracer. Keep CPU-only installs and cancellation intact."""

from __future__ import annotations

import importlib.util
import logging
import os
import subprocess
import threading
import time

logger = logging.getLogger(__name__)
_lock = threading.Lock()
_probe = None
_device = None
_unavailable = False


def requested(side):
    mode = os.environ.get("ASSET_STUDIO_BAKE_BACKEND", "auto").strip().lower()
    if mode not in ("auto", "cpu", "cuda"):
        raise ValueError("ASSET_STUDIO_BAKE_BACKEND must be auto, cpu or cuda")
    if mode == "cpu" or (mode == "auto" and (side < 512 or _unavailable)):
        return "cpu"
    if mode == "auto" and importlib.util.find_spec("warp") is None:
        return "cpu"
    return "cuda"


def _get_device():
    global _device, _unavailable
    if _device is not None:
        return _device
    if _unavailable:
        return None
    try:
        import warp as wp

        wp.config.log_level = wp.LOG_WARNING
        wp.init()
        devices = wp.get_cuda_devices()
        if devices:
            _device = devices[0]
            return _device
    except Exception:
        logger.info("CUDA projection not available", exc_info=True)
    _unavailable = True
    return None


def _free_bytes(device):
    # Windows can report the whole adapter as free via the CUDA driver
    # when other applications have resident allocations. Cross-check with
    # the adapter telemetry, queried at most once a second.
    import warp as wp

    # A queued bake may run on a different thread from device discovery.
    # Driver free-memory queries require a current context on that thread.
    windows = os.name == "nt"
    # Context creation itself reserves memory. A busy adapter can disappear
    # between telemetry and activation. Defer this batch, not future batches.
    free = nvidia_free_bytes() if windows else None
    if free is not None and free < 512 * 1024**2:
        return 0
    try:
        with wp.ScopedDevice(device):
            available = int(device.free_memory)
    except (RuntimeError, MemoryError):
        logger.info("CUDA memory probe could not acquire a context", exc_info=True)
        return 0
    return available if free is None else min(available, free)


def nvidia_free_bytes():
    """Read only free memory. No Warp dependency for the separate Cycles process."""
    global _probe
    now = time.monotonic()
    if _probe is None or now - _probe[0] > 1.0:
        try:
            result = subprocess.run(
                ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                timeout=2,
                check=True,
            )
            # Taking the minimum is conservative when CUDA_VISIBLE_DEVICES
            # restricts the device list or changes its enumeration order.
            free = min(int(x) for x in result.stdout.splitlines()) * 1024**2
        except (OSError, ValueError, subprocess.SubprocessError):
            free = 0
        _probe = (now, free)
    return _probe[1]


def render_device(size_bytes, *, resolution=512, samples=24):
    requested = os.environ.get("ASSET_STUDIO_RENDER_BACKEND", "auto").strip().lower()
    if requested not in ("auto", "cpu", "optix", "cuda", "hip", "metal", "oneapi"):
        raise ValueError("unknown ASSET_STUDIO_RENDER_BACKEND")
    if requested == "cpu" or requested in ("metal", "hip", "oneapi"):
        return requested
    # For small, independent previews the cost of loading kernels and
    # uploading the scene can exceed the entire CPU render.
    if requested == "auto" and resolution**2 * samples < 32 * 1024**2:
        return "cpu"
    if nvidia_free_bytes() < (3 << 30) + 6 * size_bytes:
        return "cpu"
    return requested


def _cuda(high, low, uv, side, samples, check, correspondence, source_uv):
    device = _get_device()
    if device is None:
        return None, "unavailable"
    # The kernel only keeps one chunk (<=262144 texels) on the card.
    # Include BVH, triangle streams, staging buffers and leave a reserve.
    required = 512 * 1024**2 + (len(high.faces) + len(low.faces)) * 768
    if _free_bytes(device) < required:
        return None, "memory"
    import warp as wp

    from . import warp_projection

    with wp.ScopedDevice(device):
        return warp_projection.sample(high, low, uv, side, samples, check, correspondence, source_uv, device), None


def _attempt(check, compute):
    # Share one device across projection and all assembled surface fields.
    # A cancelled job must never be restarted as an expensive CPU bake.
    while not _lock.acquire(timeout=0.15):
        check()
    try:
        check()
        cancelled = False

        def interruptible():
            nonlocal cancelled
            try:
                check()
            except BaseException:
                cancelled = True
                raise

        try:
            return compute(interruptible)
        except Exception as exc:
            if cancelled:
                raise
            logger.warning("CUDA ray queries failed. Retrying on CPU.", exc_info=True)
            return None, type(exc).__name__
    finally:
        _lock.release()


def layer_fields(triangles, points, normals, indices, scale, samples, check):
    if requested(512 if len(indices) >= 32768 else 0) != "cuda":
        return None

    def run(interruptible):
        device = _get_device()
        if device is None:
            return None, "unavailable"
        # Includes leaf/index buffers, both BVH construction buffers, ray
        # chunks and a separate reserve for existing interactive GPU work.
        if _free_bytes(device) < (512 << 20) + len(triangles) * 512:
            return None, "memory"
        import warp as wp

        from . import warp_projection

        with wp.ScopedDevice(device):
            result = warp_projection.layer_fields(
                triangles, points, normals, indices, scale, samples, interruptible, device
            )
            return result, None

    return _attempt(check, run)[0]


def sample(cpu, high, low, uv, side, samples, check, correspondence, source_uv):
    reason = None
    # The GPU table has one source index per destination shell. A change
    # of mitre grouping needs an explicit set of triangle ranges on CPU.
    if correspondence is not None and any(isinstance(group, tuple) for group in correspondence[0]):
        reason = "multiple shell sources"
    elif requested(side) == "cuda":
        result, reason = _attempt(
            check, lambda stop: _cuda(high, low, uv, side, samples, stop, correspondence, source_uv)
        )
        if result is not None:
            return result
    check()
    result = cpu(high, low, uv, side, samples, check, correspondence, source_uv)
    result[2]["backend"] = "cpu"
    if reason:
        result[2]["cudaFallback"] = reason
    return result
