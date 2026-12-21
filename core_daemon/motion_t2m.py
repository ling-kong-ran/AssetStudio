"""Pluggable Text-to-Motion (T2M) adapter protocol and provider registry.

Supports explicit dispatch across:
- ``agent_ik``: LLM motion keyframe planner + procedural FK/IK GLB compiler.
- ``local_neural``: local neural T2M adapter (e.g. HY-Motion / MoMask) via
  ``ASSET_STUDIO_LOCAL_T2M_DIR`` or ``ASSET_STUDIO_LOCAL_T2M_CMD``.
- ``cloud_api``: external HTTP T2M API endpoint via ``ASSET_STUDIO_T2M_ENDPOINT``.

Strict rules (per AGENTS.md):
- Never select or override providers by guessing words in the prompt.
- Never silently fall back to another provider or auto-retry failed cloud API requests
  (prevents hidden degraded output and duplicate billing).
"""
from __future__ import annotations

import base64
from dataclasses import dataclass, field
import importlib.util
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
from typing import Any, Literal, Protocol

import httpx
import numpy as np

from .i18n import tr
from .store import Store

RootMotionMode = Literal["world", "in_place"]


class T2MProviderError(RuntimeError):
    """Explicit provider failure (carries HTTP status and provider id; no fallback)."""

    def __init__(self, message: str, *, provider: str, status_code: int = 503, detail: str = ""):
        super().__init__(message)
        self.provider = provider
        self.status_code = status_code
        self.detail = detail or message


@dataclass
class T2MRequest:
    prompt: str
    duration: float | None = None
    fps: float = 30.0
    seed: int | None = None
    root_motion_mode: RootMotionMode = "world"
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class T2MResult:
    glb_bytes: bytes
    name: str
    provider: str
    metadata: dict[str, Any] = field(default_factory=dict)
    skeleton_standard: str | None = None
    motion_category: str | None = None


class TextToMotionAdapter(Protocol):
    id: str
    label: str

    def status(self, store: Store | None = None) -> tuple[bool, str]:
        ...

    def generate(self, req: T2MRequest, *, store: Store | None = None) -> T2MResult:
        ...


def _compile_structured_motion_payload(
    payload: dict[str, Any],
    *,
    provider: str,
    fallback_name: str,
    root_motion_mode: RootMotionMode,
) -> tuple[bytes, str, dict[str, Any]]:
    """Compile a canonical or SMPL motion payload into GLB 2.0 + kinematics report."""
    from . import motion_engine, motion_mocap, motion_quality, planner

    raw_name = str(payload.get("name") or fallback_name).strip() or fallback_name
    clip_name = planner.sanitize_name(raw_name, fallback_name, max_len=60)

    if isinstance(payload.get("glbBase64"), str) and payload["glbBase64"].strip():
        try:
            glb = base64.b64decode(payload["glbBase64"], validate=True)
        except Exception as exc:
            raise T2MProviderError(
                "T2M response contained invalid glbBase64 payload",
                provider=provider,
                status_code=502,
                detail=str(exc),
            ) from exc
        if len(glb) < 20 or glb[:4] != b"glTF":
            raise T2MProviderError(
                "T2M glbBase64 payload is not a valid GLB 2.0 binary",
                provider=provider,
                status_code=502,
            )
        std = str(payload.get("skeletonStandard") or "").strip() or None
        meta: dict[str, Any] = {"skeletonStandard": std}
        if std is not None:
            meta["kinematics"] = motion_quality.evaluate_glb_kinematics(glb, skeleton_standard=std)
        return glb, clip_name, meta

    if "global_orient" in payload and "body_pose" in payload:
        fps = float(payload.get("fps", 30.0))
        times = payload.get("times")
        if times is None:
            n = len(payload["global_orient"])
            times = np.arange(n, dtype=np.float64) / max(fps, 1.0)
        res = motion_mocap.smpl_to_canonical_frames(
            times,
            np.asarray(payload["global_orient"], dtype=np.float64),
            np.asarray(payload["body_pose"], dtype=np.float64),
            np.asarray(payload["transl"], dtype=np.float64) if "transl" in payload else None,
            source_fps=fps,
            rot_format=str(payload.get("rot_format", "axis_angle")),  # type: ignore[arg-type]
            up_axis=str(payload.get("up_axis", "y")),  # type: ignore[arg-type]
            engine=provider,
        )
        t_arr = np.asarray(res.times, dtype=np.float64)
        n = len(t_arr)
        quats = {
            j: np.asarray(
                [
                    (f[j] if (f is not None and f.get(j) is not None) else np.array([0.0, 0.0, 0.0, 1.0]))
                    for f in res.frames
                ],
                dtype=np.float64,
            )
            for j in motion_engine.JOINT_ORDER
        }
        roots = (
            res.world_root_positions.copy()
            if res.world_root_positions is not None
            else np.tile(motion_engine._HIPS_REST, (n, 1))
        )
    elif isinstance(payload.get("quats"), dict) and "times" in payload:
        t_arr = np.asarray(payload["times"], dtype=np.float64).reshape(-1)
        n = len(t_arr)
        if n < 2:
            raise T2MProviderError(
                "T2M response must contain at least 2 keyframes",
                provider=provider,
                status_code=502,
            )
        q_raw = payload["quats"]
        quats = {}
        for j in motion_engine.JOINT_ORDER:
            if j in q_raw:
                arr = np.asarray(q_raw[j], dtype=np.float64).reshape(n, 4)
                norms = np.linalg.norm(arr, axis=1, keepdims=True)
                arr = np.where(norms > 1e-8, arr / np.maximum(norms, 1e-8), np.array([0.0, 0.0, 0.0, 1.0]))
                quats[j] = arr
            else:
                quats[j] = np.tile(np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64), (n, 1))
        if "roots" in payload and payload["roots"] is not None:
            roots = np.asarray(payload["roots"], dtype=np.float64).reshape(n, 3)
        else:
            roots = np.tile(motion_engine._HIPS_REST, (n, 1))
    else:
        raise T2MProviderError(
            "T2M response must return GLB bytes, glbBase64, SMPL arrays, or canonical (times, roots, quats)",
            provider=provider,
            status_code=502,
        )

    if root_motion_mode == "in_place" and len(roots) > 0:
        roots[:, 0] = roots[0, 0]
        roots[:, 2] = roots[0, 2]

    kin = motion_quality.evaluate_kinematics(t_arr, roots, quats)
    quality = {
        "version": motion_quality.SOURCE_VERSION,
        "engine": provider,
        "correction": "world-metric" if root_motion_mode == "world" else "in-place",
        "kinematics": kin,
    }
    glb = motion_engine._build_glb(clip_name, t_arr, roots, quats, quality=quality)
    return glb, clip_name, {"kinematics": kin, "skeletonStandard": "assetstudio_engine"}


class AgentIKAdapter:
    """Default structured planner + FK/IK GLB compiler."""

    id = "agent_ik"
    label = "Agent IK 关键帧编排"

    def status(self, store: Store | None = None) -> tuple[bool, str]:
        _ = store
        return True, tr("已就绪")

    def generate(self, req: T2MRequest, *, store: Store | None = None) -> T2MResult:
        from . import motion_engine, motion_quality, planner

        prompt = planner.validate_prompt(req.prompt)
        plan = planner.plan_motion(prompt, joints=planner.get_humanoid_joints(), store=store)
        if req.duration is not None and req.duration > 0:
            plan = {**plan, "duration": float(req.duration)}
        if req.fps and req.fps > 0:
            plan = {**plan, "fps": float(req.fps)}
        glb = motion_engine.text_motion_glb(plan)
        kin = motion_quality.evaluate_glb_kinematics(glb, skeleton_standard="assetstudio_engine")
        raw_cat = plan.get("motionCategory") or plan.get("category")
        motion_cat = str(raw_cat).strip() if isinstance(raw_cat, str) and raw_cat.strip() else None
        return T2MResult(
            glb_bytes=glb,
            name=str(plan.get("name") or "agent_ik_motion"),
            provider=self.id,
            metadata={"plan": plan, "kinematics": kin},
            skeleton_standard="assetstudio_engine",
            motion_category=motion_cat,
        )


class LocalNeuralT2MAdapter:
    """Local neural T2M inference adapter (HY-Motion / MoMask / compatible CLI)."""

    id = "local_neural"
    label = "本地神经网络 T2M (MoMask / HY-Motion)"

    def _resolve_command(self) -> tuple[list[str] | None, str]:
        cmd_env = (os.environ.get("ASSET_STUDIO_LOCAL_T2M_CMD") or "").strip()
        if cmd_env:
            return shlex.split(cmd_env, posix=(os.name != "nt")), tr("已就绪")

        local_dir_raw = (os.environ.get("ASSET_STUDIO_LOCAL_T2M_DIR") or "").strip()
        has_torch = importlib.util.find_spec("torch") is not None
        if local_dir_raw and Path(local_dir_raw).is_dir():
            local_dir = Path(local_dir_raw)
            manifest = local_dir / "adapter.json"
            if manifest.is_file():
                try:
                    cfg = json.loads(manifest.read_text(encoding="utf-8"))
                    cmd = cfg.get("command")
                    if isinstance(cmd, list) and cmd and all(isinstance(x, str) for x in cmd):
                        resolved = [
                            str((local_dir / tok).resolve()) if tok.startswith("./") else tok
                            for tok in cmd
                        ]
                        return resolved, tr("已就绪")
                except (ValueError, OSError) as exc:
                    return None, f"Invalid local T2M adapter.json: {exc}"
            infer_py = local_dir / "infer.py"
            py_exe = (os.environ.get("ASSET_STUDIO_LOCAL_T2M_PYTHON") or "").strip() or sys.executable
            if has_torch or bool(os.environ.get("ASSET_STUDIO_LOCAL_T2M_PYTHON")):
                if infer_py.is_file():
                    return [py_exe, str(infer_py)], tr("已就绪")
                return None, tr("本地 T2M 目录缺少 infer.py 或 adapter.json")

        if not has_torch:
            return None, tr("未检测到 PyTorch")
        return None, tr("未配置本地 MoMask / HY-Motion 权重目录 (ASSET_STUDIO_LOCAL_T2M_DIR)")

    def status(self, store: Store | None = None) -> tuple[bool, str]:
        _ = store
        cmd, reason = self._resolve_command()
        return (cmd is not None), reason

    def generate(self, req: T2MRequest, *, store: Store | None = None) -> T2MResult:
        _ = store
        from . import motion_quality, planner

        cmd, reason = self._resolve_command()
        if cmd is None:
            raise T2MProviderError(reason, provider=self.id, status_code=503)

        prompt = planner.validate_prompt(req.prompt)
        timeout_s = float(os.environ.get("ASSET_STUDIO_LOCAL_T2M_TIMEOUT") or "180")
        with tempfile.TemporaryDirectory(prefix="as_local_t2m_") as tmp_str:
            tmp = Path(tmp_str)
            req_path = tmp / "request.json"
            out_path = tmp / "motion_out.glb"
            req_payload = {
                "prompt": prompt,
                "duration": req.duration,
                "fps": float(req.fps),
                "seed": req.seed,
                "rootMotionMode": req.root_motion_mode,
                "extra": dict(req.extra),
            }
            req_path.write_text(json.dumps(req_payload, ensure_ascii=False), encoding="utf-8")
            full_cmd = [*cmd, "--request", str(req_path), "--output", str(out_path)]
            try:
                proc = subprocess.run(
                    full_cmd,
                    capture_output=True,
                    text=True,
                    timeout=timeout_s,
                    check=False,
                )
            except subprocess.TimeoutExpired as exc:
                raise T2MProviderError(
                    f"Local neural T2M timed out after {timeout_s:.0f}s",
                    provider=self.id,
                    status_code=504,
                ) from exc
            except OSError as exc:
                raise T2MProviderError(
                    f"Failed to launch local neural T2M process: {exc}",
                    provider=self.id,
                    status_code=503,
                ) from exc

            if proc.returncode != 0:
                tail = (proc.stderr or proc.stdout or "")[-600:]
                raise T2MProviderError(
                    f"Local neural T2M exited with code {proc.returncode}: {tail}",
                    provider=self.id,
                    status_code=502,
                )

            if out_path.is_file():
                raw = out_path.read_bytes()
                if len(raw) >= 20 and raw[:4] == b"glTF":
                    std = str(req.extra.get("skeletonStandard") or "").strip() or None
                    kin = motion_quality.evaluate_glb_kinematics(raw, skeleton_standard=std)
                    return T2MResult(
                        glb_bytes=raw,
                        name="local_neural_motion",
                        provider=self.id,
                        metadata={"kinematics": kin},
                        skeleton_standard=std,
                    )
                # Try JSON inside out_path if adapter wrote JSON to the given path
                try:
                    parsed = json.loads(raw.decode("utf-8"))
                except Exception as exc:
                    raise T2MProviderError(
                        "Local neural T2M wrote unrecognized binary output",
                        provider=self.id,
                        status_code=502,
                        detail=str(exc),
                    ) from exc
                glb, name, meta = _compile_structured_motion_payload(
                    parsed,
                    provider=self.id,
                    fallback_name="local_neural_motion",
                    root_motion_mode=req.root_motion_mode,
                )
                return T2MResult(
                    glb_bytes=glb,
                    name=name,
                    provider=self.id,
                    metadata=meta,
                    skeleton_standard=meta.get("skeletonStandard"),
                )

            for alt in (out_path.with_suffix(".json"), out_path.with_suffix(".npz")):
                if alt.is_file():
                    if alt.suffix == ".json":
                        parsed = json.loads(alt.read_text(encoding="utf-8"))
                    else:
                        with np.load(alt, allow_pickle=False) as npz:
                            parsed = {k: npz[k] for k in npz.files}
                    glb, name, meta = _compile_structured_motion_payload(
                        parsed,
                        provider=self.id,
                        fallback_name="local_neural_motion",
                        root_motion_mode=req.root_motion_mode,
                    )
                    return T2MResult(
                        glb_bytes=glb,
                        name=name,
                        provider=self.id,
                        metadata=meta,
                        skeleton_standard=meta.get("skeletonStandard"),
                    )

            raise T2MProviderError(
                "Local neural T2M completed without writing output GLB/JSON/NPZ",
                provider=self.id,
                status_code=502,
            )


class CloudAPIT2MAdapter:
    """External HTTP T2M API adapter (single request, zero silent retry/fallback)."""

    id = "cloud_api"
    label = "云端 AI 动作大模型 API"

    def status(self, store: Store | None = None) -> tuple[bool, str]:
        _ = store
        endpoint = (os.environ.get("ASSET_STUDIO_T2M_ENDPOINT") or "").strip()
        ok = bool(endpoint and endpoint.startswith(("http://", "https://")))
        reason = (
            tr("已配置云端端点")
            if ok
            else tr("未配置云端 AI 动作大模型端点 (ASSET_STUDIO_T2M_ENDPOINT)")
        )
        return ok, reason

    def generate(self, req: T2MRequest, *, store: Store | None = None) -> T2MResult:
        _ = store
        from . import motion_quality, planner

        ok, reason = self.status()
        if not ok:
            raise T2MProviderError(reason, provider=self.id, status_code=503)

        endpoint = (os.environ.get("ASSET_STUDIO_T2M_ENDPOINT") or "").strip()
        api_key = (os.environ.get("ASSET_STUDIO_T2M_API_KEY") or "").strip()
        timeout_s = float(os.environ.get("ASSET_STUDIO_T2M_TIMEOUT") or "60")
        prompt = planner.validate_prompt(req.prompt)

        headers = {"Accept": "model/gltf-binary, application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        body: dict[str, Any] = {
            "prompt": prompt,
            "fps": float(req.fps),
            "rootMotionMode": req.root_motion_mode,
        }
        if req.duration is not None:
            body["duration"] = float(req.duration)
        if req.seed is not None:
            body["seed"] = int(req.seed)
        if req.extra:
            body["extra"] = dict(req.extra)

        try:
            # Exactly one POST call: never auto-retry on 5xx/timeout to avoid double billing.
            with httpx.Client(timeout=timeout_s) as client:
                resp = client.post(endpoint, json=body, headers=headers)
        except httpx.TimeoutException as exc:
            raise T2MProviderError(
                f"Cloud T2M API request timed out after {timeout_s:.0f}s",
                provider=self.id,
                status_code=504,
                detail=str(exc),
            ) from exc
        except httpx.HTTPError as exc:
            raise T2MProviderError(
                f"Cloud T2M API network error: {exc}",
                provider=self.id,
                status_code=502,
                detail=str(exc),
            ) from exc

        if resp.status_code < 200 or resp.status_code >= 300:
            raise T2MProviderError(
                f"Cloud T2M API returned HTTP {resp.status_code}: {resp.text[:300]}",
                provider=self.id,
                status_code=502 if resp.status_code >= 500 else resp.status_code,
            )

        ctype = (resp.headers.get("content-type") or "").lower()
        raw = resp.content
        if "model/gltf-binary" in ctype or (len(raw) >= 20 and raw[:4] == b"glTF"):
            std = str(resp.headers.get("x-skeleton-standard") or req.extra.get("skeletonStandard") or "").strip() or None
            kin = motion_quality.evaluate_glb_kinematics(raw, skeleton_standard=std)
            return T2MResult(
                glb_bytes=raw,
                name="cloud_t2m_motion",
                provider=self.id,
                metadata={"endpoint": endpoint, "kinematics": kin},
                skeleton_standard=std,
            )

        try:
            parsed = resp.json()
        except ValueError as exc:
            raise T2MProviderError(
                "Cloud T2M API returned invalid JSON response",
                provider=self.id,
                status_code=502,
                detail=str(exc),
            ) from exc

        if not isinstance(parsed, dict):
            raise T2MProviderError(
                "Cloud T2M API response JSON must be an object",
                provider=self.id,
                status_code=502,
            )
        glb, name, meta = _compile_structured_motion_payload(
            parsed,
            provider=self.id,
            fallback_name="cloud_t2m_motion",
            root_motion_mode=req.root_motion_mode,
        )
        return T2MResult(
            glb_bytes=glb,
            name=name,
            provider=self.id,
            metadata={**meta, "endpoint": endpoint},
            skeleton_standard=meta.get("skeletonStandard"),
        )


# ---------------------------------------------------------------------------
# Explicit T2M Registry
# ---------------------------------------------------------------------------

_ADAPTERS: dict[str, TextToMotionAdapter] = {
    AgentIKAdapter.id: AgentIKAdapter(),
    LocalNeuralT2MAdapter.id: LocalNeuralT2MAdapter(),
    CloudAPIT2MAdapter.id: CloudAPIT2MAdapter(),
}


def register_adapter(adapter: TextToMotionAdapter) -> None:
    _ADAPTERS[adapter.id] = adapter


def unregister_adapter(provider_id: str) -> None:
    _ADAPTERS.pop(provider_id, None)


def get_adapter(provider_id: str) -> TextToMotionAdapter | None:
    return _ADAPTERS.get(provider_id)


def resolve_provider_id(provider: str = "auto") -> str:
    choice = (provider or "auto").strip().lower()
    if choice == "auto":
        env_choice = (os.environ.get("ASSET_STUDIO_T2M_PROVIDER") or "").strip().lower()
        return env_choice if env_choice else AgentIKAdapter.id
    return choice


def get_registry_status(store: Store | None = None) -> dict[str, Any]:
    _label_tr = {
        AgentIKAdapter.id: tr("Agent IK 关键帧编排"),
        LocalNeuralT2MAdapter.id: tr("本地神经网络 T2M (MoMask / HY-Motion)"),
        CloudAPIT2MAdapter.id: tr("云端 AI 动作大模型 API"),
    }
    providers: list[dict[str, Any]] = []
    for pid, adapter in _ADAPTERS.items():
        ok, reason = adapter.status(store)
        entry: dict[str, Any] = {
            "id": pid,
            "label": _label_tr.get(pid, adapter.label),
            "available": ok,
        }
        if pid != AgentIKAdapter.id:
            entry["reason"] = reason
        providers.append(entry)

    active = resolve_provider_id("auto")
    if active not in _ADAPTERS or not _ADAPTERS[active].status(store)[0]:
        active = AgentIKAdapter.id
    return {"active": active, "providers": providers}


def generate_text_motion(
    req: T2MRequest,
    *,
    provider: str = "auto",
    store: Store | None = None,
) -> T2MResult:
    """Generate motion GLB using the resolved T2M adapter (strict, no silent fallback)."""
    pid = resolve_provider_id(provider)
    adapter = _ADAPTERS.get(pid)
    if adapter is None:
        known = ", ".join(sorted(_ADAPTERS.keys()))
        raise T2MProviderError(
            f"Unknown T2M provider {pid!r}; available: {known}",
            provider=pid,
            status_code=422,
        )
    ok, reason = adapter.status(store)
    if not ok:
        raise T2MProviderError(reason, provider=pid, status_code=503)
    return adapter.generate(req, store=store)
