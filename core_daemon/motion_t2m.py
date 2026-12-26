"""Pluggable Text-to-Motion (T2M) adapter protocol and provider registry.

Supports explicit dispatch across:
- ``design``: the workshop's model designs the motion, a solver makes the body do it.
- ``local_neural``: local neural T2M adapter (e.g. HY-Motion / MoMask) via
  ``ASSET_STUDIO_LOCAL_T2M_DIR`` or ``ASSET_STUDIO_LOCAL_T2M_CMD``.
- ``cloud_api``: external HTTP T2M API endpoint via ``ASSET_STUDIO_T2M_ENDPOINT``.

Strict rules (per AGENTS.md):
- Never select or override providers by guessing words in the prompt.
- Never silently fall back to another provider: a failed request is an error for the caller.
"""
from __future__ import annotations

import base64
from dataclasses import dataclass, field
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
from typing import Any, Literal, Protocol

import httpx
import numpy as np

from . import run_program
from .const import const, took_too_long
from .i18n import tr
from .store import PASSING_ANSWERS, Passing, Problem, Store

RootMotionMode = Literal["world", "in_place"]


class T2MProviderError(RuntimeError):
    """Explicit provider failure (carries HTTP status and provider id; no fallback). `passes`: asking again a little later helps."""

    def __init__(self, message: str, *, provider: str, status_code: int = 503, detail: str = "", passes: bool = False):
        super().__init__(message)
        self.provider = provider
        self.status_code = status_code
        self.detail = detail or message
        self.passes = passes


@dataclass
class T2MRequest:
    prompt: str
    duration: float | None = None
    fps: float = 30.0
    seed: int | None = None
    root_motion_mode: RootMotionMode = "world"
    pictures: list[dict[str, Any]] = field(default_factory=list)  # what it is to look like (references.workshop_pictures)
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
    from . import input_checks, motion_engine, motion_mocap, motion_quality

    raw_name = str(payload.get("name") or fallback_name).strip() or fallback_name
    clip_name = input_checks.sanitize_name(raw_name, fallback_name)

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


class DesignAdapter:
    """The model of the workshop designs the motion and the solver makes the body do it (``motion_design``)."""

    id = "design"

    def status(self, store: Store | None = None) -> tuple[bool, str]:
        from . import ai

        try:
            ai.who(ai.here(store)).need("answers")
            return True, tr("已就绪")
        except Problem as exc:
            return False, str(exc)

    def generate(self, req: T2MRequest, *, store: Store | None = None) -> T2MResult:
        from .motion_design import make, rig

        given = [name for name, left_out in (("duration", None), ("seed", None), ("fps", 30.0), ("extra", {})) if getattr(req, name) != left_out]
        if given:
            raise T2MProviderError(tr("模型设计的动作不接受这些参数：{names}，请写进动作描述", names=", ".join(given)), provider=self.id, status_code=422)
        made = make.from_words(store, req.prompt, sent=req.pictures, in_place=req.root_motion_mode == "in_place")
        return T2MResult(
            glb_bytes=rig.write_clip(made["solved"].motion, made["name"]),
            name=made["name"],
            provider=self.id,
            metadata={"operation": make.operation(made["design"], {}, prompt=req.prompt, title=made["name"], planner=made["planner"], model=made["model"]),
                      "problems": [str(one) for one in made["found"]]},
            skeleton_standard=rig.STANDARD,
            motion_category=made["category"],
        )


class LocalNeuralT2MAdapter:
    """Local neural T2M inference adapter (HY-Motion / MoMask / compatible CLI)."""

    id = "local_neural"

    def _resolve_command(self) -> tuple[list[str] | None, str]:
        cmd_env = (os.environ.get("ASSET_STUDIO_LOCAL_T2M_CMD") or "").strip()
        if cmd_env:
            return run_program.words(cmd_env), tr("已就绪")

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
        from . import input_checks, motion_quality

        cmd, reason = self._resolve_command()
        if cmd is None:
            raise T2MProviderError(reason, provider=self.id, status_code=503)

        prompt = input_checks.validate_prompt(req.prompt)
        timeout_s = const("wait.program")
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
                code, out, err, late = run_program.run(full_cmd, cwd=Path.cwd(), timeout=timeout_s)
            except OSError as exc:
                raise T2MProviderError(
                    f"Failed to launch local neural T2M process: {exc}",
                    provider=self.id,
                    status_code=503,
                ) from exc

            if late:
                raise T2MProviderError(f"Local neural T2M: {took_too_long('wait.program', timeout_s)}", provider=self.id, status_code=504)
            if code != 0:
                tail = run_program.text(err or out)[-600:]
                raise T2MProviderError(
                    f"Local neural T2M exited with code {code}: {tail}",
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
        from . import input_checks, motion_quality

        ok, reason = self.status()
        if not ok:
            raise T2MProviderError(reason, provider=self.id, status_code=503)

        endpoint = (os.environ.get("ASSET_STUDIO_T2M_ENDPOINT") or "").strip()
        api_key = (os.environ.get("ASSET_STUDIO_T2M_API_KEY") or "").strip()
        timeout_s = const("wait.answer")
        prompt = input_checks.validate_prompt(req.prompt)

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
            with httpx.Client(timeout=timeout_s) as client:
                resp = client.post(endpoint, json=body, headers=headers)
        except httpx.TimeoutException as exc:
            raise T2MProviderError(
                f"Cloud T2M API: {took_too_long('wait.answer', timeout_s)}",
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
                passes=isinstance(exc, (httpx.NetworkError, httpx.RemoteProtocolError)),
            ) from exc

        if resp.status_code < 200 or resp.status_code >= 300:
            raise T2MProviderError(
                f"Cloud T2M API returned HTTP {resp.status_code}: {resp.text[:300]}",
                provider=self.id,
                status_code=502 if resp.status_code >= 500 else resp.status_code,
                passes=resp.status_code in PASSING_ANSWERS,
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
    DesignAdapter.id: DesignAdapter(),
    LocalNeuralT2MAdapter.id: LocalNeuralT2MAdapter(),
    CloudAPIT2MAdapter.id: CloudAPIT2MAdapter(),
}


def resolve_provider_id(provider: str = "auto") -> str:
    choice = (provider or "auto").strip().lower()
    if choice == "auto":
        env_choice = (os.environ.get("ASSET_STUDIO_T2M_PROVIDER") or "").strip().lower()
        return env_choice if env_choice else DesignAdapter.id
    return choice


def check_pictures(provider: str) -> None:
    """Pictures reach the model that designs a motion; the other providers read words alone."""
    pid = resolve_provider_id(provider)
    if pid != DesignAdapter.id:
        raise T2MProviderError(tr("动作来源「{provider}」只读文字，看不到参考图。请改用 {design}，或去掉参考图", provider=pid, design=DesignAdapter.id),
                               provider=pid, status_code=422)


def get_registry_status(store: Store | None = None) -> dict[str, Any]:
    labels = {
        DesignAdapter.id: tr("模型设计，程序求解身体"),
        LocalNeuralT2MAdapter.id: tr("本地神经网络 T2M (MoMask / HY-Motion)"),
        CloudAPIT2MAdapter.id: tr("云端 AI 动作大模型 API"),
    }
    providers: list[dict[str, Any]] = []
    for pid, adapter in _ADAPTERS.items():
        ok, reason = adapter.status(store)
        entry: dict[str, Any] = {
            "id": pid,
            "label": labels[pid],
            "available": ok,
            "reason": reason,
        }
        providers.append(entry)
    return {"active": resolve_provider_id("auto"), "providers": providers}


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
    if req.pictures:
        check_pictures(pid)
    ok, reason = adapter.status(store)
    if not ok:
        raise T2MProviderError(reason, provider=pid, status_code=503)
    return adapter.generate(req, store=store)


def add_text_motion(store: Store, req: T2MRequest, *, provider: str, name: str | None = None, source: str = "motion") -> dict[str, Any]:
    """A generated motion as an entry of the library, and what the measurements find wrong with it."""
    try:
        made = generate_text_motion(req, provider=provider, store=store)
    except T2MProviderError as exc:
        raise (Passing if exc.passes else Problem)(exc.status_code, str(exc), code="MOTION_T2M_FAILED") from exc
    operation = made.metadata.get("operation") or {"kind": "motion_text", "prompt": req.prompt, "provider": made.provider}
    if made.metadata.get("kinematics") is not None:
        operation = {**operation, "kinematics": made.metadata["kinematics"]}
    record = store.import_bytes(made.glb_bytes, f"{name or made.name}.glb", source=source, operation=operation, category="motion_clip",
                                skeleton_standard=made.skeleton_standard, motion_category=made.motion_category)
    return {"asset": record, "problems": made.metadata.get("problems") or []}
