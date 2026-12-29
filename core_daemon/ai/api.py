"""What the settings pages ask for: the channels, the agent programs and Google Flow; and forgetting a conversation of the assistant."""
from __future__ import annotations

from typing import Any, Literal

from fastapi import APIRouter
from pydantic import Field

from ..request_body import RequestBody
from ..store import Store
from . import agent, channels, programs
from .image_channels import ToolInputs
from .flow import config as flow
from .work import Outside, who


class ToolInputsBody(RequestBody):
    """`image_channels.ToolInputs`: names of inputs of the picture tool of an image MCP channel. What is left out is not said."""

    description: str | None = Field(default=None, min_length=1, description="Takes what to draw.")
    size: list[str] | None = Field(default=None, max_length=2, description=(
        "One input that takes a size like 2048x1024, two that take the width and the height, or none for a tool that takes no size."))
    references: str | None = Field(default=None, min_length=1, description="Takes the pictures to draw after.")
    form: Literal["path", "base64"] | None = Field(default=None, description="How they are handed over: as addresses of files, or as the files.")

    def said(self) -> ToolInputs:
        return ToolInputs.of(self.model_dump())


class ChannelBody(RequestBody):
    providerId: str
    apiKey: str | None = None
    clearKey: bool = False
    baseUrl: str | None = None
    model: str | None = None
    enabled: bool | None = None
    setActive: bool = False
    name: str | None = None
    capability: str | None = None
    protocol: str | None = None
    cachedModels: list[str] | None = None
    imageSize: str | None = Field(default=None, max_length=32, description="One of ai.channels.IMAGE_SIZES, empty for the default.")
    toolInputs: ToolInputsBody | None = None


class ChannelTestBody(RequestBody):
    providerId: str | None = None
    apiKey: str | None = None
    baseUrl: str | None = None
    protocol: str | None = None
    model: str | None = None
    toolInputs: ToolInputsBody | None = None


class ChannelModelsBody(RequestBody):
    providerId: str | None = None
    apiKey: str | None = None
    baseUrl: str | None = None
    protocol: str | None = None


class ProgramsBody(RequestBody):
    preferredCli: str | None = Field(default=None, max_length=32)
    customCliName: str | None = None
    customCliCommand: str | None = None
    customCliArgs: str | None = None
    allowUnrestricted: dict[str, bool] | None = None


def capabilities(store: Store) -> dict[str, Any]:
    found = who(Outside(store))
    nobody = found.missing.get("draws")
    return {
        **programs.list_cli_capabilities(store),
        "componentImageAvailable": found.draws is not None,
        "componentImageModel": found.draws and (found.draws.model or found.draws.label),
        # The selected image channel is gone or has no key. That says nothing about the agent itself.
        "componentImageError": str(nobody) if nobody and nobody.code != "IMAGE_GEN_NOT_CONFIGURED" else None,
    }


def create_router(store: Store) -> APIRouter:
    routes = APIRouter()

    @routes.get("/production/ai/keys")
    def listed() -> dict[str, Any]:
        return channels.list_ai_providers(store)

    @routes.post("/production/ai/keys")
    def configure(body: ChannelBody) -> dict[str, Any]:
        return channels.configure_ai_provider(
            store, body.providerId, api_key=body.apiKey, clear_key=body.clearKey, base_url=body.baseUrl, model=body.model, enabled=body.enabled,
            set_active=body.setActive, name=body.name, capability=body.capability, protocol=body.protocol, cached_models=body.cachedModels,
            image_size=body.imageSize, tool_inputs=body.toolInputs.said() if body.toolInputs else None)

    @routes.delete("/production/ai/keys/{provider_id}")
    def delete(provider_id: str) -> dict[str, Any]:
        return channels.delete_ai_provider(store, provider_id)

    @routes.post("/production/ai/keys/models")
    def models(body: ChannelModelsBody) -> dict[str, Any]:
        return channels.fetch_provider_models(store, body.providerId, api_key=body.apiKey, base_url=body.baseUrl, protocol=body.protocol)

    @routes.post("/production/ai/keys/test")
    def test(body: ChannelTestBody) -> dict[str, Any]:
        return channels.test_ai_provider(
            store, body.providerId, api_key=body.apiKey, base_url=body.baseUrl, protocol=body.protocol, model=body.model,
            tool_inputs=body.toolInputs.said() if body.toolInputs else None)

    @routes.get("/production/agent-model/capabilities")
    def able() -> dict[str, Any]:
        return {"ok": True, **capabilities(store)}

    @routes.get("/production/agent-model/models")
    def cli_models(cli: str) -> dict[str, Any]:
        return {"ok": True, "models": programs.available_models(store, cli)}

    @routes.put("/production/agent-model/settings")
    def configure_programs(body: ProgramsBody) -> dict[str, Any]:
        return {"ok": True, **programs.save_cli_settings(
            store, preferred_cli=body.preferredCli, custom_cli_name=body.customCliName, custom_cli_command=body.customCliCommand,
            custom_cli_args=body.customCliArgs, allow_unrestricted=body.allowUnrestricted)}

    @routes.delete("/production/ai/agent/session/{session_id}")
    def forget(session_id: str) -> dict[str, Any]:
        return {"ok": True, "cleared": agent.reset_session(session_id)}

    routes.include_router(flow.router_for(store))
    return routes
