"""What the settings pages ask for: the channels, the agent programs and Google Flow; and forgetting a conversation of the assistant."""
from __future__ import annotations

from typing import Any, Literal

from fastapi import APIRouter
from pydantic import Field

from ..request_body import RequestBody
from ..store import Store
from . import agent, channels, programs
from .flow import config as flow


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


class ChannelTestBody(RequestBody):
    providerId: str
    apiKey: str | None = None
    baseUrl: str | None = None
    protocol: str | None = None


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
    componentParallelMode: Literal["auto", "off"] | None = None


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
            image_size=body.imageSize)

    @routes.delete("/production/ai/keys/{provider_id}")
    def delete(provider_id: str) -> dict[str, Any]:
        return channels.delete_ai_provider(store, provider_id)

    @routes.post("/production/ai/keys/models")
    def models(body: ChannelModelsBody) -> dict[str, Any]:
        return channels.fetch_provider_models(store, body.providerId, api_key=body.apiKey, base_url=body.baseUrl, protocol=body.protocol)

    @routes.post("/production/ai/keys/test")
    def test(body: ChannelTestBody) -> dict[str, Any]:
        return channels.test_ai_provider(store, body.providerId, api_key=body.apiKey, base_url=body.baseUrl, protocol=body.protocol)

    @routes.put("/production/agent-model/settings")
    def configure_programs(body: ProgramsBody) -> dict[str, Any]:
        return {"ok": True, **programs.save_cli_settings(
            store, preferred_cli=body.preferredCli, custom_cli_name=body.customCliName, custom_cli_command=body.customCliCommand,
            custom_cli_args=body.customCliArgs, allow_unrestricted=body.allowUnrestricted, component_parallel_mode=body.componentParallelMode)}

    @routes.delete("/production/ai/agent/session/{session_id}")
    def forget(session_id: str) -> dict[str, Any]:
        return {"ok": True, "cleared": agent.reset_session(session_id)}

    routes.include_router(flow.router_for(store))
    return routes
