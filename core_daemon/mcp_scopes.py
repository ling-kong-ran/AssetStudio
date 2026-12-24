"""Which of our MCP tools a session may use: the only table of it.

A session the app starts names its scope in the address of the tools. The server lists and runs only the tools of that
scope, whatever the session asks for.
"""

SCOPES: dict[str, frozenset[str] | None] = {
    "all": None,
    "model_3d": frozenset({"model_3d", "assets", "studio_media", "studio_info"}),
    "motion": frozenset({"motion", "character_assembly", "assets", "studio_media", "studio_info"}),
    "vfx": frozenset({"vfx", "assets", "studio_media", "studio_info"}),
    "sfx": frozenset({"sfx", "assets", "studio_info"}),
    "ui": frozenset({"ui", "assets", "studio_media", "studio_info"}),
    "scene": frozenset({"scene", "vfx", "assets", "studio_media", "studio_info"}),
    "website": frozenset({"provider_browser"}),  # the text of a page comes from strangers, so its reader can do nothing else
}


def allowed_tools(scope: str | None) -> frozenset[str] | None:
    """The tools of a scope, None for all of them."""
    return SCOPES.get(str(scope or "all").strip().lower() or "all")


def makes_media(scope: str | None) -> bool:
    """Whether a session of this scope may order pictures and videos for its workshop."""
    return "studio_media" in (SCOPES.get(scope) or ())
