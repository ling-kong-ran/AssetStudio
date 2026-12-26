"""Runs in Unreal for test_sound_engines.py: writes to out.json what the MetaSounds of the project hold and what the level
/Game/Yard plays. The first time it makes that level, with an ambient sound that plays the MetaSound ASSETSTUDIO_PLAYS. As a
developer would, it sets the pitch of the MetaSound ASSETSTUDIO_TUNES."""
import json
import os
import re
from pathlib import Path

import unreal

library, levels = unreal.EditorAssetLibrary, unreal.get_editor_subsystem(unreal.LevelEditorSubsystem)
actors = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)
YARD = "/Game/Yard"


def held(sound):
    """The inputs of a MetaSound by name, as Unreal writes them down."""
    builder, _ = unreal.get_editor_subsystem(unreal.MetaSoundEditorSubsystem).find_or_begin_building(sound)
    return {str(name): builder.get_graph_input_default(name)[0].export_text() for name in builder.get_graph_input_names()[0]}


if library.does_asset_exist(YARD):
    levels.load_level(YARD)
else:
    levels.new_level(YARD)
    actors.spawn_actor_from_class(unreal.AmbientSound, unreal.Vector()).audio_component.set_editor_property("sound", library.load_asset(os.environ["ASSETSTUDIO_PLAYS"]))
    levels.save_current_level()
if "ASSETSTUDIO_TUNES" in os.environ:
    tuned = library.load_asset(os.environ["ASSETSTUDIO_TUNES"])
    seven, _ = unreal.get_engine_subsystem(unreal.MetaSoundBuilderSubsystem).create_float_meta_sound_literal(7)
    unreal.get_editor_subsystem(unreal.MetaSoundEditorSubsystem).find_or_begin_building(tuned)[0].set_graph_input_default("Pitch Variation", seven)
    library.save_loaded_asset(tuned, only_if_is_dirty=False)
sounds = {}
for path in library.list_assets("/Game/AssetStudioAssets", recursive=True):
    sound = library.load_asset(path)
    if isinstance(sound, unreal.MetaSoundSource):
        inputs = held(sound)
        waves = [library.load_asset(wave) for wave in re.findall(r"SoundWave'([^']+)'", inputs["Takes"])]
        numbers = [round(float(re.search(r"AsFloat=\(([^)]+)\)", inputs[name])[1]), 3) for name in ("Pitch Variation", "Level Variation")]
        sounds[sound.get_name()] = {
            "loop": {wave.get_editor_property("looping") for wave in waves} == {True}, "pitch": numbers[0], "level": numbers[1],
            "takes": [[wave.get_name(), round(wave.get_editor_property("duration"), 3), wave.get_editor_property("num_channels")] for wave in waves]}
(ambient,) = (actor for actor in actors.get_all_level_actors() if isinstance(actor, unreal.AmbientSound))
played = ambient.audio_component.get_editor_property("sound")
Path(unreal.Paths.project_dir(), "out.json").write_text(json.dumps({"sounds": sounds, "level": played and played.get_path_name()}), encoding="utf-8")
