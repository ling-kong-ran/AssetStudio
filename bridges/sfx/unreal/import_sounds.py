"""Makes assets of sounds from AssetStudio: a Sound Wave of every take and a MetaSound Source that plays them in turn.

In a project these files were unpacked into: enable the plugin "Python Editor Script Plugin", then choose this file with
Tools > Execute Python Script. It takes every folder beside it that has a sound.json. A sound that is the same as when it was
imported is left as it is, and so is one whose assets were changed in the project since then; the log names them.

core_daemon/sound_design/engines.py runs it for one folder: ASSETSTUDIO_JOB names a file with {"folder", "destination"}, and
the answer goes to the file named in ASSETSTUDIO_ANSWER: {"assets": [{"path", "class"}]} or {"error": text}.
"""
import hashlib
import json
import os
import traceback
from pathlib import Path

import unreal

GRAPH = "1"  # changes with what `build` makes, so that an older MetaSound is built anew
TAG_GRAPH = "AssetStudio.Graph"
FORMATS = {1: ("Mono", unreal.MetaSoundOutputAudioFormat.MONO), 2: ("Stereo", unreal.MetaSoundOutputAudioFormat.STEREO)}
TAKES, PITCH, LEVEL = "Takes", "Pitch Variation", "Level Variation"
LIBRARY = unreal.EditorAssetLibrary


def ok(answer):
    """What a function of the builder returned, without its last value, which says whether it worked."""
    *given, result = answer if isinstance(answer, tuple) else (answer,)
    if result != unreal.MetaSoundBuilderResult.SUCCEEDED:
        raise RuntimeError("Unreal could not build the MetaSound. The log of the project says why.")
    return given[0] if len(given) == 1 else given


def file_of(path):
    """Where Unreal saves the asset with this path, /Game/folder/name or /Game/folder/name.name."""
    return Path(unreal.Paths.convert_relative_path_to_full(unreal.Paths.project_content_dir()), path.partition(".")[0].removeprefix("/Game/") + ".uasset")


def digest(*files):
    return hashlib.sha256(b"".join(file.read_bytes() for file in files)).hexdigest()


def bring(file, destination, name, loop):
    """The Sound Wave of a take, new or in the place of the one that is there, so that what uses it keeps it."""
    saved = file_of(f"{destination}/{name}")
    before = saved.stat().st_mtime_ns if saved.is_file() else None
    task = unreal.AssetImportTask()
    task.filename, task.destination_path, task.destination_name = str(file), destination, name
    task.automated = task.replace_existing = task.save = True
    unreal.AssetToolsHelpers.get_asset_tools().import_asset_tasks([task])
    # A task does not report that it failed, and the asset of before would look like a new one.
    if not saved.is_file() or saved.stat().st_mtime_ns == before:
        raise RuntimeError(f"Unreal could not import {file.name}. The log of the project says why.")
    wave = unreal.load_asset(f"{destination}/{name}")
    wave.set_editor_property("looping", loop)
    return wave


def values(sound, waves):
    """The inputs of the MetaSound: the takes, and how far a play may differ in semitones and in dB."""
    make = unreal.get_engine_subsystem(unreal.MetaSoundBuilderSubsystem)
    return {TAKES: ("WaveAsset:Array", make.create_object_array_meta_sound_literal(waves)),
            PITCH: ("Float", make.create_float_meta_sound_literal(sound["pitch"])[0]),
            LEVEL: ("Float", make.create_float_meta_sound_literal(sound["level"])[0])}


def build(name, sound, waves, destination, channels):
    """A new MetaSound: every play draws the next take from a shuffled row that all plays share, its pitch and its level."""
    make = unreal.get_engine_subsystem(unreal.MetaSoundBuilderSubsystem)
    kind, output = FORMATS[channels]
    builder, played, finished, speakers = ok(make.create_source_builder(name, output, not sound["loop"]))

    def pin(made, name):
        return ok(builder.find_node_input_by_name(made, name))

    def node(namespace, name, variant, given={}):
        made = ok(builder.add_node_by_class_name(unreal.MetasoundFrontendClassName(namespace, name, variant)))
        for key, value in given.items():
            literal, _ = (make.create_bool_meta_sound_literal if isinstance(value, bool) else make.create_float_meta_sound_literal)(value)
            ok(builder.set_node_input_default(pin(made, key), literal))
        return made

    def join(source, name, made, to):
        ok(builder.connect_nodes(ok(builder.find_node_output_by_name(source, name)), pin(made, to)))

    def varied(by):
        """A number between -by and by, drawn when the sound starts."""
        chance, width = node("UE", "RandomFloat", "", {"Min": -1.0, "Max": 1.0}), node("UE", "Multiply", "Float")
        ok(builder.connect_nodes(played, pin(chance, "Next")))
        join(chance, "Value", width, "PrimaryOperand")
        ok(builder.connect_node_input_to_graph_input(by, pin(width, "AdditionalOperands")))
        return width

    for knob, (data_type, literal) in values(sound, waves).items():
        ok(builder.add_graph_input_node(knob, data_type, literal))
    turn = node("Array", "Shuffle", "WaveAsset:Array", {"Enable Shared State": True})
    wave = node("UE", "Wave Player", kind, {"Loop": sound["loop"]})
    ok(builder.connect_nodes(played, pin(turn, "Next")))
    ok(builder.connect_node_input_to_graph_input(TAKES, pin(turn, "In Array")))
    ok(builder.connect_nodes(played, pin(wave, "Play")))
    join(turn, "Value", wave, "Wave Asset")
    join(varied(PITCH), "Out", wave, "Pitch Shift")
    gain = node("UE", "Decibels to Linear Gain", "Float")
    join(varied(LEVEL), "Out", gain, "Decibels")
    for heard, speaker in zip(ok(builder.find_node_outputs_by_data_type(wave, "Audio")), speakers, strict=True):
        louder = node("UE", "Multiply", "Audio by Float")
        ok(builder.connect_nodes(heard, pin(louder, "PrimaryOperand")))
        join(gain, "Linear Gain", louder, "AdditionalOperands")
        ok(builder.connect_nodes(ok(builder.find_node_output_by_name(louder, "Out")), speaker))
    if not sound["loop"]:
        ok(builder.connect_nodes(ok(builder.find_node_output_by_name(wave, "On Finished")), finished))
    editor = unreal.get_editor_subsystem(unreal.MetaSoundEditorSubsystem)
    return ok(editor.build_to_asset(builder, "AssetStudio", name, destination, None))


def bring_sound(folder, destination):
    """The assets of one sound: made, or brought to what is in the folder now."""
    sound = json.loads((folder / "sound.json").read_text(encoding="utf-8"))
    path, channels = f"{destination}/{sound['name']}", max(take["channels"] for take in sound["takes"])
    graph = "/".join((GRAPH, FORMATS[channels][0], "loop" if sound["loop"] else "once"))
    before = unreal.load_asset(path) if LIBRARY.does_asset_exist(path) else None
    waves = [bring(folder / take["file"], destination, take["file"].removesuffix(".wav"), sound["loop"]) for take in sound["takes"]]
    if before and LIBRARY.get_metadata_tag(before, TAG_GRAPH) == graph:
        # The same MetaSound with other values stays what others in the project are made from.
        builder = ok(unreal.get_editor_subsystem(unreal.MetaSoundEditorSubsystem).find_or_begin_building(before))
        for name, (_, literal) in values(sound, waves).items():
            ok(builder.set_graph_input_default(name, literal))
        made = before
    elif before:
        # What is open in the editor goes over to the new one first; what is closed finds it by its path. A level that Unreal
        # saves in between keeps the name beside it, so a redirector that the rename leaves there has to stay.
        beside, name = unreal.AssetToolsHelpers.get_asset_tools().create_unique_asset_name(path + "_New", "")
        made = build(name, sound, waves, destination, channels)
        if not (LIBRARY.consolidate_assets(made, [before]) and LIBRARY.delete_asset(path) and LIBRARY.rename_asset(beside, path)):
            raise RuntimeError(f"Unreal could not replace {path}.")
    else:
        made = build(sound["name"], sound, waves, destination, channels)
    LIBRARY.set_metadata_tag(made, TAG_GRAPH, graph)
    for asset in (*waves, made):
        if not LIBRARY.save_loaded_asset(asset, only_if_is_dirty=False):
            raise RuntimeError(f"Unreal could not save {asset.get_path_name()}.")
    return [{"path": asset.get_path_name(), "class": asset.get_class().get_name()} for asset in (*waves, made)]


def answer_job():
    job = json.loads(Path(os.environ["ASSETSTUDIO_JOB"]).read_text(encoding="utf-8"))
    try:
        answer = {"assets": bring_sound(Path(job["folder"]), job["destination"])}
    except Exception as exc:
        unreal.log_error(traceback.format_exc())
        answer = {"error": str(exc)}
    Path(os.environ["ASSETSTUDIO_ANSWER"]).write_text(json.dumps(answer), encoding="utf-8")


def bring_unpacked():
    here = Path(__file__).resolve().parent
    record = here / ".imported.json"  # for every folder what it held, and the assets as they were saved
    known = json.loads(record.read_text(encoding="utf-8")) if record.is_file() else {}
    for folder in sorted(file.parent for file in here.glob("*/sound.json")):
        destination, content = f"/Game/AssetStudio/Sounds/{folder.name}", digest(*sorted(folder.iterdir()))
        last = known.get(folder.name, {"content": None, "assets": {}})
        there = {path for path in LIBRARY.list_assets(destination) if not isinstance(unreal.load_asset(path), unreal.ObjectRedirector)}
        changed = sorted(path for path in there if last["assets"].get(path) != digest(file_of(path)))
        if changed:
            unreal.log_warning(f"{folder.name} was not imported, because these were changed in the project: {', '.join(changed)}. "
                               "Move them elsewhere to keep them, or delete them, then run this again.")
        elif there == set(last["assets"]) and last["content"] == content:
            unreal.log(f"{folder.name}: unchanged")
        else:
            made = [asset["path"] for asset in bring_sound(folder, destination)]
            for path in there.difference(made):  # a take that the sound no longer has
                LIBRARY.delete_asset(path)
            known[folder.name] = {"content": content, "assets": {path: digest(file_of(path)) for path in made}}
            record.write_text(json.dumps(known, ensure_ascii=False, indent=1), encoding="utf-8")
            unreal.log(f"{folder.name}: {', '.join(made)}")


answer_job() if "ASSETSTUDIO_JOB" in os.environ else bring_unpacked()
