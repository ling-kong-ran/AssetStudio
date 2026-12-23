extends "import_model.gd"

# Refresh a delivered wrapper scene after its GLB was replaced. Runs twice, with
# -- <before|after> <model.glb> <model.tscn> <state.json> [<result.json> <candidate.tscn>]
# "before", with the old GLB still in place, notes which clips saved in the scene are plain copies of the GLB's.
# "after" replaces those copies. Everything else in the scene stays as the project has it.

func build_model() -> void:
    var args := OS.get_cmdline_user_args()
    var model := ResourceLoader.load(args[1], "PackedScene") as PackedScene
    var scene := ResourceLoader.load(args[2], "PackedScene") as PackedScene
    if model == null or scene == null:
        push_error("Cannot load %s or %s" % [args[1], args[2]])
        quit(2)
        return
    # The scene is packed again as the editor does it, so its instances stay instances.
    var root := scene.instantiate(PackedScene.GEN_EDIT_STATE_MAIN)
    var original := model.instantiate()
    var outcome := 0
    if args[0] == "before":
        outcome = store_json(args[3], note_copies(root, original, args[1]))
    else:
        outcome = refresh(root, original, args)
    root.free()
    original.free()
    quit(outcome)

func store_json(path: String, value: Variant) -> int:
    var file := FileAccess.open(path, FileAccess.WRITE)
    if file == null:
        return 6
    file.store_string(JSON.stringify(value))
    file.close()
    return 0

# Instances of the model in the scene: usually one, more when the project added its own.
func instances(root: Node, model_path: String) -> Array[Node]:
    var found: Array[Node] = []
    for node in [root] + root.find_children("*", "", true, false):
        if node.scene_file_path == model_path:
            found.append(node)
    return found

func players(root: Node) -> Array[Node]:
    return root.find_children("*", "AnimationPlayer", true, false)

# Libraries of a player that the scene saved itself instead of taking them from the GLB.
func own_libraries(player: AnimationPlayer, model_path: String) -> Array:
    return player.get_animation_library_list().filter(func(key):
        return not player.get_animation_library(key).resource_path.begins_with(model_path))

func same_clip(a: Animation, b: Animation) -> bool:
    if not is_equal_approx(a.length, b.length) or a.get_track_count() != b.get_track_count():
        return false
    for track in a.get_track_count():
        if (a.track_get_type(track) != b.track_get_type(track) or a.track_get_path(track) != b.track_get_path(track)
                or a.track_get_key_count(track) != b.track_get_key_count(track)
                or a.track_is_enabled(track) != b.track_is_enabled(track)
                or a.track_get_interpolation_type(track) != b.track_get_interpolation_type(track)):
            return false
        for key in a.track_get_key_count(track):
            if (not is_equal_approx(a.track_get_key_time(track, key), b.track_get_key_time(track, key))
                    or a.track_get_key_value(track, key) != b.track_get_key_value(track, key)):
                return false
    return true

func note_copies(root: Node, original: Node, model_path: String) -> Dictionary:
    var noted := {"clips": [], "copies": []}
    for player in players(original):
        noted["clips"].append_array(Array((player as AnimationPlayer).get_animation_list()))
    for instance in instances(root, model_path):
        for node in players(original):
            var source := node as AnimationPlayer
            var player := instance.get_node_or_null(original.get_path_to(source)) as AnimationPlayer
            if player == null:
                continue
            for library in own_libraries(player, model_path):
                if not source.has_animation_library(library):
                    continue
                var theirs := source.get_animation_library(library)
                for clip in player.get_animation_library(library).get_animation_list():
                    if theirs.has_animation(clip) and same_clip(player.get_animation_library(library).get_animation(clip), theirs.get_animation(clip)):
                        noted["copies"].append([str(root.get_path_to(player)), str(library), str(clip)])
    return noted

func outline(root: Node, inside: Array[Node]) -> Dictionary:
    var found := {}
    for node in [root] + root.find_children("*", "", true, false):
        if not inside.any(func(instance): return instance.is_ancestor_of(node)):
            var script = node.get_script()
            found[str(root.get_path_to(node))] = [node.get_class(), script.resource_path if script else ""]
    return found

func refresh(root: Node, original: Node, args: PackedStringArray) -> int:
    var noted: Dictionary = JSON.parse_string(FileAccess.get_file_as_string(args[3]))
    var manifest := _load_asset_manifest(args[1])
    var changed := false
    var kept := []
    for instance in instances(root, args[1]):
        for node in players(original):
            var source := node as AnimationPlayer
            var player := instance.get_node_or_null(original.get_path_to(source)) as AnimationPlayer
            if player == null:
                continue
            var where := str(root.get_path_to(player))
            for library in own_libraries(player, args[1]):
                if not source.has_animation_library(library):
                    continue
                var mine := player.get_animation_library(library)
                var theirs := source.get_animation_library(library)
                for clip in mine.get_animation_list():
                    if noted["copies"].has([where, str(library), str(clip)]):
                        var loop := mine.get_animation(clip).loop_mode
                        mine.remove_animation(clip)
                        if theirs.has_animation(clip):
                            var renewed := theirs.get_animation(clip).duplicate() as Animation
                            renewed.loop_mode = loop
                            mine.add_animation(clip, renewed)
                        changed = true
                    elif theirs.has_animation(clip):
                        kept.append(str(clip))
                for clip in theirs.get_animation_list():
                    if not mine.has_animation(clip):
                        mine.add_animation(clip, theirs.get_animation(clip).duplicate())
                        changed = true
            for clip in player.get_animation_list():
                if not noted["clips"].has(clip) and loop_clip(player, clip, manifest):
                    root.set_editable_instance(instance, true)
                    changed = true
            var first := first_clip(player)
            # The same start as a first delivery, when the model had no clips before or the one that started is gone.
            if first != "" and (noted["clips"].is_empty() or (player.autoplay != "" and not player.has_animation(player.autoplay))):
                root.set_editable_instance(instance, true)
                configure_playback(player, first, manifest)
                changed = true
    if changed:
        var before := outline(root, instances(root, args[1]))
        var packed := PackedScene.new()
        if packed.pack(root) != OK or ResourceSaver.save(packed, args[5]) != OK:
            return 3
        var reopened := ResourceLoader.load(args[5], "PackedScene", ResourceLoader.CACHE_MODE_IGNORE) as PackedScene
        if reopened == null:
            return 4
        var copy := reopened.instantiate()
        var after := outline(copy, instances(copy, args[1]))
        copy.free()
        if before != after:
            push_error("The scene did not survive being saved again")
            return 5
    var animations := 0
    for player in players(root):
        animations += (player as AnimationPlayer).get_animation_list().size()
    return store_json(args[4], {
        "objects": root.find_children("*", "", true, false).size(),
        "meshes": root.find_children("*", "MeshInstance3D", true, false).size(),
        "actions": animations,
        "keptAssets": kept,
        "editorVersion": Engine.get_version_info().string,
    })
