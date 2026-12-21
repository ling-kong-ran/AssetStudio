extends SceneTree

# Run with the editor binary after its --import pass.
func _initialize() -> void:
    call_deferred("build_model")

func first_clip(player: AnimationPlayer) -> String:
    for clip_name in player.get_animation_list():
        var clip := player.get_animation(clip_name)
        if clip_name.get_file() != "RESET" and clip.get_track_count() > 0 and clip.length > 0.0:
            return clip_name
    return ""

func _load_asset_manifest(model_res_path: String) -> Dictionary:
    var manifest_path := model_res_path.get_base_dir().path_join("asset_manifest.json")
    if not FileAccess.file_exists(manifest_path):
        return {}
    var parsed = JSON.parse_string(FileAccess.get_file_as_string(manifest_path))
    return parsed if parsed is Dictionary else {}

func should_loop(clip_name: String, manifest: Dictionary) -> bool:
    var clips = manifest.get("clips", {})
    if not (clips is Dictionary):
        return false
    var key := clip_name.get_file()
    var entry = clips.get(clip_name, clips.get(key, null))
    if entry is Dictionary:
        return entry.get("loop", false) == true
    if entry is bool:
        return entry
    return false

func configure_playback(player: AnimationPlayer, clip_name: String, manifest: Dictionary) -> void:
    var clip := player.get_animation(clip_name)
    if clip.loop_mode == Animation.LOOP_NONE and should_loop(clip_name, manifest):
        # Imported libraries are shared with the GLB. Save the loop override in the wrapper.
        var library_name := player.find_animation_library(clip)
        var library := player.get_animation_library(library_name).duplicate() as AnimationLibrary
        var local_clip := clip.duplicate() as Animation
        local_clip.loop_mode = Animation.LOOP_LINEAR
        var key := clip_name.get_file()
        library.remove_animation(key)
        library.add_animation(key, local_clip)
        player.remove_animation_library(library_name)
        player.add_animation_library(library_name, library)
    player.autoplay = clip_name

const NON_COMMERCIAL_NOTICE := "AssetStudio: exported under a non-commercial licence (non-commercial use only; re-export with a Commercial plan for commercial use)."

func _check_licence_notice(model_res_path: String, manifest: Dictionary) -> void:
    if str(manifest.get("licence", "")) == "non-commercial":
        print(NON_COMMERCIAL_NOTICE)
        return
    var f := FileAccess.open(model_res_path, FileAccess.READ)
    if f == null or f.get_length() < 20:
        return
    var magic := f.get_buffer(4).get_string_from_ascii()
    if magic != "glTF":
        return
    f.get_32()
    f.get_32()
    var chunk_len := f.get_32()
    var chunk_type := f.get_buffer(4).get_string_from_ascii()
    if chunk_type != "JSON" or chunk_len <= 0 or chunk_len > 16 * 1024 * 1024:
        return
    var doc = JSON.parse_string(f.get_buffer(chunk_len).get_string_from_utf8())
    if doc is Dictionary:
        var asset = doc.get("asset", {})
        var extras = asset.get("extras", {}) if asset is Dictionary else {}
        var studio = extras.get("assetstudio", {}) if extras is Dictionary else {}
        if studio is Dictionary and str(studio.get("licence", "")) == "non-commercial":
            print(NON_COMMERCIAL_NOTICE)

func build_model() -> void:
    var args := OS.get_cmdline_user_args()
    var manifest := _load_asset_manifest(args[0])
    _check_licence_notice(args[0], manifest)
    var model := ResourceLoader.load(args[0], "PackedScene") as PackedScene
    if model == null:
        quit(2)
        return
    var wrapper := Node3D.new()
    wrapper.name = "AssetStudioAsset"
    var child := model.instantiate(PackedScene.GEN_EDIT_STATE_INSTANCE)
    wrapper.add_child(child)
    child.owner = wrapper
    wrapper.set_meta("assetstudio_asset_id", args[3])
    var expected := {}
    for node in wrapper.find_children("*", "AnimationPlayer", true, false):
        var player := node as AnimationPlayer
        var clip_name := first_clip(player)
        if clip_name != "":
            wrapper.set_editable_instance(child, true)
            configure_playback(player, clip_name, manifest)
            expected[wrapper.get_path_to(player)] = [clip_name, player.get_animation(clip_name).loop_mode]
    var packed := PackedScene.new()
    if packed.pack(wrapper) != OK or ResourceSaver.save(packed, args[1]) != OK:
        wrapper.free()
        quit(3)
        return
    wrapper.free()
    var reopened := ResourceLoader.load(args[1], "PackedScene", ResourceLoader.CACHE_MODE_IGNORE) as PackedScene
    if reopened == null:
        quit(4)
        return
    var root := reopened.instantiate()
    if root.get_child_count() == 0 or root.get_meta("assetstudio_asset_id", "") != args[3]:
        root.free()
        quit(5)
        return
    get_root().add_child(root)
    for player_path in expected:
        var player := root.get_node_or_null(player_path) as AnimationPlayer
        var settings: Array = expected[player_path]
        if (player == null or player.autoplay != settings[0] or not player.is_playing()
                or player.current_animation != settings[0]
                or player.get_animation(settings[0]).loop_mode != settings[1]):
            push_error("Saved scene did not start the expected animation: %s" % settings[0])
            root.free()
            quit(5)
            return
    var animations := 0
    for player in root.find_children("*", "AnimationPlayer", true, false):
        animations += (player as AnimationPlayer).get_animation_list().size()
    # Godot 4's glTF importer preserves exported MikkTSpace TANGENT vertex arrays and multi-set materials natively.
    var tangent_surfaces := 0
    var total_surfaces := 0
    var unique_materials := {}
    for mi in root.find_children("*", "MeshInstance3D", true, false):
        var mesh := (mi as MeshInstance3D).mesh
        if mesh == null:
            continue
        for surf in mesh.get_surface_count():
            total_surfaces += 1
            if (mesh.surface_get_format(surf) & Mesh.ARRAY_FORMAT_TANGENT) != 0:
                tangent_surfaces += 1
            var smat := mesh.surface_get_material(surf)
            if smat != null:
                unique_materials[smat.get_instance_id()] = true
    var result := {
        "objects": root.find_children("*", "", true, false).size(),
        "meshes": root.find_children("*", "MeshInstance3D", true, false).size(),
        "actions": animations,
        "materials": unique_materials.size(),
        "tangentSurfaces": tangent_surfaces,
        "totalSurfaces": total_surfaces,
        "editorVersion": Engine.get_version_info().string,
    }
    root.free()
    var receipt := FileAccess.open(args[2], FileAccess.WRITE)
    if receipt == null:
        quit(6)
        return
    receipt.store_string(JSON.stringify(result))
    receipt.close()
    quit(0)
